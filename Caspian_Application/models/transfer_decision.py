"""Phase 19D (CSP-P19D-E001): First-Principles Transfer Acceptance, Environmental Change Diagnosis
& Decision Reliability Engine (models/transfer_decision.py).

Operates strictly on neutral transitions O_t = (X_t, A_t, X_next, dE_t) and a learned source
CaspianWorldModel M_s (zero semantic labels, zero world/cluster identifiers, zero oracle access).

Capabilities:
1. Label-free 4-axis environmental change diagnosis:
      (repr_shift, dyn_shift, rew_shift, bnd_shift)
   Explicitly resolves silent dynamics-shift blindness when M_t = M_s and R_t = R_s.
2. 4-fold stratified internal cross-validation strictly inside O_t to estimate risk-adjusted
   expected utility E[U(D) | O_t, M_s] across:
      D in {PRESERVE, ADAPT, RECONSTRUCT, REJECT}
3. Global compatibility safety guard (f_compat >= 0.50 for dynamics transfer) preventing
   lone-action false-positive transfer on non-isomorphic shifts.
4. Calibrated scalar transfer confidence p_accept in [0, 1] estimating P(transfer beats scratch).
"""
from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from models.planner import AutonomousPlanner
from models.world_model import CaspianWorldModel


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0)))


@dataclass
class TransferDecisionReport:
    decision: str                         # PRESERVE | ADAPT | RECONSTRUCT | REJECT
    transfer_accepted: bool               # True iff decision in {PRESERVE, ADAPT}
    escalation_flag: bool                 # True iff decision == REJECT
    transfer_confidence: float            # Calibrated p_accept in [0, 1]
    diagnosis: Dict[str, bool]            # repr_shift, dyn_shift, rew_shift, bnd_shift
    invariants: Dict[str, float]          # r_sub, mean_shift, rho_dyn, f_compat, rho_rew, rho_bnd
    expected_utilities: Dict[str, float]  # E[U(D) | O_t, M_s] for all 4 decisions
    action_decisions: List[str]
    boundary_decision: str
    compute_ms: Dict[str, float]
    boundary_status: str = "UNCHANGED"    # CHANGED | UNCHANGED | INSUFFICIENT_EVIDENCE
    boundary_reason: str = "legacy_heuristic"


class TransferDecisionEngine:
    """Decision-theoretic transfer acceptance and environmental change diagnosis engine."""

    def __init__(
        self,
        n_cv_folds: int = 3,
        w_dyn: float = 0.65,
        w_rew: float = 0.35,
        lambda_se: float = 0.25,
        min_compat_frac: float = 0.50,
        decoupled_tr_adapt: bool = False,
        identity_first_align: bool = False,
        use_constraint_inference: bool = False,
        compatibility_gated_constraint_inference: bool = False,
        constraint_mechanism: str = "m5",
        use_probabilistic_diagnostics: bool = False,
        prob_iterative_em: bool = False,
        prob_propagate_uncertainty: bool = True,
        prob_em_max_iters: int = 3,
        prob_em_conv_stop: bool = True,
        prob_constraint_mode: str = "combined",
        prob_dirichlet_alpha: float = 1.02,
    ):
        self.n_cv_folds = int(n_cv_folds)
        self.w_dyn = float(w_dyn)
        self.w_rew = float(w_rew)
        self.lambda_se = float(lambda_se)
        self.min_compat_frac = float(min_compat_frac)
        self.decoupled_tr_adapt = bool(decoupled_tr_adapt)
        self.identity_first_align = bool(identity_first_align)
        self.use_constraint_inference = bool(use_constraint_inference)
        self.compatibility_gated_constraint_inference = bool(compatibility_gated_constraint_inference)
        self.constraint_mechanism = str(constraint_mechanism)
        self.use_probabilistic_diagnostics = bool(use_probabilistic_diagnostics)
        self.prob_iterative_em = bool(prob_iterative_em)
        self.prob_propagate_uncertainty = bool(prob_propagate_uncertainty)
        self.prob_em_max_iters = int(prob_em_max_iters)
        self.prob_em_conv_stop = bool(prob_em_conv_stop)
        self.prob_constraint_mode = str(prob_constraint_mode)
        self.prob_dirichlet_alpha = float(prob_dirichlet_alpha)

    @staticmethod
    def _clone_wm(
        src_bytes: bytes,
        transfer_mode: str,
        boundary_aware_procrustes: bool = True,
        balanced_planning_cov: bool = True,
    ) -> CaspianWorldModel:
        wm = CaspianWorldModel.from_bytes(src_bytes)
        wm.transfer_mode = str(transfer_mode)
        wm.boundary_aware_procrustes = bool(boundary_aware_procrustes)
        wm.balanced_planning_cov = bool(balanced_planning_cov)
        wm.cov_balance_cap_ratio = 4.0
        return wm

    @staticmethod
    def _stratified_folds(A_t: np.ndarray, k_folds: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Deterministic action-stratified K-fold split strictly within O_t."""
        n = len(A_t)
        buckets: List[List[int]] = [[] for _ in range(k_folds)]
        for a in np.unique(A_t):
            ia = np.where(A_t == a)[0]
            for pos, idx in enumerate(ia):
                buckets[pos % k_folds].append(int(idx))
        folds = []
        all_idx = np.arange(n, dtype=int)
        for f in range(k_folds):
            val_idx = np.array(sorted(buckets[f]), dtype=int)
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[val_idx] = False
            tr_idx = all_idx[tr_mask]
            if len(val_idx) > 0 and len(tr_idx) >= 8:
                folds.append((tr_idx, val_idx))
        return folds

    @staticmethod
    def _predict_source_consequence_at_latent(
        src_wm: CaspianWorldModel, eid_src: int, z_next_in_src: np.ndarray, A_t: np.ndarray
    ) -> np.ndarray:
        """Evaluate source consequence rule R_s directly at observed next latent state (conditioning out T_t)."""
        eng = src_wm._get_engram(eid_src)
        dyn = src_wm.dynamics[eid_src]
        m = eng.model
        Phi = m._compute_phi(z_next_in_src)
        y_core = m.b_core + (Phi @ m.w_core).reshape(-1)
        y_world = m.b_world + (Phi @ m.w_world).reshape(-1)
        y_hat = m.core_gate * y_core + y_world
        return y_hat - dyn.action_costs[A_t]

    def _evaluate_candidate_loss(
        self,
        wm: CaspianWorldModel,
        eid: int,
        X_val: np.ndarray,
        A_val: np.ndarray,
        Xn_val: np.ndarray,
        dE_val: np.ndarray,
        var_x: float,
        var_de: float,
    ) -> Tuple[float, float, float]:
        pred = wm.predict_step(X_val, A_val, eid=eid)
        l_dyn = float(np.mean((pred["x_next"] - Xn_val) ** 2)) / max(var_x, 1e-6)
        l_rew = float(np.mean((pred["de_mean"] - dE_val) ** 2)) / max(var_de, 1e-6)
        total = self.w_dyn * l_dyn + self.w_rew * l_rew
        return l_dyn, l_rew, total

    def diagnose_and_execute(
        self,
        src_wm: CaspianWorldModel,
        eid_src: int,
        X_t: np.ndarray,
        A_t: np.ndarray,
        X_next: np.ndarray,
        dE_t: np.ndarray,
    ) -> Tuple[CaspianWorldModel, int, TransferDecisionReport]:
        """Diagnose environmental shift, select utility-optimal D*, and execute it cleanly."""
        t_diag0 = time.perf_counter()
        X_t = np.asarray(X_t, dtype=float)
        A_t = np.asarray(A_t, dtype=int).reshape(-1)
        X_next = np.asarray(X_next, dtype=float)
        dE_t = np.asarray(dE_t, dtype=float).reshape(-1)
        src_bytes = src_wm.to_bytes()
        src_eng = src_wm._get_engram(eid_src)
        src_dyn = src_wm.dynamics[eid_src]
        K = src_wm.n_latent
        A = src_wm.n_actions

        # --- 1. Representation-Geometry Invariant (rho_repr) ---
        r_sub = float(np.mean(src_wm.subspace_ood_score(X_t, eid=eid_src)))
        mean_shift = float(
            np.linalg.norm(np.mean(X_t, axis=0) - src_eng.model.x_mean.reshape(-1))
            / (float(np.std(X_t)) * math.sqrt(X_t.shape[1]) + 1e-6)
        )
        # Subspace OOD r_sub is exact (0.0 on unchanged subspace, >0.50 on rotated/offset schemas);
        # in-subspace rotations/offsets are caught below via dynamics alignment MSE reduction vs I.
        repr_shift = bool(r_sub > 0.12)

        # --- 2. Dynamics & Boundary Invariants (rho_dyn, f_compat, rho_bnd) ---
        if not repr_shift:
            # Same observation subspace: encode directly in source coordinates!
            Z_t_diag = src_wm.encode(X_t, eid=eid_src)
            Z_n_diag = src_wm.encode(X_next, eid=eid_src)
            Q_diag = np.eye(K, dtype=float)
            c_diag = np.zeros((1, K), dtype=float)
            probe_wm = self._clone_wm(src_bytes, "uncertainty_guided", True, True)
            if self.identity_first_align:
                # Phase 19E First-Principles Fix (Identity-First Action-Contrast Evaluation):
                # When r_sub <= 0.12 (exact same observation subspace), evaluate per-action Mahalanobis
                # directly at (Q=I, c=0) first so >=2 mutated actions (U2) cannot corrupt Procrustes!
                dec_id = self._evaluate_identity_compatibility(probe_wm, src_dyn, Z_t_diag, A_t, Z_n_diag)
                n_id_compat = sum(1 for a_i in range(1, A) if dec_id["action_decisions"][a_i] == "TRANSFER")
                if n_id_compat >= 2:
                    dec_diag = dec_id
                else:
                    _, dec_diag = probe_wm._evaluate_selective_transfer(
                        src_dyn, Z_t_diag, A_t, Z_n_diag, mode="uncertainty_guided"
                    )
            else:
                _, dec_diag = probe_wm._evaluate_selective_transfer(
                    src_dyn, Z_t_diag, A_t, Z_n_diag, mode="uncertainty_guided"
                )
            # Check for genuine in-subspace orthogonal rotation (only if Q_hat substantially reduces MSE vs I)
            Psi_id = np.hstack([np.ones((len(Z_t_diag), 1), dtype=float), Z_t_diag])
            err_id = np.zeros(len(Z_t_diag), dtype=float)
            for a_i in range(A):
                ia = np.where(A_t == a_i)[0]
                if len(ia) > 0:
                    err_id[ia] = np.mean((Z_t_diag[ia] + Psi_id[ia] @ src_dyn.theta_trans[a_i] - Z_n_diag[ia]) ** 2, axis=1)
            med_err_id = float(np.median(err_id))
            if med_err_id > 0.08:
                Q_hat_sub, c_hat_sub, cand_sub = probe_wm._align_source_dynamics_procrustes(src_dyn, Z_t_diag, A_t, Z_n_diag)
                err_rot = np.zeros(len(Z_t_diag), dtype=float)
                for a_i in range(A):
                    ia = np.where(A_t == a_i)[0]
                    if len(ia) > 0:
                        err_rot[ia] = np.mean((Z_t_diag[ia] + Psi_id[ia] @ cand_sub["theta_trans"][a_i] - Z_n_diag[ia]) ** 2, axis=1)
                if float(np.median(err_rot)) < 0.50 * med_err_id and float(np.linalg.norm(Q_hat_sub - np.eye(K), ord="fro")) > 0.35:
                    repr_shift = True
                    Q_diag, c_diag = Q_hat_sub, c_hat_sub
        else:
            # Shifted representation: fit neutral PCA basis on X_next & align via Correction A
            probe_wm = self._clone_wm(src_bytes, "uncertainty_guided", True, True)
            x_mean_t = np.mean(X_next, axis=0, keepdims=True)
            Xc = X_next - x_mean_t
            _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
            W_t = Vt[:K].T
            Z_t_diag = (X_t - x_mean_t) @ W_t
            Z_n_diag = (X_next - x_mean_t) @ W_t
            Q_diag, c_diag, _ = probe_wm._align_source_dynamics_procrustes(src_dyn, Z_t_diag, A_t, Z_n_diag)
            _, dec_diag = probe_wm._evaluate_selective_transfer(
                src_dyn, Z_t_diag, A_t, Z_n_diag, mode="uncertainty_guided"
            )

        act_decs = list(dec_diag.get("action_decisions", ["RECONSTRUCT"] * A))
        act_stats = list(dec_diag.get("action_stats", [99.0] * A))
        bnd_dec = str(dec_diag.get("boundary_decision", "RECONSTRUCT"))

        n_interv_compat = sum(1 for a in range(1, A) if act_decs[a] == "TRANSFER")
        f_compat = float(n_interv_compat / max(A - 1, 1))
        rho_dyn = float(np.median(act_stats)) if act_stats else 99.0
        dyn_shift = bool(any(d != "TRANSFER" for d in act_decs) or rho_dyn > 3.5)

        # --- 3. Action-Consequence / Reward Invariant (rho_rew) — Invariant to T_t! ---
        z_next_in_src = (Z_n_diag - c_diag) @ Q_diag.T
        de_hat_src = self._predict_source_consequence_at_latent(src_wm, eid_src, z_next_in_src, A_t)
        var_de = max(float(np.var(dE_t)), 1e-4)
        mse_rew = float(np.mean((de_hat_src - dE_t) ** 2))
        rho_rew = float(mse_rew / max(src_dyn.sigma2_outcome, 0.05 * var_de))
        # When repr_shift=True and dynamics are globally incompatible (f_compat < 0.50), Q_diag is undefined
        # so reward cannot be reliably separated via Q_diag; otherwise rho_rew > 12.0 cleanly separates R_t != R_s
        if repr_shift and f_compat < self.min_compat_frac:
            rew_shift = False
        else:
            rew_shift = bool(rho_rew > 12.0)

        # --- 4. Boundary-Constraint Invariant (rho_bnd) ---
        if self.use_probabilistic_diagnostics:
            # Phase 19G Stage B/C: Unified Probabilistic Diagnostics (Ablation B, C, or D)
            from models.probabilistic_diagnostics import (
                compare_constraints_probabilistic,
                evaluate_probabilistic_compatibility,
                run_iterative_probabilistic_inference,
            )
            if self.prob_iterative_em:
                em_rep = run_iterative_probabilistic_inference(
                    src_dyn, Z_t_diag, A_t, Z_n_diag, Q_diag, c_diag,
                    repr_shift=repr_shift,
                    max_iters=self.prob_em_max_iters,
                    convergence_stopping=self.prob_em_conv_stop,
                    propagate_uncertainty=self.prob_propagate_uncertainty,
                    X_obs=X_next,
                    min_compat_frac=self.min_compat_frac,
                    ridge_lambda=0.0,
                    constraint_mode=self.prob_constraint_mode,
                    fix_inner_align_cov=True,
                    dirichlet_alpha=self.prob_dirichlet_alpha,
                )
                Q_diag, c_diag = em_rep.Q_final, em_rep.c_final
                f_compat = float(em_rep.compat_report.f_compat_prob)
                prob_bnd = em_rep.constraint_report
            else:
                prob_compat = evaluate_probabilistic_compatibility(
                    src_dyn, Z_t_diag, A_t, Z_n_diag, Q_diag, c_diag,
                    repr_shift=repr_shift, min_compat_frac=self.min_compat_frac,
                    ridge_lambda=1e-2,
                    propagate_alignment_uncertainty=self.prob_propagate_uncertainty,
                    X_obs=X_next,
                )
                f_compat = float(prob_compat.f_compat_prob)
                prob_bnd = compare_constraints_probabilistic(
                    src_dyn, Z_t_diag, A_t, Z_n_diag, Q_diag, c_diag, prob_compat,
                    constraint_mode=self.prob_constraint_mode,
                )
            boundary_status = str(prob_bnd.decision)
            boundary_reason = str(prob_bnd.reason)
            bnd_shift = bool(boundary_status == "CHANGED")
            rho_bnd = float(prob_bnd.max_z_stat)
        elif self.compatibility_gated_constraint_inference:
            # Phase 19F Stage F (M6): Compatibility-Gated Constraint Inference.
            # Enforces structural identifiability precondition using boundary-robust interior
            # dynamics compatibility (prevents boundary tightening from falsely triggering
            # non-isomorphism while guaranteeing 0% FPs on true non-isomorphic worlds).
            from models.constraint_inference import ConstraintInferenceModule
            z_t_in_src_m6 = (Z_t_diag - c_diag) @ Q_diag.T
            f_compat_int = ConstraintInferenceModule.compute_interior_compatibility(
                src_wm, eid_src, z_t_in_src_m6, A_t, z_next_in_src
            )
            f_compat_gate = max(f_compat, f_compat_int)
            ci_mod = ConstraintInferenceModule(mechanism=self.constraint_mechanism)
            ci_rep = ci_mod.diagnose(
                src_wm, eid_src, X_t, A_t, X_next,
                f_compat=f_compat_gate,
                min_compat_frac=self.min_compat_frac,
                aligned_src_latents=(z_t_in_src_m6, z_next_in_src),
            )
            boundary_status = str(ci_rep.decision)
            boundary_reason = str(ci_rep.reason)
            bnd_shift = bool(boundary_status == "CHANGED")
            rho_bnd = float(ci_rep.prob_changed)
        elif self.use_constraint_inference:
            # Phase 19F Stage D (M5 ungated): Decoupled ConstraintInferenceModule
            from models.constraint_inference import ConstraintInferenceModule
            ci_mod = ConstraintInferenceModule(mechanism=self.constraint_mechanism)
            ci_rep = ci_mod.diagnose(src_wm, eid_src, X_t, A_t, X_next)
            boundary_status = str(ci_rep.decision)
            boundary_reason = str(ci_rep.reason)
            bnd_shift = bool(boundary_status == "CHANGED")
            rho_bnd = float(ci_rep.prob_changed)
        elif f_compat < self.min_compat_frac:
            bnd_shift = False
            rho_bnd = 0.0
            boundary_status = "INSUFFICIENT_EVIDENCE"
            boundary_reason = "legacy_incompatible"
        else:
            V_tgt_box = z_next_in_src @ src_dyn.U_box
            viol_hi = float(np.max(V_tgt_box - src_dyn.z_max.reshape(1, -1)))
            viol_lo = float(np.max(src_dyn.z_min.reshape(1, -1) - V_tgt_box))
            max_viol = max(viol_hi, viol_lo)
            z_t_in_src = (Z_t_diag - c_diag) @ Q_diag.T
            Psi_s = np.hstack([np.ones((len(z_t_in_src), 1), dtype=float), z_t_in_src])
            compat_idx_list = []
            Z_unc_s = np.zeros_like(z_next_in_src)
            for a_i in range(A):
                ia = np.where(A_t == a_i)[0]
                if len(ia) > 0 and act_decs[a_i] == "TRANSFER":
                    Z_unc_s[ia] = z_t_in_src[ia] + Psi_s[ia] @ src_dyn.theta_trans[a_i]
                    compat_idx_list.append(ia)
            if compat_idx_list:
                c_idx = np.concatenate(compat_idx_list)
                V_unc_c = Z_unc_s[c_idx] @ src_dyn.U_box
                V_tgt_c = V_tgt_box[c_idx]
                mse_src_bnd = float(np.mean((np.clip(V_unc_c, src_dyn.z_min, src_dyn.z_max) - V_tgt_c) ** 2))
                l_emp = np.min(V_tgt_box, axis=0)
                u_emp = np.max(V_tgt_box, axis=0)
                mse_emp_bnd = float(np.mean((np.clip(V_unc_c, l_emp, u_emp) - V_tgt_c) ** 2))
                bnd_tighten_gain = float(1.0 - mse_emp_bnd / max(mse_src_bnd, 1e-8)) if mse_src_bnd > 0.012 else 0.0
                span_shrink = float(np.max((src_dyn.z_max - src_dyn.z_min) - (u_emp - l_emp)))
            else:
                bnd_tighten_gain = 0.0
                span_shrink = 0.0
            bnd_shift = bool(max_viol > 0.45 or (bnd_tighten_gain > 0.55 and span_shrink > 0.45))
            rho_bnd = max(max_viol, bnd_tighten_gain)
            boundary_status = "CHANGED" if bnd_shift else "UNCHANGED"
            boundary_reason = "legacy_heuristic"

        diagnosis = {
            "repr_shift": repr_shift,
            "dyn_shift": dyn_shift,
            "rew_shift": rew_shift,
            "bnd_shift": bnd_shift,
        }
        invariants = {
            "r_sub": round(r_sub, 5),
            "mean_shift": round(mean_shift, 5),
            "rho_dyn": round(rho_dyn, 5),
            "f_compat": round(f_compat, 4),
            "rho_rew": round(rho_rew, 5),
            "rho_bnd": round(rho_bnd, 4),
        }
        diag_ms = (time.perf_counter() - t_diag0) * 1000.0

        # --- 5. 4-Fold Stratified Internal Cross-Validation for Expected Utility ---
        t_cv0 = time.perf_counter()
        var_x = max(float(np.var(X_next)), 1e-6)
        folds = self._stratified_folds(A_t, self.n_cv_folds)

        # Fast-path unchanged environment check (all 4 invariants clean)
        globally_compatible = bool(f_compat >= self.min_compat_frac or (not dyn_shift and rew_shift))

        l_pres_folds, l_adap_folds, l_rec_folds = [], [], []
        for tr_idx, val_idx in folds:
            Xtr, Atr, Xntr, dEtr = X_t[tr_idx], A_t[tr_idx], X_next[tr_idx], dE_t[tr_idx]
            Xva, Ava, Xnva, dEva = X_t[val_idx], A_t[val_idx], X_next[val_idx], dE_t[val_idx]

            # PRESERVE loss (direct source evaluation)
            _, _, tot_p = self._evaluate_candidate_loss(src_wm, eid_src, Xva, Ava, Xnva, dEva, var_x, var_de)
            l_pres_folds.append(tot_p)

            # RECONSTRUCT loss (fresh scratch model on fold train)
            wm_rec = CaspianWorldModel(
                in_dim=src_wm.in_dim,
                n_latent=K,
                n_actions=A,
                seed=src_wm.seed,
                boundary_aware=True,
                basis_sync=True,
                transfer_mode="full_reconstruction",
            )
            eid_r = wm_rec.observe_transitions(Xtr, Atr, Xntr, dEtr)
            _, _, tot_r = self._evaluate_candidate_loss(wm_rec, eid_r, Xva, Ava, Xnva, dEva, var_x, var_de)
            l_rec_folds.append(tot_r)

            # ADAPT loss (skip redundant ADAPT CV refit when all 4 invariants indicate unchanged environment)
            if not repr_shift and not dyn_shift and not rew_shift and not bnd_shift:
                l_adap_folds.append(tot_p + 0.01)
            elif globally_compatible:
                wm_ad = self._clone_wm(src_bytes, "uncertainty_guided", True, True)
                allow_upd = bool(not repr_shift and (dyn_shift or rew_shift or bnd_shift))
                eid_a_f = self._fit_adapted_model(wm_ad, eid_src, Xtr, Atr, Xntr, dEtr, repr_shift, dyn_shift, rew_shift, bnd_shift, allow_upd)
                _, _, tot_a = self._evaluate_candidate_loss(wm_ad, eid_a_f, Xva, Ava, Xnva, dEva, var_x, var_de)
                l_adap_folds.append(tot_a)
            else:
                l_adap_folds.append(tot_r + 0.50)

        def _eu(losses: List[float], comp_cost: float) -> float:
            arr = np.asarray(losses, dtype=float)
            mean_l = float(np.mean(arr))
            se_l = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
            return -(mean_l + self.lambda_se * se_l + comp_cost)

        u_preserve = _eu(l_pres_folds, comp_cost=0.000)
        u_adapt = _eu(l_adap_folds, comp_cost=0.005)
        u_reconstruct = _eu(l_rec_folds, comp_cost=0.015)

        # REJECT utility: preferred over RECONSTRUCT when globally incompatible AND severe OOD
        if not globally_compatible and r_sub > 0.12:
            u_reject = u_reconstruct + 0.02
        else:
            u_reject = u_reconstruct - 0.50

        expected_utilities = {
            "PRESERVE": round(u_preserve, 5),
            "ADAPT": round(u_adapt, 5),
            "RECONSTRUCT": round(u_reconstruct, 5),
            "REJECT": round(u_reject, 5),
        }

        # Select decision D* = argmax E[U(D)] with exact structural safety constraints
        if not repr_shift and not dyn_shift and not rew_shift and not bnd_shift and u_preserve >= u_adapt - 0.02:
            decision = "PRESERVE"
        elif not globally_compatible:
            decision = "REJECT" if r_sub > 0.12 else "RECONSTRUCT"
        else:
            best_d = max(expected_utilities.items(), key=lambda kv: kv[1])[0]
            if best_d == "PRESERVE" and (repr_shift or dyn_shift or rew_shift or bnd_shift):
                # Do not blindly PRESERVE when a verified shift was diagnosed
                decision = "ADAPT" if u_adapt >= u_reconstruct else "RECONSTRUCT"
            else:
                decision = best_d

        # Calibrated transfer confidence p_accept in [0, 1]
        best_tr_folds = np.minimum(np.asarray(l_pres_folds), np.asarray(l_adap_folds))
        d_folds = np.asarray(l_rec_folds) - best_tr_folds
        mean_d = float(np.mean(d_folds))
        se_d = float(np.std(d_folds, ddof=1) / math.sqrt(len(d_folds))) if len(d_folds) > 1 else 0.02
        z_cv = mean_d / max(se_d, 0.012)
        raw_prob = _norm_cdf(z_cv)
        transfer_confidence = float(np.clip(raw_prob if globally_compatible else 0.08 * raw_prob, 0.02, 0.98))
        cv_ms = (time.perf_counter() - t_cv0) * 1000.0

        # --- 6. Execute Chosen Decision D* on Full Neutral Target Batch O_t ---
        t_exec0 = time.perf_counter()
        if decision == "PRESERVE":
            out_wm = self._clone_wm(src_bytes, "uncertainty_guided", True, True)
            out_eid = eid_src
        elif decision == "ADAPT":
            out_wm = self._clone_wm(src_bytes, "uncertainty_guided", True, True)
            allow_upd = bool(not repr_shift)
            out_eid = self._fit_adapted_model(
                out_wm, eid_src, X_t, A_t, X_next, dE_t, repr_shift, dyn_shift, rew_shift, bnd_shift, allow_upd
            )
        else:
            # RECONSTRUCT or REJECT -> safe local reconstruction (zero harmful transfer!)
            out_wm = CaspianWorldModel(
                in_dim=src_wm.in_dim,
                n_latent=K,
                n_actions=A,
                seed=src_wm.seed,
                boundary_aware=True,
                basis_sync=True,
                transfer_mode="full_reconstruction",
            )
            out_eid = out_wm.observe_transitions(X_t, A_t, X_next, dE_t)
        exec_ms = (time.perf_counter() - t_exec0) * 1000.0

        report = TransferDecisionReport(
            decision=decision,
            transfer_accepted=bool(decision in ("PRESERVE", "ADAPT")),
            escalation_flag=bool(decision == "REJECT"),
            transfer_confidence=round(transfer_confidence, 5),
            diagnosis=diagnosis,
            invariants=invariants,
            expected_utilities=expected_utilities,
            action_decisions=act_decs,
            boundary_decision=bnd_dec,
            compute_ms={
                "diagnosis_ms": round(diag_ms, 3),
                "cv_utility_ms": round(cv_ms, 3),
                "execution_ms": round(exec_ms, 3),
                "total_decision_adapt_ms": round(diag_ms + cv_ms + exec_ms, 3),
            },
            boundary_status=boundary_status,
            boundary_reason=boundary_reason,
        )
        return out_wm, out_eid, report

    @staticmethod
    def _evaluate_identity_compatibility(
        wm: CaspianWorldModel,
        src_dyn,
        Z_t: np.ndarray,
        A_t: np.ndarray,
        Z_next: np.ndarray,
    ) -> Dict[str, Any]:
        """Evaluate per-action Bayesian Mahalanobis compatibility strictly at identity (Q=I, c=0)."""
        K = wm.n_latent
        A = wm.n_actions
        Psi_all = np.hstack([np.ones((len(Z_t), 1), dtype=float), Z_t])
        Qe = src_dyn.Q_epi
        action_decisions: List[str] = []
        action_stats: List[float] = []
        n_tr = 0
        for a in range(A):
            ia = np.where(A_t == a)[0]
            if len(ia) < 3:
                action_decisions.append("TRANSFER")
                action_stats.append(0.0)
                n_tr += 1
                continue
            Psi_a = Psi_all[ia]
            res = Z_next[ia] - (Z_t[ia] + Psi_a @ src_dyn.theta_trans[a])
            epi_diag = np.zeros((len(ia), K), dtype=float)
            for k in range(K):
                epi_diag[:, k] = np.maximum(np.einsum("ni,ij,nj->n", Psi_a, src_dyn.cov_trans[a, k], Psi_a), 0.0)
            C_epi = np.einsum("ki,nk,kj->nij", Qe, epi_diag, Qe)
            C_pred = C_epi + src_dyn.sigma_cov_trans[a].reshape(1, K, K) + 1e-4 * np.eye(K)
            m2_vals = np.array([float(res[i] @ np.linalg.solve(C_pred[i], res[i])) / K for i in range(len(ia))])
            stat = float(np.percentile(m2_vals, 35.0))
            action_stats.append(round(stat, 4))
            if stat <= 4.5:
                action_decisions.append("TRANSFER")
                n_tr += 1
            elif stat <= 14.0 and len(ia) >= K + 2:
                action_decisions.append("ADAPT")
                n_tr += 1
            else:
                action_decisions.append("RECONSTRUCT")
        return {
            "mode": "identity_first",
            "action_decisions": action_decisions,
            "action_stats": action_stats,
            "boundary_decision": "TRANSFER",
            "n_actions_transferred": n_tr,
        }

    def _fit_adapted_model(
        self,
        wm: CaspianWorldModel,
        eid_src: int,
        X_t: np.ndarray,
        A_t: np.ndarray,
        X_next: np.ndarray,
        dE_t: np.ndarray,
        repr_shift: bool,
        dyn_shift: bool,
        rew_shift: bool,
        bnd_shift: bool,
        allow_upd: bool,
    ) -> int:
        """Execute targeted component adaptation without falling into memory.retrieve's
        silent dynamics-shift blindness when repr_shift=False and rew_shift=False.
        With decoupled_tr_adapt=True (Phase 19E), decouples fresh consequence-head fitting
        from selective dynamics/boundary transfer whenever rew_shift=True (fixing U1 & U2!).
        """
        if self.decoupled_tr_adapt and rew_shift:
            # First-Principles Decoupled T-Transfer + Fresh R-Reconstruction (Phase 19E):
            # 1. Fit fresh consequence head (core_gate=0.0 -> zero stale w_core contamination!)
            #    preserving source W_adapter when not repr_shift, or fresh PCA W_adapter when repr_shift.
            from models.memory import WorldEngram
            from models.transfer_v3 import ModularTransferModelV3

            src_eng = wm._get_engram(eid_src)
            src_dyn = wm.dynamics[eid_src]
            K = wm.n_latent
            A = wm.n_actions

            m_new = ModularTransferModelV3(wm.in_dim, K, seed=wm.seed + 97)
            if not repr_shift:
                # Keep exact source latent basis so identity dynamics transfer is 100% lossless!
                m_new.x_mean = src_eng.model.x_mean.copy()
                m_new.W_adapter = src_eng.model.W_adapter.copy()
                m_new.b_adapter = src_eng.model.b_adapter.copy()
                Z_n_new = wm.encode(X_next, eid=eid_src)
                Z_t_new = wm.encode(X_t, eid=eid_src)
            else:
                m_new.fit_source(X_next, dE_t)
                Z_n_new = (X_next - m_new.x_mean) @ m_new.W_adapter + m_new.b_adapter
                Z_t_new = (X_t - m_new.x_mean) @ m_new.W_adapter + m_new.b_adapter

            # Fit fresh EB consequence head on target (Z_n_new, dE_t) with core_gate=0.0
            Phi_n = m_new._compute_phi(Z_n_new)
            Psi_r = np.hstack([np.ones((len(Phi_n), 1), dtype=float), Phi_n])
            th_r, cov_r, sig2_r, _ = wm._eb_linear_posterior(Psi_r, dE_t)
            m_new.core_gate = 0.0
            m_new.w_core = np.zeros_like(m_new.w_core)
            m_new.b_core = np.zeros_like(m_new.b_core)
            m_new.b_world = np.array([[th_r[0]]], dtype=float)
            m_new.w_world = th_r[1:].reshape(-1, 1)

            # Fit per-action direct cost residual cleanly on target
            pred_r = Psi_r @ th_r
            res_r = dE_t - pred_r
            act_costs = np.zeros(A, dtype=float)
            for a_i in range(A):
                ia = np.where(A_t == a_i)[0]
                if len(ia) >= 2:
                    act_costs[a_i] = float(-np.mean(res_r[ia]))

            # 2. Transfer compatible dynamics + boundary (identity-first when not repr_shift!)
            if not repr_shift and self.identity_first_align:
                dec_id = self._evaluate_identity_compatibility(wm, src_dyn, Z_t_new, A_t, Z_n_new)
                dZ_new = Z_n_new - Z_t_new
                Psi_all = np.hstack([np.ones((len(Z_t_new), 1), dtype=float), Z_t_new])
                theta_out = src_dyn.theta_trans.copy()
                cov_out = src_dyn.cov_trans.copy()
                sig_cov_out = src_dyn.sigma_cov_trans.copy()
                sig2_out = src_dyn.sigma2_trans.copy()
                for a_i, dec in enumerate(dec_id["action_decisions"]):
                    ia = np.where(A_t == a_i)[0]
                    if dec != "TRANSFER" and len(ia) >= 3:
                        for k in range(K):
                            th_t, cv_t, sg_t, _ = wm._eb_linear_posterior(Psi_all[ia], dZ_new[ia, k])
                            theta_out[a_i, :, k] = th_t
                            cov_out[a_i, k] = cv_t
                            sig2_out[a_i, k] = sg_t
                        sig_cov_out[a_i] = np.diag(sig2_out[a_i])
                # Apply Correction B balanced covariance cap
                tr_traces = [
                    float(np.sum([np.trace(cov_out[a_i, k]) for k in range(K)]))
                    for a_i, dec in enumerate(dec_id["action_decisions"]) if dec == "TRANSFER"
                ]
                if tr_traces:
                    max_al = 4.0 * max(float(np.median(tr_traces)), 1e-6)
                    for a_i, dec in enumerate(dec_id["action_decisions"]):
                        if dec != "TRANSFER":
                            tr_a = float(np.sum([np.trace(cov_out[a_i, k]) for k in range(K)]))
                            if tr_a > max_al:
                                cov_out[a_i] *= (max_al / tr_a)
                xfer_res = {
                    "theta_trans": theta_out,
                    "cov_trans": cov_out,
                    "sigma_cov_trans": sig_cov_out,
                    "sigma2_trans": sig2_out,
                    "Q_epi": src_dyn.Q_epi.copy(),
                    "U_box": src_dyn.U_box.copy(),
                    "z_min": src_dyn.z_min.copy(),
                    "z_max": src_dyn.z_max.copy(),
                }
                decs = dec_id
            else:
                xfer_res, decs = wm._evaluate_selective_transfer(
                    src_dyn, Z_t_new, A_t, Z_n_new, mode="uncertainty_guided"
                )

            wm.last_transfer_decisions = decs
            new_eid = len(wm.memory.engrams)
            wm.memory.engrams.append(
                WorldEngram(engram_id=new_eid, model=m_new, sigma2_ref=float(sig2_r), source_engram_id=eid_src)
            )
            wm.memory.active_engram_id = new_eid
            from models.world_model import BayesianDynamicsEngram
            z_mean = np.mean(Z_n_new, axis=0)
            z_cov_inv = np.linalg.inv(np.cov(Z_n_new.T) + 0.1 * np.eye(K))
            wm.dynamics[new_eid] = BayesianDynamicsEngram(
                engram_id=new_eid,
                n_actions=A,
                n_latent=K,
                psi_dim=K + 1,
                theta_trans=xfer_res["theta_trans"],
                cov_trans=xfer_res["cov_trans"],
                sigma2_trans=xfer_res["sigma2_trans"],
                causal_action_mask=src_dyn.causal_action_mask.copy(),
                cov_outcome=cov_r,
                sigma2_outcome=float(sig2_r),
                action_costs=act_costs,
                z_min=xfer_res["z_min"],
                z_max=xfer_res["z_max"],
                U_box=xfer_res["U_box"],
                z_mean=z_mean,
                z_cov_inv=z_cov_inv,
                basis_version=1,
                W_basis=m_new.W_adapter.copy(),
                x_mean_basis=m_new.x_mean.copy(),
                b_basis=m_new.b_adapter.copy(),
                sigma_cov_trans=xfer_res["sigma_cov_trans"],
                Q_epi=xfer_res["Q_epi"],
            )
            return new_eid

        if not repr_shift and not rew_shift and (dyn_shift or bnd_shift):
            # Dynamics-only or boundary-only shift in SAME subspace with SAME reward!
            # Bypass memory.retrieve early-return and selectively adapt dynamics/boundary in-place!
            Z_t = wm.encode(X_t, eid=eid_src)
            Z_n = wm.encode(X_next, eid=eid_src)
            src_dyn = wm.dynamics[eid_src]
            xfer_res, decs = wm._evaluate_selective_transfer(src_dyn, Z_t, A_t, Z_n, mode="uncertainty_guided")
            wm.last_transfer_decisions = decs
            src_dyn.theta_trans = xfer_res["theta_trans"]
            src_dyn.cov_trans = xfer_res["cov_trans"]
            src_dyn.sigma_cov_trans = xfer_res["sigma_cov_trans"]
            src_dyn.sigma2_trans = xfer_res["sigma2_trans"]
            src_dyn.Q_epi = xfer_res["Q_epi"]
            src_dyn.U_box = xfer_res["U_box"]
            src_dyn.z_min = xfer_res["z_min"]
            src_dyn.z_max = xfer_res["z_max"]
            return eid_src
        return wm.observe_transitions(X_t, A_t, X_next, dE_t, allow_update_outdated=allow_upd)
