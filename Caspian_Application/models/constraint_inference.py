"""Phase 19F Stage D: Standalone Constraint Inference & Comparative Boundary-Shift Diagnosis
Module (models/constraint_inference.py).

Decouples two distinct cognitive tasks strictly from neutral transitions (zero semantic labels,
zero hidden environment identifiers, zero oracle access):
  Stage 1 — Constraint Inference (infer_constraints):
      Estimates per-face orthogonal constraint bounds g_{k,+}(z) = (z U)_k - u_k <= 0 and
      g_{k,-}(z) = l_k - (z U)_k <= 0, per-face interior noise scale sigma_int_k, and
      evidence quality (outer-region probe count, distinct probing actions, face coverage),
      after filtering mutated actions via 25th-percentile interior residual.
  Stage 2 — Comparative Boundary-Shift Diagnosis (diagnose_boundary_shift):
      Compares source constraints against target evidence using a justified asymmetric
      corroboration fusion of:
        - M2 (Face-level one-sided transition residual z-score: high recall, rotated-shift robust)
        - M4 (Wall-directed vs interior action-contrast truncation: low FPR, Dynamics != Constraints)
      Explicitly represents insufficient evidence via a 3-way outcome:
        CHANGED | UNCHANGED | INSUFFICIENT_EVIDENCE
"""
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from models.world_model import CaspianWorldModel


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(x))))))


@dataclass
class FaceConstraintEstimate:
    face_idx: int
    l_est: float
    u_est: float
    sigma_int: float
    n_probes: int
    n_distinct_actions: int
    z_m2: float
    c_m4: float
    face_prob_changed: float
    face_status: str  # CHANGED | UNCHANGED | INSUFFICIENT_EVIDENCE


@dataclass
class ConstraintDiagnosisReport:
    decision: str                     # CHANGED | UNCHANGED | INSUFFICIENT_EVIDENCE
    prob_changed: float               # Calibrated probability in [0, 1] (0.50 when INSUFFICIENT_EVIDENCE)
    confidence: float                 # Decision confidence in [0.5, 1.0] (0.50 when INSUFFICIENT_EVIDENCE)
    n_total_probes: int
    n_faces_probed: int
    n_distinct_probing_actions: int
    max_z_m2: float
    max_c_m4: float
    inferred_l: np.ndarray            # (K,) inferred lower bounds in source U_box frame
    inferred_u: np.ndarray            # (K,) inferred upper bounds in source U_box frame
    action_interior_ok: List[bool]    # Which actions passed interior dynamics consistency filter
    per_face: List[FaceConstraintEstimate]
    reason: str = ""                  # boundary_constraint_changed | sufficient_evidence_unchanged | insufficient_boundary_contact | incompatible_representation


class ConstraintInferenceModule:
    """Two-stage constraint inference and comparative boundary-shift diagnosis module."""

    def __init__(
        self,
        z_m2_thresh: float = 3.2,
        c_m4_corrob_thresh: float = 1.55,
        z_m2_strong_thresh: float = 5.0,
        c_m4_min_dir_thresh: float = 1.15,
        min_total_probes: int = 4,
        min_faces_probed: int = 2,
        min_distinct_actions: int = 2,
        interior_sq_thresh: float = 0.04,
        mechanism: str = "m5",
    ):
        if mechanism not in ("m2", "m4", "m5"):
            raise ValueError(f"Unsupported constraint mechanism: {mechanism!r}")
        self.z_m2_thresh = float(z_m2_thresh)
        self.c_m4_corrob_thresh = float(c_m4_corrob_thresh)
        self.z_m2_strong_thresh = float(z_m2_strong_thresh)
        self.c_m4_min_dir_thresh = float(c_m4_min_dir_thresh)
        self.min_total_probes = int(min_total_probes)
        self.min_faces_probed = int(min_faces_probed)
        self.min_distinct_actions = int(min_distinct_actions)
        self.interior_sq_thresh = float(interior_sq_thresh)
        self.mechanism = str(mechanism)

    def align_to_source_box_frame(
        self,
        src_wm: CaspianWorldModel,
        eid_src: int,
        X_t: np.ndarray,
        A_t: np.ndarray,
        X_next: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[bool]]:
        """Project neutral target transitions into source orthogonal box-normal frame V = Z @ U_box_src.
        Filters mutated actions using 25th-percentile interior residual so dynamics shifts do not
        corrupt constraint inference.
        """
        X_t = np.asarray(X_t, dtype=float)
        A_t = np.asarray(A_t, dtype=int).reshape(-1)
        X_next = np.asarray(X_next, dtype=float)
        src_dyn = src_wm.dynamics[eid_src]
        K = src_wm.n_latent
        A = src_wm.n_actions

        r_sub = float(np.mean(src_wm.subspace_ood_score(X_t, eid=eid_src)))
        if r_sub <= 0.12:
            Z_t = src_wm.encode(X_t, eid=eid_src)
            Z_n = src_wm.encode(X_next, eid=eid_src)
        else:
            x_mean_t = np.mean(X_next, axis=0, keepdims=True)
            Xc = X_next - x_mean_t
            if float(np.linalg.norm(Xc)) < 1e-8:
                Z_t = np.zeros((len(X_t), K), dtype=float)
                Z_n = np.zeros((len(X_next), K), dtype=float)
            else:
                _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
                W_t = Vt[:K].T
                Z_t_raw = (X_t - x_mean_t) @ W_t
                Z_n_raw = (X_next - x_mean_t) @ W_t
                probe = CaspianWorldModel.from_bytes(src_wm.to_bytes())
                probe.boundary_aware_procrustes = True
                Q_hat, c_hat, _ = probe._align_source_dynamics_procrustes(src_dyn, Z_t_raw, A_t, Z_n_raw)
                Z_t = (Z_t_raw - c_hat) @ Q_hat.T
                Z_n = (Z_n_raw - c_hat) @ Q_hat.T

        Psi = np.hstack([np.ones((len(Z_t), 1), dtype=float), Z_t])
        Z_unc = np.zeros_like(Z_n)
        action_interior_ok: List[bool] = []
        for a in range(A):
            ia = np.where(A_t == a)[0]
            if len(ia) == 0:
                action_interior_ok.append(True)
                continue
            Z_unc[ia] = Z_t[ia] + Psi[ia] @ src_dyn.theta_trans[a]
            sq = np.mean((Z_unc[ia] - Z_n[ia]) ** 2, axis=1)
            action_interior_ok.append(bool(float(np.percentile(sq, 25.0)) < self.interior_sq_thresh))

        U = src_dyn.U_box
        return Z_t @ U, Z_n @ U, Z_unc @ U, src_dyn.z_min.copy(), src_dyn.z_max.copy(), action_interior_ok

    def diagnose_from_box_frame(
        self,
        V_t: np.ndarray,
        V_tgt: np.ndarray,
        V_unc: np.ndarray,
        A_t: np.ndarray,
        l_src: np.ndarray,
        u_src: np.ndarray,
        action_interior_ok: List[bool],
    ) -> ConstraintDiagnosisReport:
        """Run Stage 1 (per-face constraint inference) + Stage 2 (comparative 3-way diagnosis)."""
        V_t = np.asarray(V_t, dtype=float)
        V_tgt = np.asarray(V_tgt, dtype=float)
        V_unc = np.asarray(V_unc, dtype=float)
        A_t = np.asarray(A_t, dtype=int).reshape(-1)
        K = V_tgt.shape[1]

        ok_mask = np.array([action_interior_ok[int(a)] for a in A_t], dtype=bool)
        if int(np.sum(ok_mask)) < 6:
            return ConstraintDiagnosisReport(
                decision="INSUFFICIENT_EVIDENCE",
                prob_changed=0.50,
                confidence=0.50,
                n_total_probes=0,
                n_faces_probed=0,
                n_distinct_probing_actions=0,
                max_z_m2=0.0,
                max_c_m4=0.0,
                inferred_l=l_src.copy(),
                inferred_u=u_src.copy(),
                action_interior_ok=list(action_interior_ok),
                per_face=[],
            )

        V0 = V_t[ok_mask]
        Vt = V_tgt[ok_mask]
        Vu = V_unc[ok_mask]
        Ao = A_t[ok_mask]

        per_face: List[FaceConstraintEstimate] = []
        inferred_l = l_src.copy()
        inferred_u = u_src.copy()
        total_probes = 0
        faces_probed = 0
        all_probing_actions: set = set()
        max_z_m2 = 0.0
        max_c_m4 = 0.0
        any_face_changed = False
        best_face_prob = 0.0

        for k in range(K):
            rad_k = max(0.5 * float(u_src[k] - l_src[k]), 1e-4)
            mid_k = 0.5 * float(u_src[k] + l_src[k])
            probe_m = np.abs(Vu[:, k] - mid_k) > 0.68 * rad_k
            n_probes_k = int(np.sum(probe_m))
            acts_k = set(int(a) for a in Ao[probe_m])
            n_acts_k = len(acts_k)
            total_probes += n_probes_k
            if n_probes_k >= 2:
                faces_probed += 1
            all_probing_actions.update(acts_k)

            lo_e, hi_e = float(np.min(Vt[:, k])), float(np.max(Vt[:, k]))
            int_m = (Vt[:, k] > lo_e + 0.10) & (Vt[:, k] < hi_e - 0.10)
            sig_int = float(np.std(Vu[int_m, k] - Vt[int_m, k])) if int(np.sum(int_m)) >= 4 else 0.05
            sig_int = max(sig_int, 0.035)

            # --- M2: Face-level one-sided residual z-score ---
            err_src = np.abs(np.clip(Vu[:, k], l_src[k], u_src[k]) - Vt[:, k])
            err_emp = np.abs(np.clip(Vu[:, k], lo_e, hi_e) - Vt[:, k])
            act_m = (Vu[:, k] > hi_e + 0.04) | (Vu[:, k] < lo_e - 0.04)
            n_act = int(np.sum(act_m))
            if n_act >= 2:
                z_m2 = float(np.mean(err_src[act_m] - err_emp[act_m])) / sig_int * math.sqrt(n_act)
            else:
                z_m2 = 0.0
            # Also handle genuine boundary expansion (>= 3 points strictly outside source bounds by > 0.35,
            # preventing small Procrustes offset jitter on representation-only shifts from causing false alarms)
            exp_hi = int(np.sum(Vt[:, k] > u_src[k] + 0.35))
            exp_lo = int(np.sum(Vt[:, k] < l_src[k] - 0.35))
            if exp_hi >= 3 or exp_lo >= 3:
                z_m2 = max(z_m2, 6.0)

            # --- M4: Wall-directed vs interior action-contrast truncation ---
            # Physical wall requires BOTH directional intent crossing the face AND terminal pile-up on the face!
            hi_dir = (
                (hi_e < u_src[k] - 0.18)
                & (Vt[:, k] >= hi_e - 0.06)
                & (Vu[:, k] > hi_e + 0.05)
                & ((Vu[:, k] - V0[:, k]) > 0.05)
            )
            lo_dir = (
                (lo_e > l_src[k] + 0.18)
                & (Vt[:, k] <= lo_e + 0.06)
                & (Vu[:, k] < lo_e - 0.05)
                & ((Vu[:, k] - V0[:, k]) < -0.05)
            )
            wall_m = hi_dir | lo_dir
            non_wall_m = ~wall_m
            n_w = int(np.sum(wall_m))
            if n_w >= 2 and int(np.sum(non_wall_m)) >= 4:
                trunc_w = np.abs(Vu[wall_m, k] - Vt[wall_m, k])
                err_int = float(np.median(np.abs(Vu[non_wall_m, k] - Vt[non_wall_m, k]))) + 0.03
                c_m4 = float(np.mean(trunc_w) / err_int) * min(1.0, n_w / 3.0)
            elif exp_hi >= 3 or exp_lo >= 3:
                c_m4 = 3.0
            else:
                c_m4 = 0.0

            max_z_m2 = max(max_z_m2, z_m2)
            max_c_m4 = max(max_c_m4, c_m4)

            # Calibrated probability with mechanism selection & disagreement shrinkage
            p_m2 = _sigmoid(0.85 * (z_m2 - self.z_m2_thresh))
            p_m4 = _sigmoid(1.50 * (c_m4 - self.c_m4_corrob_thresh))
            if self.mechanism == "m2":
                corroborated = bool(z_m2 >= self.z_m2_thresh)
                p_face = float(p_m2)
            elif self.mechanism == "m4":
                corroborated = bool(c_m4 >= self.c_m4_corrob_thresh)
                p_face = float(p_m4)
            else:
                # Justified Asymmetric Corroboration Fusion Rule (accounts for M2-M4 dependence):
                # Requires M2 significance AND M4 directional truncation corroboration (suppressing C01_dyn_only FPs),
                # or overwhelming M2 residual with minimum directional consistency (preserving C11_both_repr recall).
                corroborated = (z_m2 >= self.z_m2_thresh and c_m4 >= self.c_m4_corrob_thresh) or (
                    z_m2 >= self.z_m2_strong_thresh and c_m4 >= self.c_m4_min_dir_thresh
                )
                if (p_m2 >= 0.5) == (p_m4 >= 0.5):
                    # Concordant evidence: conservative weighted fusion (avoids double-counting)
                    p_face = float(0.60 * p_m2 + 0.40 * p_m4)
                else:
                    # Discordant evidence (M2 vs M4 disagree): shrink toward 0.50
                    p_face = float(0.50 + 0.45 * (0.55 * p_m2 + 0.45 * p_m4 - 0.50))

            if n_probes_k < 2 and not corroborated:
                f_status = "INSUFFICIENT_EVIDENCE"
                p_face = 0.50
            elif corroborated:
                f_status = "CHANGED"
                any_face_changed = True
                if hi_e < u_src[k] - 0.18 or exp_hi >= 2:
                    inferred_u[k] = hi_e
                if lo_e > l_src[k] + 0.18 or exp_lo >= 2:
                    inferred_l[k] = lo_e
            else:
                f_status = "UNCHANGED"

            best_face_prob = max(best_face_prob, p_face if f_status != "INSUFFICIENT_EVIDENCE" else 0.0)
            per_face.append(
                FaceConstraintEstimate(
                    face_idx=k,
                    l_est=round(float(inferred_l[k]), 5),
                    u_est=round(float(inferred_u[k]), 5),
                    sigma_int=round(sig_int, 5),
                    n_probes=n_probes_k,
                    n_distinct_actions=n_acts_k,
                    z_m2=round(z_m2, 4),
                    c_m4=round(c_m4, 4),
                    face_prob_changed=round(p_face, 4),
                    face_status=f_status,
                )
            )

        n_distinct_acts = len(all_probing_actions)
        sufficient_evidence = bool(
            total_probes >= self.min_total_probes
            and faces_probed >= self.min_faces_probed
            and n_distinct_acts >= self.min_distinct_actions
        )

        if any_face_changed:
            decision = "CHANGED"
            prob_changed = float(np.clip(best_face_prob, 0.51, 0.99))
            confidence = prob_changed
            reason = "boundary_constraint_changed"
        elif not sufficient_evidence:
            decision = "INSUFFICIENT_EVIDENCE"
            prob_changed = 0.50
            confidence = 0.50
            reason = "insufficient_boundary_contact"
        else:
            decision = "UNCHANGED"
            prob_changed = float(np.clip(best_face_prob, 0.01, 0.49))
            confidence = 1.0 - prob_changed
            reason = "sufficient_evidence_unchanged"

        return ConstraintDiagnosisReport(
            decision=decision,
            prob_changed=round(prob_changed, 4),
            confidence=round(confidence, 4),
            n_total_probes=total_probes,
            n_faces_probed=faces_probed,
            n_distinct_probing_actions=n_distinct_acts,
            max_z_m2=round(max_z_m2, 4),
            max_c_m4=round(max_c_m4, 4),
            inferred_l=inferred_l,
            inferred_u=inferred_u,
            action_interior_ok=list(action_interior_ok),
            per_face=per_face,
            reason=reason,
        )

    @staticmethod
    def compute_interior_compatibility(
        src_wm: CaspianWorldModel,
        eid_src: int,
        Z_t_in_src: np.ndarray,
        A_t: np.ndarray,
        Z_n_in_src: np.ndarray,
        median_mse_thresh: float = 0.025,
    ) -> float:
        """Compute boundary-robust interior dynamics compatibility fraction in [0, 1].

        First-principles rationale (Dynamics != Constraints):
        A naive mean-residual compatibility check over all transitions is corrupted when a
        tightened boundary clips 30-50% of transitions (false non-isomorphism on C6/B1).
        Evaluating the MEDIAN (50th-percentile) per-action transition MSE in source latent
        coordinates excludes wall-clipped tails while remaining high whenever interior
        dynamics are genuinely non-isomorphic (C7, C7b).
        """
        src_dyn = src_wm.dynamics[eid_src]
        A = src_wm.n_actions
        Psi = np.hstack([np.ones((len(Z_t_in_src), 1), dtype=float), Z_t_in_src])
        ok = 0
        for a in range(1, A):
            ia = np.where(A_t == a)[0]
            if len(ia) < 3:
                ok += 1
                continue
            res = Z_n_in_src[ia] - (Z_t_in_src[ia] + Psi[ia] @ src_dyn.theta_trans[a])
            if float(np.median(np.mean(res ** 2, axis=1))) <= float(median_mse_thresh):
                ok += 1
        return float(ok / max(A - 1, 1))

    def diagnose_from_aligned_latents(
        self,
        src_wm: CaspianWorldModel,
        eid_src: int,
        Z_t_in_src: np.ndarray,
        A_t: np.ndarray,
        Z_n_in_src: np.ndarray,
    ) -> ConstraintDiagnosisReport:
        """Run constraint inference directly on already-aligned source-frame latents (zero redundant SVD)."""
        src_dyn = src_wm.dynamics[eid_src]
        A = src_wm.n_actions
        Psi = np.hstack([np.ones((len(Z_t_in_src), 1), dtype=float), Z_t_in_src])
        Z_unc = np.zeros_like(Z_n_in_src)
        action_interior_ok: List[bool] = [True] * A
        for a in range(A):
            ia = np.where(A_t == a)[0]
            if len(ia) == 0:
                continue
            pred_a = Z_t_in_src[ia] + Psi[ia] @ src_dyn.theta_trans[a]
            Z_unc[ia] = pred_a
            if a > 0 and len(ia) >= 3:
                sq_err = np.mean((pred_a - Z_n_in_src[ia]) ** 2, axis=1)
                if float(np.percentile(sq_err, 25)) > self.interior_sq_thresh:
                    action_interior_ok[a] = False
        V_t = Z_t_in_src @ src_dyn.U_box
        V_tgt = Z_n_in_src @ src_dyn.U_box
        V_unc = Z_unc @ src_dyn.U_box
        return self.diagnose_from_box_frame(
            V_t, V_tgt, V_unc, A_t, src_dyn.z_min.copy(), src_dyn.z_max.copy(), action_interior_ok
        )

    def diagnose(
        self,
        src_wm: CaspianWorldModel,
        eid_src: int,
        X_t: np.ndarray,
        A_t: np.ndarray,
        X_next: np.ndarray,
        f_compat: Optional[float] = None,
        min_compat_frac: float = 0.50,
        aligned_src_latents: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> ConstraintDiagnosisReport:
        """End-to-end neutral constraint inference and comparative boundary-shift diagnosis.

        Phase 19F Stage F1 Compatibility Precondition:
        When `f_compat` is provided and `f_compat < min_compat_frac`, comparative constraint
        inference is mathematically unidentifiable (source and target dynamics are non-isomorphic).
        Do NOT execute comparative alignment or silently collapse to UNCHANGED; return
        INSUFFICIENT_EVIDENCE explicitly with reason='incompatible_representation'.
        """
        if f_compat is not None and float(f_compat) < float(min_compat_frac):
            src_dyn = src_wm.dynamics[eid_src]
            return ConstraintDiagnosisReport(
                decision="INSUFFICIENT_EVIDENCE",
                prob_changed=0.50,
                confidence=0.50,
                n_total_probes=0,
                n_faces_probed=0,
                n_distinct_probing_actions=0,
                max_z_m2=0.0,
                max_c_m4=0.0,
                inferred_l=src_dyn.z_min.copy(),
                inferred_u=src_dyn.z_max.copy(),
                action_interior_ok=[False] * src_wm.n_actions,
                per_face=[],
                reason="incompatible_representation",
            )
        if aligned_src_latents is not None:
            return self.diagnose_from_aligned_latents(
                src_wm, eid_src, aligned_src_latents[0], A_t, aligned_src_latents[1]
            )
        V_t, V_tgt, V_unc, l_src, u_src, act_ok = self.align_to_source_box_frame(
            src_wm, eid_src, X_t, A_t, X_next
        )
        return self.diagnose_from_box_frame(V_t, V_tgt, V_unc, A_t, l_src, u_src, act_ok)
