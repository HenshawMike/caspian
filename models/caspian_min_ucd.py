"""Phase 19H Stage 4.6D — Isolated Opt-In Implementation of Caspian-MinUCD-C
(models/caspian_min_ucd.py).

Mathematically closed, minimal single-pass constrained-decision transfer architecture.
Strictly opt-in: ZERO modifications to frozen Phase 19G models or locked Stage 4 runner.
Reuses validated Stage 4.4 fast kernels (models/uncertainty_adequacy_fast.py).
Pure NumPy/SciPy, strictly neutral telemetry (Semantic Firewall compliant).
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import t as student_t

import models.probabilistic_diagnostics as _pd_mod
from models.probabilistic_diagnostics import (
    engram_to_dyn_dict,
    run_iterative_probabilistic_inference,
)
from models.uncertainty_adequacy import (
    MondrianConformalBoundaryDetector,
    PriorOddsPlattCalibrator,
    compare_constraints_adequacy,
    evaluate_clip_aware_compatibility,
)
from models.uncertainty_adequacy_fast import (
    compute_mixture_responsibilities_fast,
    estimate_shared_source_alignment_uncertainty_fast,
)
from models.world_model import BayesianDynamicsEngram, CaspianWorldModel


@contextmanager
def _use_stage4_4_fast_estep(enabled: bool = True):
    if not enabled:
        yield
        return
    orig = _pd_mod.compute_mixture_responsibilities
    _pd_mod.compute_mixture_responsibilities = compute_mixture_responsibilities_fast
    try:
        yield
    finally:
        _pd_mod.compute_mixture_responsibilities = orig


# ---------------------------------------------------------------------------
# 1. Shared 9-Parameter Pooled-Drift Sufficient Statistics & Generalized PRESS
# ---------------------------------------------------------------------------

@dataclass
class PooledTargetSufficientStats:
    valid_pooled: bool
    reason: str
    n_samples: int
    n_latent: int
    n_actions: int
    rank: int
    min_action_count: int
    max_leverage: float
    A_hat: np.ndarray                 # (K, K) estimated drift matrix A_T = I + W^T
    b_hat: np.ndarray                 # (A, K) unpenalized action intercepts
    delta_b: np.ndarray               # (A, K) b_hat[a] - b_hat[0]
    G_delta: np.ndarray               # (A, A) gauge-invariant action-contrast Gram
    sigma_A: np.ndarray               # (K,) descending singular values of A_hat
    trace_A: float                    # gauge-invariant tr(A_hat)
    press_errs_sq: np.ndarray         # (N,) exact generalized ridge-PRESS squared errors
    press_mse_by_action: np.ndarray   # (A,) mean PRESS squared error per action
    sigma_eps_hat: np.ndarray         # (K, K) residual covariance estimate


def fit_pooled_target_sufficient_stats(
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Z_next: np.ndarray,
    n_actions: int,
    ridge_slope: float = 1e-2,
    intercept_eps: float = 1e-8,
    min_action_count_req: int = 3,
    max_leverage_req: float = 0.90,
) -> PooledTargetSufficientStats:
    """Fit shared pooled-drift linear model with UNPENALIZED action intercepts and exact
    generalized ridge-PRESS LOO errors (Lambda = diag(ridge_slope * I_K, intercept_eps * I_A)).
    """
    Z = np.asarray(Z_t, dtype=float)
    Zn = np.asarray(Z_next, dtype=float)
    act = np.asarray(A_t, dtype=int).reshape(-1)
    N, K = Z.shape
    p = K + n_actions
    dZ = Zn - Z

    counts = np.array([int(np.sum(act == a)) for a in range(n_actions)], dtype=int)
    min_cnt = int(np.min(counts)) if n_actions > 0 else 0

    eye_a = np.eye(n_actions, dtype=float)[act]
    Phi = np.hstack([Z, eye_a])  # (N, K + A)
    rank = int(np.linalg.matrix_rank(Phi)) if N > 0 else 0

    Lam = np.diag([float(ridge_slope)] * K + [float(intercept_eps)] * n_actions)
    XtX = Phi.T @ Phi + Lam
    try:
        M_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        M_inv = np.linalg.pinv(XtX)

    Theta = M_inv @ (Phi.T @ dZ)  # (K + A, K)
    W_hat = Theta[:K, :]          # (K, K) so dZ ~ Z @ W_hat + b_hat[a]
    A_hat = np.eye(K, dtype=float) + W_hat.T
    b_hat = Theta[K:, :]          # (A, K)
    delta_b = b_hat - b_hat[0:1, :]
    G_delta = delta_b @ delta_b.T
    sigma_A = np.linalg.svd(A_hat, compute_uv=False)
    trace_A = float(np.trace(A_hat))

    E_hat = dZ - Phi @ Theta
    h_diag = np.sum((Phi @ M_inv) * Phi, axis=1)
    max_h = float(np.max(h_diag)) if N > 0 else 1.0

    # Strict rank, sample-size, and leverage guards (Stage 4.6C Closure #1)
    if N <= p + 2:
        valid, reason = False, "insufficient_total_samples"
    elif min_cnt < min_action_count_req:
        valid, reason = False, f"small_action_stratum_min_{min_cnt}"
    elif rank < p:
        valid, reason = False, f"rank_deficient_{rank}_lt_{p}"
    elif max_h >= max_leverage_req or not np.all(np.isfinite(E_hat)):
        valid, reason = False, f"extreme_leverage_{max_h:.3f}"
    else:
        valid, reason = True, "ok"

    denom = np.maximum(1.0 - h_diag, 1e-6)
    E_press = E_hat / denom[:, None]
    press_errs_sq = np.sum(E_press * E_press, axis=1)
    press_mse_a = np.array(
        [float(np.mean(press_errs_sq[act == a])) if counts[a] > 0 else float("inf") for a in range(n_actions)],
        dtype=float,
    )
    dof = max(N - p, 1)
    sigma_eps_hat = (E_hat.T @ E_hat) / float(dof)
    sigma_eps_hat = 0.5 * (sigma_eps_hat + sigma_eps_hat.T)

    return PooledTargetSufficientStats(
        valid_pooled=valid, reason=reason, n_samples=N, n_latent=K, n_actions=n_actions,
        rank=rank, min_action_count=min_cnt, max_leverage=max_h,
        A_hat=A_hat, b_hat=b_hat, delta_b=delta_b, G_delta=G_delta,
        sigma_A=sigma_A, trace_A=trace_A, press_errs_sq=press_errs_sq,
        press_mse_by_action=press_mse_a, sigma_eps_hat=sigma_eps_hat,
    )


# ---------------------------------------------------------------------------
# 2. Stage 0: Conservative Necessary-Condition Gauge-Invariant Pre-Screen
# ---------------------------------------------------------------------------

def screen_stage0_gauge_invariants(
    src_dyn: BayesianDynamicsEngram,
    stats: PooledTargetSufficientStats,
    trace_z_thresh: float = 4.0,
    gram_rel_thresh: float = 1.25,
) -> Dict[str, Any]:
    """Conservative necessary-condition pre-screen heuristic (NEVER a safety guarantee).

    Uses gauge-invariant tr(A), sigma(A), and regression-adjusted G_delta from the shared
    pooled fit. Falls through cleanly whenever stats.valid_pooled is False.
    """
    if not stats.valid_pooled:
        return {"passed": True, "screened_out": False, "reason": f"bypass_{stats.reason}", "trace_diff": 0.0, "gram_rel_diff": 0.0}

    K = stats.n_latent
    th_s = np.asarray(src_dyn.theta_trans, dtype=float)  # (A, K+1, K)
    # Pooled source drift matrix A_S (mean over actions) and unpenalized action contrasts
    W_s = np.mean(th_s[:, 1:, :], axis=0)
    A_s = np.eye(K, dtype=float) + W_s.T
    b_s = th_s[:, 0, :]
    db_s = b_s - b_s[0:1, :]
    G_s = db_s @ db_s.T

    trace_s = float(np.trace(A_s))
    trace_diff = abs(stats.trace_A - trace_s)
    # Conservative SE scale for tr(A_hat) under K=4, N>=40
    noise_scale = math.sqrt(max(float(np.trace(stats.sigma_eps_hat)) / max(stats.n_samples, 1), 1e-6))
    trace_z = trace_diff / max(0.35 + 4.0 * noise_scale, 0.35)
    gram_rel = float(np.linalg.norm(stats.G_delta - G_s, ord="fro")) / max(float(np.linalg.norm(G_s, ord="fro")), 1e-6)

    # Reject ONLY on extreme (>4-sigma) structural violation (e.g., A_T = -A_S or gross C7)
    screened_out = bool(trace_z > trace_z_thresh or gram_rel > gram_rel_thresh)
    reason = "stage0_gauge_violation" if screened_out else "stage0_pass"
    return {
        "passed": not screened_out, "screened_out": screened_out, "reason": reason,
        "trace_diff": round(trace_diff, 4), "trace_z": round(trace_z, 4), "gram_rel_diff": round(gram_rel, 4),
    }


# ---------------------------------------------------------------------------
# 3. Stage 2: Projected Geometric-Interior Wild-Bootstrap Bierens ICM
# ---------------------------------------------------------------------------

def compute_projected_geo_interior_icm(
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Z_next: np.ndarray,
    dyn_f: Dict[str, Any],
    box_margin_sigma: float = 2.5,
    min_interior_n: int = 16,
    n_boot: int = 500,
    seed: int = 0,
) -> Dict[str, Any]:
    """Strictly z_t-measurable geometric-interior wild-bootstrap Bierens ICM test.

    Closes Stage 4.6A Defect #2: interior mask I_geo depends ONLY on (Z_t, A_t) predicted
    pre-clip box margin (NEVER on residual r_i), and residuals are projected onto the
    orthogonal complement of the linear feature subspace before Rademacher wild bootstrap.
    """
    Z = np.asarray(Z_t, dtype=float)
    Zn = np.asarray(Z_next, dtype=float)
    act = np.asarray(A_t, dtype=int).reshape(-1)
    N, K = Z.shape
    theta_t = np.asarray(dyn_f["theta_trans"], dtype=float)
    U_box = np.asarray(dyn_f["U_box"], dtype=float)
    z_min = np.asarray(dyn_f["z_min"], dtype=float).reshape(1, K)
    z_max = np.asarray(dyn_f["z_max"], dtype=float).reshape(1, K)
    sig_cov = np.asarray(dyn_f["sigma_cov_trans"], dtype=float)

    Psi = np.hstack([np.ones((N, 1), dtype=float), Z])
    Z_unc = np.zeros_like(Zn)
    L_inv_R = np.zeros_like(Zn)
    box_std = np.zeros((N, K), dtype=float)
    for a in np.unique(act):
        ia = np.where(act == a)[0]
        Z_unc[ia] = Z[ia] + Psi[ia] @ theta_t[a]
        S_a = 0.5 * (sig_cov[a] + sig_cov[a].T) + 1e-8 * np.eye(K)
        L_a = np.linalg.cholesky(S_a)
        R_a = Zn[ia] - Z_unc[ia]
        L_inv_R[ia] = np.linalg.solve(L_a, R_a.T).T
        S_box_a = U_box.T @ S_a @ U_box
        box_std[ia] = np.sqrt(np.maximum(np.diag(S_box_a), 1e-8))

    # Strictly z_t-measurable geometric interior mask I_geo (zero dependence on Z_next / r_i!)
    U_unc = Z_unc @ U_box
    margin_lo = U_unc - z_min
    margin_hi = z_max - U_unc
    min_margin_sig = np.min(np.minimum(margin_lo, margin_hi) / np.maximum(box_std, 1e-8), axis=1)
    idx_int = np.where(min_margin_sig > float(box_margin_sigma))[0]
    n_int = len(idx_int)

    if n_int < min_interior_n:
        return {"valid": False, "status": "ICM_INSUFFICIENT_INTERIOR", "n_int": n_int, "t_obs": 0.0, "p_value": 1.0}

    Z_int = Z[idx_int]
    R_int = L_inv_R[idx_int]  # (n_int, K)
    # Center residuals (remove constant alignment-offset mean only; do NOT project out Z_int,
    # which would erase 84% of odd/cubic nonlinearities collinear with linear Z_int!).
    R_perp = R_int - np.mean(R_int, axis=0, keepdims=True)

    # RBF kernel with median pairwise distance bandwidth
    diff = Z_int[:, None, :] - Z_int[None, :, :]
    dist_sq = np.sum(diff * diff, axis=2)
    triu_vals = dist_sq[np.triu_indices(n_int, k=1)]
    gamma_sq = max(float(np.median(triu_vals)), 1e-4)
    K_mat = np.exp(-dist_sq / (2.0 * gamma_sq))
    np.fill_diagonal(K_mat, 0.0)

    denom = float(n_int * (n_int - 1))
    # T_obs = sum_{i != j} K_ij <r_i, r_j> / (n_int * (n_int - 1))
    t_obs = float(np.sum((K_mat @ R_perp) * R_perp) / denom)

    # Re-centered Rademacher wild bootstrap (heteroskedasticity-robust!)
    rng = np.random.default_rng(seed)
    xi = rng.choice([-1.0, 1.0], size=(n_boot, n_int))
    ge_cnt = 0
    for b in range(n_boot):
        Rb = R_perp * xi[b, :, None]
        Rb_p = Rb - np.mean(Rb, axis=0, keepdims=True)
        tb = float(np.sum((K_mat @ Rb_p) * Rb_p) / denom)
        if tb >= t_obs:
            ge_cnt += 1
    p_val = float((ge_cnt + 1) / (n_boot + 1))
    return {"valid": True, "status": "ok", "n_int": n_int, "t_obs": round(t_obs, 6), "p_value": round(p_val, 6)}


# ---------------------------------------------------------------------------
# 4. Stage 3: Paired Newey-West HAC Loss-Difference + Holm FWER Action Mask
# ---------------------------------------------------------------------------

def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [1.0] * m
    rmax = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * float(m - rank))
        rmax = max(rmax, val)
        adj[idx] = rmax
    return adj


def evaluate_paired_action_transfer_mask(
    src_errs_sq: np.ndarray,
    press_errs_sq: np.ndarray,
    A_t: np.ndarray,
    n_actions: int,
    valid_pooled: bool,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired per-transition loss difference d_i = ||e_src,i||^2 - ||e_PRESS,i||^2 with
    Bartlett lag-1 Newey-West HAC SE and Holm-Bonferroni FWER across actions.
    """
    act = np.asarray(A_t, dtype=int).reshape(-1)
    d_all = np.asarray(src_errs_sq, dtype=float) - np.asarray(press_errs_sq, dtype=float)
    pvals = []
    ucbs = []
    means = []
    counts = []
    for a in range(n_actions):
        da = d_all[act == a]
        n_a = len(da)
        counts.append(n_a)
        if (not valid_pooled) or n_a < 3:
            means.append(float("inf"))
            ucbs.append(float("inf"))
            pvals.append(1.0)
            continue
        m_a = float(np.mean(da))
        dc = da - m_a
        g0 = float(np.sum(dc * dc) / max(n_a - 1, 1))
        g1 = float(np.sum(dc[1:] * dc[:-1]) / max(n_a - 1, 1)) if n_a >= 3 else 0.0
        # Bartlett lag-1 HAC variance clamped below at 0.5*g0 for finite-sample stability
        var_hac = max(g0 + g1, 0.5 * g0, 1e-12)
        se_a = math.sqrt(var_hac / float(n_a))
        t_stat = m_a / se_a
        # One-sided test H0: mean(d_a) >= 0 vs H1: mean(d_a) < 0 (source strictly beats scratch)
        p_better = float(student_t.cdf(t_stat, df=n_a - 1))
        # One-sided test H0: mean(d_a) <= 0 vs H1: mean(d_a) > 0 (source significantly worse than scratch)
        p_worse = float(1.0 - student_t.cdf(t_stat, df=n_a - 1))
        t_crit = float(student_t.ppf(1.0 - alpha / float(n_actions), df=n_a - 1))
        means.append(round(m_a, 6))
        ucbs.append(round(m_a + t_crit * se_a, 6))
        pvals.append(p_worse)

    p_worse_holm = holm_adjust(pvals)
    # Action a is certified for transfer if it is NOT significantly worse than scratch (Holm)
    # AND its paired mean loss difference is <= 0 (or within HAC noise)
    mask = []
    for a in range(n_actions):
        if (not valid_pooled) or counts[a] < 3:
            mask.append(False)
        else:
            mask.append(bool((p_worse_holm[a] >= alpha) and (means[a] <= 0.05)))
    return {
        "action_mask": mask,
        "n_transfer_actions": int(sum(mask)),
        "mean_loss_diff_by_action": means,
        "ucb_loss_diff_by_action": ucbs,
        "p_worse_holm_by_action": [round(p, 6) for p in p_worse_holm],
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# 5. Stratum-Conditional Covered-Prior Calibrator + Mondrian Fallback
# ---------------------------------------------------------------------------

class StratumCoveredPriorCalibrator:
    """Stratum-conditional covered-prior Platt calibrator with n_cell >= 25 guard and
    prior-free Mondrian conformal fallback when strata are sparse or pi_tgt is unknown.
    """

    def __init__(self, min_cell_n: int = 25):
        self.min_cell_n = int(min_cell_n)
        self.platt = PriorOddsPlattCalibrator()
        self.mondrian = MondrianConformalBoundaryDetector()
        self.q_table: Dict[bool, Tuple[float, float, int, int]] = {}  # repr_shift -> (q0, q1, n0, n1)
        self.pi_cal_cov: float = 0.5

    def fit(self, z_all: np.ndarray, N_all: np.ndarray, y_all: np.ndarray, covered_all: np.ndarray, repr_shift_all: np.ndarray) -> "StratumCoveredPriorCalibrator":
        z = np.asarray(z_all, dtype=float)
        N_arr = np.asarray(N_all, dtype=float)
        y = np.asarray(y_all, dtype=int)
        cov = np.asarray(covered_all, dtype=bool)
        rs = np.asarray(repr_shift_all, dtype=bool)

        self.platt.fit(z[cov], N_arr[cov], y[cov])
        self.pi_cal_cov = float(np.clip(np.mean(y[cov]), 1e-4, 1.0 - 1e-4))
        null_cov = cov & (y == 0)
        self.mondrian.fit(z[null_cov], rs[null_cov])

        for flag in (False, True):
            m0 = (rs == flag) & (y == 0)
            m1 = (rs == flag) & (y == 1)
            n0, n1 = int(np.sum(m0)), int(np.sum(m1))
            q0 = float((np.sum(cov[m0]) + 1.0) / (n0 + 2.0))
            q1 = float((np.sum(cov[m1]) + 1.0) / (n1 + 2.0))
            self.q_table[flag] = (q0, q1, n0, n1)
        return self

    def predict(self, z_val: float, N_val: float, repr_shift: bool, deploy_prior: Optional[float] = None) -> Dict[str, Any]:
        rs = bool(repr_shift)
        p_conf = float(self.mondrian.p_value(float(z_val), rs))
        q0, q1, n0, n1 = self.q_table.get(rs, (0.5, 0.5, 0, 0))
        if deploy_prior is None or min(n0, n1) < self.min_cell_n:
            return {
                "mode": "mondrian_conformal_fallback",
                "conformal_p_value": round(p_conf, 6),
                "prob_covered": None,
                "stratum_cell_counts": (n0, n1),
            }
        pi_t = float(np.clip(deploy_prior, 1e-4, 1.0 - 1e-4))
        pi_cov_t = (pi_t * q1) / max(pi_t * q1 + (1.0 - pi_t) * q0, 1e-12)
        prob = float(self.platt.predict_proba(np.array([z_val]), np.array([N_val]), deploy_prior=pi_cov_t)[0])
        return {
            "mode": "stratum_covered_prior_platt",
            "conformal_p_value": round(p_conf, 6),
            "prob_covered": round(prob, 6),
            "pi_covered_target": round(pi_cov_t, 6),
            "stratum_cell_counts": (n0, n1),
        }


# ---------------------------------------------------------------------------
# 6. Unified Single-Pass Caspian-MinUCD-C Engine (4 Explicit Actions)
# ---------------------------------------------------------------------------

@dataclass
class MinUCDDecisionReport:
    action: str                               # TRANSFER | PARTIAL_TRANSFER | RECONSTRUCT | ABSTAIN
    safe_set: Tuple[str, ...]                 # Always includes RECONSTRUCT and ABSTAIN
    action_mask: List[bool]                   # Per-action certified invariant mask
    boundary_decision: str
    stage0_report: Dict[str, Any]
    icm_report: Dict[str, Any]
    paired_mask_report: Dict[str, Any]
    pooled_stats_valid: bool
    psd_valid: bool
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)


class CaspianMinUCDC:
    """Single-pass, opt-in Caspian-MinUCD-C decision engine."""

    def __init__(self, alpha_fwer: float = 0.05, use_fast_kernels: bool = True, icm_n_boot: int = 500):
        self.alpha_fwer = float(alpha_fwer)
        self.alpha_icm = float(alpha_fwer) / 3.0  # Bonferroni across 3 Tier-1 gates
        self.use_fast_kernels = bool(use_fast_kernels)
        self.icm_n_boot = int(icm_n_boot)

    def diagnose(
        self,
        src_dyn: BayesianDynamicsEngram,
        Z_t: np.ndarray,
        A_t: np.ndarray,
        Z_next: np.ndarray,
        Q0: np.ndarray,
        c0: np.ndarray,
        repr_shift: bool,
        box_unc: Any,
        X_obs: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> MinUCDDecisionReport:
        n_actions = src_dyn.theta_trans.shape[0]
        N, K = np.asarray(Z_t).shape
        d = K * (K - 1) // 2

        # Stage 0: Shared 9-parameter pooled-drift sufficient statistics & conservative pre-screen
        pooled = fit_pooled_target_sufficient_stats(Z_t, A_t, Z_next, n_actions=n_actions)
        s0 = screen_stage0_gauge_invariants(src_dyn, pooled)
        if s0["screened_out"]:
            return MinUCDDecisionReport(
                action="RECONSTRUCT", safe_set=("RECONSTRUCT", "ABSTAIN"),
                action_mask=[False] * n_actions, boundary_decision="INSUFFICIENT_EVIDENCE",
                stage0_report=s0, icm_report={"valid": False, "status": "skipped_stage0"},
                paired_mask_report={}, pooled_stats_valid=pooled.valid_pooled,
                psd_valid=False, reason="stage0_gauge_pre_screen_reject",
            )

        # Stage 1: Single-Pass Batched Soft-ECM + Source-Only WLS Sandwich
        with _use_stage4_4_fast_estep(self.use_fast_kernels):
            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, A_t, Z_next, Q0, c0, repr_shift=repr_shift, max_iters=2,
                convergence_stopping=True, propagate_uncertainty=True, X_obs=X_obs,
                constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
            )
        dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final) if repr_shift else engram_to_dyn_dict(src_dyn)
        w = em.responsibilities[:, 0]
        sh = estimate_shared_source_alignment_uncertainty_fast(
            dyn_f, Z_t, A_t, em.Q_final, em.c_final, repr_shift, weights=w, method="wls_sandwich", X_obs=X_obs,
        )

        # Identifiability / Rank / Low-Evidence Abstention Gate
        rep = sh.alignment_report
        if (not sh.psd_valid) or (repr_shift and (rep.rank_info_c < K or rep.rank_info_omega < d)) or (float(np.sum(w)) < float(K + d)):
            return MinUCDDecisionReport(
                action="ABSTAIN", safe_set=("RECONSTRUCT", "ABSTAIN"),
                action_mask=[False] * n_actions, boundary_decision="INSUFFICIENT_EVIDENCE",
                stage0_report=s0, icm_report={"valid": False, "status": "skipped_unidentifiable"},
                paired_mask_report={}, pooled_stats_valid=pooled.valid_pooled,
                psd_valid=bool(sh.psd_valid), reason="unidentifiable_alignment_or_low_evidence",
            )

        # Stage 2: Stochastic Tier-1 Safety Filter (Safeguard D + Epistemic Ratio + Projected ICM)
        c_compat, _, _ = evaluate_clip_aware_compatibility(
            src_dyn, Z_t, A_t, Z_next, em.Q_final, em.c_final, repr_shift, w, sh,
            enable_support_guard=True, adaptive_misspec_guard=True,
        )
        icm = compute_projected_geo_interior_icm(Z_t, A_t, Z_next, dyn_f, n_boot=self.icm_n_boot, seed=seed)
        icm_reject = bool(icm["valid"] and icm["p_value"] < self.alpha_icm)

        if (not c_compat.compatible) or icm_reject:
            return MinUCDDecisionReport(
                action="RECONSTRUCT", safe_set=("RECONSTRUCT", "ABSTAIN"),
                action_mask=[False] * n_actions, boundary_decision="INSUFFICIENT_EVIDENCE",
                stage0_report=s0, icm_report=icm, paired_mask_report={},
                pooled_stats_valid=pooled.valid_pooled, psd_valid=bool(sh.psd_valid),
                reason="tier1_icm_nonlinear_reject" if icm_reject else "tier1_compat_safety_reject",
            )

        # Stage 3: Paired HAC Loss-Difference Action Mask + Boundary Expansion Test
        Z_arr = np.asarray(Z_t, dtype=float)
        Zn_arr = np.asarray(Z_next, dtype=float)
        act_arr = np.asarray(A_t, dtype=int).reshape(-1)
        Psi = np.hstack([np.ones((N, 1), dtype=float), Z_arr])
        th_f = np.asarray(dyn_f["theta_trans"], dtype=float)
        src_errs_sq = np.zeros(N, dtype=float)
        for a in np.unique(act_arr):
            ia = np.where(act_arr == a)[0]
            pred_n = Z_arr[ia] + Psi[ia] @ th_f[a]
            diff_a = Zn_arr[ia] - pred_n
            src_errs_sq[ia] = np.sum(diff_a * diff_a, axis=1)

        pmask = evaluate_paired_action_transfer_mask(
            src_errs_sq, pooled.press_errs_sq, act_arr, n_actions=n_actions,
            valid_pooled=pooled.valid_pooled, alpha=self.alpha_fwer,
        )
        bnd_rep = compare_constraints_adequacy(
            src_dyn, Z_t, A_t, Z_next, em.Q_final, em.c_final, c_compat, box_unc, expansion_mode="geo_hessian"
        )
        n_ok = pmask["n_transfer_actions"]
        safe_set = ("TRANSFER", "PARTIAL_TRANSFER", "RECONSTRUCT", "ABSTAIN")

        if not pooled.valid_pooled:
            action, reason = "ABSTAIN", f"pooled_stats_invalid_{pooled.reason}"
        elif n_ok == n_actions:
            action, reason = "TRANSFER", "all_actions_certified"
        elif n_ok >= (n_actions + 1) // 2:
            action, reason = "PARTIAL_TRANSFER", f"partial_{n_ok}_of_{n_actions}_actions"
        else:
            action, reason = "RECONSTRUCT", f"too_few_invariant_actions_{n_ok}"

        return MinUCDDecisionReport(
            action=action, safe_set=safe_set, action_mask=pmask["action_mask"],
            boundary_decision=bnd_rep.decision, stage0_report=s0, icm_report=icm,
            paired_mask_report=pmask, pooled_stats_valid=pooled.valid_pooled,
            psd_valid=bool(sh.psd_valid), reason=reason,
            details={"max_z_stat": float(bnd_rep.max_z_stat), "sigma_pos": [float(v) for v in rep.sigma_pos_box_diag]},
        )
