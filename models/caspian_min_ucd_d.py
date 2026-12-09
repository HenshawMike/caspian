"""Phase 19H Stage 4.6G — Isolated Opt-In Implementation of Caspian-MinUCD-D
(models/caspian_min_ucd_d.py).

Faithful translation of the approved Stage 4.6F mathematical and architectural
reconstruction into a standalone, opt-in module.

STRICT GOVERNANCE:
- ZERO modifications to frozen Phase 19G models (dcc4d68).
- ZERO modifications to immutable Caspian-MinUCD-C (models/caspian_min_ucd.py).
- Pure NumPy/SciPy, strictly neutral telemetry (Semantic Firewall compliant).
- Implementation tests verify algebraic/algorithmic faithfulness ONLY, NOT
  empirical validation (deferred to separately authorized Stage 4.6H).
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, Final, List, Optional, Tuple, Union
import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student_t

import models.probabilistic_diagnostics as _pd_mod
from models.probabilistic_diagnostics import (
    _so_k_basis,
    engram_to_dyn_dict,
    run_iterative_probabilistic_inference,
)
from models.uncertainty_adequacy import (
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
# 0. Typed Failure Sentinels (Non-Coercible)
# ---------------------------------------------------------------------------

class CalibrationStatus(str, Enum):
    VALID_STRATUM_PLATT = "VALID_STRATUM_PLATT"
    MONDRIAN_CONFORMAL_ONLY = "MONDRIAN_CONFORMAL_ONLY"
    CALIBRATION_INVALID = "CALIBRATION_INVALID"


class NonNumericSentinel:
    """Typed non-numeric sentinel that forbids silent coercion via bool()/float()/int().

    Prevents bugs such as `prob_covered or 0.5` or `float(prob_covered)` from
    turning an invalid calibration output into a numeric probability.
    """

    __slots__ = ("code", "reason")

    def __init__(self, code: str, reason: str):
        self.code = str(code)
        self.reason = str(reason)

    def __repr__(self) -> str:
        return f"NonNumericSentinel(code={self.code!r}, reason={self.reason!r})"

    def __bool__(self) -> bool:
        raise TypeError(f"Cannot coerce sentinel {self.code} ({self.reason}) to bool.")

    def __float__(self) -> float:
        raise TypeError(f"Cannot coerce sentinel {self.code} ({self.reason}) to float.")

    def __int__(self) -> int:
        raise TypeError(f"Cannot coerce sentinel {self.code} ({self.reason}) to int.")

    def __lt__(self, other: Any) -> bool:
        raise TypeError(f"Cannot order sentinel {self.code} against {type(other).__name__}.")

    def __le__(self, other: Any) -> bool:
        raise TypeError(f"Cannot order sentinel {self.code} against {type(other).__name__}.")

    def __gt__(self, other: Any) -> bool:
        raise TypeError(f"Cannot order sentinel {self.code} against {type(other).__name__}.")

    def __ge__(self, other: Any) -> bool:
        raise TypeError(f"Cannot order sentinel {self.code} against {type(other).__name__}.")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(np.asarray(x, dtype=float), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _logit(p: float) -> float:
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return math.log(pc / (1.0 - pc))


# ---------------------------------------------------------------------------
# 1. Stage 0: Shared 9-Parameter Pooled-Drift Ridge-PRESS & Gauge Pre-Screen
# ---------------------------------------------------------------------------

@dataclass
class PooledTargetStatsD:
    valid_pooled: bool
    reason: str
    n_samples: int
    n_latent: int
    n_actions: int
    rank: int
    min_action_count: int
    max_leverage: float
    A_hat: np.ndarray
    b_hat: np.ndarray
    delta_b: np.ndarray
    G_delta: np.ndarray
    sigma_A: np.ndarray
    trace_A: float
    press_errs_sq: np.ndarray
    press_mse_by_action: np.ndarray
    sigma_eps_hat: np.ndarray


def fit_pooled_target_sufficient_stats_d(
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Z_next: np.ndarray,
    n_actions: int,
    ridge_slope: float = 1e-2,
    intercept_eps: float = 1e-8,
    min_action_count_req: int = 3,
    max_leverage_req: float = 0.90,
) -> PooledTargetStatsD:
    """Exact generalized ridge-PRESS with unpenalized action intercepts."""
    Z = np.asarray(Z_t, dtype=float)
    Zn = np.asarray(Z_next, dtype=float)
    act = np.asarray(A_t, dtype=int).reshape(-1)
    N, K = Z.shape
    p = K + n_actions

    # F-01c: Pre-SVD finite-value guard (prevents unhandled LinAlgError on NaN/Inf)
    if (
        N == 0
        or Zn.shape != (N, K)
        or len(act) != N
        or not (np.all(np.isfinite(Z)) and np.all(np.isfinite(Zn)))
        or int(np.min(act)) < 0
        or int(np.max(act)) >= n_actions
    ):
        return PooledTargetStatsD(
            valid_pooled=False, reason="non_finite_or_malformed_inputs",
            n_samples=N, n_latent=K, n_actions=n_actions,
            rank=0, min_action_count=0, max_leverage=1.0,
            A_hat=np.eye(K), b_hat=np.zeros((n_actions, K)),
            delta_b=np.zeros((n_actions, K)), G_delta=np.zeros((n_actions, n_actions)),
            sigma_A=np.zeros(K), trace_A=0.0,
            press_errs_sq=np.full(N, float("inf")),
            press_mse_by_action=np.full(n_actions, float("inf")),
            sigma_eps_hat=np.eye(K),
        )

    dZ = Zn - Z

    counts = np.array([int(np.sum(act == a)) for a in range(n_actions)], dtype=int)
    min_cnt = int(np.min(counts)) if n_actions > 0 else 0

    eye_a = np.eye(n_actions, dtype=float)[act]
    Phi = np.hstack([Z, eye_a])
    rank = int(np.linalg.matrix_rank(Phi)) if N > 0 else 0

    Lam = np.diag([float(ridge_slope)] * K + [float(intercept_eps)] * n_actions)
    XtX = Phi.T @ Phi + Lam
    try:
        M_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        M_inv = np.linalg.pinv(XtX)

    Theta = M_inv @ (Phi.T @ dZ)
    W_hat = Theta[:K, :]
    A_hat = np.eye(K, dtype=float) + W_hat.T
    b_hat = Theta[K:, :]
    delta_b = b_hat - b_hat[0:1, :]
    G_delta = delta_b @ delta_b.T
    sigma_A = np.linalg.svd(A_hat, compute_uv=False)
    trace_A = float(np.trace(A_hat))

    E_hat = dZ - Phi @ Theta
    h_diag = np.sum((Phi @ M_inv) * Phi, axis=1)
    max_h = float(np.max(h_diag)) if N > 0 else 1.0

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

    return PooledTargetStatsD(
        valid_pooled=valid, reason=reason, n_samples=N, n_latent=K, n_actions=n_actions,
        rank=rank, min_action_count=min_cnt, max_leverage=max_h,
        A_hat=A_hat, b_hat=b_hat, delta_b=delta_b, G_delta=G_delta,
        sigma_A=sigma_A, trace_A=trace_A, press_errs_sq=press_errs_sq,
        press_mse_by_action=press_mse_a, sigma_eps_hat=sigma_eps_hat,
    )


def screen_stage0_gauge_invariants_d(
    src_dyn: BayesianDynamicsEngram,
    stats: PooledTargetStatsD,
    trace_z_thresh: float = 4.0,
    gram_rel_thresh: float = 1.25,
) -> Dict[str, Any]:
    """Conservative necessary-condition gauge-invariant pre-screen."""
    if not stats.valid_pooled:
        return {"passed": True, "screened_out": False, "reason": f"bypass_{stats.reason}", "trace_diff": 0.0, "gram_rel_diff": 0.0}
    K = stats.n_latent
    th_s = np.asarray(src_dyn.theta_trans, dtype=float)
    W_s = np.mean(th_s[:, 1:, :], axis=0)
    A_s = np.eye(K, dtype=float) + W_s.T
    b_s = th_s[:, 0, :]
    db_s = b_s - b_s[0:1, :]
    G_s = db_s @ db_s.T

    trace_diff = abs(stats.trace_A - float(np.trace(A_s)))
    noise_scale = math.sqrt(max(float(np.trace(stats.sigma_eps_hat)) / max(stats.n_samples, 1), 1e-6))
    trace_z = trace_diff / max(0.35 + 4.0 * noise_scale, 0.35)
    gram_rel = float(np.linalg.norm(stats.G_delta - G_s, ord="fro")) / max(float(np.linalg.norm(G_s, ord="fro")), 1e-6)
    screened_out = bool(trace_z > trace_z_thresh or gram_rel > gram_rel_thresh)
    return {
        "passed": not screened_out,
        "screened_out": screened_out,
        "reason": "stage0_gauge_violation" if screened_out else "stage0_pass",
        "trace_diff": round(trace_diff, 4),
        "trace_z": round(trace_z, 4),
        "gram_rel_diff": round(gram_rel, 4),
    }


# ---------------------------------------------------------------------------
# 2. Area B: Cross-Fitted Target-Support Geometry Estimator (Strictly Z_t, A_t)
# ---------------------------------------------------------------------------

@dataclass
class TargetInteriorReport:
    valid: bool
    status: str                  # "ok" | "ICM_INSUFFICIENT_INTERIOR"
    reason: str
    n_total: int
    n_int: int
    idx_int: np.ndarray          # Strictly ascending original time indices in {0..N-1}
    fold_ids: np.ndarray         # Deterministic 5-fold assignment per sample
    L_bounds: np.ndarray         # (N, K) intersected lower bounds per sample
    U_bounds: np.ndarray         # (N, K) intersected upper bounds per sample
    sigma_tot: np.ndarray        # (N, K) combined uncertainty margin
    sigma_meas_box: np.ndarray   # (K,) measurement/process noise proxy in box coords
    min_margin_sig: np.ndarray   # (N,) minimum coordinatewise margin in sigma_tot units
    interior_ratio: float


def estimate_cross_fitted_target_interior(
    Z_t: np.ndarray,
    A_t: np.ndarray,
    dyn_f: Dict[str, Any],
    sigma_align_box_diag: np.ndarray,
    sigma_eps_hat: np.ndarray,
    box_margin_sigma: float = 2.5,
    n_folds: int = 5,
    min_interior_n: int = 20,
    min_interior_ratio: float = 0.25,
    max_align_to_halfwidth: float = 0.25,
) -> TargetInteriorReport:
    """Strictly (Z_t, A_t)-measurable 5-fold cross-fitted trimmed support interior estimator.

    NOTE: Z_next is intentionally absent from this function's signature to guarantee
    zero residual-selection leakage. Empirical support does NOT identify physical target
    walls; it provides a conservative unclipped-interior envelope only.
    """
    Z = np.asarray(Z_t, dtype=float)
    act = np.asarray(A_t, dtype=int).reshape(-1)
    N, K = Z.shape

    theta_t = np.asarray(dyn_f["theta_trans"], dtype=float)
    U_box = np.asarray(dyn_f["U_box"], dtype=float)
    z_min_src = np.asarray(dyn_f["z_min"], dtype=float).reshape(1, K)
    z_max_src = np.asarray(dyn_f["z_max"], dtype=float).reshape(1, K)
    sig_cov = np.asarray(dyn_f["sigma_cov_trans"], dtype=float)
    sig_align = np.asarray(sigma_align_box_diag, dtype=float).reshape(1, K)
    S_eps = 0.5 * (np.asarray(sigma_eps_hat, dtype=float) + np.asarray(sigma_eps_hat, dtype=float).T)
    sig_meas = np.sqrt(np.maximum(np.diag(U_box.T @ S_eps @ U_box), 1e-8)).reshape(1, K)

    if (
        N < min_interior_n
        or not np.all(np.isfinite(Z))
        or not np.all(np.isfinite(sig_align))
        or not np.all(np.isfinite(sig_meas))
    ):
        empty = np.array([], dtype=int)
        zeros_nk = np.zeros((N, K), dtype=float)
        return TargetInteriorReport(
            valid=False, status="ICM_INSUFFICIENT_INTERIOR", reason="non_finite_or_n_below_min",
            n_total=N, n_int=0, idx_int=empty, fold_ids=np.arange(N, dtype=int) % n_folds,
            L_bounds=zeros_nk, U_bounds=zeros_nk, sigma_tot=zeros_nk,
            sigma_meas_box=sig_meas.reshape(-1), min_margin_sig=np.full(N, -np.inf), interior_ratio=0.0,
        )

    # Observed target states in source-aligned box coordinates (Z_t only!)
    U_obs = Z @ U_box  # (N, K)

    # Predicted unconstrained next states from (Z_t, A_t) only
    Psi = np.hstack([np.ones((N, 1), dtype=float), Z])
    Z_unc = np.zeros((N, K), dtype=float)
    sig_trans = np.zeros((N, K), dtype=float)
    for a in np.unique(act):
        ia = np.where(act == a)[0]
        Z_unc[ia] = Z[ia] + Psi[ia] @ theta_t[a]
        S_a = 0.5 * (sig_cov[a] + sig_cov[a].T) + 1e-8 * np.eye(K)
        S_box_a = U_box.T @ S_a @ U_box
        sig_trans[ia] = np.sqrt(np.maximum(np.diag(S_box_a), 1e-8))
    U_unc = Z_unc @ U_box

    # F-03: Non-double-counted variance decomposition in aligned box coordinates:
    # sigma_eps_box_diag already contains process noise + excess measurement noise.
    # sigma_tot = sqrt(max(sigma_trans^2, sigma_eps_box_diag) + sigma_align^2)
    sig_eps_box_sq = np.maximum(np.diag(U_box.T @ S_eps @ U_box), 1e-8).reshape(1, K)
    sigma_tot = np.sqrt(np.maximum(sig_trans ** 2, sig_eps_box_sq) + sig_align ** 2)

    # Deterministic 5-fold cross-fitted trimmed empirical support bounds
    fold_ids = np.arange(N, dtype=int) % int(n_folds)
    L_bounds = np.zeros((N, K), dtype=float)
    U_bounds = np.zeros((N, K), dtype=float)
    for f in range(int(n_folds)):
        in_f = (fold_ids == f)
        out_f = ~in_f
        n_out = int(np.sum(out_f))
        tau = min(0.49, max(0.025, 2.0 / float(max(n_out, 1))))
        q_lo = np.quantile(U_obs[out_f], tau, axis=0)
        q_hi = np.quantile(U_obs[out_f], 1.0 - tau, axis=0)
        L_bounds[in_f] = np.maximum(z_min_src, q_lo.reshape(1, K))
        U_bounds[in_f] = np.minimum(z_max_src, q_hi.reshape(1, K))

    margin_lo = U_unc - L_bounds
    margin_hi = U_bounds - U_unc
    min_margin_sig = np.min(np.minimum(margin_lo, margin_hi) / np.maximum(sigma_tot, 1e-8), axis=1)
    idx_int = np.where(min_margin_sig > float(box_margin_sigma))[0]  # Strictly ascending original indices!
    n_int = int(len(idx_int))
    interior_ratio = float(n_int) / float(max(N, 1))

    # Abstention gates (Stage 4.6F Section 2.4)
    med_halfwidth = 0.5 * np.median(U_bounds - L_bounds, axis=0)
    align_dom = bool(np.any(sig_align.reshape(-1) > float(max_align_to_halfwidth) * np.maximum(med_halfwidth, 1e-8)))

    if align_dom:
        return TargetInteriorReport(
            valid=False, status="ICM_INSUFFICIENT_INTERIOR", reason="alignment_noise_dominates_box_halfwidth",
            n_total=N, n_int=n_int, idx_int=idx_int, fold_ids=fold_ids,
            L_bounds=L_bounds, U_bounds=U_bounds, sigma_tot=sigma_tot,
            sigma_meas_box=sig_meas.reshape(-1), min_margin_sig=min_margin_sig, interior_ratio=interior_ratio,
        )
    if n_int < int(min_interior_n):
        return TargetInteriorReport(
            valid=False, status="ICM_INSUFFICIENT_INTERIOR", reason=f"n_int_{n_int}_lt_{min_interior_n}",
            n_total=N, n_int=n_int, idx_int=idx_int, fold_ids=fold_ids,
            L_bounds=L_bounds, U_bounds=U_bounds, sigma_tot=sigma_tot,
            sigma_meas_box=sig_meas.reshape(-1), min_margin_sig=min_margin_sig, interior_ratio=interior_ratio,
        )
    if interior_ratio < float(min_interior_ratio):
        return TargetInteriorReport(
            valid=False, status="ICM_INSUFFICIENT_INTERIOR", reason=f"boundary_dominated_ratio_{interior_ratio:.3f}",
            n_total=N, n_int=n_int, idx_int=idx_int, fold_ids=fold_ids,
            L_bounds=L_bounds, U_bounds=U_bounds, sigma_tot=sigma_tot,
            sigma_meas_box=sig_meas.reshape(-1), min_margin_sig=min_margin_sig, interior_ratio=interior_ratio,
        )

    int_span = np.max(U_obs[idx_int], axis=0) - np.min(U_obs[idx_int], axis=0)
    mean_sig = np.mean(sigma_tot[idx_int], axis=0)
    if bool(np.any(int_span < 3.0 * mean_sig)):
        return TargetInteriorReport(
            valid=False, status="ICM_INSUFFICIENT_INTERIOR", reason="collapsed_interior_span",
            n_total=N, n_int=n_int, idx_int=idx_int, fold_ids=fold_ids,
            L_bounds=L_bounds, U_bounds=U_bounds, sigma_tot=sigma_tot,
            sigma_meas_box=sig_meas.reshape(-1), min_margin_sig=min_margin_sig, interior_ratio=interior_ratio,
        )

    return TargetInteriorReport(
        valid=True, status="ok", reason="ok",
        n_total=N, n_int=n_int, idx_int=idx_int, fold_ids=fold_ids,
        L_bounds=L_bounds, U_bounds=U_bounds, sigma_tot=sigma_tot,
        sigma_meas_box=sig_meas.reshape(-1), min_margin_sig=min_margin_sig, interior_ratio=interior_ratio,
    )


# ---------------------------------------------------------------------------
# 3. Area C: Dependent Wild Bootstrap (DWB) Geometric-Interior ICM
# ---------------------------------------------------------------------------

def dwb_block_length(n_int: int) -> int:
    """Stage 4.6F block-length rule: l_n = max(2, ceil(n_int^(1/3)))."""
    if n_int <= 0:
        return 2
    return max(2, int(math.ceil(float(n_int) ** (1.0 / 3.0))))


def build_bartlett_dwb_matrix(time_indices: np.ndarray, block_len: int) -> np.ndarray:
    """Bartlett temporal correlation matrix W_ab = max(0, 1 - |t_a - t_b| / l_n)
    over ORIGINAL temporal indices t_a, t_b (never compressed indices).
    """
    t = np.asarray(time_indices, dtype=float).reshape(-1)
    dt = np.abs(t[:, None] - t[None, :])
    W = np.maximum(0.0, 1.0 - dt / float(max(block_len, 1)))
    W = 0.5 * (W + W.T)
    return W


def compute_rotation_nuisance_variance(
    Z_int: np.ndarray,
    A_int: np.ndarray,
    dyn_f: Dict[str, Any],
    cov_omega: Optional[np.ndarray],
    c_hat: Optional[np.ndarray] = None,
    repr_shift: bool = True,
) -> Tuple[bool, str, float]:
    """F-02: Exact first-order rotation-induced linear-drift residual variance on I_safe.

    Uses Stage 1's canonical so(K) basis E_m (_so_k_basis(K)) and row-vector drift
    D_a = theta_trans[a, 1:, :] so J_{w,i,m} = (dZ_i) E_m - (Z_i - c_hat) E_m D_{a_i}.
    Centering J_{w,i} across I_safe isolates strictly the component surviving R_perp
    mean-centering. Translation uncertainty (sigma_pos_box_diag) is NEVER used here.
    """
    Z_i = np.asarray(Z_int, dtype=float)
    act_i = np.asarray(A_int, dtype=int).reshape(-1)
    n_int, K = Z_i.shape
    d = K * (K - 1) // 2

    if not repr_shift:
        return True, "same_subspace_zero_rotation_nuisance", 0.0
    if cov_omega is None:
        return False, "missing_cov_omega", float("inf")

    Sw = np.asarray(cov_omega, dtype=float)
    if Sw.shape != (d, d) or not np.all(np.isfinite(Sw)):
        return False, "malformed_or_non_finite_cov_omega", float("inf")
    Sw = 0.5 * (Sw + Sw.T)
    eigs = np.linalg.eigvalsh(Sw)
    if float(np.min(eigs)) < -1e-8 * max(float(np.max(eigs)), 1.0):
        return False, "non_psd_cov_omega", float("inf")
    Sw = np.where(np.abs(Sw) < 1e-18, 0.0, Sw)

    theta_t = np.asarray(dyn_f["theta_trans"], dtype=float)
    c_row = np.zeros((1, K), dtype=float) if c_hat is None else np.asarray(c_hat, dtype=float).reshape(1, K)
    E_basis = np.stack(_so_k_basis(K), axis=0)  # (d, K, K)

    D_all = theta_t[act_i, 1:, :]                                   # (n_int, K, K)
    b_all = theta_t[act_i, 0, :]                                    # (n_int, K)
    dz_all = np.einsum("ni,nij->nj", Z_i, D_all) + b_all            # (n_int, K)
    Zc = Z_i - c_row                                                # (n_int, K)
    dz_E = np.einsum("ni,dij->ndj", dz_all, E_basis)                # (n_int, d, K)
    ZcE_D = np.einsum("ni,dij,njk->ndk", Zc, E_basis, D_all)        # (n_int, d, K)
    J_w = np.swapaxes(dz_E - ZcE_D, 1, 2)                           # (n_int, K, d)
    # Center across I_safe (matches R_perp = R_int - mean(R_int))
    J_c = J_w - np.mean(J_w, axis=0, keepdims=True)                 # (n_int, K, d)
    # V_rot = (1 / n_int) * sum_i tr(J_c[i] @ Sw @ J_c[i].T)
    v_rot = float(np.einsum("nkd,de,nke->", J_c, Sw, J_c) / float(max(n_int, 1)))
    if not math.isfinite(v_rot) or v_rot < -1e-10:
        return False, "non_finite_rotation_variance", float("inf")
    return True, "ok", max(0.0, v_rot)


def compute_dwb_geo_interior_icm(
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Z_next: np.ndarray,
    dyn_f: Dict[str, Any],
    interior_report: TargetInteriorReport,
    sigma_eps_hat: np.ndarray,
    cov_omega: Optional[np.ndarray] = None,
    c_hat: Optional[np.ndarray] = None,
    repr_shift: bool = True,
    tau_nuis: float = 0.25,
    n_boot: int = 500,
    seed: int = 0,
) -> Dict[str, Any]:
    """Shao (2010) Dependent Wild Bootstrap Bierens ICM over cross-fitted interior I_safe.

    F-02 repaired: nuisance_ratio gates rotation-induced linear-drift variance propagated
    from Stage 1 wls_sandwich cov_omega (NEVER translation sigma_pos_box_diag).
    Fails closed with status='ICM_NUISANCE_UNIDENTIFIED' if repr_shift=True and cov_omega
    is missing, malformed, or non-PSD.
    """
    if not interior_report.valid:
        return {
            "valid": False,
            "status": interior_report.status,
            "reason": interior_report.reason,
            "n_int": interior_report.n_int,
            "block_length": 0,
            "nuisance_ratio": float("nan"),
            "rotation_nuisance_var": float("nan"),
            "t_obs": 0.0,
            "p_value": 1.0,
            "time_indices": [],
        }

    Z = np.asarray(Z_t, dtype=float)
    Zn = np.asarray(Z_next, dtype=float)
    act = np.asarray(A_t, dtype=int).reshape(-1)
    idx_int = np.sort(np.asarray(interior_report.idx_int, dtype=int))
    n_int = int(len(idx_int))

    # F-02: Rotation-induced linear-drift nuisance gate from Stage 1 cov_omega
    rot_ok, rot_reason, v_rot = compute_rotation_nuisance_variance(
        Z[idx_int], act[idx_int], dyn_f, cov_omega=cov_omega, c_hat=c_hat, repr_shift=repr_shift
    )
    if not rot_ok:
        return {
            "valid": False,
            "status": "ICM_NUISANCE_UNIDENTIFIED",
            "reason": rot_reason,
            "n_int": n_int,
            "block_length": 0,
            "nuisance_ratio": float("inf"),
            "rotation_nuisance_var": float("inf"),
            "t_obs": 0.0,
            "p_value": 1.0,
            "time_indices": [int(i) for i in idx_int],
        }

    S_eps = 0.5 * (np.asarray(sigma_eps_hat, dtype=float) + np.asarray(sigma_eps_hat, dtype=float).T)
    tr_eps = max(float(np.trace(S_eps)), 1e-8)
    nuisance_ratio = float(v_rot / tr_eps)
    if not math.isfinite(nuisance_ratio) or nuisance_ratio > float(tau_nuis):
        return {
            "valid": False,
            "status": "ICM_NUISANCE_DOMINATED",
            "reason": f"rotation_nuisance_ratio_{nuisance_ratio:.4f}_gt_{tau_nuis}",
            "n_int": n_int,
            "block_length": 0,
            "nuisance_ratio": round(nuisance_ratio, 6) if math.isfinite(nuisance_ratio) else float("inf"),
            "rotation_nuisance_var": round(v_rot, 6),
            "t_obs": 0.0,
            "p_value": 1.0,
            "time_indices": [int(i) for i in idx_int],
        }

    N, K = Z.shape
    theta_t = np.asarray(dyn_f["theta_trans"], dtype=float)
    sig_cov = np.asarray(dyn_f["sigma_cov_trans"], dtype=float)
    Psi = np.hstack([np.ones((N, 1), dtype=float), Z])
    L_inv_R = np.zeros((N, K), dtype=float)
    for a in np.unique(act):
        ia = np.where(act == a)[0]
        Z_unc_a = Z[ia] + Psi[ia] @ theta_t[a]
        S_a = 0.5 * (sig_cov[a] + sig_cov[a].T) + 1e-8 * np.eye(K)
        L_a = np.linalg.cholesky(S_a)
        R_a = Zn[ia] - Z_unc_a
        L_inv_R[ia] = np.linalg.solve(L_a, R_a.T).T

    Z_int = Z[idx_int]
    R_int = L_inv_R[idx_int]
    if not (np.all(np.isfinite(Z_int)) and np.all(np.isfinite(R_int))):
        return {
            "valid": False, "status": "ICM_INSUFFICIENT_INTERIOR", "reason": "non_finite_residuals",
            "n_int": n_int, "block_length": 0, "nuisance_ratio": round(nuisance_ratio, 6),
            "t_obs": 0.0, "p_value": 1.0, "time_indices": [int(i) for i in idx_int],
        }

    R_perp = R_int - np.mean(R_int, axis=0, keepdims=True)
    diff = Z_int[:, None, :] - Z_int[None, :, :]
    dist_sq = np.sum(diff * diff, axis=2)
    triu_vals = dist_sq[np.triu_indices(n_int, k=1)]
    gamma_sq = max(float(np.median(triu_vals)), 1e-4)
    K_mat = np.exp(-dist_sq / (2.0 * gamma_sq))
    np.fill_diagonal(K_mat, 0.0)

    denom = float(n_int * (n_int - 1))
    t_obs = float(np.sum((K_mat @ R_perp) * R_perp) / denom)

    # Shao (2010) Dependent Wild Bootstrap over ORIGINAL time indices
    l_n = dwb_block_length(n_int)
    W = build_bartlett_dwb_matrix(idx_int, l_n)
    # PSD-safe Cholesky (eigen-floor fallback if numerical jitter needed)
    try:
        L_W = np.linalg.cholesky(W + 1e-10 * np.eye(n_int))
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(W)
        eigvals = np.maximum(eigvals, 1e-10)
        L_W = eigvecs @ np.diag(np.sqrt(eigvals))

    rng = np.random.default_rng(int(seed))
    G = rng.standard_normal((n_int, int(n_boot)))
    Xi = L_W @ G  # (n_int, B), Cov(Xi_a, Xi_b) = W_ab

    # Vectorized bootstrap evaluation
    # R_boot[b] = R_perp * Xi[:, b:b+1], centered across i
    R_b = R_perp[:, :, None] * Xi[:, None, :]  # (n_int, K, B)
    R_b = R_b - np.mean(R_b, axis=0, keepdims=True)
    KR_b = np.einsum("ij,jkb->ikb", K_mat, R_b)
    t_boot = np.sum(KR_b * R_b, axis=(0, 1)) / denom  # (B,)

    ge_cnt = int(np.sum(t_boot >= t_obs))
    p_val = float((ge_cnt + 1) / (int(n_boot) + 1))
    return {
        "valid": True,
        "status": "ok",
        "reason": "ok",
        "n_int": n_int,
        "block_length": int(l_n),
        "nuisance_ratio": round(nuisance_ratio, 6),
        "rotation_nuisance_var": round(v_rot, 6),
        "t_obs": round(t_obs, 6),
        "p_value": round(p_val, 6),
        "time_indices": [int(i) for i in idx_int],
    }


# ---------------------------------------------------------------------------
# 4. Stage 3: Paired HAC Loss-Difference + Holm FWER Action Mask
# ---------------------------------------------------------------------------

def holm_adjust_d(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [1.0] * m
    rmax = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * float(m - rank))
        rmax = max(rmax, val)
        adj[idx] = rmax
    return adj


def evaluate_paired_action_mask_d(
    src_errs_sq: np.ndarray,
    press_errs_sq: np.ndarray,
    A_t: np.ndarray,
    n_actions: int,
    valid_pooled: bool,
    alpha: float = 0.05,
    mean_tol: float = 0.05,
) -> Dict[str, Any]:
    """Paired per-transition loss difference with Bartlett lag-1 HAC & Holm FWER."""
    act = np.asarray(A_t, dtype=int).reshape(-1)
    d_all = np.asarray(src_errs_sq, dtype=float) - np.asarray(press_errs_sq, dtype=float)
    pvals, ucbs, means, counts = [], [], [], []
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
        var_hac = max(g0 + g1, 0.5 * g0, 1e-12)
        se_a = math.sqrt(var_hac / float(n_a))
        t_stat = m_a / se_a
        p_worse = float(1.0 - student_t.cdf(t_stat, df=n_a - 1))
        t_crit = float(student_t.ppf(1.0 - alpha / float(n_actions), df=n_a - 1))
        means.append(round(m_a, 6))
        ucbs.append(round(m_a + t_crit * se_a, 6))
        pvals.append(p_worse)

    p_worse_holm = holm_adjust_d(pvals)
    mask = [
        bool((p_worse_holm[a] >= alpha) and (means[a] <= mean_tol)) if (valid_pooled and counts[a] >= 3) else False
        for a in range(n_actions)
    ]
    return {
        "action_mask": mask,
        "n_transfer_actions": int(sum(mask)),
        "mean_loss_diff_by_action": means,
        "ucb_loss_diff_by_action": ucbs,
        "p_worse_holm_by_action": [round(p, 6) for p in p_worse_holm],
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# 5. Areas A & D: Stratum-Specific Platt Calibrator + Mondrian Conformal Fallback
# ---------------------------------------------------------------------------

@dataclass
class StratumFitState:
    repr_shift: bool
    n0_total: int
    n1_total: int
    n0_cov: int
    n1_cov: int
    q0_hat: float
    q1_hat: float
    delta_q_se: float
    pi_cal_cov: float
    platt_fitted: bool
    platt_reason: str
    alpha_hat: float
    beta_hat: float
    gamma_hat: float
    beta_wald_z: float
    hessian_cond: float
    z_min_cal: float
    z_max_cal: float
    null_cov_scores: np.ndarray


@dataclass
class CalibrationResult:
    status: CalibrationStatus
    reason: str
    repr_shift: bool
    prior_type: Optional[str]
    prob_covered: Union[float, NonNumericSentinel]
    pi_covered_target: Optional[float]
    conformal_p_value: Optional[float]
    conformal_prediction_set: Optional[Tuple[int, ...]]
    stratum_counts: Dict[str, int]
    delta_q_se: float
    confidence_certified: bool
    out_of_support: bool = False


class StratumPlattConformalCalibrator:
    """Separate per-stratum Platt calibrator + Mondrian conformal fallback.

    Non-overridable Stage 4.6G.2 gates:
      - MIN_COVERED_CLASS_N = 25   (n_{0,cov}(s) >= 25 and n_{1,cov}(s) >= 25)
      - MAX_DELTA_Q_SE      = 0.20 (active attainable bound: sup under n_cov=25 is 0.2774;
                                    0.20 rejects heavy abstention q < 0.50 at n_cov=25)
      - MIN_PLATT_WALD_Z    = 2.0  (Hessian-based Wald z(beta_s) > 2.0)
      - MAX_HESSIAN_COND    = 1e8  (rejects singular/ill-conditioned Fisher info & separation)
      - MIN_CONFORMAL_NULL_N = 19  (n_{0,cov}(s) >= 19 for Mondrian fallback)
      - Out-of-support z detection (z outside [z_min_cal, z_max_cal] rejects Platt)
    """

    MIN_COVERED_CLASS_N: Final[int] = 25
    MAX_DELTA_Q_SE: Final[float] = 0.20
    MIN_PLATT_WALD_Z: Final[float] = 2.0
    MAX_HESSIAN_COND: Final[float] = 1e8
    MIN_CONFORMAL_NULL_N: Final[int] = 19
    VALID_PRIOR_TYPES: Final[Tuple[str, ...]] = ("unconditional", "covered")

    def __init__(self, l2_reg: float = 1e-4):
        self.l2_reg = float(l2_reg)
        self.strata: Dict[bool, StratumFitState] = {}
        self._is_fitted: bool = False

    @classmethod
    def _fit_logistic_mle(
        cls, z: np.ndarray, log_n: np.ndarray, y: np.ndarray, l2_reg: float
    ) -> Tuple[bool, str, float, float, float, float, float]:
        if len(y) < 4 or not (np.all(np.isfinite(z)) and np.all(np.isfinite(log_n)) and np.all(np.isfinite(y))):
            return False, "non_finite_or_too_few", 0.0, 0.0, 0.0, 0.0, float("inf")
        if np.std(z) < 1e-10:
            return False, "degenerate_zero_variance_z", 0.0, 0.0, 0.0, 0.0, float("inf")
        if len(np.unique(y)) < 2:
            return False, "single_class_only", 0.0, 0.0, 0.0, 0.0, float("inf")

        # Complete-separation check on z (perfectly separated classes => ill-posed MLE)
        z0, z1 = z[y == 0], z[y == 1]
        if float(np.max(z0)) < float(np.min(z1)) or float(np.max(z1)) < float(np.min(z0)):
            return False, "complete_separation_detected", 0.0, 0.0, 0.0, 0.0, float("inf")

        # Include log_n only if non-constant; keep 3-column interface cleanly
        use_log_n = bool(np.std(log_n) > 1e-10)
        X = np.column_stack([np.ones_like(z), z, log_n]) if use_log_n else np.column_stack([np.ones_like(z), z])
        y_f = y.astype(float)
        n = float(len(y_f))
        p_dim = X.shape[1]

        def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
            eta = np.clip(X @ w, -40.0, 40.0)
            reg_term = 0.5 * l2_reg * float(np.sum(w[1:] ** 2))
            loss = float(np.mean(np.logaddexp(0.0, eta) - y_f * eta)) + reg_term
            p = _sigmoid(eta)
            grad = (X.T @ (p - y_f)) / n
            grad[1:] += l2_reg * w[1:]
            return loss, grad

        res = minimize(loss_and_grad, np.zeros(p_dim, dtype=float), jac=True, method="L-BFGS-B")
        w = res.x
        a_h = float(w[0])
        b_h = float(w[1])
        g_h = float(w[2]) if use_log_n else 0.0
        if (not res.success) or (not np.all(np.isfinite(w))):
            return False, f"optimizer_failed_{res.message}", 0.0, 0.0, 0.0, 0.0, float("inf")
        if b_h <= 0.0:
            return False, f"non_positive_platt_slope_{b_h:.6f}", a_h, b_h, g_h, 0.0, float("inf")

        # Exact Fisher Information / Hessian conditioning & Wald z(beta_s) check (F-04b)
        eta = np.clip(X @ w, -40.0, 40.0)
        p = _sigmoid(eta)
        v = p * (1.0 - p)
        reg_diag = np.zeros(p_dim, dtype=float)
        reg_diag[1:] = n * l2_reg
        H = (X.T * v) @ X + np.diag(reg_diag)
        H = 0.5 * (H + H.T)
        eigs = np.linalg.eigvalsh(H)
        min_eig = float(np.min(eigs))
        max_eig = float(np.max(eigs))
        cond_h = (max_eig / min_eig) if min_eig > 1e-12 else float("inf")
        if min_eig <= 1e-10 or not math.isfinite(cond_h) or cond_h > cls.MAX_HESSIAN_COND:
            return False, f"ill_conditioned_hessian_cond={cond_h:.2e}", a_h, b_h, g_h, 0.0, cond_h

        cov_w = np.linalg.inv(H)
        se_beta = math.sqrt(max(float(cov_w[1, 1]), 1e-16))
        wald_z = b_h / se_beta
        if not math.isfinite(wald_z) or wald_z <= cls.MIN_PLATT_WALD_Z:
            return False, f"insignificant_platt_slope_wald_z={wald_z:.4f}_le_{cls.MIN_PLATT_WALD_Z}", a_h, b_h, g_h, wald_z, cond_h

        return True, "ok", a_h, b_h, g_h, wald_z, cond_h

    def fit(
        self,
        z_all: np.ndarray,
        N_all: np.ndarray,
        y_all: np.ndarray,
        covered_all: np.ndarray,
        repr_shift_all: np.ndarray,
    ) -> "StratumPlattConformalCalibrator":
        z = np.asarray(z_all, dtype=float).reshape(-1)
        N_arr = np.asarray(N_all, dtype=float).reshape(-1)
        y = np.asarray(y_all, dtype=int).reshape(-1)
        cov = np.asarray(covered_all, dtype=bool).reshape(-1)
        rs = np.asarray(repr_shift_all, dtype=bool).reshape(-1)
        if not (len(z) == len(N_arr) == len(y) == len(cov) == len(rs)):
            raise ValueError("All calibration input arrays must have identical length.")

        self.strata = {}
        for flag in (False, True):
            m0 = (rs == flag) & (y == 0)
            m1 = (rs == flag) & (y == 1)
            n0_tot, n1_tot = int(np.sum(m0)), int(np.sum(m1))
            k0_cov = int(np.sum(cov[m0]))
            k1_cov = int(np.sum(cov[m1]))

            q0 = float((k0_cov + 1.0) / (n0_tot + 2.0))
            q1 = float((k1_cov + 1.0) / (n1_tot + 2.0))
            if n0_tot > 0 and n1_tot > 0:
                var_dq = (1.0 - q1) / max(n1_tot * q1, 1e-12) + (1.0 - q0) / max(n0_tot * q0, 1e-12)
                dq_se = math.sqrt(max(var_dq, 0.0))
            else:
                dq_se = float("inf")

            m_cov = (rs == flag) & cov
            null_scores = z[(rs == flag) & cov & (y == 0)]
            null_scores = null_scores[np.isfinite(null_scores)]

            if int(np.sum(m_cov)) > 0:
                pi_cal_cov = float(np.clip(np.mean(y[m_cov]), 1e-4, 1.0 - 1e-4))
            else:
                pi_cal_cov = 0.5

            z_cov_fin = z[m_cov]
            z_cov_fin = z_cov_fin[np.isfinite(z_cov_fin)]
            z_min_c = float(np.min(z_cov_fin)) if len(z_cov_fin) > 0 else float("inf")
            z_max_c = float(np.max(z_cov_fin)) if len(z_cov_fin) > 0 else float("-inf")

            if k0_cov < self.MIN_COVERED_CLASS_N or k1_cov < self.MIN_COVERED_CLASS_N:
                platt_ok, platt_reason, a_h, b_h, g_h, wz, ch = (
                    False, f"insufficient_covered_counts_n0={k0_cov}_n1={k1_cov}_min={self.MIN_COVERED_CLASS_N}",
                    0.0, 0.0, 0.0, 0.0, float("inf"),
                )
            else:
                log_n = np.log(np.maximum(N_arr[m_cov], 1.0))
                platt_ok, platt_reason, a_h, b_h, g_h, wz, ch = self._fit_logistic_mle(z[m_cov], log_n, y[m_cov], self.l2_reg)

            self.strata[flag] = StratumFitState(
                repr_shift=flag, n0_total=n0_tot, n1_total=n1_tot,
                n0_cov=k0_cov, n1_cov=k1_cov, q0_hat=q0, q1_hat=q1,
                delta_q_se=dq_se, pi_cal_cov=pi_cal_cov,
                platt_fitted=platt_ok, platt_reason=platt_reason,
                alpha_hat=a_h, beta_hat=b_h, gamma_hat=g_h,
                beta_wald_z=wz, hessian_cond=ch,
                z_min_cal=z_min_c, z_max_cal=z_max_c,
                null_cov_scores=np.sort(null_scores),
            )
        self._is_fitted = True
        return self

    def _conformal_fallback(
        self, st: StratumFitState, z_val: float, alpha_conf: float, fail_reason: str, prior_type: Optional[str], out_of_support: bool = False
    ) -> CalibrationResult:
        counts = {"n0_total": st.n0_total, "n1_total": st.n1_total, "n0_cov": st.n0_cov, "n1_cov": st.n1_cov}
        if (not math.isfinite(z_val)) or len(st.null_cov_scores) < self.MIN_CONFORMAL_NULL_N:
            inv_reason = f"{fail_reason};conformal_n0_cov={len(st.null_cov_scores)}_lt_{self.MIN_CONFORMAL_NULL_N}"
            return CalibrationResult(
                status=CalibrationStatus.CALIBRATION_INVALID,
                reason=inv_reason,
                repr_shift=st.repr_shift,
                prior_type=prior_type,
                prob_covered=NonNumericSentinel(CalibrationStatus.CALIBRATION_INVALID.value, inv_reason),
                pi_covered_target=None,
                conformal_p_value=None,
                conformal_prediction_set=None,
                stratum_counts=counts,
                delta_q_se=st.delta_q_se,
                confidence_certified=False,
                out_of_support=out_of_support,
            )
        n0 = len(st.null_cov_scores)
        n_ge = int(np.sum(st.null_cov_scores >= z_val))
        p_conf = float((1 + n_ge) / (1 + n0))
        pred_set: Tuple[int, ...] = (0, 1) if p_conf > float(alpha_conf) else (1,)
        return CalibrationResult(
            status=CalibrationStatus.MONDRIAN_CONFORMAL_ONLY,
            reason=fail_reason,
            repr_shift=st.repr_shift,
            prior_type=prior_type,
            prob_covered=NonNumericSentinel(CalibrationStatus.MONDRIAN_CONFORMAL_ONLY.value, fail_reason),
            pi_covered_target=None,
            conformal_p_value=round(p_conf, 6),
            conformal_prediction_set=pred_set,
            stratum_counts=counts,
            delta_q_se=st.delta_q_se,
            confidence_certified=False,
            out_of_support=out_of_support,
        )

    def predict(
        self,
        z_val: float,
        N_val: float,
        repr_shift: bool,
        deploy_prior: Optional[float] = None,
        prior_type: Optional[str] = None,
        alpha_conf: float = 0.05,
    ) -> CalibrationResult:
        if not self._is_fitted:
            raise RuntimeError("StratumPlattConformalCalibrator must be fitted before predict().")
        if prior_type is not None and prior_type not in self.VALID_PRIOR_TYPES:
            raise ValueError(f"Invalid prior_type={prior_type!r}; must be one of {self.VALID_PRIOR_TYPES}.")
        if deploy_prior is not None and prior_type is None:
            raise ValueError("Explicit prior_type ('unconditional' or 'covered') is mandatory whenever deploy_prior is supplied.")

        st = self.strata[bool(repr_shift)]
        zf = float(z_val)
        Nf = float(N_val)
        if not (math.isfinite(zf) and math.isfinite(Nf) and Nf > 0.0):
            return self._conformal_fallback(st, float("nan"), alpha_conf, "non_finite_query_inputs", prior_type)

        if deploy_prior is None:
            return self._conformal_fallback(st, zf, alpha_conf, "deploy_prior_unspecified", prior_type)

        pi_in = float(deploy_prior)
        if not (math.isfinite(pi_in) and 0.0 < pi_in < 1.0):
            return self._conformal_fallback(st, zf, alpha_conf, f"invalid_deploy_prior_{pi_in}", prior_type)

        if not st.platt_fitted:
            return self._conformal_fallback(st, zf, alpha_conf, st.platt_reason, prior_type)

        # F-04b: Out-of-support detection (do not extrapolate Platt beyond calibration support)
        if zf < st.z_min_cal or zf > st.z_max_cal:
            return self._conformal_fallback(
                st, zf, alpha_conf, f"out_of_calibration_support_z={zf:.4f}_outside_[{st.z_min_cal:.4f},{st.z_max_cal:.4f}]",
                prior_type, out_of_support=True,
            )

        if prior_type == "unconditional":
            if not math.isfinite(st.delta_q_se) or st.delta_q_se > self.MAX_DELTA_Q_SE:
                return self._conformal_fallback(
                    st, zf, alpha_conf, f"delta_q_se_{st.delta_q_se:.4f}_gt_{self.MAX_DELTA_Q_SE}", prior_type
                )
            pi_cov_t = (pi_in * st.q1_hat) / max(pi_in * st.q1_hat + (1.0 - pi_in) * st.q0_hat, 1e-12)
        else:  # prior_type == "covered"
            pi_cov_t = pi_in

        # Stratum-conditional log-likelihood ratio + target covered prior log-odds
        g_s = st.alpha_hat + st.beta_hat * zf + st.gamma_hat * math.log(Nf)
        llr_s = g_s - _logit(st.pi_cal_cov)
        prob = float(_sigmoid(np.array([llr_s + _logit(pi_cov_t)]))[0])
        if not math.isfinite(prob):
            return self._conformal_fallback(st, zf, alpha_conf, "non_finite_predicted_probability", prior_type)

        # Also report conformal set when null count >= 19
        p_conf: Optional[float] = None
        pred_set: Optional[Tuple[int, ...]] = None
        if len(st.null_cov_scores) >= self.MIN_CONFORMAL_NULL_N:
            n_ge = int(np.sum(st.null_cov_scores >= zf))
            p_conf = round(float((1 + n_ge) / (1 + len(st.null_cov_scores))), 6)
            pred_set = (0, 1) if p_conf > float(alpha_conf) else (1,)

        return CalibrationResult(
            status=CalibrationStatus.VALID_STRATUM_PLATT,
            reason="ok",
            repr_shift=st.repr_shift,
            prior_type=prior_type,
            prob_covered=round(prob, 6),
            pi_covered_target=round(float(pi_cov_t), 6),
            conformal_p_value=p_conf,
            conformal_prediction_set=pred_set,
            stratum_counts={"n0_total": st.n0_total, "n1_total": st.n1_total, "n0_cov": st.n0_cov, "n1_cov": st.n1_cov},
            delta_q_se=round(st.delta_q_se, 6) if math.isfinite(st.delta_q_se) else float("inf"),
            confidence_certified=True,
        )


# ---------------------------------------------------------------------------
# 6. Area E: Unified Four-Action Engine & Non-Silent-Escalation Invariant
# ---------------------------------------------------------------------------

@dataclass
class MinUCDDDecisionReport:
    action: str                                  # TRANSFER | PARTIAL_TRANSFER | RECONSTRUCT | ABSTAIN
    safe_set: Tuple[str, ...]
    action_mask: List[bool]
    boundary_decision: str
    confidence_certified: bool
    stage0_report: Dict[str, Any]
    interior_report: Dict[str, Any]
    icm_report: Dict[str, Any]
    paired_mask_report: Dict[str, Any]
    calibration_result: Optional[CalibrationResult]
    pooled_stats_valid: bool
    psd_valid: bool
    reason: str
    decision_trace: List[Dict[str, Any]] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


def apply_non_silent_escalation_guard(
    proposed_action: str,
    proposed_boundary_decision: str,
    icm_status: str,
    calibration_result: Optional[CalibrationResult],
    trace: List[Dict[str, Any]],
) -> Tuple[str, str, Tuple[str, ...], bool, Optional[str]]:
    """F-01 Repaired: Fail-closed Non-Silent-Escalation Invariant.

    NONE of {missing calibration (None), CALIBRATION_INVALID, MONDRIAN_CONFORMAL_ONLY,
    ICM_INSUFFICIENT_INTERIOR, ICM_NUISANCE_DOMINATED, ICM_NUISANCE_UNIDENTIFIED} may
    authorize TRANSFER or PARTIAL_TRANSFER. Guarantees `action in safe_set` unconditionally.
    """
    action = proposed_action
    bnd_dec = proposed_boundary_decision
    confidence_certified = True
    override_reason: Optional[str] = None

    if icm_status != "ok":
        confidence_certified = False
        if action in ("TRANSFER", "PARTIAL_TRANSFER"):
            override_reason = f"non_silent_escalation_{icm_status.lower()}_blocks_{action.lower()}"
            action = "ABSTAIN"
            trace.append({"gate": "non_silent_escalation_icm", "status": icm_status, "action": action, "reason": override_reason})

    if calibration_result is None:
        # F-01b: Fail-closed when calibration evidence is absent
        confidence_certified = False
        if action in ("TRANSFER", "PARTIAL_TRANSFER"):
            override_reason = f"missing_calibration_evidence_blocks_{action.lower()}"
            action = "ABSTAIN"
            trace.append({"gate": "non_silent_escalation_cal", "status": "MISSING_CALIBRATION", "action": action, "reason": override_reason})
    else:
        cstatus = calibration_result.status
        if cstatus == CalibrationStatus.CALIBRATION_INVALID:
            confidence_certified = False
            bnd_dec = "INSUFFICIENT_EVIDENCE"
            if action in ("TRANSFER", "PARTIAL_TRANSFER"):
                override_reason = f"non_silent_escalation_calibration_invalid:{calibration_result.reason}"
                action = "ABSTAIN"
                trace.append({"gate": "non_silent_escalation_cal", "status": cstatus.value, "action": action, "reason": override_reason})
        elif cstatus == CalibrationStatus.MONDRIAN_CONFORMAL_ONLY:
            confidence_certified = False
            if action in ("TRANSFER", "PARTIAL_TRANSFER"):
                override_reason = f"non_silent_escalation_mondrian_conformal_only:{calibration_result.reason}"
                action = "ABSTAIN"
                trace.append({"gate": "non_silent_escalation_cal", "status": cstatus.value, "action": action, "reason": override_reason})

    safe_set = ("RECONSTRUCT", "ABSTAIN") if not confidence_certified else ("TRANSFER", "PARTIAL_TRANSFER", "RECONSTRUCT", "ABSTAIN")
    # Hard invariant: returned action MUST belong to declared safe_set
    if action not in safe_set:
        override_reason = f"safe_set_enforcement_downgraded_{action.lower()}"
        action = "ABSTAIN"
    return action, bnd_dec, safe_set, confidence_certified, override_reason


class CaspianMinUCDD:
    """Isolated opt-in Stage 4.6G implementation of Caspian-MinUCD-D."""

    def __init__(
        self,
        alpha_fwer: float = 0.05,
        use_fast_kernels: bool = True,
        icm_n_boot: int = 500,
        tau_nuis: float = 0.25,
        min_interior_n: int = 20,
    ):
        self.alpha_fwer = float(alpha_fwer)
        self.alpha_icm = float(alpha_fwer) / 3.0
        self.use_fast_kernels = bool(use_fast_kernels)
        self.icm_n_boot = int(icm_n_boot)
        self.tau_nuis = float(tau_nuis)
        self.min_interior_n = int(min_interior_n)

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
        calibrator: Optional[StratumPlattConformalCalibrator] = None,
        deploy_prior: Optional[float] = None,
        prior_type: Optional[str] = None,
    ) -> MinUCDDDecisionReport:
        n_actions = src_dyn.theta_trans.shape[0]
        Z_arr_in = np.asarray(Z_t, dtype=float)
        Zn_arr_in = np.asarray(Z_next, dtype=float)
        A_arr_in = np.asarray(A_t)
        Q0_arr = np.asarray(Q0, dtype=float)
        c0_arr = np.asarray(c0, dtype=float)
        trace: List[Dict[str, Any]] = []

        # F-01c: Pre-SVD finite-value & shape validation at public diagnose() boundary
        x_bad = (X_obs is not None) and (not np.all(np.isfinite(np.asarray(X_obs, dtype=float))))
        if (
            Z_arr_in.ndim != 2
            or Zn_arr_in.shape != Z_arr_in.shape
            or A_arr_in.reshape(-1).shape[0] != Z_arr_in.shape[0]
            or Z_arr_in.shape[0] == 0
            or not (
                np.all(np.isfinite(Z_arr_in))
                and np.all(np.isfinite(Zn_arr_in))
                and np.all(np.isfinite(Q0_arr))
                and np.all(np.isfinite(c0_arr))
            )
            or x_bad
        ):
            trace.append({"stage": "input_validation", "valid": False, "reason": "non_finite_or_malformed_input_telemetry"})
            return MinUCDDDecisionReport(
                action="ABSTAIN", safe_set=("RECONSTRUCT", "ABSTAIN"),
                action_mask=[False] * n_actions, boundary_decision="INSUFFICIENT_EVIDENCE",
                confidence_certified=False, stage0_report={"passed": False, "reason": "skipped_invalid_input"},
                interior_report={"valid": False, "status": "skipped_invalid_input"},
                icm_report={"valid": False, "status": "skipped_invalid_input"},
                paired_mask_report={}, calibration_result=None,
                pooled_stats_valid=False, psd_valid=False,
                reason="non_finite_or_malformed_input_telemetry", decision_trace=trace,
            )

        N, K = Z_arr_in.shape
        d = K * (K - 1) // 2

        # Stage 0: Pooled sufficient statistics + gauge pre-screen
        pooled = fit_pooled_target_sufficient_stats_d(Z_t, A_t, Z_next, n_actions=n_actions)
        s0 = screen_stage0_gauge_invariants_d(src_dyn, pooled)
        trace.append({"stage": "stage0", "valid_pooled": pooled.valid_pooled, "screened_out": s0["screened_out"], "reason": s0["reason"]})
        if s0["screened_out"]:
            return MinUCDDDecisionReport(
                action="RECONSTRUCT", safe_set=("RECONSTRUCT", "ABSTAIN"),
                action_mask=[False] * n_actions, boundary_decision="INSUFFICIENT_EVIDENCE",
                confidence_certified=False, stage0_report=s0,
                interior_report={"valid": False, "status": "skipped_stage0"},
                icm_report={"valid": False, "status": "skipped_stage0"},
                paired_mask_report={}, calibration_result=None,
                pooled_stats_valid=pooled.valid_pooled, psd_valid=False,
                reason="stage0_gauge_pre_screen_reject", decision_trace=trace,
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
        rep = sh.alignment_report
        ident_fail = (
            (not sh.psd_valid)
            or (repr_shift and (rep.rank_info_c < K or rep.rank_info_omega < d))
            or (float(np.sum(w)) < float(K + d))
        )
        trace.append({"stage": "stage1_ident", "psd_valid": bool(sh.psd_valid), "n_eff": round(float(np.sum(w)), 3), "ident_fail": ident_fail})
        if ident_fail:
            return MinUCDDDecisionReport(
                action="ABSTAIN", safe_set=("RECONSTRUCT", "ABSTAIN"),
                action_mask=[False] * n_actions, boundary_decision="INSUFFICIENT_EVIDENCE",
                confidence_certified=False, stage0_report=s0,
                interior_report={"valid": False, "status": "skipped_unidentifiable"},
                icm_report={"valid": False, "status": "skipped_unidentifiable"},
                paired_mask_report={}, calibration_result=None,
                pooled_stats_valid=pooled.valid_pooled, psd_valid=bool(sh.psd_valid),
                reason="unidentifiable_alignment_or_low_evidence", decision_trace=trace,
            )

        # Stage 2: Tier-1 Safety Filter (Safeguard D + Cross-Fitted Interior + DWB-ICM)
        c_compat, _, _ = evaluate_clip_aware_compatibility(
            src_dyn, Z_t, A_t, Z_next, em.Q_final, em.c_final, repr_shift, w, sh,
            enable_support_guard=True, adaptive_misspec_guard=True,
        )
        int_rep = estimate_cross_fitted_target_interior(
            Z_t, A_t, dyn_f, rep.sigma_pos_box_diag, pooled.sigma_eps_hat,
            min_interior_n=self.min_interior_n,
        )
        icm = compute_dwb_geo_interior_icm(
            Z_t, A_t, Z_next, dyn_f, int_rep, pooled.sigma_eps_hat,
            cov_omega=rep.sigma_omega, c_hat=em.c_final, repr_shift=repr_shift,
            tau_nuis=self.tau_nuis, n_boot=self.icm_n_boot, seed=seed,
        )
        icm_reject = bool(icm["valid"] and icm["p_value"] < self.alpha_icm)
        int_summary = {"valid": int_rep.valid, "status": int_rep.status, "reason": int_rep.reason, "n_int": int_rep.n_int, "interior_ratio": round(int_rep.interior_ratio, 4)}
        trace.append({"stage": "stage2_tier1", "compat": bool(c_compat.compatible), "icm_status": icm["status"], "icm_p": icm["p_value"], "icm_reject": icm_reject})

        if (not c_compat.compatible) or icm_reject:
            return MinUCDDDecisionReport(
                action="RECONSTRUCT", safe_set=("RECONSTRUCT", "ABSTAIN"),
                action_mask=[False] * n_actions, boundary_decision="INSUFFICIENT_EVIDENCE",
                confidence_certified=False, stage0_report=s0,
                interior_report=int_summary, icm_report=icm, paired_mask_report={},
                calibration_result=None, pooled_stats_valid=pooled.valid_pooled, psd_valid=bool(sh.psd_valid),
                reason="tier1_icm_nonlinear_reject" if icm_reject else "tier1_compat_safety_reject",
                decision_trace=trace,
            )

        # Stage 3: Paired HAC Loss-Difference Action Mask + Boundary Adequacy + Optional Calibration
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

        pmask = evaluate_paired_action_mask_d(
            src_errs_sq, pooled.press_errs_sq, act_arr, n_actions=n_actions,
            valid_pooled=pooled.valid_pooled, alpha=self.alpha_fwer,
        )
        bnd_rep = compare_constraints_adequacy(
            src_dyn, Z_t, A_t, Z_next, em.Q_final, em.c_final, c_compat, box_unc, expansion_mode="geo_hessian"
        )
        cal_res: Optional[CalibrationResult] = None
        if calibrator is not None:
            cal_res = calibrator.predict(
                float(bnd_rep.max_z_stat), float(N), bool(repr_shift),
                deploy_prior=deploy_prior, prior_type=prior_type, alpha_conf=self.alpha_fwer,
            )
            trace.append({"stage": "layer2_calibration", "status": cal_res.status.value, "reason": cal_res.reason})

        n_ok = pmask["n_transfer_actions"]
        if not pooled.valid_pooled:
            prop_action, prop_reason = "ABSTAIN", f"pooled_stats_invalid_{pooled.reason}"
        elif n_ok == n_actions:
            prop_action, prop_reason = "TRANSFER", "all_actions_certified"
        elif n_ok >= (n_actions + 1) // 2:
            prop_action, prop_reason = "PARTIAL_TRANSFER", f"partial_{n_ok}_of_{n_actions}_actions"
        else:
            prop_action, prop_reason = "RECONSTRUCT", f"too_few_invariant_actions_{n_ok}"

        action, bnd_dec, safe_set, conf_cert, override_reason = apply_non_silent_escalation_guard(
            prop_action, bnd_rep.decision, icm["status"], cal_res, trace
        )
        final_reason = override_reason if override_reason is not None else prop_reason
        trace.append({"stage": "final_decision", "action": action, "confidence_certified": conf_cert, "reason": final_reason})

        return MinUCDDDecisionReport(
            action=action, safe_set=safe_set, action_mask=pmask["action_mask"],
            boundary_decision=bnd_dec, confidence_certified=conf_cert,
            stage0_report=s0, interior_report=int_summary, icm_report=icm,
            paired_mask_report=pmask, calibration_result=cal_res,
            pooled_stats_valid=pooled.valid_pooled, psd_valid=bool(sh.psd_valid),
            reason=final_reason, decision_trace=trace,
            details={"max_z_stat": float(bnd_rep.max_z_stat), "sigma_pos": [float(v) for v in rep.sigma_pos_box_diag]},
        )
