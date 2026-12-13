"""Phase 19H Stage 2 — Opt-In Candidate Uncertainty Adequacy & Calibration Module
(models/uncertainty_adequacy.py).

Strictly opt-in module for Phase 19H exploratory investigations (zero edits to frozen
Phase 19G code at dcc4d68). Implements pure-NumPy/SciPy analytical candidate estimators
strictly from neutral transitions (zero semantic labels, zero privileged state access):

  - Investigation A: Exact column-major source-parameter Jacobian G_i, soft-responsibility
    WLS Sandwich covariance (preserving w_i^2 != w_i), and singularity-free Cholesky-factored
    Woodbury marginal Fisher covariance.
  - Investigation B: Source-only Lie-algebra Gauss-Newton Hessian orientation uncertainty
    (sigma_geo) and null-calibrated binomial expansion testing.
  - Investigation C: Prior-odds-separated Platt scaling, 3-parameter Beta calibration,
    split-conformal and Mondrian conditional conformal detectors, Log Loss, Murphy Brier
    decomposition, and debiased ECE with bootstrap CIs.
  - Investigation D: Explicit 5-category diagnostic schema (GENUINE_INCOMPATIBILITY,
    INSUFFICIENT_EVIDENCE, GEOMETRIC_BOUNDARY_UNCERTAINTY, DYNAMICS_UNCERTAINTY,
    SUSPECTED_MISSPECIFICATION) and EM interior-responsibility clip-aware compatibility.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.linalg import block_diag, cho_solve
from scipy.optimize import minimize
from scipy.stats import binom, chi2, norm

from models.probabilistic_diagnostics import (
    AlignmentUncertaintyReport,
    FaceConstraintComparison,
    ProbabilisticCompatibilityReport,
    ProbabilisticConstraintReport,
    _so_k_basis,
    cholesky_mahalanobis_sq,
    compute_predictive_covariance,
    engram_to_dyn_dict,
    estimate_pca_subspace_variance,
    estimate_source_boundary_uncertainty,
    validate_and_symmetrize_cov,
)
from models.world_model import BayesianDynamicsEngram, CaspianWorldModel


# ---------------------------------------------------------------------------
# Investigation A: Shared Source-Parameter Epistemic Uncertainty
# ---------------------------------------------------------------------------

def build_source_param_jacobian(psi_row: np.ndarray, Q_epi: np.ndarray) -> np.ndarray:
    """Build exact column-major source-parameter Jacobian G_i = Q_epi^T (I_K kron psi_i).

    Args:
        psi_row: (P,) regressor [1, z_i].
        Q_epi:   (K, K) output-rotation matrix from dyn_tgt.
    Returns:
        G_i: (K, K * P) matrix satisfying G_i @ Sigma_Theta_a @ G_i^T == C_epi[i].
    """
    psi = np.asarray(psi_row, dtype=float).reshape(1, -1)
    Qe = np.asarray(Q_epi, dtype=float)
    K = Qe.shape[0]
    return Qe.T @ np.kron(np.eye(K, dtype=float), psi)


def _psd_sqrt_factor(Sigma: np.ndarray) -> np.ndarray:
    """Symmetric PSD square-root factor L (Sigma == L @ L.T), well-defined even when Sigma == 0."""
    S = 0.5 * (np.asarray(Sigma, dtype=float) + np.asarray(Sigma, dtype=float).T)
    eigvals, eigvecs = np.linalg.eigh(S)
    eigvals_pos = np.maximum(eigvals, 0.0)
    return eigvecs * np.sqrt(eigvals_pos).reshape(1, -1)


@dataclass
class SharedSourceAlignmentReport:
    method: str                          # "19g_iid" | "wls_sandwich" | "chol_woodbury_marg"
    alignment_report: AlignmentUncertaintyReport
    sigma_joint_aleatoric: np.ndarray    # (K+d, K+d) O(1/N) target noise component
    sigma_joint_shared_src: np.ndarray   # (K+d, K+d) O(1/N_src) shared source floor
    psd_valid: bool
    max_cond: float
    effective_weight_sum: float


def estimate_shared_source_alignment_uncertainty(
    dyn_tgt: Dict[str, Any],
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Q_hat: np.ndarray,
    c_hat: np.ndarray,
    repr_shift: bool,
    weights: Optional[np.ndarray] = None,
    method: str = "wls_sandwich",
    max_cond: float = 1e8,
    X_obs: Optional[np.ndarray] = None,
    Z_next: Optional[np.ndarray] = None,
    cluster_size: int = 20,
) -> SharedSourceAlignmentReport:
    """Compute alignment covariance accounting for shared source-parameter epistemic error.

    Methods:
      - "19g_iid":             Frozen Phase 19G i.i.d. joint Fisher (baseline).
      - "wls_sandwich":        Exact soft-responsibility WLS sandwich covariance (Prop. A3-Revised),
                               preserving w_i^2 != w_i and exact O(1/N_src) shared-source floor.
      - "chol_woodbury_marg":  Singularity-free Cholesky-factored Woodbury marginal Fisher bound,
                               remaining well-conditioned down to cov_trans == 0.
      - "wls_hc0":             Opt-in Stage 2.1 empirical Huber-White HC0 residual meat + shared source.
      - "wls_hc1":             Opt-in Stage 2.1 finite-sample HC1 (N_eff / (N_eff - p)) meat + shared source.
      - "wls_cluster":         Opt-in Stage 2.1 episode cluster-robust meat + shared source.
    Note on Safeguard C: Dynamics compatibility gating MUST always use source-only "wls_sandwich"
    (zero target residuals). Empirical-meat modes ("wls_hc0", "wls_hc1", "wls_cluster") are
    strictly for post-compatibility alignment/boundary uncertainty quantification.
    """
    if method not in ("19g_iid", "wls_sandwich", "chol_woodbury_marg", "wls_hc0", "wls_hc1", "wls_hc2", "wls_hc3", "wls_cluster"):
        raise ValueError(f"Unsupported method: {method!r}")

    Z_arr = np.asarray(Z_t, dtype=float)
    A_arr = np.asarray(A_t, dtype=int).reshape(-1)
    N, K = Z_arr.shape
    P = K + 1
    d = K * (K - 1) // 2
    dim_th = K + d
    c_row = np.asarray(c_hat, dtype=float).reshape(1, K)

    if not repr_shift:
        z_rep = AlignmentUncertaintyReport(
            repr_shift=False, offset_identifiable=True, rotation_identifiable=True,
            sigma_c_fisher=np.zeros((K, K)), sigma_c_sandwich=np.zeros((K, K)),
            sigma_omega=np.zeros((d, d)), sigma_align_dyn=np.zeros((N, K, K)),
            sigma_pos_box_diag=np.zeros(K), cond_info_c=1.0, cond_info_omega=1.0,
            rank_info_c=K, rank_info_omega=d, reason="same_subspace_exact",
            sigma_joint=np.zeros((dim_th, dim_th)), max_cross_corr_c_omega=0.0,
            pca_subspace_var=0.0, sigma_rot_pos_box_diag=np.zeros(K),
        )
        return SharedSourceAlignmentReport(
            method=method, alignment_report=z_rep,
            sigma_joint_aleatoric=np.zeros((dim_th, dim_th)),
            sigma_joint_shared_src=np.zeros((dim_th, dim_th)),
            psd_valid=True, max_cond=1.0, effective_weight_sum=float(N),
        )

    w = np.ones(N, dtype=float) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    C_pred, max_c_pred, valid_pred = compute_predictive_covariance(dyn_tgt, Z_arr, A_arr, max_cond=max_cond)
    theta_t = np.asarray(dyn_tgt["theta_trans"], dtype=float)
    cov_trans = np.asarray(dyn_tgt["cov_trans"], dtype=float)
    sig_cov = np.asarray(dyn_tgt["sigma_cov_trans"], dtype=float)
    Qe = np.asarray(dyn_tgt["Q_epi"], dtype=float)
    U_box_t = np.asarray(dyn_tgt["U_box"], dtype=float)
    n_actions = theta_t.shape[0]
    E_basis = _so_k_basis(K)
    Z_centered = Z_arr - c_row
    Psi = np.hstack([np.ones((N, 1), dtype=float), Z_arr])
    pca_var = estimate_pca_subspace_variance(X_obs, K) if X_obs is not None else 0.0

    # Per-action block-diagonal source parameter covariances Sigma_Theta_a (KP x KP)
    Sigma_Th = [block_diag(*[cov_trans[a, k] for k in range(K)]) for a in range(n_actions)]
    L_Th = [_psd_sqrt_factor(Sigma_Th[a]) for a in range(n_actions)]
    vr_eps = [validate_and_symmetrize_cov(sig_cov[a], max_cond=max_cond) for a in range(n_actions)]

    H_w = np.zeros((dim_th, dim_th), dtype=float)
    M_eps_w = np.zeros((dim_th, dim_th), dtype=float)
    M_hc0 = np.zeros((dim_th, dim_th), dtype=float)
    scores_all = np.zeros((N, dim_th), dtype=float)
    H_terms = np.zeros((N, dim_th, dim_th), dtype=float)
    has_zn = Z_next is not None
    Zn_arr = np.asarray(Z_next, dtype=float) if has_zn else None
    B_w = [np.zeros((dim_th, K * P), dtype=float) for _ in range(n_actions)]
    JRJ = np.zeros((dim_th, dim_th), dtype=float)
    U_a = [np.zeros((dim_th, K * P), dtype=float) for _ in range(n_actions)]
    V_a = [np.zeros((K * P, K * P), dtype=float) for _ in range(n_actions)]
    J_full_all = np.zeros((N, K, dim_th), dtype=float)
    max_c_seen = max_c_pred

    for i in range(N):
        a_i = int(A_arr[i])
        D_i = theta_t[a_i, 1:, :]
        b_i = theta_t[a_i, 0, :]
        dz_hat = Z_arr[i] @ D_i + b_i
        J_c = -D_i.T
        J_om = np.column_stack([(dz_hat @ E_basis[m]) - ((Z_centered[i] @ E_basis[m]) @ D_i) for m in range(d)])
        J_full = np.hstack([J_c, J_om])
        J_full_all[i] = J_full

        wi = float(w[i])
        if wi <= 1e-12:
            continue
        vr_ci = validate_and_symmetrize_cov(C_pred[i], max_cond=max_cond)
        max_c_seen = max(max_c_seen, vr_ci.cond)
        if not vr_ci.valid or vr_ci.cho is None:
            continue
        G_i = build_source_param_jacobian(Psi[i], Qe)
        Ci_inv_J = cho_solve(vr_ci.cho, J_full, check_finite=False)
        Ci_inv_G = cho_solve(vr_ci.cho, G_i, check_finite=False)

        H_i = wi * (J_full.T @ Ci_inv_J)
        H_terms[i] = H_i
        H_w += H_i
        M_eps_w += (wi ** 2) * (Ci_inv_J.T @ sig_cov[a_i] @ Ci_inv_J)
        B_w[a_i] += wi * (J_full.T @ Ci_inv_G)
        if has_zn and Zn_arr is not None:
            r_i = (Zn_arr[i] - Z_arr[i]) - dz_hat
            Ci_inv_r = cho_solve(vr_ci.cho, r_i, check_finite=False)
            sc_i = wi * (J_full.T @ Ci_inv_r)
            scores_all[i] = sc_i
            M_hc0 += np.outer(sc_i, sc_i)

        if vr_eps[a_i].valid and vr_eps[a_i].cho is not None:
            Re_inv_J = cho_solve(vr_eps[a_i].cho, J_full, check_finite=False)
            Re_inv_G = cho_solve(vr_eps[a_i].cho, G_i, check_finite=False)
            JRJ += wi * (J_full.T @ Re_inv_J)
            U_a[a_i] += wi * (J_full.T @ Re_inv_G)
            V_a[a_i] += wi * (G_i.T @ Re_inv_G)

    H_w = 0.5 * (H_w + H_w.T)
    vr_h = validate_and_symmetrize_cov(H_w, max_cond=max_cond)
    vr_ic = validate_and_symmetrize_cov(H_w[:K, :K], max_cond=max_cond)
    vr_iom = validate_and_symmetrize_cov(H_w[K:, K:], max_cond=max_cond)
    eigs_c = np.linalg.eigvalsh(H_w[:K, :K])
    eigs_om = np.linalg.eigvalsh(H_w[K:, K:])
    rank_c = int(np.sum(eigs_c > 1e-10 * max(float(eigs_c[-1]), 1e-12)))
    rank_om = int(np.sum(eigs_om > 1e-10 * max(float(eigs_om[-1]), 1e-12)))
    offset_ok = bool(rank_c == K and vr_ic.valid)
    rot_ok = bool(rank_om == d and vr_iom.valid)

    sig_aleat = np.full((dim_th, dim_th), float("inf"), dtype=float)
    sig_shared = np.zeros((dim_th, dim_th), dtype=float)
    sigma_joint = np.full((dim_th, dim_th), float("inf"), dtype=float)
    psd_ok = False

    if offset_ok and rot_ok and vr_h.valid and vr_h.cho is not None:
        H_inv = cho_solve(vr_h.cho, np.eye(dim_th, dtype=float), check_finite=False)
        H_inv = 0.5 * (H_inv + H_inv.T)
        sig_aleat = 0.5 * (H_inv @ M_eps_w @ H_inv.T + (H_inv @ M_eps_w @ H_inv.T).T)
        M_shared = np.zeros((dim_th, dim_th), dtype=float)
        for a in range(n_actions):
            M_shared += B_w[a] @ Sigma_Th[a] @ B_w[a].T
        sig_shared = 0.5 * (H_inv @ M_shared @ H_inv.T + (H_inv @ M_shared @ H_inv.T).T)

        if method == "19g_iid":
            sigma_joint = H_inv.copy()
            vr_sj = validate_and_symmetrize_cov(sigma_joint, max_cond=max_cond)
            psd_ok = vr_sj.valid
        elif method == "wls_sandwich":
            sigma_joint = 0.5 * ((sig_aleat + sig_shared) + (sig_aleat + sig_shared).T)
            vr_sj = validate_and_symmetrize_cov(sigma_joint, max_cond=max_cond)
            psd_ok = vr_sj.valid
            if vr_sj.valid:
                sigma_joint = vr_sj.matrix
                max_c_seen = max(max_c_seen, vr_sj.cond)
        elif method in ("wls_hc0", "wls_hc1", "wls_hc2", "wls_hc3", "wls_cluster"):
            n_eff = float(np.sum(w))
            if (not has_zn) or n_eff <= float(dim_th + 1):
                sig_emp = sig_aleat
            elif method == "wls_hc0":
                sig_emp = H_inv @ M_hc0 @ H_inv.T
            elif method == "wls_hc1":
                df_scale = n_eff / max(n_eff - float(dim_th), 1.0)
                sig_emp = H_inv @ (df_scale * M_hc0) @ H_inv.T
            elif method in ("wls_hc2", "wls_hc3"):
                M_lev = np.zeros((dim_th, dim_th), dtype=float)
                pwr = 1.0 if method == "wls_hc2" else 2.0
                for i in range(N):
                    if w[i] <= 1e-12:
                        continue
                    h_ii = float(np.trace(H_terms[i] @ H_inv)) / max(float(K), 1.0)
                    h_clamped = float(np.clip(h_ii, 0.0, 0.85))
                    M_lev += np.outer(scores_all[i], scores_all[i]) / ((1.0 - h_clamped) ** pwr)
                sig_emp = H_inv @ M_lev @ H_inv.T
            else:  # "wls_cluster"
                cs = max(int(cluster_size), 2)
                n_cl = N // cs
                if n_cl >= 2:
                    M_cl = np.zeros((dim_th, dim_th), dtype=float)
                    for g in range(n_cl):
                        sg = np.sum(scores_all[g * cs:(g + 1) * cs], axis=0)
                        M_cl += np.outer(sg, sg)
                    if N % cs > 0:
                        sg = np.sum(scores_all[n_cl * cs:], axis=0)
                        M_cl += np.outer(sg, sg)
                        n_cl += 1
                    M_cl *= float(n_cl) / max(float(n_cl - 1), 1.0)
                    sig_emp = H_inv @ M_cl @ H_inv.T
                else:
                    df_scale = n_eff / max(n_eff - float(dim_th), 1.0)
                    sig_emp = H_inv @ (df_scale * M_hc0) @ H_inv.T
            sig_aleat = 0.5 * (sig_emp + sig_emp.T)
            sigma_joint = 0.5 * ((sig_aleat + sig_shared) + (sig_aleat + sig_shared).T)
            vr_sj = validate_and_symmetrize_cov(sigma_joint, max_cond=max_cond)
            psd_ok = vr_sj.valid
            if vr_sj.valid:
                sigma_joint = vr_sj.matrix
                max_c_seen = max(max_c_seen, vr_sj.cond)
        else:  # "chol_woodbury_marg"
            I_marg = 0.5 * (JRJ + JRJ.T)
            for a in range(n_actions):
                La = L_Th[a]
                if np.all(La == 0.0):
                    continue
                inner = np.eye(K * P, dtype=float) + La.T @ V_a[a] @ La
                inner = 0.5 * (inner + inner.T)
                vr_in = validate_and_symmetrize_cov(inner, max_cond=max_cond)
                if vr_in.valid and vr_in.cho is not None:
                    solved = cho_solve(vr_in.cho, La.T, check_finite=False)
                    I_marg -= U_a[a] @ (La @ solved) @ U_a[a].T
            I_marg = 0.5 * (I_marg + I_marg.T)
            vr_im = validate_and_symmetrize_cov(I_marg, max_cond=max_cond)
            if vr_im.valid and vr_im.cho is not None:
                sigma_joint = cho_solve(vr_im.cho, np.eye(dim_th, dtype=float), check_finite=False)
                sigma_joint = 0.5 * (sigma_joint + sigma_joint.T)
                psd_ok = True
                max_c_seen = max(max_c_seen, vr_im.cond)

    sigma_align_dyn = np.zeros((N, K, K), dtype=float)
    pos_var_box = np.zeros(K, dtype=float)
    rot_only_var_box = np.zeros(K, dtype=float)
    max_cross_corr = 0.0

    if psd_ok and np.all(np.isfinite(sigma_joint)):
        sigma_c_use = sigma_joint[:K, :K].copy()
        sigma_omega = sigma_joint[K:, K:].copy()
        sd_j = np.sqrt(np.maximum(np.diag(sigma_joint), 1e-30))
        corr_j = sigma_joint / np.outer(sd_j, sd_j)
        max_cross_corr = float(np.max(np.abs(corr_j[:K, K:])))

        cov_c_box = U_box_t.T @ sigma_c_use @ U_box_t
        pos_var_box += np.maximum(np.diag(cov_c_box), 0.0) + pca_var
        rot_pos_vars = np.zeros((N, K), dtype=float)
        for i in range(N):
            S_ai = J_full_all[i] @ sigma_joint @ J_full_all[i].T
            if pca_var > 0.0:
                S_ai = S_ai + pca_var * np.eye(K, dtype=float)
            sigma_align_dyn[i] = 0.5 * (S_ai + S_ai.T)

            J_pos_box = np.zeros((K, d), dtype=float)
            for m in range(d):
                J_pos_box[:, m] = -((Z_centered[i] @ E_basis[m]) @ U_box_t)
            J_pos_full = np.hstack([-U_box_t.T, J_pos_box])
            cov_pos_i = J_pos_full @ sigma_joint @ J_pos_full.T
            rot_pos_vars[i] = np.maximum(np.diag(cov_pos_i) - np.diag(cov_c_box), 0.0)
        rot_only_var_box = np.median(rot_pos_vars, axis=0) + pca_var
        pos_var_box += np.median(rot_pos_vars, axis=0)
        reason = "ok"
    else:
        sigma_c_use = np.full((K, K), float("inf"))
        sigma_omega = np.full((d, d), float("inf"))
        pos_var_box[:] = float("inf")
        rot_only_var_box[:] = float("inf")
        reason = "unidentifiable_offset" if not offset_ok else ("unidentifiable_rotation" if not rot_ok else "non_psd_joint_cov")

    rep = AlignmentUncertaintyReport(
        repr_shift=True, offset_identifiable=(offset_ok and psd_ok), rotation_identifiable=(rot_ok and psd_ok),
        sigma_c_fisher=sigma_c_use, sigma_c_sandwich=sigma_c_use, sigma_omega=sigma_omega,
        sigma_align_dyn=sigma_align_dyn, sigma_pos_box_diag=np.sqrt(np.maximum(pos_var_box, 0.0)),
        cond_info_c=vr_ic.cond, cond_info_omega=vr_iom.cond, rank_info_c=rank_c, rank_info_omega=rank_om,
        reason=reason, sigma_joint=sigma_joint, max_cross_corr_c_omega=round(max_cross_corr, 4),
        pca_subspace_var=pca_var, sigma_rot_pos_box_diag=np.sqrt(np.maximum(rot_only_var_box, 0.0)),
    )
    return SharedSourceAlignmentReport(
        method=method, alignment_report=rep,
        sigma_joint_aleatoric=sig_aleat, sigma_joint_shared_src=sig_shared,
        psd_valid=psd_ok, max_cond=float(max_c_seen), effective_weight_sum=float(np.sum(w)),
    )


# ---------------------------------------------------------------------------
# Investigation B: Source-Only Lie-Algebra Geometric Uncertainty & Expansion Tests
# ---------------------------------------------------------------------------

@dataclass
class BoxOrientationUncertaintyReport:
    sigma_omega_box: np.ndarray     # (d, d) Lie-algebra orientation covariance on so(K)
    sigma_geo_face: np.ndarray      # (K,) per-face scale-invariant tilt std (u_k - l_k)/2 * sum_{j!=k} sd(w_jk)
    sigma_clip_resid: float         # RMS post-clip residual in source training data
    p_self_exceed_lo: np.ndarray    # (K,) empirical source self-prediction exceedance rate below l_src - 2*sig_proj
    p_self_exceed_hi: np.ndarray    # (K,) empirical source self-prediction exceedance rate above u_src + 2*sig_proj
    n_source_samples: int
    valid: bool
    cond_hessian: float


def estimate_box_orientation_uncertainty(
    Z_t_src: np.ndarray,
    A_t_src: np.ndarray,
    Z_next_src: np.ndarray,
    src_dyn: BayesianDynamicsEngram,
    max_cond: float = 1e8,
) -> BoxOrientationUncertaintyReport:
    """Source-only Lie-algebra Gauss-Newton Hessian estimator for U_box orientation uncertainty.

    Uses strictly neutral source transitions (zero privileged geometry access).
    Exact residual Jacobian wrt Lie-algebra perturbation U(w) = U_box exp(sum_m w_m E_m):
        J_box,i^{(m)} = (V_unc,i E_m) * I_int,i - V_next,i E_m.
    Strictly scale-invariant under latent rescaling z -> alpha * z.
    """
    Z_t = np.asarray(Z_t_src, dtype=float)
    A_t = np.asarray(A_t_src, dtype=int).reshape(-1)
    Z_n = np.asarray(Z_next_src, dtype=float)
    N, K = Z_n.shape
    d = K * (K - 1) // 2
    U_box = np.asarray(src_dyn.U_box, dtype=float)
    l_box = np.asarray(src_dyn.z_min, dtype=float)
    u_box = np.asarray(src_dyn.z_max, dtype=float)
    Psi = np.hstack([np.ones((N, 1), dtype=float), Z_t])

    Z_unc = np.zeros_like(Z_n)
    for a in range(src_dyn.n_actions):
        ia = np.where(A_t == a)[0]
        if len(ia) > 0:
            Z_unc[ia] = Z_t[ia] + Psi[ia] @ src_dyn.theta_trans[a]

    V_unc = Z_unc @ U_box
    V_nxt = Z_n @ U_box
    C_clip = np.clip(V_unc, l_box, u_box)
    R_clip = C_clip - V_nxt
    I_int = ((V_unc > l_box) & (V_unc < u_box)).astype(float)

    E_basis = _so_k_basis(K)
    H_box = np.zeros((d, d), dtype=float)
    for i in range(N):
        J_i = np.zeros((K, d), dtype=float)
        for m in range(d):
            J_i[:, m] = (V_unc[i] @ E_basis[m]) * I_int[i] - (V_nxt[i] @ E_basis[m])
        H_box += J_i.T @ J_i
    H_box = 0.5 * (H_box + H_box.T)

    dof = max(N * K - d, 1)
    sig2_clip = float(np.sum(R_clip ** 2) / dof)
    vr_h = validate_and_symmetrize_cov(H_box, max_cond=max_cond)

    # Empirical source self-prediction exceedance rates (for null_calibrated_binom)
    src_unc_list = estimate_source_boundary_uncertainty(src_dyn)
    sig_proj = np.array([src_unc_list[2 * k].sigma_proj for k in range(K)], dtype=float)
    p_lo = np.array([float(np.mean(V_nxt[:, k] < l_box[k] - 2.0 * sig_proj[k])) for k in range(K)], dtype=float)
    p_hi = np.array([float(np.mean(V_nxt[:, k] > u_box[k] + 2.0 * sig_proj[k])) for k in range(K)], dtype=float)

    if vr_h.valid and vr_h.cho is not None:
        H_inv = cho_solve(vr_h.cho, np.eye(d, dtype=float), check_finite=False)
        sig_om = 0.5 * sig2_clip * (H_inv + H_inv.T)
        # Map basis index m <-> pair (p, q) with p < q
        pair_var = np.zeros((K, K), dtype=float)
        idx = 0
        for p_i in range(K):
            for q_i in range(p_i + 1, K):
                v_pq = max(float(sig_om[idx, idx]), 0.0)
                pair_var[p_i, q_i] = v_pq
                pair_var[q_i, p_i] = v_pq
                idx += 1
        half_span = 0.5 * np.maximum(u_box - l_box, 1e-6)
        sig_geo = np.array(
            [half_span[k] * float(np.sum([math.sqrt(pair_var[k, j]) for j in range(K) if j != k])) for k in range(K)],
            dtype=float,
        )
        return BoxOrientationUncertaintyReport(
            sigma_omega_box=sig_om, sigma_geo_face=sig_geo, sigma_clip_resid=math.sqrt(sig2_clip),
            p_self_exceed_lo=p_lo, p_self_exceed_hi=p_hi, n_source_samples=N, valid=True, cond_hessian=vr_h.cond,
        )
    return BoxOrientationUncertaintyReport(
        sigma_omega_box=np.full((d, d), float("inf")), sigma_geo_face=np.full(K, float("inf")),
        sigma_clip_resid=math.sqrt(sig2_clip), p_self_exceed_lo=p_lo, p_self_exceed_hi=p_hi,
        n_source_samples=N, valid=False, cond_hessian=vr_h.cond,
    )


def compare_constraints_adequacy(
    src_dyn: BayesianDynamicsEngram,
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Z_next: np.ndarray,
    Q_hat: np.ndarray,
    c_hat: np.ndarray,
    compat_report: ProbabilisticCompatibilityReport,
    box_unc: Optional[BoxOrientationUncertaintyReport] = None,
    expansion_mode: str = "geo_hessian",
    z_crit: float = 3.2,
    min_src_contacts: int = 3,
    min_face_probes: int = 2,
    min_alignment_snr: float = 1.5,
) -> ProbabilisticConstraintReport:
    """Uncertainty-adequate constraint comparator supporting three expansion modes:
      - "19g_z_expand":          Frozen Phase 19G expansion rule (baseline).
      - "geo_hessian":           Propagates derived Lie-algebra sigma_geo_face into expansion SE.
      - "null_calibrated_binom": One-sided exact binomial test of exceedance count vs source
                                 self-prediction upper bound p0 = p_self + 2*SE (no hypercube assumption).
    """
    if expansion_mode not in ("19g_z_expand", "geo_hessian", "null_calibrated_binom"):
        raise ValueError(f"Unsupported expansion_mode: {expansion_mode!r}")
    if not compat_report.compatible:
        return ProbabilisticConstraintReport(
            decision="INSUFFICIENT_EVIDENCE", reason=compat_report.reason,
            max_z_stat=0.0, n_verified_faces_tested=0, per_face=[],
        )

    Z_arr = np.asarray(Z_t, dtype=float)
    A_arr = np.asarray(A_t, dtype=int).reshape(-1)
    Zn_arr = np.asarray(Z_next, dtype=float)
    N, K = Z_arr.shape
    repr_shift = compat_report.alignment_uncertainty.repr_shift
    dyn_tgt = (
        CaspianWorldModel._transform_dynamics_candidate(src_dyn, Q_hat, c_hat)
        if repr_shift else engram_to_dyn_dict(src_dyn)
    )
    U_box_t = np.asarray(dyn_tgt["U_box"], dtype=float)
    l_src = np.asarray(dyn_tgt["z_min"], dtype=float)
    u_src = np.asarray(dyn_tgt["z_max"], dtype=float)
    theta_t = np.asarray(dyn_tgt["theta_trans"], dtype=float)

    act_ok = compat_report.per_action_compatible
    ok_mask = np.array([bool(act_ok[int(a)]) or int(a) == 0 for a in A_arr], dtype=bool)
    if int(np.sum(ok_mask)) < 4:
        return ProbabilisticConstraintReport(
            decision="INSUFFICIENT_EVIDENCE", reason="insufficient_compatible_transitions",
            max_z_stat=0.0, n_verified_faces_tested=0, per_face=[],
        )

    Psi = np.hstack([np.ones((N, 1), dtype=float), Z_arr])
    Z_unc = np.zeros_like(Zn_arr)
    for a in range(src_dyn.n_actions):
        ia = np.where(A_arr == a)[0]
        if len(ia) > 0:
            Z_unc[ia] = Z_arr[ia] + Psi[ia] @ theta_t[a]

    Vt = Zn_arr[ok_mask] @ U_box_t
    Vu = Z_unc[ok_mask] @ U_box_t
    n_compat = len(Vt)

    src_unc_map = {(u.face_idx, u.side): u for u in estimate_source_boundary_uncertainty(src_dyn, min_src_contacts=min_src_contacts)}
    sig_pos_align = compat_report.alignment_uncertainty.sigma_pos_box_diag
    sig_rot_only = (
        compat_report.alignment_uncertainty.sigma_rot_pos_box_diag
        if compat_report.alignment_uncertainty.sigma_rot_pos_box_diag is not None
        else np.zeros(K, dtype=float)
    )

    per_face: List[FaceConstraintComparison] = []
    any_changed = False
    n_verified_tested = 0
    max_z_all = 0.0

    for k in range(K):
        u_lo = src_unc_map[(k, "lo")]
        u_hi = src_unc_map[(k, "hi")]
        sig_proj = max(u_lo.sigma_proj, 1e-6)
        sig_al = float(sig_pos_align[k]) if np.isfinite(sig_pos_align[k]) else float("inf")
        sig_rot = float(sig_rot_only[k]) if np.isfinite(sig_rot_only[k]) else float("inf")
        sig_geo_k = (
            float(box_unc.sigma_geo_face[k])
            if (box_unc is not None and box_unc.valid and np.isfinite(box_unc.sigma_geo_face[k]))
            else 0.0
        )

        lo_e, hi_e = float(np.min(Vt[:, k])), float(np.max(Vt[:, k]))
        rad_k = max(0.5 * (u_src[k] - l_src[k]), sig_proj)
        mid_k = 0.5 * (u_src[k] + l_src[k])
        n_probes_k = int(np.sum(np.abs(Vu[:, k] - mid_k) > 0.68 * rad_k))

        act_lo = (Vu[:, k] < lo_e - 2.0 * sig_proj) & (Vt[:, k] <= lo_e + 2.0 * sig_proj)
        act_hi = (Vu[:, k] > hi_e + 2.0 * sig_proj) & (Vt[:, k] >= hi_e - 2.0 * sig_proj)
        n_lo, n_hi = int(np.sum(act_lo)), int(np.sum(act_hi))

        z_tl = z_th = z_el = z_eh = 0.0
        sig_eff_lo = sig_eff_hi = float("inf")
        snr_best = 0.0

        def _eval_expansion(side_vals: np.ndarray, bound_val: float, sig_eff_base: float, is_lo: bool) -> Tuple[float, float]:
            if expansion_mode == "19g_z_expand":
                m_ex = (side_vals < bound_val - 2.0 * sig_eff_base) if is_lo else (side_vals > bound_val + 2.0 * sig_eff_base)
                if int(np.sum(m_ex)) >= 3:
                    sh = float(bound_val - np.mean(side_vals[m_ex])) if is_lo else float(np.mean(side_vals[m_ex]) - bound_val)
                    return float(sh / max(sig_eff_base, 1e-12)), float(sh / max(sig_al, sig_proj))
                return 0.0, 0.0
            elif expansion_mode == "geo_hessian":
                sig_exp = math.sqrt(sig_eff_base ** 2 + sig_geo_k ** 2)
                m_ex = (side_vals < bound_val - 2.0 * sig_exp) if is_lo else (side_vals > bound_val + 2.0 * sig_exp)
                if int(np.sum(m_ex)) >= 3:
                    sh = float(bound_val - np.mean(side_vals[m_ex])) if is_lo else float(np.mean(side_vals[m_ex]) - bound_val)
                    return float(sh / max(sig_exp, 1e-12)), float(sh / max(sig_al, sig_geo_k, sig_proj))
                return 0.0, 0.0
            else:  # "null_calibrated_binom"
                # Count points exceeding bound by 2 * sqrt(sig_proj^2 + sig_bnd^2 + sig_al^2 + sig_geo^2)
                sig_pt = math.sqrt(sig_proj ** 2 + (u_lo.sigma_bnd if is_lo else u_hi.sigma_bnd) ** 2 + sig_al ** 2 + sig_geo_k ** 2)
                m_ex = (side_vals < bound_val - 2.0 * sig_pt) if is_lo else (side_vals > bound_val + 2.0 * sig_pt)
                k_ex = int(np.sum(m_ex))
                if k_ex < 3:
                    return 0.0, 0.0
                if box_unc is not None:
                    p_hat = float(box_unc.p_self_exceed_lo[k] if is_lo else box_unc.p_self_exceed_hi[k])
                    se_p = math.sqrt(max(p_hat * (1.0 - p_hat), 1e-4) / max(box_unc.n_source_samples, 1))
                    p0 = min(0.25, max(p_hat + 2.0 * se_p, 0.025))
                else:
                    p0 = 0.025
                pval = float(binom.sf(k_ex - 1, n_compat, p0))
                z_eq = float(norm.isf(max(pval, 1e-15)))
                sh = float(bound_val - np.mean(side_vals[m_ex])) if is_lo else float(np.mean(side_vals[m_ex]) - bound_val)
                return max(0.0, z_eq), float(sh / max(sig_al, sig_proj))

        if u_lo.verified and np.isfinite(sig_al):
            sig_eff_lo = math.sqrt((sig_proj ** 2) / max(n_lo, 1) + u_lo.sigma_bnd ** 2 + sig_al ** 2)
            if n_lo >= 2 and lo_e > l_src[k]:
                shift_lo = lo_e - l_src[k]
                z_tl = float(shift_lo / max(sig_eff_lo, 1e-12))
                snr_best = max(snr_best, float(shift_lo / max(sig_al, sig_proj)))
            z_el, snr_el = _eval_expansion(Vt[:, k], l_src[k], sig_eff_lo, is_lo=True)
            snr_best = max(snr_best, snr_el)

        if u_hi.verified and np.isfinite(sig_al):
            sig_eff_hi = math.sqrt((sig_proj ** 2) / max(n_hi, 1) + u_hi.sigma_bnd ** 2 + sig_al ** 2)
            if n_hi >= 2 and hi_e < u_src[k]:
                shift_hi = u_src[k] - hi_e
                z_th = float(shift_hi / max(sig_eff_hi, 1e-12))
                snr_best = max(snr_best, float(shift_hi / max(sig_al, sig_proj)))
            z_eh, snr_eh = _eval_expansion(Vt[:, k], u_src[k], sig_eff_hi, is_lo=False)
            snr_best = max(snr_best, snr_eh)

        delta_span = float((u_src[k] - l_src[k]) - (hi_e - lo_e))
        span_verified = bool(u_lo.verified and u_hi.verified and np.isfinite(sig_rot))
        sigma_span = float("inf")
        z_span = 0.0
        if span_verified:
            sigma_span = math.sqrt(
                (sig_proj ** 2) / max(n_lo, 1) + (sig_proj ** 2) / max(n_hi, 1)
                + u_lo.sigma_bnd ** 2 + u_hi.sigma_bnd ** 2 + 2.0 * (sig_rot ** 2)
            )
            if delta_span > 0.0 and n_lo >= 2 and n_hi >= 2:
                z_span = float(delta_span / max(sigma_span, 1e-12))
            elif delta_span < 0.0 and n_compat >= 6:
                s_sorted = np.sort(Vt[:, k])
                robust_emp_span = float(s_sorted[-2] - s_sorted[1])
                sig_span_exp = math.sqrt(sigma_span ** 2 + (2.0 * sig_geo_k ** 2 if expansion_mode != "19g_z_expand" else 0.0))
                if robust_emp_span > (u_src[k] - l_src[k]):
                    z_span = float((robust_emp_span - (u_src[k] - l_src[k])) / max(sig_span_exp, 1e-12))

        one_sided_z = max(z_tl, z_th, z_el, z_eh)
        one_sided_hit = bool(one_sided_z >= z_crit and (not repr_shift or snr_best >= min_alignment_snr))
        span_hit = bool(span_verified and z_span >= z_crit)
        face_z = max(one_sided_z, z_span)
        is_hit = bool(one_sided_hit or span_hit)
        hit_reason = (
            "probabilistic_bound_shift" if (one_sided_hit and not span_hit)
            else ("translation_invariant_span_shift" if (span_hit and not one_sided_hit) else "corroborated_one_sided_and_span_shift")
        )
        max_z_all = max(max_z_all, face_z)

        if not u_lo.verified and not u_hi.verified:
            f_st, f_rsn = "INSUFFICIENT_EVIDENCE", "unverified_source_face"
        elif is_hit:
            f_st, f_rsn = "CHANGED", hit_reason
            any_changed = True
            n_verified_tested += 1
        elif n_probes_k < min_face_probes:
            f_st, f_rsn = "INSUFFICIENT_EVIDENCE", "insufficient_boundary_contact"
        elif repr_shift and one_sided_z >= 2.0 and snr_best < min_alignment_snr and not span_verified:
            f_st, f_rsn = "INSUFFICIENT_EVIDENCE", "low_alignment_snr"
        else:
            f_st, f_rsn = "UNCHANGED", "sufficient_evidence_unchanged"
            n_verified_tested += 1

        per_face.append(
            FaceConstraintComparison(
                face_idx=k, status=f_st, reason=f_rsn,
                z_tight_lo=round(z_tl, 4), z_tight_hi=round(z_th, 4),
                z_expand_lo=round(z_el, 4), z_expand_hi=round(z_eh, 4),
                sigma_eff_lo=(round(sig_eff_lo, 5) if np.isfinite(sig_eff_lo) else float("inf")),
                sigma_eff_hi=(round(sig_eff_hi, 5) if np.isfinite(sig_eff_hi) else float("inf")),
                alignment_snr=round(snr_best, 4), n_probes=n_probes_k,
                delta_span=round(delta_span, 5),
                sigma_span=(round(sigma_span, 5) if np.isfinite(sigma_span) else float("inf")),
                z_span=round(z_span, 4), span_verified=span_verified,
            )
        )

    if any_changed:
        changed_reasons = [f.reason for f in per_face if f.status == "CHANGED"]
        return ProbabilisticConstraintReport("CHANGED", changed_reasons[0], round(max_z_all, 4), n_verified_tested, per_face)
    if n_verified_tested < 2:
        reasons = [f.reason for f in per_face if f.status == "INSUFFICIENT_EVIDENCE"]
        return ProbabilisticConstraintReport("INSUFFICIENT_EVIDENCE", reasons[0] if reasons else "insufficient_boundary_contact", round(max_z_all, 4), n_verified_tested, per_face)
    return ProbabilisticConstraintReport("UNCHANGED", "sufficient_evidence_unchanged", round(max_z_all, 4), n_verified_tested, per_face)


# ---------------------------------------------------------------------------
# Investigation C: Proper Scoring, Prior-Odds Platt, Beta, & Mondrian Conformal
# ---------------------------------------------------------------------------

def compute_log_loss(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-6) -> float:
    p = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    y = np.asarray(labels, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def compute_calibration_slope_intercept(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-5) -> Dict[str, float]:
    """Fit logistic recalibration logit(P(y=1|p)) = intercept + slope * logit(p).
    Ideal calibration: intercept == 0.0, slope == 1.0 (slope < 1 indicates overconfidence)."""
    p = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    y = np.asarray(labels, dtype=float)
    if len(p) < 4 or np.all(y == y[0]):
        return {"cal_intercept": 0.0, "cal_slope": 1.0}
    lp = np.log(p / (1.0 - p))
    X = np.column_stack([np.ones_like(lp), lp])

    def _nll(theta: np.ndarray) -> float:
        z = np.clip(X @ theta, -20.0, 20.0)
        q = 1.0 / (1.0 + np.exp(-z))
        return -float(np.mean(y * np.log(np.clip(q, 1e-9, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - q, 1e-9, 1.0)))) + 1e-4 * float(np.sum((theta - np.array([0.0, 1.0])) ** 2))

    res = minimize(_nll, np.array([0.0, 1.0], dtype=float), method="BFGS")
    return {"cal_intercept": round(float(res.x[0]), 4), "cal_slope": round(float(res.x[1]), 4)}


def brier_murphy_decomposition(probs: np.ndarray, labels: np.ndarray, n_bins: int = 5) -> Dict[str, float]:
    """Exact Murphy decomposition of Brier score: BS = Reliability - Resolution + Uncertainty."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    n = len(p)
    bs = float(np.mean((p - y) ** 2))
    y_bar = float(np.mean(y))
    unc = y_bar * (1.0 - y_bar)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rel = 0.0
    res = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            p_k = float(np.mean(p[m]))
            y_k = float(np.mean(y[m]))
            rel += (cnt / n) * ((p_k - y_k) ** 2)
            res += (cnt / n) * ((y_k - y_bar) ** 2)
    return {"brier": bs, "reliability": rel, "resolution": res, "uncertainty": unc}


def compute_debiased_ece_and_ci(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 5, n_boot: int = 2000, seed: int = 19801
) -> Dict[str, Any]:
    """Compute standard 5-bin ECE, debiased L2-ECE (Kumar et al. 2019), and bootstrap 95% CI."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    def _ece_once(pa: np.ndarray, ya: np.ndarray) -> Tuple[float, float]:
        n = len(pa)
        ece = 0.0
        l2_deb = 0.0
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            m = (pa >= lo) & (pa <= hi if b == n_bins - 1 else pa < hi)
            cnt = int(np.sum(m))
            if cnt > 0:
                mp = float(np.mean(pa[m]))
                my = float(np.mean(ya[m]))
                ece += (cnt / n) * abs(mp - my)
                var_term = (my * (1.0 - my) / max(cnt - 1, 1)) if cnt > 1 else 0.0
                l2_deb += (cnt / n) * max((mp - my) ** 2 - var_term, 0.0)
        return float(ece), math.sqrt(max(l2_deb, 0.0))

    ece_obs, debiased_obs = _ece_once(p, y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(p), size=(n_boot, len(p)))
    boot_eces = np.array([_ece_once(p[ii], y[ii])[0] for ii in idx], dtype=float)
    lo_ci, hi_ci = np.percentile(boot_eces, [2.5, 97.5])
    return {
        "ece": ece_obs,
        "debiased_ece": debiased_obs,
        "ece_ci95": [float(lo_ci), float(hi_ci)],
    }


class PriorOddsPlattCalibrator:
    """Low-DOF Platt calibrator fit on a dedicated calibration split with explicit prior-odds separation."""

    def __init__(self):
        self.w: np.ndarray = np.array([1.0, 0.0, 0.0], dtype=float)  # [w_z, w_logN, b]
        self.pi_cal: float = 0.5
        self.fitted: bool = False

    def fit(self, z_scores: np.ndarray, n_budgets: np.ndarray, labels: np.ndarray, l2_reg: float = 1e-2) -> "PriorOddsPlattCalibrator":
        z = np.asarray(z_scores, dtype=float)
        ln = np.log(np.maximum(np.asarray(n_budgets, dtype=float), 1.0) / 40.0)
        y = np.asarray(labels, dtype=float)
        self.pi_cal = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        X = np.column_stack([z, ln, np.ones_like(z)])

        def _obj(theta: np.ndarray) -> float:
            logits = np.clip(X @ theta, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            nll = -float(np.mean(y * np.log(np.clip(p, 1e-9, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-9, 1.0))))
            return nll + 0.5 * l2_reg * float(np.sum(theta[:2] ** 2))

        res = minimize(_obj, np.array([0.85, 0.0, -2.7], dtype=float), method="BFGS")
        self.w = np.asarray(res.x, dtype=float)
        self.fitted = True
        return self

    def predict_proba(self, z_scores: np.ndarray, n_budgets: np.ndarray, deploy_prior: Optional[float] = None) -> np.ndarray:
        z = np.asarray(z_scores, dtype=float)
        ln = np.log(np.maximum(np.asarray(n_budgets, dtype=float), 1.0) / 40.0)
        X = np.column_stack([z, ln, np.ones_like(z)])
        logits = X @ self.w
        if deploy_prior is not None:
            pi_d = float(np.clip(deploy_prior, 1e-4, 1.0 - 1e-4))
            logits = logits + math.log((pi_d / (1.0 - pi_d)) / (self.pi_cal / (1.0 - self.pi_cal)))
        logits = np.clip(logits, -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(-logits))


class BetaCalibrator:
    """3-parameter Beta calibration (Kull et al., 2017): logit(p_cal) = a*log(p) - b*log(1-p) + c."""

    def __init__(self):
        self.params: np.ndarray = np.array([1.0, 1.0, 0.0], dtype=float)
        self.pi_cal: float = 0.5
        self.fitted: bool = False

    def fit(self, raw_probs: np.ndarray, labels: np.ndarray, l2_reg: float = 1e-2) -> "BetaCalibrator":
        p = np.clip(np.asarray(raw_probs, dtype=float), 1e-5, 1.0 - 1e-5)
        y = np.asarray(labels, dtype=float)
        self.pi_cal = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        X = np.column_stack([np.log(p), -np.log(1.0 - p), np.ones_like(p)])

        def _obj(theta: np.ndarray) -> float:
            logits = np.clip(X @ theta, -20.0, 20.0)
            q = 1.0 / (1.0 + np.exp(-logits))
            nll = -float(np.mean(y * np.log(np.clip(q, 1e-9, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - q, 1e-9, 1.0))))
            return nll + 0.5 * l2_reg * float(np.sum((theta[:2] - 1.0) ** 2))

        res = minimize(_obj, np.array([1.0, 1.0, 0.0]), bounds=[(0.0, 10.0), (0.0, 10.0), (-10.0, 10.0)], method="L-BFGS-B")
        self.params = np.asarray(res.x, dtype=float)
        self.fitted = True
        return self

    def predict_proba(self, raw_probs: np.ndarray, deploy_prior: Optional[float] = None) -> np.ndarray:
        p = np.clip(np.asarray(raw_probs, dtype=float), 1e-5, 1.0 - 1e-5)
        X = np.column_stack([np.log(p), -np.log(1.0 - p), np.ones_like(p)])
        logits = X @ self.params
        if deploy_prior is not None:
            pi_d = float(np.clip(deploy_prior, 1e-4, 1.0 - 1e-4))
            logits = logits + math.log((pi_d / (1.0 - pi_d)) / (self.pi_cal / (1.0 - self.pi_cal)))
        logits = np.clip(logits, -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(-logits))


class SplitConformalBoundaryDetector:
    """Split-conformal p-value detector under H0 (boundary unchanged) fit strictly on calib_fit negatives."""

    def __init__(self):
        self.null_scores: np.ndarray = np.array([], dtype=float)

    def fit(self, null_z_scores: np.ndarray) -> "SplitConformalBoundaryDetector":
        self.null_scores = np.sort(np.asarray(null_z_scores, dtype=float))
        return self

    def p_value(self, z_score: float) -> float:
        n = len(self.null_scores)
        if n == 0:
            return 1.0
        n_ge = int(np.sum(self.null_scores >= float(z_score)))
        return float((n_ge + 1) / (n + 1))


class MondrianConformalBoundaryDetector:
    """Mondrian conditional split-conformal detector stratified by repr_shift in {False, True}."""

    def __init__(self):
        self.strata: Dict[bool, SplitConformalBoundaryDetector] = {
            False: SplitConformalBoundaryDetector(),
            True: SplitConformalBoundaryDetector(),
        }

    def fit(self, null_z_scores: np.ndarray, repr_shifts: np.ndarray) -> "MondrianConformalBoundaryDetector":
        z = np.asarray(null_z_scores, dtype=float)
        rs = np.asarray(repr_shifts, dtype=bool)
        for flag in (False, True):
            self.strata[flag].fit(z[rs == flag])
        return self

    def p_value(self, z_score: float, repr_shift: bool) -> float:
        return self.strata[bool(repr_shift)].p_value(z_score)


# ---------------------------------------------------------------------------
# Investigation D: 5-Category Diagnostic Framework & Clip-Aware Compatibility
# ---------------------------------------------------------------------------

@dataclass
class FiveCategoryDiagnosticReport:
    primary_category: str            # GENUINE_INCOMPATIBILITY | INSUFFICIENT_EVIDENCE | GEOMETRIC_BOUNDARY_UNCERTAINTY | DYNAMICS_UNCERTAINTY | SUSPECTED_MISSPECIFICATION | COMPATIBLE_VERIFIED
    boundary_status: str             # CHANGED | UNCHANGED | INSUFFICIENT_EVIDENCE
    boundary_reason: str
    f_compat: float
    max_z_stat: float
    suspected_misspecification: bool
    interior_gof_d2: float           # Median interior Mahalanobis D^2/K
    mean_sigma_dynamics_pos: float   # Mean alignment/dynamics position std
    mean_sigma_geometric: float      # Mean box orientation/boundary std
    compat_report: ProbabilisticCompatibilityReport
    constraint_report: ProbabilisticConstraintReport
    categories_flagged: List[str] = field(default_factory=list)


def evaluate_clip_aware_compatibility(
    src_dyn: BayesianDynamicsEngram,
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Z_next: np.ndarray,
    Q_hat: np.ndarray,
    c_hat: np.ndarray,
    repr_shift: bool,
    interior_resp: np.ndarray,
    shared_align: SharedSourceAlignmentReport,
    alpha_chi2: float = 1e-3,
    min_compat_frac: float = 0.50,
    min_action_samples: int = 3,
    min_interior_weight: float = 0.35,
    max_cond: float = 1e8,
    enable_support_guard: bool = False,
    adaptive_misspec_guard: bool = False,
    max_support_excursion: float = 2.0,
    max_epistemic_ratio: float = 2.5,
) -> Tuple[ProbabilisticCompatibilityReport, float, bool]:
    """EM interior-responsibility-filtered compatibility gate decoupling wall-clipped
    transitions from dynamics incompatibility while preserving strict C7 rejection.

    Opt-in Stage 2.1 safeguards (default False to preserve Stage 2 exact behavior):
      - enable_support_guard:   Safeguard D — rejects out-of-support epistemic covariance
                                inflation (rho_sup > max_support_excursion or
                                tr(C_pred)/tr(Sigma_eps) > max_epistemic_ratio).
      - adaptive_misspec_guard: Statistically calibrated chi2 upper-tail goodness-of-fit
                                misspecification detector on interior residuals.

    Returns:
        compat_report:      ProbabilisticCompatibilityReport
        interior_gof_d2:    Median interior D^2/K across compatible interior transitions
        suspected_misspec:  True if misspecification detected (diagnostic flag)
    """
    Z_arr = np.asarray(Z_t, dtype=float)
    A_arr = np.asarray(A_t, dtype=int).reshape(-1)
    Zn_arr = np.asarray(Z_next, dtype=float)
    r_int = np.asarray(interior_resp, dtype=float).reshape(-1)
    N, K = Z_arr.shape
    A = src_dyn.n_actions
    align_rep = shared_align.alignment_report

    dyn_tgt = (
        CaspianWorldModel._transform_dynamics_candidate(src_dyn, Q_hat, c_hat)
        if repr_shift else engram_to_dyn_dict(src_dyn)
    )
    C_pred, max_c_pred, valid_pred = compute_predictive_covariance(dyn_tgt, Z_arr, A_arr, max_cond=max_cond)
    if (not valid_pred) or (repr_shift and (not align_rep.offset_identifiable or not align_rep.rotation_identifiable)):
        rep = ProbabilisticCompatibilityReport(
            compatible=False, status="INSUFFICIENT_EVIDENCE",
            reason=("ill_conditioned_covariance" if not valid_pred else align_rep.reason),
            f_compat_prob=0.0, per_action_d2_per_dim=[float("nan")] * A,
            per_action_chi2_sf=[float("nan")] * A, per_action_compatible=[False] * A,
            max_cov_cond=max_c_pred, all_cov_valid=False, alignment_uncertainty=align_rep,
        )
        return rep, float("inf"), False

    # Opt-in Stage 2.1 Safeguard D: scale-invariant support-domain & epistemic-dominance gate
    if enable_support_guard and repr_shift:
        z_src_aligned = (Z_arr - np.asarray(c_hat, dtype=float).reshape(1, K)) @ np.asarray(Q_hat, dtype=float).T
        z_box = z_src_aligned @ np.asarray(src_dyn.U_box, dtype=float)
        cen = 0.5 * (np.asarray(src_dyn.z_min, dtype=float) + np.asarray(src_dyn.z_max, dtype=float))
        hw = np.maximum(0.5 * (np.asarray(src_dyn.z_max, dtype=float) - np.asarray(src_dyn.z_min, dtype=float)), 1e-6)
        rho_sup = float(np.median(np.max(np.abs(z_box - cen.reshape(1, K)) / hw.reshape(1, K), axis=1)))
        sig_cov_t = np.asarray(dyn_tgt["sigma_cov_trans"], dtype=float)
        tr_pred = float(np.mean([np.trace(C_pred[i]) for i in range(N)]))
        tr_eps = float(np.mean([np.trace(sig_cov_t[int(A_arr[i])]) for i in range(N)]))
        rho_epi = tr_pred / max(tr_eps, 1e-12)
        if rho_sup > max_support_excursion or rho_epi > max_epistemic_ratio:
            rep = ProbabilisticCompatibilityReport(
                compatible=False, status="INCOMPATIBLE",
                reason="out_of_support_epistemic_extrapolation",
                f_compat_prob=0.0, per_action_d2_per_dim=[float("inf")] * A,
                per_action_chi2_sf=[0.0] * A, per_action_compatible=[False] * A,
                max_cov_cond=round(max_c_pred, 3), all_cov_valid=True,
                alignment_uncertainty=align_rep,
            )
            return rep, float("inf"), True

    C_eff = C_pred + align_rep.sigma_align_dyn
    Psi = np.hstack([np.ones((N, 1), dtype=float), Z_arr])
    theta_t = dyn_tgt["theta_trans"]
    crit_per_dim = float(chi2.ppf(1.0 - alpha_chi2, df=K) / K)

    # Guard against degenerate responsibilities (non-isomorphic C7/C7b/U3 worlds)
    if float(np.sum(r_int)) < float(K + 2):
        rep = ProbabilisticCompatibilityReport(
            compatible=False, status="INCOMPATIBLE", reason="degenerate_responsibilities",
            f_compat_prob=0.0, per_action_d2_per_dim=[float("inf")] * A,
            per_action_chi2_sf=[0.0] * A, per_action_compatible=[False] * A,
            max_cov_cond=max_c_pred, all_cov_valid=True, alignment_uncertainty=align_rep,
        )
        return rep, float("inf"), False

    act_d2: List[float] = []
    act_sf: List[float] = []
    act_ok: List[bool] = []
    int_d2_pool: List[float] = []
    max_c_all = max_c_pred
    n_tested = 0

    for a in range(A):
        ia = np.where(A_arr == a)[0]
        if len(ia) < min_action_samples:
            act_d2.append(float("nan"))
            act_sf.append(float("nan"))
            act_ok.append(False)
            continue
        res_a = Zn_arr[ia] - (Z_arr[ia] + Psi[ia] @ theta_t[a])
        _, d2_dim, _, mc_a, ok_a = cholesky_mahalanobis_sq(res_a, C_eff[ia], max_cond=max_cond, raise_on_invalid=False)
        max_c_all = max(max_c_all, mc_a)
        if not ok_a:
            act_d2.append(float("nan"))
            act_sf.append(float("nan"))
            act_ok.append(False)
            continue

        # Filter to interior-responsibility transitions ONLY if at least 2 interior points exist for action a
        # (non-isomorphic actions have r_int ~ 0 everywhere, so they fall back to all points and are rejected!)
        ra = r_int[ia]
        int_m = ra >= min_interior_weight
        if int(np.sum(int_m)) >= 2:
            stat_d2 = float(np.percentile(d2_dim[int_m], 35.0))
        else:
            stat_d2 = float(np.percentile(d2_dim, 35.0))
        stat_sf = float(chi2.sf(stat_d2 * K, df=K))
        is_ok = bool(stat_d2 <= crit_per_dim)
        act_d2.append(round(stat_d2, 5))
        act_sf.append(round(stat_sf, 6))
        act_ok.append(is_ok)
        if is_ok and int(np.sum(int_m)) >= 2:
            int_d2_pool.extend([float(v) for v in d2_dim[int_m]])
        if a > 0:
            n_tested += 1

    f_compat = float(sum(1 for a in range(1, A) if act_ok[a]) / max(A - 1, 1)) if n_tested >= 2 else 0.0
    is_compat = bool(n_tested >= 2 and f_compat >= min_compat_frac)
    gof_d2 = float(np.median(int_d2_pool)) if int_d2_pool else float("inf")
    if adaptive_misspec_guard and int_d2_pool:
        m0 = float(chi2.ppf(0.5, df=K) / K)
        f_m0 = max(float(K * chi2.pdf(m0 * K, df=K)), 1e-6)
        se_med = 1.0 / (2.0 * f_m0 * math.sqrt(max(len(int_d2_pool), 1)))
        med_crit = max(1.35, m0 + 4.0 * se_med)
        suspected_misspec = bool(is_compat and np.isfinite(gof_d2) and gof_d2 > med_crit)
    else:
        suspected_misspec = bool(is_compat and np.isfinite(gof_d2) and gof_d2 > 2.2)

    rep = ProbabilisticCompatibilityReport(
        compatible=is_compat,
        status=("COMPATIBLE" if is_compat else ("INSUFFICIENT_EVIDENCE" if n_tested < 2 else "INCOMPATIBLE")),
        reason=("compatible_dynamics" if is_compat else ("insufficient_action_coverage" if n_tested < 2 else "non_isomorphic_dynamics")),
        f_compat_prob=round(f_compat, 4),
        per_action_d2_per_dim=act_d2,
        per_action_chi2_sf=act_sf,
        per_action_compatible=act_ok,
        max_cov_cond=round(max_c_all, 3),
        all_cov_valid=True,
        alignment_uncertainty=align_rep,
    )
    return rep, gof_d2, suspected_misspec


def classify_five_categories(
    compat_rep: ProbabilisticCompatibilityReport,
    constraint_rep: ProbabilisticConstraintReport,
    box_unc: Optional[BoxOrientationUncertaintyReport],
    interior_gof_d2: float,
    suspected_misspec: bool,
) -> FiveCategoryDiagnosticReport:
    """Assemble explicit 5-category uncertainty diagnostic report."""
    sig_dyn = compat_rep.alignment_uncertainty.sigma_pos_box_diag
    mean_sig_dyn = float(np.mean(sig_dyn)) if np.all(np.isfinite(sig_dyn)) else float("inf")
    mean_sig_geo = (
        float(np.mean(box_unc.sigma_geo_face))
        if (box_unc is not None and box_unc.valid and np.all(np.isfinite(box_unc.sigma_geo_face)))
        else 0.0
    )

    flagged: List[str] = []
    if not compat_rep.compatible and compat_rep.status == "INCOMPATIBLE":
        flagged.append("GENUINE_INCOMPATIBILITY")
    if constraint_rep.decision == "INSUFFICIENT_EVIDENCE" and compat_rep.status != "INCOMPATIBLE":
        flagged.append("INSUFFICIENT_EVIDENCE")
    if mean_sig_geo > 0.05:
        flagged.append("GEOMETRIC_BOUNDARY_UNCERTAINTY")
    if mean_sig_dyn > 0.12 or not np.isfinite(mean_sig_dyn):
        flagged.append("DYNAMICS_UNCERTAINTY")
    if suspected_misspec:
        flagged.append("SUSPECTED_MISSPECIFICATION")

    if "GENUINE_INCOMPATIBILITY" in flagged:
        primary = "GENUINE_INCOMPATIBILITY"
    elif "SUSPECTED_MISSPECIFICATION" in flagged:
        primary = "SUSPECTED_MISSPECIFICATION"
    elif "INSUFFICIENT_EVIDENCE" in flagged:
        primary = "INSUFFICIENT_EVIDENCE"
    elif "DYNAMICS_UNCERTAINTY" in flagged:
        primary = "DYNAMICS_UNCERTAINTY"
    elif "GEOMETRIC_BOUNDARY_UNCERTAINTY" in flagged:
        primary = "GEOMETRIC_BOUNDARY_UNCERTAINTY"
    else:
        primary = "COMPATIBLE_VERIFIED"

    return FiveCategoryDiagnosticReport(
        primary_category=primary,
        boundary_status=constraint_rep.decision,
        boundary_reason=constraint_rep.reason,
        f_compat=compat_rep.f_compat_prob,
        max_z_stat=constraint_rep.max_z_stat,
        suspected_misspecification=suspected_misspec,
        interior_gof_d2=(round(interior_gof_d2, 4) if np.isfinite(interior_gof_d2) else float("inf")),
        mean_sigma_dynamics_pos=(round(mean_sig_dyn, 5) if np.isfinite(mean_sig_dyn) else float("inf")),
        mean_sigma_geometric=round(mean_sig_geo, 5),
        compat_report=compat_rep,
        constraint_report=constraint_rep,
        categories_flagged=flagged,
    )
