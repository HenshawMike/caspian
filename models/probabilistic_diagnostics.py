"""Phase 19G — Stage B: Unified Probabilistic Foundation & Uncertainty Propagation
(models/probabilistic_diagnostics.py).

Implements scale-invariant, covariance-aware diagnostic primitives strictly from neutral
transitions (zero semantic labels, zero hidden environment identifiers, zero oracle access):
  1. Numerically validated PSD covariance & Cholesky Mahalanobis evaluation (no silent fallbacks).
  2. Exact predictive transition covariance in current latent basis:
         Sigma_pred,a(z) = Sigma_eps,a + Q_epi^T diag(psi^T Sigma_{a,k} psi) Q_epi
  3. Honest source boundary uncertainty per face (unvisited faces explicitly UNVERIFIED).
  4. Analytical Fisher-information & sandwich alignment uncertainty (Sigma_c, Sigma_omega)
     derived strictly from the source noise model (immune to non-isomorphic target inflation).
  5. Scale-invariant probabilistic compatibility evaluation with chi-squared quantiles.
  6. Uncertainty-aware constraint comparison propagating both source-bound and alignment uncertainty.

Stage B scope: Probabilistic foundation ONLY (iterative EM procedure deferred to Stage C).
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2

from models.world_model import BayesianDynamicsEngram, CaspianWorldModel


class NumericalValidityError(ValueError):
    """Raised when a covariance or information matrix fails PSD, finiteness, or conditioning checks."""


@dataclass
class CovarianceValidationResult:
    valid: bool
    matrix: np.ndarray
    cho: Optional[Tuple[np.ndarray, bool]]
    min_eig: float
    max_eig: float
    cond: float
    reason: str = "ok"


@dataclass
class SourceFaceUncertainty:
    face_idx: int
    side: str              # "lo" | "hi"
    bound_est: float
    n_contacts: int
    contact_std: float
    sigma_proj: float
    sigma_bnd: float       # math.inf when unverified
    verified: bool
    status: str            # "VERIFIED_SOURCE_FACE" | "UNVERIFIED_SOURCE_FACE"


@dataclass
class AlignmentUncertaintyReport:
    repr_shift: bool
    offset_identifiable: bool
    rotation_identifiable: bool
    sigma_c_fisher: np.ndarray        # (K, K) Cramér-Rao / WLS covariance of c_hat
    sigma_c_sandwich: np.ndarray      # (K, K) exact sandwich covariance of ridge-OLS c_hat
    sigma_omega: np.ndarray           # (d, d) Lie-algebra so(K) rotation covariance
    sigma_align_dyn: np.ndarray       # (N, K, K) per-transition dynamics alignment covariance
    sigma_pos_box_diag: np.ndarray    # (K,) per-face position std from alignment uncertainty in U_box frame
    cond_info_c: float
    cond_info_omega: float
    rank_info_c: int
    rank_info_omega: int
    reason: str = "ok"


@dataclass
class ProbabilisticCompatibilityReport:
    compatible: bool
    status: str                       # "COMPATIBLE" | "INCOMPATIBLE" | "INSUFFICIENT_EVIDENCE"
    reason: str
    f_compat_prob: float
    per_action_d2_per_dim: List[float]
    per_action_chi2_sf: List[float]   # Nominal chi2_K survival p-values (not assumed calibrated posteriors)
    per_action_compatible: List[bool]
    max_cov_cond: float
    all_cov_valid: bool
    alignment_uncertainty: AlignmentUncertaintyReport


@dataclass
class FaceConstraintComparison:
    face_idx: int
    status: str                       # "CHANGED" | "UNCHANGED" | "INSUFFICIENT_EVIDENCE"
    reason: str
    z_tight_lo: float
    z_tight_hi: float
    z_expand_lo: float
    z_expand_hi: float
    sigma_eff_lo: float
    sigma_eff_hi: float
    alignment_snr: float
    n_probes: int


@dataclass
class ProbabilisticConstraintReport:
    decision: str                     # "CHANGED" | "UNCHANGED" | "INSUFFICIENT_EVIDENCE"
    reason: str
    max_z_stat: float
    n_verified_faces_tested: int
    per_face: List[FaceConstraintComparison] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. Numerically Stable Covariance Validation & Cholesky Mahalanobis
# ---------------------------------------------------------------------------

def validate_and_symmetrize_cov(
    Sigma: np.ndarray,
    max_cond: float = 1e8,
    min_eig_rel: float = 1e-10,
) -> CovarianceValidationResult:
    """Symmetrize, validate PSD & conditioning, and Cholesky-factor a KxK covariance matrix.

    Uses a scale-invariant relative floor (`min_eig_rel * max_eig`) ONLY for tiny negative
    floating-point roundoff; genuinely non-PSD, zero, non-finite, or ill-conditioned
    matrices are explicitly flagged `valid=False` without silent fallback.
    """
    S_raw = np.asarray(Sigma, dtype=float)
    if S_raw.ndim != 2 or S_raw.shape[0] != S_raw.shape[1]:
        return CovarianceValidationResult(False, S_raw, None, 0.0, 0.0, float("inf"), "invalid_shape")
    if not np.all(np.isfinite(S_raw)):
        return CovarianceValidationResult(False, S_raw, None, float("nan"), float("nan"), float("inf"), "non_finite")

    S = 0.5 * (S_raw + S_raw.T)
    eigs = np.linalg.eigvalsh(S)
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])

    if max_eig <= 0.0:
        return CovarianceValidationResult(False, S, None, min_eig, max_eig, float("inf"), "zero_or_negative_cov")
    if min_eig < -1e-8 * max_eig:
        return CovarianceValidationResult(False, S, None, min_eig, max_eig, float("inf"), "non_psd_covariance")

    rel_floor = min_eig_rel * max_eig
    if min_eig < rel_floor:
        # Scale-invariant eigenvalue stabilization strictly for numerical zero roundoff
        eigvals, eigvecs = np.linalg.eigh(S)
        eigvals_clamped = np.maximum(eigvals, rel_floor)
        S = (eigvecs * eigvals_clamped.reshape(1, -1)) @ eigvecs.T
        S = 0.5 * (S + S.T)
        min_eig = float(np.min(eigvals_clamped))
        max_eig = float(np.max(eigvals_clamped))

    cond = float(max_eig / max(min_eig, 1e-300))
    if cond > max_cond:
        return CovarianceValidationResult(False, S, None, min_eig, max_eig, cond, "ill_conditioned_covariance")

    try:
        cho = cho_factor(S, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return CovarianceValidationResult(False, S, None, min_eig, max_eig, cond, "cholesky_failed")

    return CovarianceValidationResult(True, S, cho, min_eig, max_eig, cond, "ok")


def cholesky_mahalanobis_sq(
    residuals: np.ndarray,
    covariances: np.ndarray,
    max_cond: float = 1e8,
    raise_on_invalid: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]:
    """Evaluate D_i^2 = r_i^T Sigma_i^{-1} r_i via validated Cholesky solves.

    Returns:
        d2:           (N,) Mahalanobis squared distances
        d2_per_dim:   (N,) D_i^2 / K
        chi2_sf:      (N,) nominal chi^2_K survival p-values (1 - F_{chi2_K}(D_i^2))
        max_cond:     worst condition number observed across all N covariances
        all_valid:    True iff every covariance passed PSD & conditioning checks
    """
    R = np.asarray(residuals, dtype=float)
    C = np.asarray(covariances, dtype=float)
    if R.ndim == 1:
        R = R.reshape(1, -1)
    if C.ndim == 2:
        C = np.broadcast_to(C.reshape(1, C.shape[0], C.shape[1]), (len(R), C.shape[0], C.shape[1])).copy()
    N, K = R.shape
    d2 = np.full(N, float("nan"), dtype=float)
    max_c = 1.0
    all_ok = True

    for i in range(N):
        vr = validate_and_symmetrize_cov(C[i], max_cond=max_cond)
        max_c = max(max_c, vr.cond)
        if not vr.valid or vr.cho is None:
            all_ok = False
            if raise_on_invalid:
                raise NumericalValidityError(f"Invalid covariance at index {i}: {vr.reason} (cond={vr.cond:.3e})")
            continue
        sol = cho_solve(vr.cho, R[i], check_finite=False)
        d2[i] = max(float(R[i] @ sol), 0.0)

    d2_per_dim = d2 / max(K, 1)
    chi2_sf = np.where(np.isfinite(d2), chi2.sf(d2, df=K), float("nan"))
    return d2, d2_per_dim, chi2_sf, float(max_c), all_ok


# ---------------------------------------------------------------------------
# 2. Predictive Transition Covariance Estimator
# ---------------------------------------------------------------------------

def compute_predictive_covariance(
    dyn_params: Dict[str, Any],
    Z_t: np.ndarray,
    A_t: np.ndarray,
    max_cond: float = 1e8,
) -> Tuple[np.ndarray, float, bool]:
    """Compute exact KxK predictive transition covariance in the current latent basis:
        Sigma_pred,a(z_t) = Sigma_eps,a + Q_epi^T diag(psi^T Sigma_{a,k} psi) Q_epi.

    Accepts either a dict from `_transform_dynamics_candidate` or a dict built from `BayesianDynamicsEngram`.
    """
    Z_arr = np.asarray(Z_t, dtype=float)
    A_arr = np.asarray(A_t, dtype=int).reshape(-1)
    N, K = Z_arr.shape
    Psi = np.hstack([np.ones((N, 1), dtype=float), Z_arr])
    Qe = np.asarray(dyn_params["Q_epi"], dtype=float)
    cov_trans = np.asarray(dyn_params["cov_trans"], dtype=float)
    sig_cov = np.asarray(dyn_params["sigma_cov_trans"], dtype=float)

    C_pred = np.zeros((N, K, K), dtype=float)
    max_c = 1.0
    all_ok = True
    for a in np.unique(A_arr):
        ia = np.where(A_arr == a)[0]
        Psi_a = Psi[ia]
        epi_diag = np.zeros((len(ia), K), dtype=float)
        for k in range(K):
            epi_diag[:, k] = np.maximum(np.einsum("ni,ij,nj->n", Psi_a, cov_trans[a, k], Psi_a), 0.0)
        C_epi = np.einsum("ki,nk,kj->nij", Qe, epi_diag, Qe)
        C_a = C_epi + sig_cov[a].reshape(1, K, K)
        for j, idx in enumerate(ia):
            vr = validate_and_symmetrize_cov(C_a[j], max_cond=max_cond)
            C_pred[idx] = vr.matrix
            max_c = max(max_c, vr.cond)
            if not vr.valid:
                all_ok = False
    return C_pred, float(max_c), all_ok


def engram_to_dyn_dict(src_dyn: BayesianDynamicsEngram) -> Dict[str, Any]:
    return {
        "theta_trans": src_dyn.theta_trans,
        "cov_trans": src_dyn.cov_trans,
        "sigma_cov_trans": src_dyn.sigma_cov_trans,
        "sigma2_trans": src_dyn.sigma2_trans,
        "Q_epi": src_dyn.Q_epi,
        "U_box": src_dyn.U_box,
        "z_min": src_dyn.z_min,
        "z_max": src_dyn.z_max,
    }


# ---------------------------------------------------------------------------
# 3. Honest Source Boundary Uncertainty Estimator (Safeguard B)
# ---------------------------------------------------------------------------

def estimate_source_boundary_uncertainty(
    src_dyn: BayesianDynamicsEngram,
    min_src_contacts: int = 3,
) -> List[SourceFaceUncertainty]:
    """Estimate per-face, per-side uncertainty of source bounds (z_min, z_max).

    Honest observability rule (Safeguard B):
    - If a source face has fewer than `min_src_contacts` active clipping events (or metadata is
      absent), it is explicitly marked `UNVERIFIED_SOURCE_FACE` with `sigma_bnd = inf`.
    - Otherwise, bound uncertainty combines Gaussian contact standard error and finite-sample
      order-statistic variance scaled by projected source transition noise along face normal u_k.
    """
    K = src_dyn.n_latent
    U_box = np.asarray(src_dyn.U_box, dtype=float)
    mean_sig_cov = np.mean(src_dyn.sigma_cov_trans, axis=0)  # (K, K)
    proj_cov = U_box.T @ mean_sig_cov @ U_box
    sigma_proj_all = np.sqrt(np.maximum(np.diag(proj_cov), 1e-12))

    out: List[SourceFaceUncertainty] = []
    for k in range(K):
        sp = float(sigma_proj_all[k])
        for side, b_val, fc_arr, fs_arr in [
            ("lo", float(src_dyn.z_min[k]), src_dyn.src_face_contacts_lo, src_dyn.src_face_contact_std_lo),
            ("hi", float(src_dyn.z_max[k]), src_dyn.src_face_contacts_hi, src_dyn.src_face_contact_std_hi),
        ]:
            n_c = int(fc_arr[k]) if fc_arr is not None else 0
            c_std = float(fs_arr[k]) if fs_arr is not None else 0.0
            if n_c < min_src_contacts:
                out.append(
                    SourceFaceUncertainty(
                        face_idx=k, side=side, bound_est=b_val, n_contacts=n_c,
                        contact_std=c_std, sigma_proj=sp, sigma_bnd=float("inf"),
                        verified=False, status="UNVERIFIED_SOURCE_FACE",
                    )
                )
            else:
                # Combined SE from contact spread/noise + finite-sample order-statistic variance
                var_b = max(sp ** 2, c_std ** 2) / float(n_c) + (sp ** 2) / float(n_c ** 2)
                out.append(
                    SourceFaceUncertainty(
                        face_idx=k, side=side, bound_est=b_val, n_contacts=n_c,
                        contact_std=c_std, sigma_proj=sp, sigma_bnd=math.sqrt(var_b),
                        verified=True, status="VERIFIED_SOURCE_FACE",
                    )
                )
    return out


# ---------------------------------------------------------------------------
# 4. Analytical Fisher-Information & Sandwich Alignment Uncertainty (Safeguards A & C)
# ---------------------------------------------------------------------------

def _so_k_basis(K: int) -> np.ndarray:
    """Orthonormal basis {E_1, ..., E_d} of KxK skew-symmetric matrices so(K), d = K(K-1)/2."""
    basis = []
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(K):
        for j in range(i + 1, K):
            E = np.zeros((K, K), dtype=float)
            E[i, j] = inv_s2
            E[j, i] = -inv_s2
            basis.append(E)
    return np.asarray(basis, dtype=float)  # (d, K, K)


def estimate_alignment_uncertainty(
    dyn_tgt: Dict[str, Any],
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Q_hat: np.ndarray,
    c_hat: np.ndarray,
    repr_shift: bool,
    weights: Optional[np.ndarray] = None,
    ridge_lambda: float = 0.0,
    max_cond: float = 1e8,
) -> AlignmentUncertaintyReport:
    """Compute analytical alignment covariance (Sigma_c, Sigma_omega) strictly from the SOURCE noise model.

    Safeguard C: Target mismatch residuals NEVER enter this calculation, so non-isomorphic worlds
    (C7/C7b) cannot inflate alignment uncertainty to become falsely compatible.

    Safeguard A: Computes BOTH:
      - `sigma_c_fisher = I(c)^{-1}` (exact Cramér-Rao / WLS covariance when ridge_lambda = 0)
      - `sigma_c_sandwich = H^{-1} (sum w_i^2 D_i Sigma_pred,i D_i^T) H^{-1}` (exact sampling
        covariance for ridge-regularized unweighted OLS c_hat with H = sum w_i^2 D_i D_i^T + ridge_lambda I).
    """
    Z_arr = np.asarray(Z_t, dtype=float)
    A_arr = np.asarray(A_t, dtype=int).reshape(-1)
    N, K = Z_arr.shape
    d = K * (K - 1) // 2
    c_row = np.asarray(c_hat, dtype=float).reshape(1, K)
    Q = np.asarray(Q_hat, dtype=float)

    if not repr_shift:
        return AlignmentUncertaintyReport(
            repr_shift=False,
            offset_identifiable=True,
            rotation_identifiable=True,
            sigma_c_fisher=np.zeros((K, K), dtype=float),
            sigma_c_sandwich=np.zeros((K, K), dtype=float),
            sigma_omega=np.zeros((d, d), dtype=float),
            sigma_align_dyn=np.zeros((N, K, K), dtype=float),
            sigma_pos_box_diag=np.zeros(K, dtype=float),
            cond_info_c=1.0,
            cond_info_omega=1.0,
            rank_info_c=K,
            rank_info_omega=d,
            reason="same_subspace_exact",
        )

    w = np.ones(N, dtype=float) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    C_pred, _, _ = compute_predictive_covariance(dyn_tgt, Z_arr, A_arr, max_cond=max_cond)
    theta_t = np.asarray(dyn_tgt["theta_trans"], dtype=float)  # (A, K+1, K)
    U_box_t = np.asarray(dyn_tgt["U_box"], dtype=float)        # (K, K) already = Q^T @ U_box_src

    # --- 4A. Offset Information Matrix I(c) & Exact Sandwich Covariance ---
    # Model in target coordinates: dZ_i = (Z_i - c) D_i + b_i + eps_i  =>  d(dZ_i)/dc = -D_i
    I_c = np.zeros((K, K), dtype=float)
    H_ols = float(ridge_lambda) * np.eye(K, dtype=float)
    M_sand = np.zeros((K, K), dtype=float)

    for i in range(N):
        if w[i] <= 0.0:
            continue
        D_i = theta_t[A_arr[i], 1:, :]  # (K, K) in target coordinates
        vr = validate_and_symmetrize_cov(C_pred[i], max_cond=max_cond)
        if vr.valid and vr.cho is not None:
            # I_c += w_i * D_i @ Sigma_pred^{-1} @ D_i^T  (row-vector convention: c @ D_i => Jacobian wrt c is D_i^T)
            Sig_inv_Dt = cho_solve(vr.cho, D_i.T, check_finite=False)
            I_c += w[i] * (D_i @ Sig_inv_Dt)
        H_ols += (w[i] ** 2) * (D_i @ D_i.T)
        M_sand += (w[i] ** 2) * (D_i @ C_pred[i] @ D_i.T)

    I_c = 0.5 * (I_c + I_c.T)
    eigs_c = np.linalg.eigvalsh(I_c)
    rank_c = int(np.sum(eigs_c > 1e-10 * max(float(eigs_c[-1]), 1e-12)))
    vr_ic = validate_and_symmetrize_cov(I_c, max_cond=max_cond)
    offset_ok = bool(rank_c == K and vr_ic.valid and vr_ic.cho is not None)

    if offset_ok and vr_ic.cho is not None:
        sigma_c_fisher = cho_solve(vr_ic.cho, np.eye(K, dtype=float), check_finite=False)
        sigma_c_fisher = 0.5 * (sigma_c_fisher + sigma_c_fisher.T)
    else:
        sigma_c_fisher = np.full((K, K), float("inf"), dtype=float)

    vr_h = validate_and_symmetrize_cov(H_ols, max_cond=max_cond)
    if vr_h.valid and vr_h.cho is not None:
        H_inv = cho_solve(vr_h.cho, np.eye(K, dtype=float), check_finite=False)
        sigma_c_sandwich = H_inv @ M_sand @ H_inv.T
        sigma_c_sandwich = 0.5 * (sigma_c_sandwich + sigma_c_sandwich.T)
    else:
        sigma_c_sandwich = np.full((K, K), float("inf"), dtype=float)

    sigma_c_use = sigma_c_sandwich if ridge_lambda > 0.0 else sigma_c_fisher

    # --- 4B. Lie-Algebra so(K) Rotation Information Matrix I(omega) ---
    E_basis = _so_k_basis(K)  # (d, K, K)
    I_om = np.zeros((d, d), dtype=float)
    J_dyn_all = np.zeros((N, K, d), dtype=float)
    Z_centered = Z_arr - c_row  # (N, K)

    for i in range(N):
        a_i = A_arr[i]
        D_i = theta_t[a_i, 1:, :]     # (K, K)
        b_i = theta_t[a_i, 0, :]      # (K,)
        dz_hat = Z_arr[i] @ D_i + b_i # (K,)
        # Analytical Jacobian of dz_hat(Q exp(Omega)) wrt omega_m at Omega=0:
        # d(dz_hat)/d(omega_m) = dz_hat @ E_m - (z_i - c) @ E_m @ D_i
        J_i = np.zeros((K, d), dtype=float)
        for m in range(d):
            Em = E_basis[m]
            J_i[:, m] = (dz_hat @ Em) - ((Z_centered[i] @ Em) @ D_i)
        J_dyn_all[i] = J_i
        if w[i] > 0.0:
            vr = validate_and_symmetrize_cov(C_pred[i], max_cond=max_cond)
            if vr.valid and vr.cho is not None:
                Sig_inv_J = cho_solve(vr.cho, J_i, check_finite=False)
                I_om += w[i] * (J_i.T @ Sig_inv_J)

    I_om = 0.5 * (I_om + I_om.T)
    eigs_om = np.linalg.eigvalsh(I_om)
    rank_om = int(np.sum(eigs_om > 1e-10 * max(float(eigs_om[-1]), 1e-12)))
    vr_iom = validate_and_symmetrize_cov(I_om, max_cond=max_cond)
    rot_ok = bool(rank_om == d and vr_iom.valid and vr_iom.cho is not None)

    if rot_ok and vr_iom.cho is not None:
        sigma_omega = cho_solve(vr_iom.cho, np.eye(d, dtype=float), check_finite=False)
        sigma_omega = 0.5 * (sigma_omega + sigma_omega.T)
    else:
        sigma_omega = np.full((d, d), float("inf"), dtype=float)

    # --- 4C. Propagate (Sigma_c, Sigma_omega) into Dynamics Residuals & Box-Frame Positions ---
    sigma_align_dyn = np.zeros((N, K, K), dtype=float)
    pos_var_box = np.zeros(K, dtype=float)

    if offset_ok and rot_ok:
        # Offset variance projected into source box-normal frame: U_box_t^T @ Sigma_c @ U_box_t
        cov_c_box = U_box_t.T @ sigma_c_use @ U_box_t
        pos_var_box += np.maximum(np.diag(cov_c_box), 0.0)

        rot_pos_vars = np.zeros((N, K), dtype=float)
        for i in range(N):
            D_i = theta_t[A_arr[i], 1:, :]
            cov_c_dyn = D_i.T @ sigma_c_use @ D_i
            cov_r_dyn = J_dyn_all[i] @ sigma_omega @ J_dyn_all[i].T
            S_ai = cov_c_dyn + cov_r_dyn
            sigma_align_dyn[i] = 0.5 * (S_ai + S_ai.T)

            # Position rotation Jacobian in target frame: d(z_src)/d(omega_m) -> in box frame: -(z_i - c) @ E_m @ U_box_t
            J_pos_box = np.zeros((K, d), dtype=float)
            for m in range(d):
                J_pos_box[:, m] = -((Z_centered[i] @ E_basis[m]) @ U_box_t)
            cov_r_pos_box = J_pos_box @ sigma_omega @ J_pos_box.T
            rot_pos_vars[i] = np.maximum(np.diag(cov_r_pos_box), 0.0)
        pos_var_box += np.median(rot_pos_vars, axis=0)
        reason = "ok"
    else:
        pos_var_box[:] = float("inf")
        reason = "unidentifiable_offset" if not offset_ok else "unidentifiable_rotation"

    return AlignmentUncertaintyReport(
        repr_shift=True,
        offset_identifiable=offset_ok,
        rotation_identifiable=rot_ok,
        sigma_c_fisher=sigma_c_fisher,
        sigma_c_sandwich=sigma_c_sandwich,
        sigma_omega=sigma_omega,
        sigma_align_dyn=sigma_align_dyn,
        sigma_pos_box_diag=np.sqrt(pos_var_box),
        cond_info_c=vr_ic.cond,
        cond_info_omega=vr_iom.cond,
        rank_info_c=rank_c,
        rank_info_omega=rank_om,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# 5. Scale-Invariant Probabilistic Compatibility Engine
# ---------------------------------------------------------------------------

def evaluate_probabilistic_compatibility(
    src_dyn: BayesianDynamicsEngram,
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Z_next: np.ndarray,
    Q_hat: np.ndarray,
    c_hat: np.ndarray,
    repr_shift: bool,
    alpha_chi2: float = 1e-3,
    min_compat_frac: float = 0.50,
    min_action_samples: int = 3,
    ridge_lambda: float = 0.0,
    max_cond: float = 1e8,
) -> ProbabilisticCompatibilityReport:
    """Evaluate per-action and global dynamics compatibility using scale-invariant Cholesky
    Mahalanobis statistics with source-derived alignment uncertainty propagation.

    Threshold `chi2_crit_per_dim = chi2.ppf(1 - alpha_chi2, df=K) / K` is strictly a
    dimensionless chi-squared quantile (completely invariant to coordinate rescaling).
    """
    Z_arr = np.asarray(Z_t, dtype=float)
    A_arr = np.asarray(A_t, dtype=int).reshape(-1)
    Zn_arr = np.asarray(Z_next, dtype=float)
    N, K = Z_arr.shape
    A = src_dyn.n_actions

    dyn_tgt = (
        CaspianWorldModel._transform_dynamics_candidate(src_dyn, Q_hat, c_hat)
        if repr_shift
        else engram_to_dyn_dict(src_dyn)
    )
    C_pred, max_cond_pred, valid_pred = compute_predictive_covariance(dyn_tgt, Z_arr, A_arr, max_cond=max_cond)
    align_rep = estimate_alignment_uncertainty(
        dyn_tgt, Z_arr, A_arr, Q_hat, c_hat, repr_shift=repr_shift,
        ridge_lambda=ridge_lambda, max_cond=max_cond,
    )

    if not valid_pred:
        return ProbabilisticCompatibilityReport(
            compatible=False, status="INSUFFICIENT_EVIDENCE", reason="ill_conditioned_covariance",
            f_compat_prob=0.0, per_action_d2_per_dim=[float("nan")] * A,
            per_action_chi2_sf=[float("nan")] * A, per_action_compatible=[False] * A,
            max_cov_cond=max_cond_pred, all_cov_valid=False, alignment_uncertainty=align_rep,
        )
    if repr_shift and (not align_rep.offset_identifiable or not align_rep.rotation_identifiable):
        return ProbabilisticCompatibilityReport(
            compatible=False, status="INSUFFICIENT_EVIDENCE", reason=align_rep.reason,
            f_compat_prob=0.0, per_action_d2_per_dim=[float("nan")] * A,
            per_action_chi2_sf=[float("nan")] * A, per_action_compatible=[False] * A,
            max_cov_cond=max(max_cond_pred, align_rep.cond_info_c, align_rep.cond_info_omega),
            all_cov_valid=False, alignment_uncertainty=align_rep,
        )

    C_eff = C_pred + align_rep.sigma_align_dyn
    Psi = np.hstack([np.ones((N, 1), dtype=float), Z_arr])
    theta_t = dyn_tgt["theta_trans"]
    crit_per_dim = float(chi2.ppf(1.0 - alpha_chi2, df=K) / K)

    act_d2: List[float] = []
    act_sf: List[float] = []
    act_ok: List[bool] = []
    max_c_all = max_cond_pred
    all_valid = True
    n_tested = 0

    for a in range(A):
        ia = np.where(A_arr == a)[0]
        if len(ia) < min_action_samples:
            act_d2.append(float("nan"))
            act_sf.append(float("nan"))
            act_ok.append(False)
            continue
        res_a = Zn_arr[ia] - (Z_arr[ia] + Psi[ia] @ theta_t[a])
        _, d2_dim, sf_a, mc_a, ok_a = cholesky_mahalanobis_sq(
            res_a, C_eff[ia], max_cond=max_cond, raise_on_invalid=False
        )
        max_c_all = max(max_c_all, mc_a)
        if not ok_a:
            all_valid = False
            act_d2.append(float("nan"))
            act_sf.append(float("nan"))
            act_ok.append(False)
            continue
        # 35th percentile evaluates strictly interior transitions even under ~50% boundary clipping
        stat_d2 = float(np.percentile(d2_dim, 35.0))
        stat_sf = float(chi2.sf(stat_d2 * K, df=K))
        is_ok = bool(stat_d2 <= crit_per_dim)
        act_d2.append(round(stat_d2, 5))
        act_sf.append(round(stat_sf, 6))
        act_ok.append(is_ok)
        if a > 0:
            n_tested += 1

    if not all_valid:
        return ProbabilisticCompatibilityReport(
            compatible=False, status="INSUFFICIENT_EVIDENCE", reason="ill_conditioned_covariance",
            f_compat_prob=0.0, per_action_d2_per_dim=act_d2, per_action_chi2_sf=act_sf,
            per_action_compatible=act_ok, max_cov_cond=max_c_all, all_cov_valid=False,
            alignment_uncertainty=align_rep,
        )
    if n_tested < 2:
        return ProbabilisticCompatibilityReport(
            compatible=False, status="INSUFFICIENT_EVIDENCE", reason="insufficient_action_coverage",
            f_compat_prob=0.0, per_action_d2_per_dim=act_d2, per_action_chi2_sf=act_sf,
            per_action_compatible=act_ok, max_cov_cond=max_c_all, all_cov_valid=True,
            alignment_uncertainty=align_rep,
        )

    f_compat = float(sum(1 for a in range(1, A) if act_ok[a]) / max(A - 1, 1))
    is_compat = bool(f_compat >= min_compat_frac)
    return ProbabilisticCompatibilityReport(
        compatible=is_compat,
        status=("COMPATIBLE" if is_compat else "INCOMPATIBLE"),
        reason=("compatible_dynamics" if is_compat else "non_isomorphic_dynamics"),
        f_compat_prob=round(f_compat, 4),
        per_action_d2_per_dim=act_d2,
        per_action_chi2_sf=act_sf,
        per_action_compatible=act_ok,
        max_cov_cond=round(max_c_all, 3),
        all_cov_valid=True,
        alignment_uncertainty=align_rep,
    )


# ---------------------------------------------------------------------------
# 6. Uncertainty-Aware Constraint Comparison (No Raw Coordinate Thresholds)
# ---------------------------------------------------------------------------

def compare_constraints_probabilistic(
    src_dyn: BayesianDynamicsEngram,
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Z_next: np.ndarray,
    Q_hat: np.ndarray,
    c_hat: np.ndarray,
    compat_report: ProbabilisticCompatibilityReport,
    z_crit: float = 3.2,
    min_src_contacts: int = 3,
    min_face_probes: int = 2,
    min_alignment_snr: float = 1.5,
) -> ProbabilisticConstraintReport:
    """Compare target vs source box constraints propagating BOTH source-bound uncertainty
    (Safeguard B) and alignment offset/rotation position uncertainty (Safeguard A/C).

    Eliminates raw coordinate thresholds (e.g. 0.04, 0.18, 0.35): all margins and test
    statistics are normalized by projected transition noise + source bound SE + alignment SE.
    """
    if not compat_report.compatible:
        return ProbabilisticConstraintReport(
            decision="INSUFFICIENT_EVIDENCE",
            reason=compat_report.reason,
            max_z_stat=0.0,
            n_verified_faces_tested=0,
            per_face=[],
        )

    Z_arr = np.asarray(Z_t, dtype=float)
    A_arr = np.asarray(A_t, dtype=int).reshape(-1)
    Zn_arr = np.asarray(Z_next, dtype=float)
    N, K = Z_arr.shape
    repr_shift = compat_report.alignment_uncertainty.repr_shift

    dyn_tgt = (
        CaspianWorldModel._transform_dynamics_candidate(src_dyn, Q_hat, c_hat)
        if repr_shift
        else engram_to_dyn_dict(src_dyn)
    )
    U_box_t = np.asarray(dyn_tgt["U_box"], dtype=float)
    l_src = np.asarray(dyn_tgt["z_min"], dtype=float)
    u_src = np.asarray(dyn_tgt["z_max"], dtype=float)
    theta_t = np.asarray(dyn_tgt["theta_trans"], dtype=float)

    # Filter strictly to probabilistically compatible actions (no fixed 0.04 heuristic!)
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

    Vt = (Zn_arr[ok_mask]) @ U_box_t
    Vu = (Z_unc[ok_mask]) @ U_box_t

    src_unc_list = estimate_source_boundary_uncertainty(src_dyn, min_src_contacts=min_src_contacts)
    src_unc_map = {(u.face_idx, u.side): u for u in src_unc_list}
    sig_pos_align = compat_report.alignment_uncertainty.sigma_pos_box_diag  # (K,)

    per_face: List[FaceConstraintComparison] = []
    any_changed = False
    n_verified_tested = 0
    max_z_all = 0.0

    for k in range(K):
        u_lo = src_unc_map[(k, "lo")]
        u_hi = src_unc_map[(k, "hi")]
        sig_proj = max(u_lo.sigma_proj, 1e-6)
        sig_al = float(sig_pos_align[k]) if np.isfinite(sig_pos_align[k]) else float("inf")

        lo_e, hi_e = float(np.min(Vt[:, k])), float(np.max(Vt[:, k]))
        rad_k = max(0.5 * (u_src[k] - l_src[k]), sig_proj)
        mid_k = 0.5 * (u_src[k] + l_src[k])
        n_probes_k = int(np.sum(np.abs(Vu[:, k] - mid_k) > 0.68 * rad_k))

        z_tl = z_th = z_el = z_eh = 0.0
        sig_eff_lo = float("inf")
        sig_eff_hi = float("inf")
        snr_best = 0.0

        # Lower face comparison (only if source lower face is verified!)
        if u_lo.verified and np.isfinite(sig_al):
            # Active clipping evidence near empirical lower bound (scale-invariant 2*sigma_proj margin)
            act_lo = (Vu[:, k] < lo_e - 2.0 * sig_proj) & (Vt[:, k] <= lo_e + 2.0 * sig_proj)
            n_lo = int(np.sum(act_lo))
            sig_eff_lo = math.sqrt((sig_proj ** 2) / max(n_lo, 1) + u_lo.sigma_bnd ** 2 + sig_al ** 2)
            if n_lo >= 2 and lo_e > l_src[k]:
                shift_lo = lo_e - l_src[k]
                z_tl = float(shift_lo / max(sig_eff_lo, 1e-12))
                snr_best = max(snr_best, float(shift_lo / max(sig_al, sig_proj)))
            exp_lo_m = Vt[:, k] < l_src[k] - 2.0 * sig_eff_lo
            if int(np.sum(exp_lo_m)) >= 3:
                shift_el = float(l_src[k] - np.mean(Vt[exp_lo_m, k]))
                z_el = float(shift_el / max(sig_eff_lo, 1e-12))
                snr_best = max(snr_best, float(shift_el / max(sig_al, sig_proj)))

        # Upper face comparison (only if source upper face is verified!)
        if u_hi.verified and np.isfinite(sig_al):
            act_hi = (Vu[:, k] > hi_e + 2.0 * sig_proj) & (Vt[:, k] >= hi_e - 2.0 * sig_proj)
            n_hi = int(np.sum(act_hi))
            sig_eff_hi = math.sqrt((sig_proj ** 2) / max(n_hi, 1) + u_hi.sigma_bnd ** 2 + sig_al ** 2)
            if n_hi >= 2 and hi_e < u_src[k]:
                shift_hi = u_src[k] - hi_e
                z_th = float(shift_hi / max(sig_eff_hi, 1e-12))
                snr_best = max(snr_best, float(shift_hi / max(sig_al, sig_proj)))
            exp_hi_m = Vt[:, k] > u_src[k] + 2.0 * sig_eff_hi
            if int(np.sum(exp_hi_m)) >= 3:
                shift_eh = float(np.mean(Vt[exp_hi_m, k]) - u_src[k])
                z_eh = float(shift_eh / max(sig_eff_hi, 1e-12))
                snr_best = max(snr_best, float(shift_eh / max(sig_al, sig_proj)))

        face_z = max(z_tl, z_th, z_el, z_eh)
        max_z_all = max(max_z_all, face_z)

        if not u_lo.verified and not u_hi.verified:
            f_st, f_rsn = "INSUFFICIENT_EVIDENCE", "unverified_source_face"
        elif face_z >= z_crit and (not repr_shift or snr_best >= min_alignment_snr):
            f_st, f_rsn = "CHANGED", "probabilistic_bound_shift"
            any_changed = True
            n_verified_tested += 1
        elif n_probes_k < min_face_probes:
            f_st, f_rsn = "INSUFFICIENT_EVIDENCE", "insufficient_boundary_contact"
        elif repr_shift and face_z >= 2.0 and snr_best < min_alignment_snr:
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
            )
        )

    if any_changed:
        return ProbabilisticConstraintReport("CHANGED", "probabilistic_bound_shift", round(max_z_all, 4), n_verified_tested, per_face)
    if n_verified_tested < 2:
        reasons = [f.reason for f in per_face if f.status == "INSUFFICIENT_EVIDENCE"]
        top_reason = reasons[0] if reasons else "insufficient_boundary_contact"
        return ProbabilisticConstraintReport("INSUFFICIENT_EVIDENCE", top_reason, round(max_z_all, 4), n_verified_tested, per_face)
    return ProbabilisticConstraintReport("UNCHANGED", "sufficient_evidence_unchanged", round(max_z_all, 4), n_verified_tested, per_face)
