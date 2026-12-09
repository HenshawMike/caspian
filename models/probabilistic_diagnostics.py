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
    sigma_c_fisher: np.ndarray        # (K, K) Cramér-Rao / WLS covariance of c_hat (joint marginal when joint=True)
    sigma_c_sandwich: np.ndarray      # (K, K) exact sandwich covariance of ridge-OLS c_hat
    sigma_omega: np.ndarray           # (d, d) Lie-algebra so(K) rotation covariance (joint marginal when joint=True)
    sigma_align_dyn: np.ndarray       # (N, K, K) per-transition dynamics alignment covariance
    sigma_pos_box_diag: np.ndarray    # (K,) per-face position std from alignment uncertainty in U_box frame
    cond_info_c: float
    cond_info_omega: float
    rank_info_c: int
    rank_info_omega: int
    reason: str = "ok"
    sigma_joint: Optional[np.ndarray] = None  # (K+d, K+d) joint Fisher inverse for theta=[c, omega]
    max_cross_corr_c_omega: float = 0.0
    pca_subspace_var: float = 0.0             # Davis-Kahan PCA subspace perturbation variance (0 when noiseless)
    sigma_rot_pos_box_diag: Optional[np.ndarray] = None  # (K,) rotation+PCA only position std (excludes offset Sigma_c)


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
    delta_span: float = 0.0           # (u_src - l_src) - (hi_e - lo_e)
    sigma_span: float = float("inf")  # translation-invariant span SE (excludes offset Sigma_c)
    z_span: float = 0.0               # |delta_span| / sigma_span (when both sides verified & active)
    span_verified: bool = False       # True iff both source lo & hi faces verified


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


def estimate_pca_subspace_variance(X_obs: np.ndarray, K: int) -> float:
    """First-order Davis-Kahan / Anderson asymptotic PCA subspace perturbation variance.

    Given centered observations X_obs (N, D) with sample covariance eigenvalues lambda_1 >= ... >= lambda_D:
    - Trailing eigenvalues lambda_{K+1..D} estimate orthogonal observation noise variance sigma_perp^2.
    - When observations lie noiselessly in a K-dim subspace (sigma_perp^2 ~ 0), returns 0.0.
    - When orthogonal sensor noise is present, returns:
          Var_PCA = (sigma_perp^2 / N) * mean_{k <= K} [ lambda_k / (lambda_k - sigma_perp^2)^2 ]
      providing a scale-consistent subspace perturbation variance (units of squared latent coords).
    """
    X = np.asarray(X_obs, dtype=float)
    N, D = X.shape
    if D <= K or N <= K + 1:
        return 0.0
    Xc = X - np.mean(X, axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(Xc, full_matrices=False)
    eigs = (svals ** 2) / max(N - 1, 1)
    if len(eigs) <= K:
        return 0.0
    sig2_perp = float(np.mean(eigs[K:]))
    if sig2_perp <= 1e-12 * max(float(eigs[0]), 1e-12):
        return 0.0
    sig_eigs = eigs[:K]
    gaps = np.maximum(sig_eigs - sig2_perp, 1e-6 * max(float(sig_eigs[0]), 1e-6))
    # Dimensionless angular perturbation variance multiplied by mean signal variance -> latent coord^2
    ang_var = float((sig2_perp / max(N, 1)) * np.mean(sig_eigs / (gaps ** 2)))
    return float(ang_var * float(np.mean(sig_eigs)))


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
    use_joint_fisher: bool = True,
    X_obs: Optional[np.ndarray] = None,
) -> AlignmentUncertaintyReport:
    """Compute analytical alignment covariance (Sigma_c, Sigma_omega) strictly from the SOURCE noise model.

    Safeguard C: Target mismatch residuals NEVER enter this calculation, so non-isomorphic worlds
    (C7/C7b) cannot inflate alignment uncertainty to become falsely compatible.

    Stage C Upgrade (Joint Fisher Information I([c, omega])):
    When `use_joint_fisher=True`, forms the full (K+d)x(K+d) joint Fisher information matrix
    accounting for cross-covariance I_{c, omega} between translation and Lie-algebra rotation,
    and optionally adds Davis-Kahan PCA subspace variance when noisy X_obs is provided.
    """
    Z_arr = np.asarray(Z_t, dtype=float)
    A_arr = np.asarray(A_t, dtype=int).reshape(-1)
    N, K = Z_arr.shape
    d = K * (K - 1) // 2
    c_row = np.asarray(c_hat, dtype=float).reshape(1, K)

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
            sigma_joint=np.zeros((K + d, K + d), dtype=float),
            max_cross_corr_c_omega=0.0,
            pca_subspace_var=0.0,
            sigma_rot_pos_box_diag=np.zeros(K, dtype=float),
        )

    w = np.ones(N, dtype=float) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    C_pred, _, _ = compute_predictive_covariance(dyn_tgt, Z_arr, A_arr, max_cond=max_cond)
    theta_t = np.asarray(dyn_tgt["theta_trans"], dtype=float)  # (A, K+1, K)
    U_box_t = np.asarray(dyn_tgt["U_box"], dtype=float)        # (K, K) = Q^T @ U_box_src
    E_basis = _so_k_basis(K)                                   # (d, K, K)
    Z_centered = Z_arr - c_row
    pca_var = estimate_pca_subspace_variance(X_obs, K) if X_obs is not None else 0.0

    I_joint = np.zeros((K + d, K + d), dtype=float)
    H_ols = float(ridge_lambda) * np.eye(K, dtype=float)
    M_sand = np.zeros((K, K), dtype=float)
    J_dyn_all = np.zeros((N, K, d), dtype=float)
    J_full_all = np.zeros((N, K, K + d), dtype=float)

    for i in range(N):
        a_i = A_arr[i]
        D_i = theta_t[a_i, 1:, :]     # (K, K)
        b_i = theta_t[a_i, 0, :]      # (K,)
        dz_hat = Z_arr[i] @ D_i + b_i # (K,)
        J_c = -D_i.T                  # (K, K) Jacobian of column-vector dz_hat wrt column-vector c
        J_om = np.zeros((K, d), dtype=float)
        for m in range(d):
            Em = E_basis[m]
            J_om[:, m] = (dz_hat @ Em) - ((Z_centered[i] @ Em) @ D_i)
        J_dyn_all[i] = J_om
        J_full = np.hstack([J_c, J_om])  # (K, K+d)
        J_full_all[i] = J_full
        if w[i] > 0.0:
            vr = validate_and_symmetrize_cov(C_pred[i], max_cond=max_cond)
            if vr.valid and vr.cho is not None:
                Sig_inv_J = cho_solve(vr.cho, J_full, check_finite=False)
                I_joint += w[i] * (J_full.T @ Sig_inv_J)
            H_ols += (w[i] ** 2) * (D_i @ D_i.T)
            M_sand += (w[i] ** 2) * (D_i @ C_pred[i] @ D_i.T)

    I_joint = 0.5 * (I_joint + I_joint.T)
    I_c = I_joint[:K, :K]
    I_om = I_joint[K:, K:]

    eigs_c = np.linalg.eigvalsh(I_c)
    rank_c = int(np.sum(eigs_c > 1e-10 * max(float(eigs_c[-1]), 1e-12)))
    vr_ic = validate_and_symmetrize_cov(I_c, max_cond=max_cond)
    offset_ok = bool(rank_c == K and vr_ic.valid and vr_ic.cho is not None)

    eigs_om = np.linalg.eigvalsh(I_om)
    rank_om = int(np.sum(eigs_om > 1e-10 * max(float(eigs_om[-1]), 1e-12)))
    vr_iom = validate_and_symmetrize_cov(I_om, max_cond=max_cond)
    rot_ok = bool(rank_om == d and vr_iom.valid and vr_iom.cho is not None)

    vr_ij = validate_and_symmetrize_cov(I_joint, max_cond=max_cond)
    joint_ok = bool(use_joint_fisher and offset_ok and rot_ok and vr_ij.valid and vr_ij.cho is not None)

    sigma_joint: Optional[np.ndarray] = None
    max_cross_corr = 0.0
    if joint_ok and vr_ij.cho is not None:
        sigma_joint = cho_solve(vr_ij.cho, np.eye(K + d, dtype=float), check_finite=False)
        sigma_joint = 0.5 * (sigma_joint + sigma_joint.T)
        sigma_c_fisher = sigma_joint[:K, :K].copy()
        sigma_omega = sigma_joint[K:, K:].copy()
        sd_j = np.sqrt(np.maximum(np.diag(sigma_joint), 1e-30))
        corr_j = sigma_joint / np.outer(sd_j, sd_j)
        max_cross_corr = float(np.max(np.abs(corr_j[:K, K:])))
    else:
        if offset_ok and vr_ic.cho is not None:
            sigma_c_fisher = cho_solve(vr_ic.cho, np.eye(K, dtype=float), check_finite=False)
            sigma_c_fisher = 0.5 * (sigma_c_fisher + sigma_c_fisher.T)
        else:
            sigma_c_fisher = np.full((K, K), float("inf"), dtype=float)
        if rot_ok and vr_iom.cho is not None:
            sigma_omega = cho_solve(vr_iom.cho, np.eye(d, dtype=float), check_finite=False)
            sigma_omega = 0.5 * (sigma_omega + sigma_omega.T)
        else:
            sigma_omega = np.full((d, d), float("inf"), dtype=float)

    vr_h = validate_and_symmetrize_cov(H_ols, max_cond=max_cond)
    if vr_h.valid and vr_h.cho is not None:
        H_inv = cho_solve(vr_h.cho, np.eye(K, dtype=float), check_finite=False)
        sigma_c_sandwich = H_inv @ M_sand @ H_inv.T
        sigma_c_sandwich = 0.5 * (sigma_c_sandwich + sigma_c_sandwich.T)
    else:
        sigma_c_sandwich = np.full((K, K), float("inf"), dtype=float)

    sigma_c_use = sigma_c_sandwich if ridge_lambda > 0.0 else sigma_c_fisher

    sigma_align_dyn = np.zeros((N, K, K), dtype=float)
    pos_var_box = np.zeros(K, dtype=float)

    if offset_ok and rot_ok:
        cov_c_box = U_box_t.T @ sigma_c_use @ U_box_t
        pos_var_box += np.maximum(np.diag(cov_c_box), 0.0) + pca_var

        rot_pos_vars = np.zeros((N, K), dtype=float)
        for i in range(N):
            if joint_ok and sigma_joint is not None and ridge_lambda == 0.0:
                S_ai = J_full_all[i] @ sigma_joint @ J_full_all[i].T
            else:
                D_i = theta_t[A_arr[i], 1:, :]
                S_ai = (D_i.T @ sigma_c_use @ D_i) + (J_dyn_all[i] @ sigma_omega @ J_dyn_all[i].T)
            if pca_var > 0.0:
                S_ai = S_ai + pca_var * np.eye(K, dtype=float)
            sigma_align_dyn[i] = 0.5 * (S_ai + S_ai.T)

            J_pos_box = np.zeros((K, d), dtype=float)
            for m in range(d):
                J_pos_box[:, m] = -((Z_centered[i] @ E_basis[m]) @ U_box_t)
            if joint_ok and sigma_joint is not None and ridge_lambda == 0.0:
                J_pos_full = np.hstack([-U_box_t.T, J_pos_box])  # (K, K+d)
                cov_pos_i = J_pos_full @ sigma_joint @ J_pos_full.T
                rot_pos_vars[i] = np.maximum(np.diag(cov_pos_i) - np.diag(cov_c_box), 0.0)
            else:
                cov_r_pos_box = J_pos_box @ sigma_omega @ J_pos_box.T
                rot_pos_vars[i] = np.maximum(np.diag(cov_r_pos_box), 0.0)
        rot_only_var_box = np.median(rot_pos_vars, axis=0) + pca_var
        pos_var_box += np.median(rot_pos_vars, axis=0)
        reason = "ok"
    else:
        pos_var_box[:] = float("inf")
        rot_only_var_box = np.full(K, float("inf"), dtype=float)
        reason = "unidentifiable_offset" if not offset_ok else "unidentifiable_rotation"

    return AlignmentUncertaintyReport(
        repr_shift=True,
        offset_identifiable=offset_ok,
        rotation_identifiable=rot_ok,
        sigma_c_fisher=sigma_c_fisher,
        sigma_c_sandwich=sigma_c_sandwich,
        sigma_omega=sigma_omega,
        sigma_align_dyn=sigma_align_dyn,
        sigma_pos_box_diag=np.sqrt(np.maximum(pos_var_box, 0.0)),
        cond_info_c=vr_ic.cond,
        cond_info_omega=vr_iom.cond,
        rank_info_c=rank_c,
        rank_info_omega=rank_om,
        reason=reason,
        sigma_joint=sigma_joint,
        max_cross_corr_c_omega=round(max_cross_corr, 4),
        pca_subspace_var=pca_var,
        sigma_rot_pos_box_diag=np.sqrt(np.maximum(rot_only_var_box, 0.0)),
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
    propagate_alignment_uncertainty: bool = True,
    X_obs: Optional[np.ndarray] = None,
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
        dyn_tgt, Z_arr, A_arr, Q_hat, c_hat,
        repr_shift=(repr_shift and propagate_alignment_uncertainty),
        ridge_lambda=ridge_lambda, max_cond=max_cond, X_obs=X_obs,
    )
    if repr_shift and not propagate_alignment_uncertainty:
        # Preserve repr_shift=True so downstream constraint comparator still transforms dynamics by (Q_hat, c_hat)
        align_rep.repr_shift = True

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
    constraint_mode: str = "combined",
) -> ProbabilisticConstraintReport:
    """Compare target vs source box constraints propagating BOTH source-bound uncertainty
    (Safeguard B) and alignment offset/rotation position uncertainty (Safeguard A/C).

    Stage C.1 Task A (`constraint_mode`):
      - "one_sided": Original Stage B/C one-sided lo/hi comparisons only.
      - "span_only": Translation-invariant two-sided box span comparison ONLY:
                     Delta_span = (u_src - l_src) - (hi_e - lo_e), where offset error delta_c
                     cancels identically. Requires BOTH source sides verified and (for tightening)
                     BOTH target endpoints actively contacted.
      - "combined":  Evaluates BOTH one-sided AND translation-invariant span diagnostics; fires
                     CHANGED if either exceeds z_crit, so single-face asymmetric violations are
                     never concealed while symmetric tightening under repr_shift is recovered.
    """
    if constraint_mode not in ("one_sided", "span_only", "combined"):
        raise ValueError(f"Unsupported constraint_mode: {constraint_mode!r}")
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

        lo_e, hi_e = float(np.min(Vt[:, k])), float(np.max(Vt[:, k]))
        rad_k = max(0.5 * (u_src[k] - l_src[k]), sig_proj)
        mid_k = 0.5 * (u_src[k] + l_src[k])
        n_probes_k = int(np.sum(np.abs(Vu[:, k] - mid_k) > 0.68 * rad_k))

        z_tl = z_th = z_el = z_eh = 0.0
        sig_eff_lo = float("inf")
        sig_eff_hi = float("inf")
        snr_best = 0.0
        n_lo = 0
        n_hi = 0

        # Active clipping evidence at empirical lower/upper ends (scale-invariant 2*sigma_proj margin)
        act_lo = (Vu[:, k] < lo_e - 2.0 * sig_proj) & (Vt[:, k] <= lo_e + 2.0 * sig_proj)
        act_hi = (Vu[:, k] > hi_e + 2.0 * sig_proj) & (Vt[:, k] >= hi_e - 2.0 * sig_proj)
        n_lo = int(np.sum(act_lo))
        n_hi = int(np.sum(act_hi))

        # --- One-sided lower face comparison (only if source lower face is verified!) ---
        if u_lo.verified and np.isfinite(sig_al):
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

        # --- One-sided upper face comparison (only if source upper face is verified!) ---
        if u_hi.verified and np.isfinite(sig_al):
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

        # --- Translation-Invariant Two-Sided Span Diagnostic (Stage C.1 Task A) ---
        # Delta_span = (u_src - l_src) - (hi_e - lo_e): offset error delta_c cancels identically!
        delta_span = float((u_src[k] - l_src[k]) - (hi_e - lo_e))
        span_verified = bool(u_lo.verified and u_hi.verified and np.isfinite(sig_rot))
        sigma_span = float("inf")
        z_span = 0.0
        if span_verified:
            sigma_span = math.sqrt(
                (sig_proj ** 2) / max(n_lo, 1)
                + (sig_proj ** 2) / max(n_hi, 1)
                + u_lo.sigma_bnd ** 2
                + u_hi.sigma_bnd ** 2
                + 2.0 * (sig_rot ** 2)
            )
            if delta_span > 0.0 and n_lo >= 2 and n_hi >= 2:
                # Tightening requires active wall clipping at BOTH empirical ends (prevents unvisited-space FPs)
                z_span = float(delta_span / max(sigma_span, 1e-12))
            elif delta_span < 0.0:
                # Expansion: empirical span strictly exceeds verified source span
                # Guard against single noisy outlier by verifying 2nd-most-extreme points also exceed span
                if len(Vt) >= 6:
                    s_sorted = np.sort(Vt[:, k])
                    robust_emp_span = float(s_sorted[-2] - s_sorted[1])
                    if robust_emp_span > (u_src[k] - l_src[k]):
                        z_span = float((robust_emp_span - (u_src[k] - l_src[k])) / max(sigma_span, 1e-12))

        one_sided_z = max(z_tl, z_th, z_el, z_eh)
        one_sided_hit = bool(one_sided_z >= z_crit and (not repr_shift or snr_best >= min_alignment_snr))
        span_hit = bool(span_verified and z_span >= z_crit)

        if constraint_mode == "one_sided":
            face_z = one_sided_z
            is_hit = one_sided_hit
            hit_reason = "probabilistic_bound_shift"
        elif constraint_mode == "span_only":
            face_z = z_span
            is_hit = span_hit
            hit_reason = "translation_invariant_span_shift"
        else:  # "combined"
            face_z = max(one_sided_z, z_span)
            is_hit = bool(one_sided_hit or span_hit)
            hit_reason = (
                "probabilistic_bound_shift"
                if (one_sided_hit and not span_hit)
                else ("translation_invariant_span_shift" if (span_hit and not one_sided_hit) else "corroborated_one_sided_and_span_shift")
            )

        max_z_all = max(max_z_all, face_z)

        if constraint_mode == "span_only" and not span_verified:
            f_st, f_rsn = "INSUFFICIENT_EVIDENCE", "unverified_source_face"
        elif not u_lo.verified and not u_hi.verified:
            f_st, f_rsn = "INSUFFICIENT_EVIDENCE", "unverified_source_face"
        elif is_hit:
            f_st, f_rsn = "CHANGED", hit_reason
            any_changed = True
            n_verified_tested += 1
        elif n_probes_k < min_face_probes:
            f_st, f_rsn = "INSUFFICIENT_EVIDENCE", "insufficient_boundary_contact"
        elif constraint_mode != "span_only" and repr_shift and one_sided_z >= 2.0 and snr_best < min_alignment_snr and not span_verified:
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
                z_span=round(z_span, 4),
                span_verified=span_verified,
            )
        )

    if any_changed:
        changed_reasons = [f.reason for f in per_face if f.status == "CHANGED"]
        return ProbabilisticConstraintReport("CHANGED", changed_reasons[0], round(max_z_all, 4), n_verified_tested, per_face)
    if n_verified_tested < 2:
        reasons = [f.reason for f in per_face if f.status == "INSUFFICIENT_EVIDENCE"]
        top_reason = reasons[0] if reasons else "insufficient_boundary_contact"
        return ProbabilisticConstraintReport("INSUFFICIENT_EVIDENCE", top_reason, round(max_z_all, 4), n_verified_tested, per_face)
    return ProbabilisticConstraintReport("UNCHANGED", "sufficient_evidence_unchanged", round(max_z_all, 4), n_verified_tested, per_face)


# ---------------------------------------------------------------------------
# 7. Stage C: Formal 3-Class Latent-Variable Mixture Generalized EM Engine
# ---------------------------------------------------------------------------

@dataclass
class IterationTrace:
    iteration: int
    obs_loglik: float                 # L_observed = sum_i log sum_j pi_j p(r_i | z_i=j) [float64]
    delta_loglik: float               # L_MAP^{(t)} - L_MAP^{(t-1)} (primary monotone objective)
    delta_Q: float
    delta_c: float
    delta_resp: float
    sum_w_int: float
    n_eff_int: float
    f_compat: float
    pi: Tuple[float, float, float]    # Exact float64 simplex weights (zero internal rounding)
    delta_obs_loglik: float = 0.0     # L_observed^{(t)} - L_observed^{(t-1)} [float64]
    log_prior: float = 0.0            # sum_j (alpha_j - 1) log(pi_j) [float64]
    map_loglik: float = 0.0           # L_MAP = L_observed + log_prior [float64]
    delta_map_loglik: float = 0.0     # L_MAP^{(t)} - L_MAP^{(t-1)} [float64]


@dataclass
class IterativeInferenceReport:
    Q_final: np.ndarray
    c_final: np.ndarray
    responsibilities: np.ndarray              # (N, 3): [r_int, r_bnd, r_mut], rows sum to 1
    pi_final: Tuple[float, float, float]
    compat_report: ProbabilisticCompatibilityReport
    constraint_report: ProbabilisticConstraintReport
    iterations_run: int
    converged: bool
    oscillating: bool
    diverging: bool
    degenerate_responsibilities: bool
    singular_update: bool
    stop_reason: str
    trace: List[IterationTrace] = field(default_factory=list)
    dirichlet_alpha: float = 1.02
    map_monotone_ok: bool = True              # True iff every accepted step satisfied L_MAP^{t+1} >= L_MAP^t - 1e-10


def validate_simplex_weights(pi: Tuple[float, float, float], require_strict_pos: bool = False) -> np.ndarray:
    """Validate that mixture weights lie on the 3-simplex in float64 precision."""
    arr = np.asarray(pi, dtype=float).reshape(-1)
    if len(arr) != 3 or not np.all(np.isfinite(arr)):
        raise NumericalValidityError(f"Mixture weights must be finite length-3 vector; got {arr}")
    if require_strict_pos:
        if np.any(arr <= 0.0):
            raise NumericalValidityError(f"Dirichlet-MAP mixture weights must be strictly positive; got {arr}")
    else:
        if np.any(arr < 0.0):
            raise NumericalValidityError(f"Mixture weights must be non-negative; got {arr}")
    if abs(float(np.sum(arr)) - 1.0) > 1e-9:
        raise NumericalValidityError(f"Mixture weights must sum to 1.0; got sum={float(np.sum(arr))}")
    return arr


def dirichlet_log_prior(pi: Tuple[float, float, float], dirichlet_alpha: float = 1.02) -> float:
    """Symmetric Dirichlet log-prior (up to normalizing constant): sum_j (alpha - 1) log(pi_j).

    Returns 0.0 identically when dirichlet_alpha == 1.0 (unregularized MLE).
    """
    alpha = float(dirichlet_alpha)
    if alpha < 1.0:
        raise ValueError(f"dirichlet_alpha must be >= 1.0 for concave MAP simplex barrier; got {alpha}")
    if alpha == 1.0:
        validate_simplex_weights(pi, require_strict_pos=False)
        return 0.0
    arr = validate_simplex_weights(pi, require_strict_pos=True)
    return float((alpha - 1.0) * np.sum(np.log(arr)))


def dirichlet_map_pi_update(
    resp: np.ndarray,
    dirichlet_alpha: float = 1.02,
) -> Tuple[float, float, float]:
    """Exact closed-form Dirichlet-MAP mixture-weight M-step in float64 precision:
        pi_j^{(t+1)} = (sum_i r_{i,j} + alpha - 1) / (N + 3 * (alpha - 1)).

    Zero independent clipping, zero decimal rounding. Validates positivity and simplex sum.
    """
    alpha = float(dirichlet_alpha)
    if alpha < 1.0:
        raise ValueError(f"dirichlet_alpha must be >= 1.0; got {alpha}")
    R = np.asarray(resp, dtype=float)
    N = R.shape[0]
    pseudo = alpha - 1.0
    num = np.sum(R, axis=0) + pseudo
    den = float(N) + 3.0 * pseudo
    pi_arr = num / den
    # Remove 1-ULP float64 sum drift only (no clipping or rounding)
    pi_arr = pi_arr / float(np.sum(pi_arr))
    pi_t = (float(pi_arr[0]), float(pi_arr[1]), float(pi_arr[2]))
    validate_simplex_weights(pi_t, require_strict_pos=(alpha > 1.0))
    return pi_t


def _log_mvn_pdf_cho(r: np.ndarray, vr: CovarianceValidationResult) -> float:
    """Exact log N(r | 0, Sigma) using validated Cholesky factor L (Sigma = L L^T)."""
    if not vr.valid or vr.cho is None:
        return -1e6
    L, _ = vr.cho
    K = len(r)
    logdet = 2.0 * float(np.sum(np.log(np.maximum(np.diag(L), 1e-300))))
    sol = cho_solve(vr.cho, r, check_finite=False)
    d2 = max(float(r @ sol), 0.0)
    return -0.5 * (K * math.log(2.0 * math.pi) + logdet + d2)


def compute_mixture_responsibilities(
    dyn_tgt: Dict[str, Any],
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Z_next: np.ndarray,
    C_eff: np.ndarray,
    pi: Tuple[float, float, float] = (0.70, 0.20, 0.10),
    kappa_bnd: float = 16.0,
    kappa_mut: float = 25.0,
    max_cond: float = 1e8,
) -> Tuple[np.ndarray, float, bool, str]:
    """Exact Bayes E-step for the 3-class latent-variable transition mixture:
        z_i in {interior (0), boundary-clipped (1), mutated-action (2)}.

    Class-conditional densities (strictly scale-invariant in Mahalanobis space):
      - Interior:  N(r_i | 0, Sigma_eff,i)
      - Boundary:  N(r_i | 0, Sigma_bnd,i) where variance is inflated by kappa_bnd ONLY along the
                   dominant box-normal face k* when v_{i, k*} is outward-directed at the empirical
                   extreme of face k*; otherwise penalized by exp(-4) so interior mutations map to mut.
      - Mutated:   N(r_i | 0, kappa_mut * Sigma_eff,i) (isotropic heavy-variance mismatch across all K axes).
    """
    Z_arr = np.asarray(Z_t, dtype=float)
    A_arr = np.asarray(A_t, dtype=int).reshape(-1)
    Zn_arr = np.asarray(Z_next, dtype=float)
    N, K = Z_arr.shape
    Psi = np.hstack([np.ones((N, 1), dtype=float), Z_arr])
    theta_t = np.asarray(dyn_tgt["theta_trans"], dtype=float)
    U_box_t = np.asarray(dyn_tgt["U_box"], dtype=float)

    Z_unc = np.zeros_like(Zn_arr)
    for a in np.unique(A_arr):
        ia = np.where(A_arr == a)[0]
        Z_unc[ia] = Z_arr[ia] + Psi[ia] @ theta_t[a]
    R = Zn_arr - Z_unc  # (N, K)

    Vt = Zn_arr @ U_box_t
    Vu = Z_unc @ U_box_t
    V_res = R @ U_box_t
    lo_emp = np.min(Vt, axis=0)
    hi_emp = np.max(Vt, axis=0)

    pi_arr = validate_simplex_weights(pi, require_strict_pos=False)
    log_pi = np.where(pi_arr > 0.0, np.log(np.maximum(pi_arr, 1e-300)), -1e12)
    resp = np.zeros((N, 3), dtype=float)
    total_ll = 0.0
    any_invalid = False

    for i in range(N):
        vr_int = validate_and_symmetrize_cov(C_eff[i], max_cond=max_cond)
        if not vr_int.valid:
            any_invalid = True
            resp[i] = [0.0, 0.0, 1.0]
            continue

        # 1. Interior log-likelihood
        ll_int = _log_mvn_pdf_cho(R[i], vr_int)

        # 2. Boundary-clipped log-likelihood (anisotropic along dominant face k* at empirical extreme)
        Sig_box = U_box_t.T @ vr_int.matrix @ U_box_t
        sig_box_std = np.sqrt(np.maximum(np.diag(Sig_box), 1e-12))
        norm_v_res = np.abs(V_res[i]) / sig_box_std
        k_star = int(np.argmax(norm_v_res))
        s_ks = float(sig_box_std[k_star])
        at_hi = (Vt[i, k_star] >= hi_emp[k_star] - 2.0 * s_ks) and (Vu[i, k_star] > hi_emp[k_star] + s_ks)
        at_lo = (Vt[i, k_star] <= lo_emp[k_star] + 2.0 * s_ks) and (Vu[i, k_star] < lo_emp[k_star] - s_ks)

        Sig_bnd_box = Sig_box.copy()
        Sig_bnd_box[k_star, k_star] += (kappa_bnd - 1.0) * max(float(Sig_box[k_star, k_star]), 1e-12)
        Sig_bnd = U_box_t @ Sig_bnd_box @ U_box_t.T
        vr_bnd = validate_and_symmetrize_cov(Sig_bnd, max_cond=max_cond)
        ll_bnd = _log_mvn_pdf_cho(R[i], vr_bnd) + (0.0 if (at_hi or at_lo) else -4.0)

        # 3. Mutated-action log-likelihood (isotropic kappa_mut * Sigma_eff,i)
        vr_mut = validate_and_symmetrize_cov(kappa_mut * vr_int.matrix, max_cond=max_cond)
        ll_mut = _log_mvn_pdf_cho(R[i], vr_mut)

        log_joint = log_pi + np.array([ll_int, ll_bnd, ll_mut], dtype=float)
        m_max = float(np.max(log_joint))
        lse = m_max + math.log(float(np.sum(np.exp(log_joint - m_max))))
        resp[i] = np.exp(log_joint - lse)
        # Enforce exact normalization
        resp[i] /= float(np.sum(resp[i]))
        total_ll += lse

    sum_w_int = float(np.sum(resp[:, 0]))
    degenerate = bool(any_invalid or sum_w_int < float(K + 2))
    reason = "invalid_covariance" if any_invalid else ("degenerate_responsibilities" if degenerate else "ok")
    return resp, float(total_ll), degenerate, reason


def _weighted_interior_ll(
    src_dyn: BayesianDynamicsEngram,
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Z_next: np.ndarray,
    Q: np.ndarray,
    c: np.ndarray,
    weights: np.ndarray,
    max_cond: float = 1e8,
) -> float:
    """Expected interior complete-data log-likelihood Q_int(Q, c) = sum_i w_i log N(r_i(Q,c) | 0, Sigma_pred,i)."""
    dyn_t = CaspianWorldModel._transform_dynamics_candidate(src_dyn, Q, c)
    C_pred, _, ok = compute_predictive_covariance(dyn_t, Z_t, A_t, max_cond=max_cond)
    if not ok:
        return -1e12
    N = len(Z_t)
    Psi = np.hstack([np.ones((N, 1), dtype=float), Z_t])
    theta_t = dyn_t["theta_trans"]
    ll = 0.0
    for i in range(N):
        if weights[i] <= 1e-8:
            continue
        r_i = Z_next[i] - (Z_t[i] + Psi[i] @ theta_t[A_t[i]])
        vr = validate_and_symmetrize_cov(C_pred[i], max_cond=max_cond)
        ll += float(weights[i]) * _log_mvn_pdf_cho(r_i, vr)
    return float(ll)


def weighted_alignment_m_step(
    src_dyn: BayesianDynamicsEngram,
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Z_next: np.ndarray,
    Q_cur: np.ndarray,
    c_cur: np.ndarray,
    weights: np.ndarray,
    max_cond: float = 1e8,
    sigma_align_fixed: Optional[np.ndarray] = None,
    pi_cur: Tuple[float, float, float] = (0.70, 0.20, 0.10),
    obs_ll_cur: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, bool, str]:
    """Generalized EM M-step: damped Gauss-Newton update on (c, omega) in R^K x so(K)
    with backtracking line search verified directly against the exact observed-data
    mixture log-likelihood L(theta, pi; Sigma_eff^fixed) so every accepted step satisfies
    strict Generalized EM monotonicity L(theta^{t+1}, pi^t) >= L(theta^t, pi^t).
    """
    from scipy.linalg import expm

    N, K = Z_t.shape
    d = K * (K - 1) // 2
    dyn_t = CaspianWorldModel._transform_dynamics_candidate(src_dyn, Q_cur, c_cur)
    C_pred, _, ok = compute_predictive_covariance(dyn_t, Z_t, A_t, max_cond=max_cond)
    if not ok:
        return Q_cur.copy(), c_cur.copy(), True, "singular_predictive_cov"

    theta_t = dyn_t["theta_trans"]
    E_basis = _so_k_basis(K)
    c_row = c_cur.reshape(1, K)
    Z_centered = Z_t - c_row

    # Build weighted joint Gauss-Newton normal equations: H * delta = g
    # Residual r_i(theta) = dZ_i - dz_hat_i(theta); dr_i/dtheta = -J_full_i
    # Minimizing 0.5 sum w_i r_i^T Sigma^{-1} r_i  =>  (sum w_i J^T Sigma^{-1} J) delta = sum w_i J^T Sigma^{-1} r_i
    H = np.zeros((K + d, K + d), dtype=float)
    g = np.zeros(K + d, dtype=float)
    for i in range(N):
        if weights[i] <= 1e-8:
            continue
        a_i = int(A_t[i])
        D_i = theta_t[a_i, 1:, :]
        b_i = theta_t[a_i, 0, :]
        dz_hat = Z_t[i] @ D_i + b_i
        r_i = (Z_next[i] - Z_t[i]) - dz_hat
        J_c = -D_i.T
        J_om = np.column_stack([(dz_hat @ E_basis[m]) - ((Z_centered[i] @ E_basis[m]) @ D_i) for m in range(d)])
        J_full = np.hstack([J_c, J_om])
        vr = validate_and_symmetrize_cov(C_pred[i], max_cond=max_cond)
        if not vr.valid or vr.cho is None:
            return Q_cur.copy(), c_cur.copy(), True, "singular_predictive_cov"
        Sig_inv_J = cho_solve(vr.cho, J_full, check_finite=False)
        Sig_inv_r = cho_solve(vr.cho, r_i, check_finite=False)
        H += float(weights[i]) * (J_full.T @ Sig_inv_J)
        g += float(weights[i]) * (J_full.T @ Sig_inv_r)

    H = 0.5 * (H + H.T)
    vr_h = validate_and_symmetrize_cov(H, max_cond=max_cond)
    if not vr_h.valid or vr_h.cho is None:
        return Q_cur.copy(), c_cur.copy(), True, "singular_fisher_m_step"

    delta = cho_solve(vr_h.cho, g, check_finite=False)
    dc = delta[:K]
    dom = delta[K:]

    # Clamp extreme step norm for safe trust-region manifold retraction
    step_norm_c = float(np.linalg.norm(dc))
    step_norm_om = float(np.linalg.norm(dom))
    if step_norm_c > 0.5:
        dc = dc * (0.5 / step_norm_c)
    if step_norm_om > 0.35:
        dom = dom * (0.35 / step_norm_om)

    ll0 = (
        float(obs_ll_cur)
        if obs_ll_cur is not None
        else _weighted_interior_ll(src_dyn, Z_t, A_t, Z_next, Q_cur, c_cur, weights, max_cond=max_cond)
    )
    best_Q, best_c = Q_cur.copy(), c_cur.copy()
    for alpha_ls in (1.0, 0.5, 0.25, 0.1, 0.05):
        Omega = np.tensordot(alpha_ls * dom, E_basis, axes=([0], [0]))  # skew-symmetric KxK
        Q_try = Q_cur @ expm(Omega)
        # Re-orthogonalize to remove float64 drift
        Uq, _, Vtq = np.linalg.svd(Q_try, full_matrices=False)
        Q_try = Uq @ Vtq
        c_try = (c_row + (alpha_ls * dc).reshape(1, K))
        if obs_ll_cur is not None and sigma_align_fixed is not None:
            dyn_try = CaspianWorldModel._transform_dynamics_candidate(src_dyn, Q_try, c_try)
            C_pred_try, _, ok_try = compute_predictive_covariance(dyn_try, Z_t, A_t, max_cond=max_cond)
            if not ok_try:
                continue
            _, ll_try, _, _ = compute_mixture_responsibilities(
                dyn_try, Z_t, A_t, Z_next, C_pred_try + sigma_align_fixed, pi=pi_cur, max_cond=max_cond
            )
        else:
            ll_try = _weighted_interior_ll(src_dyn, Z_t, A_t, Z_next, Q_try, c_try, weights, max_cond=max_cond)
        if ll_try >= ll0 - 1e-12:
            best_Q, best_c = Q_try, c_try
            break

    return best_Q, best_c, False, "ok"


def run_iterative_probabilistic_inference(
    src_dyn: BayesianDynamicsEngram,
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Z_next: np.ndarray,
    Q_init: np.ndarray,
    c_init: np.ndarray,
    repr_shift: bool,
    max_iters: int = 3,
    convergence_stopping: bool = True,
    propagate_uncertainty: bool = True,
    use_joint_fisher: bool = True,
    X_obs: Optional[np.ndarray] = None,
    min_compat_frac: float = 0.50,
    ridge_lambda: float = 0.0,
    max_cond: float = 1e8,
    constraint_mode: str = "combined",
    fix_inner_align_cov: bool = True,
    dirichlet_alpha: float = 1.02,
) -> IterativeInferenceReport:
    """Formal 3-class latent-variable Expectation-Conditional Maximization (ECM) engine (Stage C.2b).

    Exact Objectives Tracked Independently in float64:
      1. Observed-data mixture log-likelihood:
             L_observed(theta, pi) = sum_i log sum_j pi_j p(r_i(theta) | z_i=j; Sigma_eff,i^fixed)
      2. Symmetric Dirichlet-MAP objective (alpha >= 1.0; alpha=1.0 recovers unregularized MLE):
             L_MAP(theta, pi)      = L_observed(theta, pi) + sum_j (alpha - 1) log(pi_j)

    Exact ECM Monotonicity Proof (when fix_inner_align_cov=True):
      - CM-step 1 (pi^{(t)} -> pi^{(t+1)} at fixed theta^{(t)}): Exact closed-form Dirichlet-MAP
        update in full float64 precision (zero rounding, zero clipping) guarantees
            L_MAP(theta^{(t)}, pi^{(t+1)}) >= L_MAP(theta^{(t)}, pi^{(t)}).
      - CM-step 2 (theta^{(t)} -> theta^{(t+1)} at fixed pi^{(t+1)}): Damped joint Gauss-Newton
        backtracking verified directly against L_observed(theta_try, pi^{(t+1)}; Sigma_eff^fixed)
        (identical to L_MAP at fixed pi^{(t+1)}) guarantees
            L_MAP(theta^{(t+1)}, pi^{(t+1)}) >= L_MAP(theta^{(t)}, pi^{(t+1)}) - 1e-12.
      - Chaining CM-step 1 and CM-step 2 guarantees L_MAP^{(t+1)} >= L_MAP^{(t)} - 1e-11 on
        every accepted complete iteration.
    """
    alpha = float(dirichlet_alpha)
    if alpha < 1.0:
        raise ValueError(f"dirichlet_alpha must be >= 1.0; got {alpha}")

    Z_arr = np.asarray(Z_t, dtype=float)
    A_arr = np.asarray(A_t, dtype=int).reshape(-1)
    Zn_arr = np.asarray(Z_next, dtype=float)
    N, K = Z_arr.shape

    Q_cur = np.asarray(Q_init, dtype=float).copy()
    c_cur = np.asarray(c_init, dtype=float).reshape(1, K).copy()
    pi_cur: Tuple[float, float, float] = (0.70, 0.20, 0.10)
    prev_resp: Optional[np.ndarray] = None
    prev_obs_ll: Optional[float] = None
    prev_map_ll: Optional[float] = None
    prev_dmap: Optional[float] = None
    prev_dr: Optional[float] = None

    trace: List[IterationTrace] = []
    converged = False
    oscillating = False
    diverging = False
    degenerate_resp = False
    singular_upd = False
    map_monotone_ok = True
    stop_reason = "max_iters_reached"

    resp_cur = np.tile(np.array([0.70, 0.20, 0.10], dtype=float), (N, 1))

    # Initialize fixed inner-loop alignment covariance once at (Q_init, c_init) from source noise model
    dyn_0 = (
        CaspianWorldModel._transform_dynamics_candidate(src_dyn, Q_cur, c_cur)
        if repr_shift
        else engram_to_dyn_dict(src_dyn)
    )
    align_0 = estimate_alignment_uncertainty(
        dyn_0, Z_arr, A_arr, Q_cur, c_cur, repr_shift=(repr_shift and propagate_uncertainty),
        weights=None, ridge_lambda=ridge_lambda, max_cond=max_cond,
        use_joint_fisher=use_joint_fisher, X_obs=X_obs,
    )
    sigma_align_fixed = align_0.sigma_align_dyn.copy() if propagate_uncertainty else np.zeros((N, K, K), dtype=float)

    for it in range(1, max(int(max_iters), 1) + 1):
        dyn_t = (
            CaspianWorldModel._transform_dynamics_candidate(src_dyn, Q_cur, c_cur)
            if repr_shift
            else engram_to_dyn_dict(src_dyn)
        )
        C_pred, _, valid_pred = compute_predictive_covariance(dyn_t, Z_arr, A_arr, max_cond=max_cond)
        if not valid_pred:
            singular_upd = True
            stop_reason = "singular_predictive_cov"
            break

        if fix_inner_align_cov:
            C_eff = C_pred + sigma_align_fixed
        else:
            w_for_align = resp_cur[:, 0] if it > 1 else None
            align_rep = estimate_alignment_uncertainty(
                dyn_t, Z_arr, A_arr, Q_cur, c_cur, repr_shift=(repr_shift and propagate_uncertainty),
                weights=w_for_align, ridge_lambda=ridge_lambda, max_cond=max_cond,
                use_joint_fisher=use_joint_fisher, X_obs=X_obs,
            )
            C_eff = C_pred + (align_rep.sigma_align_dyn if propagate_uncertainty else 0.0)

        # --- E-step at (theta^{(t)}, pi^{(t)}) ---
        resp_new, obs_ll, deg, deg_rsn = compute_mixture_responsibilities(
            dyn_t, Z_arr, A_arr, Zn_arr, C_eff, pi=pi_cur, max_cond=max_cond
        )
        log_p = dirichlet_log_prior(pi_cur, alpha)
        map_ll = obs_ll + log_p

        sum_w = float(np.sum(resp_new[:, 0]))
        n_eff = float((sum_w ** 2) / max(float(np.sum(resp_new[:, 0] ** 2)), 1e-12))
        d_resp = float(np.max(np.sum(np.abs(resp_new - prev_resp), axis=1))) if prev_resp is not None else 1.0
        d_obs_ll = (obs_ll - prev_obs_ll) if prev_obs_ll is not None else 0.0
        d_map_ll = (map_ll - prev_map_ll) if prev_map_ll is not None else 0.0

        if prev_map_ll is not None and d_map_ll < -1e-10:
            map_monotone_ok = False

        # Check degeneracy on RAW responsibilities BEFORE any Dirichlet prior update
        # (ensuring pseudocounts NEVER conceal genuine non-identifiability!)
        if deg:
            resp_cur = resp_new
            degenerate_resp = True
            stop_reason = deg_rsn
            trace.append(
                IterationTrace(
                    it, obs_ll, d_map_ll, 0.0, 0.0, d_resp, sum_w, n_eff, 0.0, pi_cur,
                    delta_obs_loglik=d_obs_ll, log_prior=log_p, map_loglik=map_ll, delta_map_loglik=d_map_ll,
                )
            )
            break

        # --- ECM CM-step 1: Exact float64 Dirichlet-MAP mixture-weight update at fixed theta^{(t)} ---
        pi_next = dirichlet_map_pi_update(resp_new, alpha)

        # --- ECM CM-step 2: Weighted alignment update at FIXED pi^{(t+1)} ---
        Q_next, c_next = Q_cur.copy(), c_cur.copy()
        if repr_shift:
            # Refresh E-step responsibilities and baseline L_observed at (theta^{(t)}, pi^{(t+1)})
            # so CM-step 2 enforces exact L_MAP(theta^{(t+1)}, pi^{(t+1)}) >= L_MAP(theta^{(t)}, pi^{(t+1)})!
            resp_mid, obs_ll_mid, deg_mid, deg_mid_rsn = compute_mixture_responsibilities(
                dyn_t, Z_arr, A_arr, Zn_arr, C_eff, pi=pi_next, max_cond=max_cond
            )
            if deg_mid:
                resp_cur = resp_mid
                pi_cur = pi_next
                degenerate_resp = True
                stop_reason = deg_mid_rsn
                trace.append(
                    IterationTrace(
                        it, obs_ll, d_map_ll, 0.0, 0.0, d_resp, sum_w, n_eff, 0.0, pi_next,
                        delta_obs_loglik=d_obs_ll, log_prior=log_p, map_loglik=map_ll, delta_map_loglik=d_map_ll,
                    )
                )
                break
            Q_next, c_next, sing, sing_rsn = weighted_alignment_m_step(
                src_dyn, Z_arr, A_arr, Zn_arr, Q_cur, c_cur, resp_mid[:, 0], max_cond=max_cond,
                sigma_align_fixed=(sigma_align_fixed if fix_inner_align_cov else None),
                pi_cur=pi_next,
                obs_ll_cur=(obs_ll_mid if fix_inner_align_cov else None),
            )
            if sing:
                singular_upd = True
                stop_reason = sing_rsn
                resp_cur = resp_new
                trace.append(
                    IterationTrace(
                        it, obs_ll, d_map_ll, 0.0, 0.0, d_resp, sum_w, n_eff, 0.0, pi_cur,
                        delta_obs_loglik=d_obs_ll, log_prior=log_p, map_loglik=map_ll, delta_map_loglik=d_map_ll,
                    )
                )
                break

        d_Q = float(np.linalg.norm(Q_next - Q_cur, ord="fro"))
        d_c = float(np.linalg.norm(c_next - c_cur))

        # Evaluate compatibility at updated parameters
        compat_cur = evaluate_probabilistic_compatibility(
            src_dyn, Z_arr, A_arr, Zn_arr, Q_next, c_next,
            repr_shift=repr_shift, min_compat_frac=min_compat_frac,
            ridge_lambda=ridge_lambda, max_cond=max_cond,
            propagate_alignment_uncertainty=propagate_uncertainty, X_obs=X_obs,
        )
        trace.append(
            IterationTrace(
                it, obs_ll, d_map_ll, d_Q, d_c, d_resp, sum_w, n_eff, compat_cur.f_compat_prob, pi_next,
                delta_obs_loglik=d_obs_ll, log_prior=log_p, map_loglik=map_ll, delta_map_loglik=d_map_ll,
            )
        )

        # Instability & Convergence Checks (monitored on MAP objective)
        if prev_map_ll is not None and d_map_ll < -1.0:
            diverging = True
            stop_reason = "diverging_loglik"
            Q_cur, c_cur, resp_cur, pi_cur = Q_next, c_next, resp_new, pi_next
            break
        if prev_dmap is not None and prev_dr is not None:
            if (d_map_ll * prev_dmap < 0.0) and abs(d_map_ll) > 0.05 and d_resp >= 0.95 * prev_dr and d_resp > 0.02:
                oscillating = True
                stop_reason = "oscillating_updates"
                Q_cur, c_cur, resp_cur, pi_cur = Q_next, c_next, resp_new, pi_next
                break

        Q_cur, c_cur, resp_cur, pi_cur = Q_next, c_next, resp_new, pi_next
        prev_resp = resp_new.copy()
        prev_dmap = d_map_ll if prev_map_ll is not None else None
        prev_dr = d_resp
        prev_obs_ll = obs_ll
        prev_map_ll = map_ll

        if it >= 2 and d_Q < 1e-3 and d_c < 1e-3 and d_resp < 1e-2 and abs(d_map_ll) < 1e-2:
            converged = True
            stop_reason = "converged"
            if convergence_stopping:
                break

    # Final outer-step compatibility & constraint evaluation at (Q_final, c_final)
    final_compat = evaluate_probabilistic_compatibility(
        src_dyn, Z_arr, A_arr, Zn_arr, Q_cur, c_cur,
        repr_shift=repr_shift, min_compat_frac=min_compat_frac,
        ridge_lambda=ridge_lambda, max_cond=max_cond,
        propagate_alignment_uncertainty=propagate_uncertainty, X_obs=X_obs,
    )
    if degenerate_resp or singular_upd or diverging:
        final_compat = ProbabilisticCompatibilityReport(
            compatible=False, status=("INCOMPATIBLE" if degenerate_resp else "INSUFFICIENT_EVIDENCE"),
            reason=stop_reason, f_compat_prob=0.0,
            per_action_d2_per_dim=final_compat.per_action_d2_per_dim,
            per_action_chi2_sf=final_compat.per_action_chi2_sf,
            per_action_compatible=[False] * src_dyn.n_actions,
            max_cov_cond=final_compat.max_cov_cond,
            all_cov_valid=(not singular_upd),
            alignment_uncertainty=final_compat.alignment_uncertainty,
        )

    final_bnd = compare_constraints_probabilistic(
        src_dyn, Z_arr, A_arr, Zn_arr, Q_cur, c_cur, final_compat,
        constraint_mode=constraint_mode,
    )

    return IterativeInferenceReport(
        Q_final=Q_cur,
        c_final=c_cur,
        responsibilities=resp_cur,
        pi_final=pi_cur,
        compat_report=final_compat,
        constraint_report=final_bnd,
        iterations_run=len(trace),
        converged=converged,
        oscillating=oscillating,
        diverging=diverging,
        degenerate_responsibilities=degenerate_resp,
        singular_update=singular_upd,
        stop_reason=stop_reason,
        trace=trace,
        dirichlet_alpha=alpha,
        map_monotone_ok=map_monotone_ok,
    )
