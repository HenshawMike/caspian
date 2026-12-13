"""Phase 19H Stage 4.3 — Opt-In Vectorized & Batched Fast Kernels
(models/uncertainty_adequacy_fast.py).

Strictly opt-in engineering module. Preserves frozen Phase 19G models
(models/probabilistic_diagnostics.py, models/world_model.py, models/transfer_decision.py)
and locked Phase 19H models (models/uncertainty_adequacy.py) completely untouched.

All functions implement mathematically identical estimators to their reference
counterparts, replacing per-transition Python loops and redundant eigvalsh/cho_factor
calls with batched 3D NumPy/LAPACK operations and exact algebraic identities.
"""
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.linalg import block_diag, cho_solve

from models.probabilistic_diagnostics import (
    AlignmentUncertaintyReport,
    _so_k_basis,
    compute_predictive_covariance,
    estimate_pca_subspace_variance,
    validate_and_symmetrize_cov,
    validate_simplex_weights,
)
from models.uncertainty_adequacy import SharedSourceAlignmentReport


def _batch_validate_sym_cov(
    C_batch: np.ndarray,
    max_cond: float = 1e8,
    min_eig_rel: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-invariant batched equivalent of validate_and_symmetrize_cov (matches line-for-line)."""
    N, K, _ = C_batch.shape
    C_sym = 0.5 * (C_batch + np.swapaxes(C_batch, -1, -2))
    finite_m = np.all(np.isfinite(C_sym), axis=(1, 2))
    eigs = np.zeros((N, K), dtype=float)
    if np.any(finite_m):
        eigs[finite_m] = np.linalg.eigvalsh(C_sym[finite_m])
    min_e = eigs[:, 0]
    max_e = eigs[:, -1]
    base_ok = finite_m & (max_e > 0.0) & (min_e >= -1e-8 * max_e)

    # Stabilize only the rare entries needing scale-invariant eigenvalue clamping
    rel_floor = min_eig_rel * max_e
    need_clamp = base_ok & (min_e < rel_floor)
    if np.any(need_clamp):
        idx_cl = np.where(need_clamp)[0]
        ev, evec = np.linalg.eigh(C_sym[idx_cl])
        ev_cl = np.maximum(ev, rel_floor[idx_cl, None])
        S_cl = np.einsum("nik,nk,njk->nij", evec, ev_cl, evec)
        C_sym[idx_cl] = 0.5 * (S_cl + np.swapaxes(S_cl, -1, -2))
        min_e[idx_cl] = np.min(ev_cl, axis=1)
        max_e[idx_cl] = np.max(ev_cl, axis=1)

    cond = np.where(base_ok & (min_e > 0.0), max_e / np.maximum(min_e, 1e-300), np.inf)
    valid = base_ok & (cond <= max_cond)
    return C_sym, valid, cond


def compute_mixture_responsibilities_fast(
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
    """Batched 3D Cholesky Bayes E-step mathematically identical to compute_mixture_responsibilities.

    Eliminates 2*N scalar validate_and_symmetrize_cov + eigvalsh + cho_factor calls by:
      1. Batched (N, K, K) symmetrization, eigenvalue validation, Cholesky, and solve.
      2. Exact scalar-multiple log-MVN identity for class 2 (mutated = kappa_mut * Sigma_eff):
         log|kappa * Sigma| = K*log(kappa) + log|Sigma|,  d_mut^2 = d_int^2 / kappa.
      3. Batched (N, K, K) boundary-face covariance Cholesky and solve for class 1.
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

    # 1. Batched scale-invariant validation + Cholesky for C_eff: (N, K, K)
    C_sym, valid_int, _ = _batch_validate_sym_cov(C_eff, max_cond=max_cond)

    resp = np.zeros((N, 3), dtype=float)
    resp[~valid_int] = [0.0, 0.0, 1.0]
    any_invalid = bool(not np.all(valid_int))
    idx_v = np.where(valid_int)[0]
    if len(idx_v) == 0:
        return resp, 0.0, any_invalid, "invalid_covariance"

    C_v = C_sym[idx_v]  # (Nv, K, K)
    R_v = R[idx_v]      # (Nv, K)
    L_int = np.linalg.cholesky(C_v)  # (Nv, K, K)
    diag_int = np.diagonal(L_int, axis1=1, axis2=2)  # (Nv, K)
    logdet_int = 2.0 * np.sum(np.log(np.maximum(diag_int, 1e-300)), axis=1)
    y_int = np.linalg.solve(L_int, R_v[..., None])[..., 0]  # (Nv, K)
    d2_int = np.maximum(np.sum(y_int * y_int, axis=1), 0.0)
    const_k = K * math.log(2.0 * math.pi)
    ll_int = -0.5 * (const_k + logdet_int + d2_int)

    # 2. Exact closed-form mutated class log-likelihood (zero extra eigvalsh/Cholesky!)
    logdet_mut = logdet_int + K * math.log(float(kappa_mut))
    d2_mut = d2_int / float(kappa_mut)
    ll_mut = -0.5 * (const_k + logdet_mut + d2_mut)

    # 3. Batched boundary-clipped class log-likelihood
    Sig_box = np.einsum("ji,njk,kl->nil", U_box_t, C_v, U_box_t)  # (Nv, K, K)
    sig_box_std = np.sqrt(np.maximum(np.diagonal(Sig_box, axis1=1, axis2=2), 1e-12))  # (Nv, K)
    V_res_v = V_res[idx_v]
    Vt_v = Vt[idx_v]
    Vu_v = Vu[idx_v]
    k_star = np.argmax(np.abs(V_res_v) / sig_box_std, axis=1)  # (Nv,)
    rows_arange = np.arange(len(idx_v))
    s_ks = sig_box_std[rows_arange, k_star]
    vt_ks = Vt_v[rows_arange, k_star]
    vu_ks = Vu_v[rows_arange, k_star]
    hi_ks = hi_emp[k_star]
    lo_ks = lo_emp[k_star]
    at_hi = (vt_ks >= hi_ks - 2.0 * s_ks) & (vu_ks > hi_ks + s_ks)
    at_lo = (vt_ks <= lo_ks + 2.0 * s_ks) & (vu_ks < lo_ks - s_ks)
    at_wall = at_hi | at_lo

    Sig_bnd_box = Sig_box.copy()
    Sig_bnd_box[rows_arange, k_star, k_star] *= float(kappa_bnd)
    Sig_bnd_sym, valid_b, _ = _batch_validate_sym_cov(Sig_bnd_box, max_cond=max_cond * float(kappa_bnd))

    ll_bnd = np.full(len(idx_v), -1e6, dtype=float)
    vb_idx = np.where(valid_b)[0]
    if len(vb_idx) > 0:
        L_b = np.linalg.cholesky(Sig_bnd_sym[vb_idx])
        diag_b = np.diagonal(L_b, axis1=1, axis2=2)
        logdet_b = 2.0 * np.sum(np.log(np.maximum(diag_b, 1e-300)), axis=1)
        y_b = np.linalg.solve(L_b, V_res_v[vb_idx][..., None])[..., 0]
        d2_b = np.maximum(np.sum(y_b * y_b, axis=1), 0.0)
        ll_bnd[vb_idx] = -0.5 * (const_k + logdet_b + d2_b)
    ll_bnd = np.where(at_wall, ll_bnd, ll_bnd - 4.0)

    log_joint = np.stack([log_pi[0] + ll_int, log_pi[1] + ll_bnd, log_pi[2] + ll_mut], axis=1)
    m_max = np.max(log_joint, axis=1, keepdims=True)
    log_norm = m_max[:, 0] + np.log(np.sum(np.exp(log_joint - m_max), axis=1))
    resp[idx_v] = np.exp(log_joint - log_norm[:, None])
    total_ll = float(np.sum(log_norm))
    return resp, total_ll, any_invalid, ("invalid_covariance" if any_invalid else "ok")


def estimate_shared_source_alignment_uncertainty_fast(
    dyn_tgt: Dict[str, Any],
    Z_t: np.ndarray,
    A_t: np.ndarray,
    Q_hat: np.ndarray,
    c_hat: np.ndarray,
    repr_shift: bool,
    weights: Optional[np.ndarray] = None,
    method: str = "wls_sandwich",
    X_obs: Optional[np.ndarray] = None,
    Z_next: Optional[np.ndarray] = None,
    max_cond: float = 1e8,
) -> SharedSourceAlignmentReport:
    """Batched 3D Cholesky & einsum version of estimate_shared_source_alignment_uncertainty
    for locked D2_sand methods ('wls_sandwich', '19g_iid'), mathematically identical to original.
    """
    if method not in ("wls_sandwich", "19g_iid"):
        raise ValueError("Fast kernel targets locked D2_sand methods ('wls_sandwich', '19g_iid').")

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
    C_pred, max_c_pred, _ = compute_predictive_covariance(dyn_tgt, Z_arr, A_arr, max_cond=max_cond)
    theta_t = np.asarray(dyn_tgt["theta_trans"], dtype=float)
    cov_trans = np.asarray(dyn_tgt["cov_trans"], dtype=float)
    sig_cov = np.asarray(dyn_tgt["sigma_cov_trans"], dtype=float)
    Qe = np.asarray(dyn_tgt["Q_epi"], dtype=float)
    U_box_t = np.asarray(dyn_tgt["U_box"], dtype=float)
    n_actions = theta_t.shape[0]
    E_basis = np.stack(_so_k_basis(K), axis=0)  # (d, K, K)
    Z_centered = Z_arr - c_row
    Psi = np.hstack([np.ones((N, 1), dtype=float), Z_arr])
    pca_var = estimate_pca_subspace_variance(X_obs, K) if X_obs is not None else 0.0

    # Per-action block-diagonal source parameter covariances Sigma_Theta_a (KP x KP)
    Sigma_Th = [block_diag(*[cov_trans[a, k] for k in range(K)]) for a in range(n_actions)]

    # 1. Batched J_full_all: (N, K, dim_th)
    D_all = theta_t[A_arr, 1:, :]  # (N, K, K)
    b_all = theta_t[A_arr, 0, :]   # (N, K)
    dz_all = np.einsum("ni,nij->nj", Z_arr, D_all) + b_all  # (N, K)
    J_full_all = np.zeros((N, K, dim_th), dtype=float)
    J_full_all[:, :, :K] = -np.swapaxes(D_all, 1, 2)
    dz_E = np.einsum("ni,dij->ndj", dz_all, E_basis)         # (N, d, K)
    ZcE_D = np.einsum("ni,dij,njk->ndk", Z_centered, E_basis, D_all)  # (N, d, K)
    J_full_all[:, :, K:] = np.swapaxes(dz_E - ZcE_D, 1, 2)   # (N, K, d)

    # 2. Batched scale-invariant C_pred validation + Cholesky for active rows (w > 1e-12)
    active = w > 1e-12
    C_sym, valid_c, cond_arr = _batch_validate_sym_cov(C_pred, max_cond=max_cond)
    valid_m = active & valid_c
    idx_v = np.where(valid_m)[0]
    max_c_seen = max(max_c_pred, float(np.max(cond_arr[idx_v])) if len(idx_v) > 0 else 1.0)

    A_v = A_arr[idx_v]
    Psi_v = Psi[idx_v]
    w_v = w[idx_v]
    C_v = C_sym[idx_v]
    J_v = J_full_all[idx_v]

    # 3. Batched Cholesky solve for C_v^{-1} @ J_v
    L_v = np.linalg.cholesky(C_v)  # (Nv, K, K)
    Y_J = np.linalg.solve(L_v, J_v)  # (Nv, K, dim_th)
    Ci_inv_J = np.linalg.solve(np.swapaxes(L_v, 1, 2), Y_J)  # (Nv, K, dim_th)

    H_w = np.einsum("n,nki,nkj->ij", w_v, Y_J, Y_J)
    H_w = 0.5 * (H_w + H_w.T)

    S_v = sig_cov[A_v]  # (Nv, K, K)
    M_eps_w = np.einsum("n,nki,nkl,nlj->ij", w_v * w_v, Ci_inv_J, S_v, Ci_inv_J)

    # Column-major G_i: block k has columns [k*P : (k+1)*P] = outer(Qe[k, :], Psi_i)
    # So (Ci_inv_J.T @ G_i)[th, k*P + p] = (sum_r Ci_inv_J[n, r, th] * Qe[k, r]) * Psi_v[n, p]
    CiJ_Qe = np.einsum("nrt,kr->ntk", Ci_inv_J, Qe)  # (Nv, dim_th, K)
    M_shared = np.zeros((dim_th, dim_th), dtype=float)
    for a in range(n_actions):
        ia = np.where(A_v == a)[0]
        if len(ia) == 0:
            continue
        # B_a[th, k, p] -> reshape(dim_th, K*P)
        B_a = np.einsum("n,ntk,np->tkp", w_v[ia], CiJ_Qe[ia], Psi_v[ia]).reshape(dim_th, K * P)
        M_shared += B_a @ Sigma_Th[a] @ B_a.T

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
        sa_raw = H_inv @ M_eps_w @ H_inv.T
        sig_aleat = 0.5 * (sa_raw + sa_raw.T)
        ss_raw = H_inv @ M_shared @ H_inv.T
        sig_shared = 0.5 * (ss_raw + ss_raw.T)
        if method == "19g_iid":
            sigma_joint = H_inv.copy()
            vr_sj = validate_and_symmetrize_cov(sigma_joint, max_cond=max_cond)
            psd_ok = vr_sj.valid
        else:
            sj_raw = sig_aleat + sig_shared
            sigma_joint = 0.5 * (sj_raw + sj_raw.T)
            vr_sj = validate_and_symmetrize_cov(sigma_joint, max_cond=max_cond)
            psd_ok = vr_sj.valid
            if vr_sj.valid:
                sigma_joint = vr_sj.matrix
                max_c_seen = max(max_c_seen, vr_sj.cond)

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

        # Batched S_ai = J_full_all @ sigma_joint @ J_full_all.T
        S_all = np.einsum("nki,ij,nlj->nkl", J_full_all, sigma_joint, J_full_all)
        if pca_var > 0.0:
            S_all = S_all + pca_var * np.eye(K, dtype=float)[None, :, :]
        sigma_align_dyn = 0.5 * (S_all + np.swapaxes(S_all, 1, 2))

        # Batched J_pos_box[n, :, m] = -((Z_centered[n] @ E_basis[m]) @ U_box_t)
        J_pos_box = -np.einsum("ni,dij,jk->nkd", Z_centered, E_basis, U_box_t)  # (N, K, d)
        J_pos_full = np.concatenate([np.broadcast_to(-U_box_t.T[None, :, :], (N, K, K)), J_pos_box], axis=2)  # (N, K, dim_th)
        cov_pos_diag = np.einsum("nki,ij,nkj->nk", J_pos_full, sigma_joint, J_pos_full)  # (N, K)
        rot_pos_vars = np.maximum(cov_pos_diag - np.diag(cov_c_box)[None, :], 0.0)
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


def reml_cluster_permutation_test_fast(
    cluster_vals: List[np.ndarray], n_perm: int = 2000, seed: int = 40001
) -> Dict[str, Any]:
    """Vectorized one-way random-effects REML/ANOVA & permutation F-test (equal-size fast path)."""
    k = len(cluster_vals)
    arrs = [np.asarray(v, dtype=float).reshape(-1) for v in cluster_vals]
    ns = [a.size for a in arrs]
    flat = np.concatenate(arrs)
    n_tot = flat.size
    grand_mean = float(np.mean(flat))
    ss_b = sum(n * ((float(np.mean(v)) - grand_mean) ** 2) for n, v in zip(ns, arrs))
    ss_w = sum(float(np.sum((v - float(np.mean(v))) ** 2)) for v in arrs)
    df_b = max(k - 1, 1)
    df_w = max(n_tot - k, 1)
    ms_b = ss_b / df_b
    ms_w = ss_w / df_w
    f_obs = ms_b / max(ms_w, 1e-12)
    n0 = (n_tot - sum(n * n for n in ns) / max(n_tot, 1)) / df_b
    tau2 = max(0.0, (ms_b - ms_w) / max(n0, 1e-12))

    rng = np.random.default_rng(seed)
    ss_tot = float(np.sum((flat - grand_mean) ** 2))
    if len(set(ns)) == 1:
        m = ns[0]
        ge_count = 0
        rem = n_perm
        while rem > 0:
            bs = min(rem, 2000)
            rem -= bs
            idx = np.argsort(rng.random((bs, n_tot)), axis=1)
            perm_vals = flat[idx].reshape(bs, k, m)
            c_means = np.mean(perm_vals, axis=2)
            p_ss_b = m * np.sum((c_means - grand_mean) ** 2, axis=1)
            p_ss_w = np.maximum(ss_tot - p_ss_b, 1e-12)
            f_p = (p_ss_b / df_b) / (p_ss_w / df_w)
            ge_count += int(np.sum(f_p >= f_obs))
    else:
        ge_count = 0
        for _ in range(n_perm):
            perm = rng.permutation(flat)
            idx = 0
            p_ss_b = 0.0
            for n in ns:
                seg = perm[idx:idx + n]
                idx += n
                p_ss_b += n * ((float(np.mean(seg)) - grand_mean) ** 2)
            p_ss_w = max(ss_tot - p_ss_b, 1e-12)
            if (p_ss_b / df_b) / (p_ss_w / df_w) >= f_obs:
                ge_count += 1
    p_val = float((ge_count + 1) / (n_perm + 1))
    return {"tau2_src": round(tau2, 6), "sigma2_tgt": round(ms_w, 6), "f_stat": round(f_obs, 4), "perm_p": round(p_val, 6)}
