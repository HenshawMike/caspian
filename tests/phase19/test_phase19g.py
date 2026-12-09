"""Phase 19G Stage B Unit & Mathematical Verification Tests (tests/test_phase19g.py).

Uses fresh unit-test seeds (8801..8820) strictly disjoint from confirmatory seeds 421..440.
Covers all 10 Stage B requirements:
  1. Covariance symmetry & PSD validation
  2. Cholesky numerical stability
  3. Singular / non-PSD / ill-conditioned covariance handling (no silent fallback)
  4. Exact scale invariance at 0.1x, 1.0x, 10.0x
  5. Fisher-information & sandwich analytical vs Monte Carlo empirical covariance comparison
  6. Honest source boundary uncertainty (unvisited faces explicitly UNVERIFIED)
  7. Offset uncertainty propagation under repr_shift
  8. Non-isomorphic compatibility rejection (C7 & C7b; Safeguard C)
  9. Backward compatibility & AST semantic purity
 10. Full regression alongside all 30 Phase 19-19F tests
"""
import copy
import math
import numpy as np
import pytest

from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19b_experiments import CLUSTER_D_INCOMPAT, SHIFT_BUDGET
from experiments.phase19d_experiments import CLUSTER_C5_BND_ONLY, CLUSTER_C7B_RECONSTRUCT
from models.probabilistic_diagnostics import (
    NumericalValidityError,
    cholesky_mahalanobis_sq,
    compare_constraints_probabilistic,
    compute_predictive_covariance,
    engram_to_dyn_dict,
    estimate_alignment_uncertainty,
    estimate_source_boundary_uncertainty,
    evaluate_probabilistic_compatibility,
    validate_and_symmetrize_cov,
)
from models.transfer_decision import TransferDecisionEngine
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL


def _build_source_agent(seed: int = 8801):
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    return ag, eid


def test_1_covariance_symmetry_and_psd_validation():
    S = np.array([[2.0, 0.300001], [0.3, 1.5]], dtype=float)
    vr = validate_and_symmetrize_cov(S)
    assert vr.valid is True
    assert vr.reason == "ok"
    assert np.allclose(vr.matrix, vr.matrix.T, atol=1e-15)
    assert vr.min_eig > 0.0
    assert vr.cond < 10.0


def test_2_cholesky_numerical_stability():
    rng = np.random.default_rng(8802)
    K = 4
    M = rng.standard_normal((K, K))
    S = M @ M.T + 0.1 * np.eye(K)
    R = rng.standard_normal((25, K))
    d2, d2_dim, sf, max_c, ok = cholesky_mahalanobis_sq(R, S)
    assert ok is True
    assert max_c < 1e4
    S_inv = np.linalg.inv(S)
    d2_ref = np.einsum("ni,ij,nj->n", R, S_inv, R)
    assert np.max(np.abs(d2 - d2_ref)) < 1e-11
    assert np.all((sf >= 0.0) & (sf <= 1.0))


def test_3_singular_nonpsd_and_ill_conditioned_handling():
    # Singular matrix (rank 1)
    S_sing = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=float)
    vr_s = validate_and_symmetrize_cov(S_sing, max_cond=1e8)
    assert vr_s.valid is False
    assert vr_s.reason == "ill_conditioned_covariance"

    # Indefinite / negative-definite matrix
    S_neg = np.array([[1.0, 0.0], [0.0, -0.5]], dtype=float)
    vr_n = validate_and_symmetrize_cov(S_neg)
    assert vr_n.valid is False
    assert vr_n.reason == "non_psd_covariance"

    # Non-finite matrix
    S_nan = np.array([[1.0, float("nan")], [0.0, 1.0]], dtype=float)
    vr_nan = validate_and_symmetrize_cov(S_nan)
    assert vr_nan.valid is False
    assert vr_nan.reason == "non_finite"

    # Ill-conditioned matrix (cond = 1e10 > 1e8)
    S_ill = np.diag([1.0, 1e-10])
    vr_ill = validate_and_symmetrize_cov(S_ill, max_cond=1e8)
    assert vr_ill.valid is False
    assert vr_ill.reason == "ill_conditioned_covariance"

    # cholesky_mahalanobis_sq raises explicitly when raise_on_invalid=True
    with pytest.raises(NumericalValidityError):
        cholesky_mahalanobis_sq(np.array([[1.0, 0.5]]), S_neg, raise_on_invalid=True)


def test_4_exact_scale_invariance_0_1x_1x_10x():
    ag, eid = _build_source_agent(8804)
    src_dyn = ag.world_model.dynamics[eid]
    lt = CLUSTER_A_NOMINAL.collect_telemetry_log(SHIFT_BUDGET, 880410)
    Z_t = ag.world_model.encode(lt["X_t"], eid=eid)
    Z_n = ag.world_model.encode(lt["X_next"], eid=eid)
    A_t = lt["A_t"]
    K = src_dyn.n_latent

    d2_by_scale = {}
    for alpha in (0.1, 1.0, 10.0):
        # Rescale all latent coordinates Z -> alpha * Z consistently
        dyn_s = copy.deepcopy(src_dyn)
        dyn_s.theta_trans[:, 0, :] *= alpha            # intercept scales by alpha; slope D_a is dimensionless!
        dyn_s.sigma_cov_trans *= (alpha ** 2)
        dyn_s.sigma2_trans *= (alpha ** 2)
        # Psi = [1, alpha * Z]: cov_trans for intercept scales by alpha^2, slope-intercept by alpha, slope by 1
        S_psi = np.diag([alpha] + [1.0] * K)
        for a in range(src_dyn.n_actions):
            for k in range(K):
                dyn_s.cov_trans[a, k] = S_psi @ src_dyn.cov_trans[a, k] @ S_psi
        dyn_s.z_min *= alpha
        dyn_s.z_max *= alpha

        rep = evaluate_probabilistic_compatibility(
            dyn_s, alpha * Z_t, A_t, alpha * Z_n,
            np.eye(K), np.zeros((1, K)), repr_shift=False,
        )
        assert rep.all_cov_valid is True
        d2_by_scale[alpha] = np.asarray(rep.per_action_d2_per_dim, dtype=float)

    diff_01 = float(np.nanmax(np.abs(d2_by_scale[0.1] - d2_by_scale[1.0])))
    diff_10 = float(np.nanmax(np.abs(d2_by_scale[10.0] - d2_by_scale[1.0])))
    assert diff_01 < 1e-4  # exact to rounding (5 decimal places in report)
    assert diff_10 < 1e-4


def test_5_fisher_and_sandwich_analytical_vs_monte_carlo_covariance():
    """Safeguard A: Validate analytical Fisher-information & sandwich offset covariance
    against independent Monte Carlo sampling across M=300 trials."""
    rng = np.random.default_rng(8805)
    K, A, N = 4, 5, 60
    D_true = np.array([
        [-0.14,  0.00,  0.08,  0.00],
        [ 0.18, -0.16,  0.00,  0.00],
        [ 0.14,  0.00, -0.18, -0.08],
        [ 0.00, -0.10,  0.00, -0.12],
    ], dtype=float)
    sig_cov = np.diag([0.0009, 0.0016, 0.0012, 0.0020])  # heterogeneous aleatoric noise
    theta_trans = np.zeros((A, K + 1, K), dtype=float)
    cov_trans = np.zeros((A, K, K + 1, K + 1), dtype=float)  # pure aleatoric validation (zero epistemic)
    sigma_cov_trans = np.tile(sig_cov.reshape(1, K, K), (A, 1, 1))
    for a in range(A):
        theta_trans[a, 1:, :] = D_true
        theta_trans[a, 0, :] = rng.uniform(-0.5, 0.5, size=K)

    dyn_tgt = {
        "theta_trans": theta_trans,
        "cov_trans": cov_trans,
        "sigma_cov_trans": sigma_cov_trans,
        "sigma2_trans": np.tile(np.diag(sig_cov).reshape(1, K), (A, 1)),
        "Q_epi": np.eye(K),
        "U_box": np.eye(K),
        "z_min": -1.6 * np.ones(K),
        "z_max": 1.6 * np.ones(K),
    }
    Z_t = rng.uniform(-1.0, 1.0, size=(N, K))
    A_t = rng.integers(0, A, size=N)
    c_true = np.array([0.35, -0.25, 0.40, -0.15], dtype=float)

    # Analytical covariances (both unregularized WLS Fisher and ridge-OLS sandwich with lambda=1e-2)
    rep_wls = estimate_alignment_uncertainty(dyn_tgt, Z_t, A_t, np.eye(K), c_true, repr_shift=True, ridge_lambda=0.0)
    rep_ols = estimate_alignment_uncertainty(dyn_tgt, Z_t, A_t, np.eye(K), c_true, repr_shift=True, ridge_lambda=1e-2)
    assert rep_wls.offset_identifiable is True
    assert rep_ols.offset_identifiable is True

    # Monte Carlo empirical covariance across M=300 independent noise realizations
    M_mc = 300
    c_hats_wls = np.zeros((M_mc, K), dtype=float)
    c_hats_ols = np.zeros((M_mc, K), dtype=float)
    Sig_inv = np.linalg.inv(sig_cov)
    I_c = N * (D_true @ Sig_inv @ D_true.T)
    H_ols = N * (D_true @ D_true.T) + 1e-2 * np.eye(K)
    L_chol = np.linalg.cholesky(sig_cov)

    for m in range(M_mc):
        eps = rng.standard_normal((N, K)) @ L_chol.T
        # True model: dZ_i = (Z_i - c_true) @ D_true + b_i + eps_i  =>  rhs_i = Z_i @ D_true + b_i - dZ_i = c_true @ D_true - eps_i
        rhs = np.tile((c_true @ D_true).reshape(1, K), (N, 1)) - eps
        # WLS solve: (sum D_i Sig^{-1} D_i^T) c = sum D_i Sig^{-1} rhs_i^T
        c_hats_wls[m] = np.linalg.solve(I_c, D_true @ Sig_inv @ np.sum(rhs, axis=0))
        # Ridge-OLS solve (matching world_model.py:567)
        c_hats_ols[m] = np.linalg.solve(H_ols, D_true @ np.sum(rhs, axis=0))

    cov_mc_wls = np.cov(c_hats_wls.T)
    cov_mc_ols = np.cov(c_hats_ols.T)

    ratio_wls = np.diag(rep_wls.sigma_c_fisher) / np.diag(cov_mc_wls)
    ratio_ols = np.diag(rep_ols.sigma_c_sandwich) / np.diag(cov_mc_ols)
    assert np.all((ratio_wls >= 0.75) & (ratio_wls <= 1.30)), f"WLS Fisher/MC diag ratios out of range: {ratio_wls}"
    assert np.all((ratio_ols >= 0.75) & (ratio_ols <= 1.30)), f"OLS Sandwich/MC diag ratios out of range: {ratio_ols}"


def test_6_source_boundary_uncertainty_honest_unverified_faces():
    """Safeguard B: Unvisited source faces (< 3 contacts) MUST be marked UNVERIFIED (sigma_bnd=inf)
    and emit INSUFFICIENT_EVIDENCE rather than false CHANGED."""
    ag, eid = _build_source_agent(8806)
    src_dyn = copy.deepcopy(ag.world_model.dynamics[eid])
    # Simulate face 0 having 0 lower contacts (unvisited) and face 1 having 25 contacts
    src_dyn.src_face_contacts_lo = np.array([0, 25, 15, 10], dtype=int)
    src_dyn.src_face_contacts_hi = np.array([0, 20, 15, 10], dtype=int)
    src_dyn.src_face_contact_std_lo = np.array([0.0, 0.02, 0.02, 0.02], dtype=float)
    src_dyn.src_face_contact_std_hi = np.array([0.0, 0.02, 0.02, 0.02], dtype=float)

    unc = estimate_source_boundary_uncertainty(src_dyn, min_src_contacts=3)
    umap = {(u.face_idx, u.side): u for u in unc}
    assert umap[(0, "lo")].verified is False
    assert umap[(0, "lo")].status == "UNVERIFIED_SOURCE_FACE"
    assert math.isinf(umap[(0, "lo")].sigma_bnd)
    assert umap[(1, "lo")].verified is True
    assert 0.0 < umap[(1, "lo")].sigma_bnd < umap[(3, "lo")].sigma_bnd  # 25 contacts tighter than 10 contacts


def test_7_offset_uncertainty_propagation_under_repr_shift():
    """Verify repr_shift=True propagates finite offset std into sigma_pos_box_diag while
    repr_shift=False yields zero alignment uncertainty."""
    ag, eid = _build_source_agent(8807)
    src_dyn = ag.world_model.dynamics[eid]
    lt = CLUSTER_A_NOMINAL.collect_telemetry_log(SHIFT_BUDGET, 880710)
    Z_t = ag.world_model.encode(lt["X_t"], eid=eid)
    A_t = lt["A_t"]
    K = src_dyn.n_latent
    dyn_dict = engram_to_dyn_dict(src_dyn)

    rep_same = estimate_alignment_uncertainty(dyn_dict, Z_t, A_t, np.eye(K), np.zeros((1, K)), repr_shift=False)
    rep_shift = estimate_alignment_uncertainty(dyn_dict, Z_t, A_t, np.eye(K), np.zeros((1, K)), repr_shift=True, ridge_lambda=1e-2)

    assert np.all(rep_same.sigma_pos_box_diag == 0.0)
    assert rep_shift.offset_identifiable is True
    assert rep_shift.rotation_identifiable is True
    assert np.all(rep_shift.sigma_pos_box_diag > 0.01)
    assert np.all(np.isfinite(rep_shift.sigma_pos_box_diag))


def test_8_non_isomorphic_compatibility_rejection_safeguard_c():
    """Safeguard C: C7_non_isomorphic and C7b_reconstruct MUST be rejected as INCOMPATIBLE
    and constraint comparison MUST return INSUFFICIENT_EVIDENCE (zero false compatibility)."""
    ag, eid = _build_source_agent(8808)
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    K = src_wm.n_latent

    # C7_non_isomorphic (rotated + non-isomorphic)
    log_c7 = CLUSTER_D_INCOMPAT.collect_telemetry_log(SHIFT_BUDGET, 880870)
    xm = np.mean(log_c7["X_next"], axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(log_c7["X_next"] - xm, full_matrices=False)
    W_t = Vt[:K].T
    Z_t7 = (log_c7["X_t"] - xm) @ W_t
    Z_n7 = (log_c7["X_next"] - xm) @ W_t
    probe = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)
    Q7, c7, _ = probe._align_source_dynamics_procrustes(src_dyn, Z_t7, log_c7["A_t"], Z_n7)

    comp7 = evaluate_probabilistic_compatibility(
        src_dyn, Z_t7, log_c7["A_t"], Z_n7, Q7, c7, repr_shift=True, ridge_lambda=1e-2
    )
    assert comp7.compatible is False
    assert comp7.status == "INCOMPATIBLE"
    bnd7 = compare_constraints_probabilistic(src_dyn, Z_t7, log_c7["A_t"], Z_n7, Q7, c7, comp7)
    assert bnd7.decision == "INSUFFICIENT_EVIDENCE"
    assert bnd7.reason == "non_isomorphic_dynamics"

    # C7b_reconstruct (same subspace + non-isomorphic)
    log_c7b = CLUSTER_C7B_RECONSTRUCT.collect_telemetry_log(SHIFT_BUDGET, 880880)
    Z_t7b = src_wm.encode(log_c7b["X_t"], eid=eid)
    Z_n7b = src_wm.encode(log_c7b["X_next"], eid=eid)
    comp7b = evaluate_probabilistic_compatibility(
        src_dyn, Z_t7b, log_c7b["A_t"], Z_n7b, np.eye(K), np.zeros((1, K)), repr_shift=False
    )
    assert comp7b.compatible is False
    assert comp7b.status == "INCOMPATIBLE"
    bnd7b = compare_constraints_probabilistic(
        src_dyn, Z_t7b, log_c7b["A_t"], Z_n7b, np.eye(K), np.zeros((1, K)), comp7b
    )
    assert bnd7b.decision == "INSUFFICIENT_EVIDENCE"


def test_9_backward_compatibility_and_ast_purity():
    ag, eid = _build_source_agent(8809)
    log_c5 = CLUSTER_C5_BND_ONLY.collect_telemetry_log(SHIFT_BUDGET, 880950)

    # Default flag is False
    eng_def = TransferDecisionEngine(decoupled_tr_adapt=True, identity_first_align=True)
    assert eng_def.use_probabilistic_diagnostics is False

    # Opt-in flag executes cleanly on C5_bnd_only
    eng_prob = TransferDecisionEngine(
        decoupled_tr_adapt=True, identity_first_align=True, use_probabilistic_diagnostics=True
    )
    _, _, rep = eng_prob.diagnose_and_execute(
        ag.world_model, eid, log_c5["X_t"], log_c5["A_t"], log_c5["X_next"], log_c5["dE"]
    )
    assert rep.boundary_status == "CHANGED"
    assert rep.transfer_accepted is True

    ast_audit = ast_leakage_audit_phase19()
    assert ast_audit["passed"] is True
    assert len(ast_audit["violations"]) == 0


# ---------------------------------------------------------------------------
# Phase 19G Stage C Tests (14 Required Verification Suites)
# ---------------------------------------------------------------------------

def test_10_joint_alignment_covariance_cross_correlation():
    """Verify joint (K+d)x(K+d) Fisher covariance captures significant c-omega cross-correlation
    and produces strictly larger or equal marginal variances than block-diagonal."""
    ag, eid = _build_source_agent(8821)
    src_dyn = ag.world_model.dynamics[eid]
    lt = CLUSTER_A_NOMINAL.collect_telemetry_log(SHIFT_BUDGET, 882120)
    Z_t = ag.world_model.encode(lt["X_t"], eid=eid)
    A_t = lt["A_t"]
    K = src_dyn.n_latent
    dyn_d = engram_to_dyn_dict(src_dyn)

    rep_block = estimate_alignment_uncertainty(dyn_d, Z_t, A_t, np.eye(K), np.zeros((1, K)), True, use_joint_fisher=False)
    rep_joint = estimate_alignment_uncertainty(dyn_d, Z_t, A_t, np.eye(K), np.zeros((1, K)), True, use_joint_fisher=True)

    assert rep_joint.sigma_joint is not None
    assert rep_joint.sigma_joint.shape == (K + K * (K - 1) // 2, K + K * (K - 1) // 2)
    assert rep_joint.max_cross_corr_c_omega > 0.10
    # Schur complement theorem: joint marginal variances >= block-diagonal variances!
    assert np.all(np.diag(rep_joint.sigma_c_fisher) >= np.diag(rep_block.sigma_c_fisher) - 1e-12)
    assert np.all(np.diag(rep_joint.sigma_omega) >= np.diag(rep_block.sigma_omega) - 1e-12)


def test_11_pca_subspace_uncertainty_noiseless_vs_noisy():
    """Verify Davis-Kahan PCA subspace variance is ~0 on noiseless ops_env and strictly positive
    (decreasing with N) when orthogonal sensor noise is added."""
    from models.probabilistic_diagnostics import estimate_pca_subspace_variance
    from prototype.ops_env import CLUSTER_B_MIGRATED

    lb = CLUSTER_B_MIGRATED.collect_telemetry_log(40, 882220)
    var_clean = estimate_pca_subspace_variance(lb["X_next"], K=4)
    assert var_clean == 0.0

    rng = np.random.default_rng(8822)
    X_noisy_40 = lb["X_next"] + rng.normal(0.0, 0.08, size=lb["X_next"].shape)
    lb_120 = CLUSTER_B_MIGRATED.collect_telemetry_log(120, 882221)
    X_noisy_120 = lb_120["X_next"] + rng.normal(0.0, 0.08, size=lb_120["X_next"].shape)
    var_40 = estimate_pca_subspace_variance(X_noisy_40, K=4)
    var_120 = estimate_pca_subspace_variance(X_noisy_120, K=4)
    assert var_40 > 0.0
    assert var_120 > 0.0
    assert var_120 < var_40


def test_12_responsibility_normalization_and_3class_separation():
    """Verify E-step responsibilities sum to 1 and separate interior, boundary-clipped,
    and mutated-action transitions without raw coordinate cutoffs."""
    from models.probabilistic_diagnostics import compute_mixture_responsibilities
    from experiments.phase19d_experiments import CLUSTER_C3_DYN_ONLY

    ag, eid = _build_source_agent(8823)
    src_dyn = ag.world_model.dynamics[eid]
    lt = CLUSTER_C3_DYN_ONLY.collect_telemetry_log(SHIFT_BUDGET, 882330)
    Z_t = ag.world_model.encode(lt["X_t"], eid=eid)
    Z_n = ag.world_model.encode(lt["X_next"], eid=eid)
    A_t = lt["A_t"]
    dyn_d = engram_to_dyn_dict(src_dyn)
    C_pred, _, _ = compute_predictive_covariance(dyn_d, Z_t, A_t)

    resp, ll, deg, rsn = compute_mixture_responsibilities(dyn_d, Z_t, A_t, Z_n, C_pred)
    assert resp.shape == (len(Z_t), 3)
    assert np.allclose(np.sum(resp, axis=1), 1.0, atol=1e-12)
    assert np.all((resp >= 0.0) & (resp <= 1.0))
    assert deg is False
    # Mutated action a=4 should have much higher mut responsibility than unchanged actions a=1,2,3!
    mut_a4 = float(np.mean(resp[A_t == 4, 2]))
    mut_unch = float(np.mean(resp[np.isin(A_t, [1, 2, 3]), 2]))
    assert mut_a4 > mut_unch + 0.25


def test_13_outlier_resistant_alignment_and_convergence_across_iters():
    """Verify M-step reduces contaminated initial offset/rotation error on C2_repr_only
    and behaves cleanly across max_iters in {1, 2, 3, 5}."""
    from models.probabilistic_diagnostics import run_iterative_probabilistic_inference
    from prototype.ops_env import CLUSTER_B_MIGRATED

    ag, eid = _build_source_agent(8824)
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    K = src_wm.n_latent

    lt = CLUSTER_B_MIGRATED.collect_telemetry_log(SHIFT_BUDGET, 882420)
    xm = np.mean(lt["X_next"], axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(lt["X_next"] - xm, full_matrices=False)
    W_t = Vt[:K].T
    Z_t = (lt["X_t"] - xm) @ W_t
    Z_n = (lt["X_next"] - xm) @ W_t
    probe = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)
    Q0, c0, _ = probe._align_source_dynamics_procrustes(src_dyn, Z_t, lt["A_t"], Z_n)

    # Perturb initial offset by +0.20 to simulate outlier-contaminated initialization
    c_pert = c0 + np.array([[0.20, -0.15, 0.10, -0.10]])
    for n_it in (1, 2, 3, 5):
        rep = run_iterative_probabilistic_inference(
            src_dyn, Z_t, lt["A_t"], Z_n, Q0, c_pert,
            repr_shift=True, max_iters=n_it, convergence_stopping=False, X_obs=lt["X_next"],
        )
        assert rep.iterations_run <= n_it
        assert np.allclose(rep.Q_final.T @ rep.Q_final, np.eye(K), atol=1e-10)
        assert rep.diverging is False
        assert rep.singular_update is False
        assert rep.compat_report.compatible is True

    # Convergence-based run from c_pert should converge monotonically to the SAME interior MLE/MAP basin as from c0
    rep_conv_pert = run_iterative_probabilistic_inference(
        src_dyn, Z_t, lt["A_t"], Z_n, Q0, c_pert,
        repr_shift=True, max_iters=10, convergence_stopping=True, X_obs=lt["X_next"],
    )
    rep_conv_clean = run_iterative_probabilistic_inference(
        src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0,
        repr_shift=True, max_iters=10, convergence_stopping=True, X_obs=lt["X_next"],
    )
    assert rep_conv_pert.converged is True
    assert rep_conv_pert.map_monotone_ok is True
    assert rep_conv_pert.trace[-1].map_loglik >= rep_conv_pert.trace[0].map_loglik - 1e-10
    assert float(np.linalg.norm(rep_conv_pert.c_final - rep_conv_clean.c_final)) < 0.05
    assert float(np.linalg.norm(rep_conv_pert.c_final - rep_conv_clean.c_final)) < float(np.linalg.norm(c_pert - c0))


def test_14_degenerate_responsibilities_and_c7_c7b_rejection_after_em():
    """Verify C7_non_isomorphic & C7b_reconstruct remain REJECTED after iterative inference
    (no false compatibility inflation) and degenerate responsibilities are explicitly flagged."""
    from models.probabilistic_diagnostics import run_iterative_probabilistic_inference

    ag, eid = _build_source_agent(8825)
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    K = src_wm.n_latent

    # C7_non_isomorphic
    log_c7 = CLUSTER_D_INCOMPAT.collect_telemetry_log(SHIFT_BUDGET, 882570)
    xm = np.mean(log_c7["X_next"], axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(log_c7["X_next"] - xm, full_matrices=False)
    W_t = Vt[:K].T
    Z_t7 = (log_c7["X_t"] - xm) @ W_t
    Z_n7 = (log_c7["X_next"] - xm) @ W_t
    probe = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)
    Q7, c7, _ = probe._align_source_dynamics_procrustes(src_dyn, Z_t7, log_c7["A_t"], Z_n7)

    rep7 = run_iterative_probabilistic_inference(
        src_dyn, Z_t7, log_c7["A_t"], Z_n7, Q7, c7, repr_shift=True, max_iters=5, X_obs=log_c7["X_next"]
    )
    assert rep7.compat_report.compatible is False
    assert rep7.constraint_report.decision == "INSUFFICIENT_EVIDENCE"

    # C7b_reconstruct
    log_c7b = CLUSTER_C7B_RECONSTRUCT.collect_telemetry_log(SHIFT_BUDGET, 882580)
    Z_t7b = src_wm.encode(log_c7b["X_t"], eid=eid)
    Z_n7b = src_wm.encode(log_c7b["X_next"], eid=eid)
    rep7b = run_iterative_probabilistic_inference(
        src_dyn, Z_t7b, log_c7b["A_t"], Z_n7b, np.eye(K), np.zeros((1, K)), repr_shift=False, max_iters=5
    )
    assert rep7b.compat_report.compatible is False
    assert rep7b.degenerate_responsibilities is True
    assert rep7b.constraint_report.decision == "INSUFFICIENT_EVIDENCE"


def test_15_c01_c2_and_determinism_and_ablation_flags():
    """Verify deterministic reproducibility, C01 mutation handling, C2 repr-only handling,
    and A/B/C/D ablation flag independence in TransferDecisionEngine."""
    from experiments.phase19d_experiments import CLUSTER_C3_DYN_ONLY
    from prototype.ops_env import CLUSTER_B_MIGRATED

    ag, eid = _build_source_agent(8826)
    log_c2 = CLUSTER_B_MIGRATED.collect_telemetry_log(SHIFT_BUDGET, 882620)
    log_c01 = CLUSTER_C3_DYN_ONLY.collect_telemetry_log(SHIFT_BUDGET, 882630)

    # Config D (combined Stage B + Stage C)
    eng_d = TransferDecisionEngine(
        decoupled_tr_adapt=True, identity_first_align=True,
        use_probabilistic_diagnostics=True, prob_iterative_em=True,
        prob_propagate_uncertainty=True, prob_em_max_iters=3,
    )
    _, _, r_c2_1 = eng_d.diagnose_and_execute(ag.world_model, eid, log_c2["X_t"], log_c2["A_t"], log_c2["X_next"], log_c2["dE"])
    _, _, r_c2_2 = eng_d.diagnose_and_execute(ag.world_model, eid, log_c2["X_t"], log_c2["A_t"], log_c2["X_next"], log_c2["dE"])
    assert r_c2_1.decision == r_c2_2.decision
    assert r_c2_1.boundary_status == r_c2_2.boundary_status
    assert r_c2_1.invariants["rho_bnd"] == r_c2_2.invariants["rho_bnd"]
    assert r_c2_1.boundary_status != "CHANGED"  # No false boundary alarm on C2_repr_only!

    _, _, r_c01 = eng_d.diagnose_and_execute(ag.world_model, eid, log_c01["X_t"], log_c01["A_t"], log_c01["X_next"], log_c01["dE"])
    assert r_c01.boundary_status != "CHANGED"  # No false boundary alarm on C01_dyn_only!

    # Config C (iterative only, uncertainty propagation off) executes cleanly
    eng_c = TransferDecisionEngine(
        decoupled_tr_adapt=True, identity_first_align=True,
        use_probabilistic_diagnostics=True, prob_iterative_em=True,
        prob_propagate_uncertainty=False, prob_em_max_iters=3,
    )
    _, _, r_c = eng_c.diagnose_and_execute(ag.world_model, eid, log_c2["X_t"], log_c2["A_t"], log_c2["X_next"], log_c2["dE"])
    assert r_c.decision in ("PRESERVE", "ADAPT", "RECONSTRUCT", "REJECT")


# ---------------------------------------------------------------------------
# Phase 19G Stage C.1 Tests (Task A: Span Diagnostic, Task B: Fixed Inner Cov)
# ---------------------------------------------------------------------------

def test_16_span_diagnostic_geometries_and_asymmetry():
    """Task A: Verify translation-invariant span diagnostic across symmetric tightening,
    expansion, pure translation shift, unchanged bounds, unverified faces, and asymmetric
    single-face violations (ensuring span never conceals single-face violations)."""
    from models.probabilistic_diagnostics import (
        AlignmentUncertaintyReport,
        ProbabilisticCompatibilityReport,
    )

    ag, eid = _build_source_agent(8831)
    src_dyn = copy.deepcopy(ag.world_model.dynamics[eid])
    K, A = src_dyn.n_latent, src_dyn.n_actions
    # Set exact verified source box [-1.6, 1.6] on faces 0..3 with U_box = I for clean geometric test
    src_dyn.U_box = np.eye(K, dtype=float)
    src_dyn.z_min = np.full(K, -1.60, dtype=float)
    src_dyn.z_max = np.full(K, +1.60, dtype=float)
    src_dyn.src_face_contacts_lo = np.array([20, 20, 20, 20], dtype=int)
    src_dyn.src_face_contacts_hi = np.array([20, 20, 20, 20], dtype=int)
    src_dyn.src_face_contact_std_lo = np.full(K, 0.02, dtype=float)
    src_dyn.src_face_contact_std_hi = np.full(K, 0.02, dtype=float)
    src_dyn.theta_trans[:, 1:, :] = 0.0
    src_dyn.theta_trans[:, 0, :] = 0.0
    src_dyn.theta_trans[1, 0, :] = np.array([+0.5, 0.0, 0.0, 0.0])
    src_dyn.theta_trans[2, 0, :] = np.array([-0.5, 0.0, 0.0, 0.0])

    # Synthetic compatible report with LARGE offset uncertainty (sigma_pos=0.25) but TINY rotation std (0.01)
    al_rep = AlignmentUncertaintyReport(
        repr_shift=True, offset_identifiable=True, rotation_identifiable=True,
        sigma_c_fisher=0.0625 * np.eye(K), sigma_c_sandwich=0.0625 * np.eye(K),
        sigma_omega=1e-4 * np.eye(6), sigma_align_dyn=np.zeros((24, K, K)),
        sigma_pos_box_diag=np.full(K, 0.25), cond_info_c=10.0, cond_info_omega=10.0,
        rank_info_c=K, rank_info_omega=6, sigma_rot_pos_box_diag=np.full(K, 0.01),
    )
    comp_rep = ProbabilisticCompatibilityReport(
        compatible=True, status="COMPATIBLE", reason="compatible_dynamics", f_compat_prob=1.0,
        per_action_d2_per_dim=[1.0] * A, per_action_chi2_sf=[0.5] * A,
        per_action_compatible=[True] * A, max_cov_cond=10.0, all_cov_valid=True,
        alignment_uncertainty=al_rep,
    )

    def _make_clipped_batch(lo_val: float, hi_val: float, shift: float = 0.0):
        Z_t = np.zeros((24, K), dtype=float)
        A_t = np.array([1] * 8 + [2] * 8 + [0] * 8, dtype=int)
        Z_t[:8, 0] = hi_val - 0.10 + shift    # action 1 pushes +0.5 -> clips at hi_val + shift
        Z_t[8:16, 0] = lo_val + 0.10 + shift  # action 2 pushes -0.5 -> clips at lo_val + shift
        Z_t[16:, :] = shift
        Z_n = Z_t.copy()
        Z_n[:8, 0] = hi_val + shift
        Z_n[8:16, 0] = lo_val + shift
        return Z_t, A_t, Z_n

    # 1. Symmetric tightening [-1.15, +1.15] with +0.20 translation shift:
    #    one_sided is masked by sigma_pos=0.25, but span_only & combined detect CHANGED!
    Zt, At, Zn = _make_clipped_batch(-1.15, +1.15, shift=0.20)
    r_one = compare_constraints_probabilistic(src_dyn, Zt, At, Zn, np.eye(K), np.zeros((1, K)), comp_rep, constraint_mode="one_sided")
    r_spn = compare_constraints_probabilistic(src_dyn, Zt, At, Zn, np.eye(K), np.zeros((1, K)), comp_rep, constraint_mode="span_only")
    r_cmb = compare_constraints_probabilistic(src_dyn, Zt, At, Zn, np.eye(K), np.zeros((1, K)), comp_rep, constraint_mode="combined")
    assert r_spn.decision == "CHANGED"
    assert r_cmb.decision == "CHANGED"
    assert r_spn.per_face[0].z_span > 3.2

    # 2. Pure translation-only shift (unchanged box [-1.60, +1.60] shifted by +0.22):
    #    span_only MUST NOT fire CHANGED!
    Zt_tr, At_tr, Zn_tr = _make_clipped_batch(-1.60, +1.60, shift=0.22)
    r_spn_tr = compare_constraints_probabilistic(src_dyn, Zt_tr, At_tr, Zn_tr, np.eye(K), np.zeros((1, K)), comp_rep, constraint_mode="span_only")
    assert r_spn_tr.decision != "CHANGED"
    assert abs(r_spn_tr.per_face[0].delta_span) < 1e-6

    # 3. Expansion [-2.10, +2.10]: span_only & combined detect CHANGED
    Zt_ex, At_ex, Zn_ex = _make_clipped_batch(-2.10, +2.10, shift=0.0)
    r_spn_ex = compare_constraints_probabilistic(src_dyn, Zt_ex, At_ex, Zn_ex, np.eye(K), np.zeros((1, K)), comp_rep, constraint_mode="span_only")
    assert r_spn_ex.decision == "CHANGED"

    # 4. Asymmetric single-face violation with unverified lower face (only hi face verified & tightened to +0.40):
    #    span_only cannot verify span, but combined catches the single-face violation via one_sided!
    src_asym = copy.deepcopy(src_dyn)
    src_asym.src_face_contacts_lo[0] = 0  # lower face unverified!
    Zt_as, At_as, Zn_as = _make_clipped_batch(-1.60, +0.40, shift=0.0)
    r_spn_as = compare_constraints_probabilistic(src_asym, Zt_as, At_as, Zn_as, np.eye(K), np.zeros((1, K)), comp_rep, constraint_mode="span_only")
    r_cmb_as = compare_constraints_probabilistic(src_asym, Zt_as, At_as, Zn_as, np.eye(K), np.zeros((1, K)), comp_rep, constraint_mode="combined")
    assert r_spn_as.per_face[0].span_verified is False
    assert r_spn_as.per_face[0].status == "INSUFFICIENT_EVIDENCE"
    assert r_cmb_as.decision == "CHANGED"  # Span NEVER conceals a single-face violation!


def test_17_fixed_inner_cov_monotonicity_and_stability():
    """Task B: Verify holding Sigma_align_dyn fixed during inner EM eliminates diverging_loglik
    and produces clean non-decreasing likelihood trajectories across max_iters in {1, 2, 3, 5}."""
    from experiments.phase19c_experiments import CLUSTER_C2_CONTROLLABLE
    from models.probabilistic_diagnostics import run_iterative_probabilistic_inference

    ag, eid = _build_source_agent(8832)
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    K = src_wm.n_latent

    lt = CLUSTER_C2_CONTROLLABLE.collect_telemetry_log(SHIFT_BUDGET, 883260)
    xm = np.mean(lt["X_next"], axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(lt["X_next"] - xm, full_matrices=False)
    W_t = Vt[:K].T
    Z_t = (lt["X_t"] - xm) @ W_t
    Z_n = (lt["X_next"] - xm) @ W_t
    probe = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)
    Q0, c0, _ = probe._align_source_dynamics_procrustes(src_dyn, Z_t, lt["A_t"], Z_n)

    for n_it in (1, 2, 3, 5):
        rep = run_iterative_probabilistic_inference(
            src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0,
            repr_shift=True, max_iters=n_it, convergence_stopping=False,
            propagate_uncertainty=True, X_obs=lt["X_next"], fix_inner_align_cov=True,
        )
        assert rep.diverging is False
        assert rep.singular_update is False
        # Every inner iteration step should be non-decreasing (within numerical tolerance)
        for tr in rep.trace[1:]:
            assert tr.delta_loglik >= -1e-2


# ---------------------------------------------------------------------------
# Phase 19G Stage C.2b Tests (Exact Float64 Simplex, Dirichlet-MAP & ECM Monotonicity)
# ---------------------------------------------------------------------------

def test_18_exact_float64_simplex_and_dirichlet_map_prior():
    """Tasks A & B: Verify float64 simplex validation, zero rounding, exact Dirichlet-MAP
    update on rare and empty classes, and exact identity L_MAP == L_obs when alpha == 1.00."""
    from models.probabilistic_diagnostics import (
        dirichlet_log_prior,
        dirichlet_map_pi_update,
        validate_simplex_weights,
    )

    # Invalid simplex inputs raise NumericalValidityError explicitly
    with pytest.raises(NumericalValidityError):
        validate_simplex_weights((0.5, 0.5, 0.1))
    with pytest.raises(NumericalValidityError):
        validate_simplex_weights((0.6, 0.5, -0.1))
    with pytest.raises(NumericalValidityError):
        validate_simplex_weights((0.5, 0.5, 0.0), require_strict_pos=True)
    with pytest.raises(ValueError):
        dirichlet_log_prior((0.7, 0.2, 0.1), dirichlet_alpha=0.95)

    # Empty class (col 2 == 0.0) & rare class (col 1 == 0.05 across N=40)
    R_empty = np.zeros((40, 3), dtype=float)
    R_empty[:, 0] = 1.0
    R_empty[0, 0] = 0.95
    R_empty[0, 1] = 0.05

    # alpha = 1.00 (unregularized MLE): empty class stays 0.0, log_prior == 0.0 identically
    pi_mle = dirichlet_map_pi_update(R_empty, dirichlet_alpha=1.00)
    assert abs(sum(pi_mle) - 1.0) < 1e-14
    assert pi_mle[2] == 0.0
    assert abs(pi_mle[1] - 0.05 / 40.0) < 1e-15
    assert dirichlet_log_prior(pi_mle, dirichlet_alpha=1.00) == 0.0

    # alpha = 1.02 (weak Dirichlet-MAP): empty class strictly positive = 0.02 / 40.06, float64 precision (not rounded!)
    pi_map = dirichlet_map_pi_update(R_empty, dirichlet_alpha=1.02)
    assert abs(sum(pi_map) - 1.0) < 1e-14
    expected_empty = 0.02 / 40.06
    assert abs(pi_map[2] - expected_empty) < 1e-15
    assert pi_map[2] > 0.0
    assert dirichlet_log_prior(pi_map, dirichlet_alpha=1.02) < 0.0  # log(pi) < 0


def test_19_exact_ecm_map_monotonicity_across_alphas_and_conditions():
    """Tasks C & D: Verify exact ECM monotonicity L_MAP^{(t+1)} >= L_MAP^{(t)} - 1e-10
    across alpha in {1.00, 1.02, 1.05}, both repr_shift=False (C3, C5) and repr_shift=True (C2, C6),
    and repeated perturbed initializations, tracking L_observed and L_MAP independently."""
    from experiments.phase19c_experiments import CLUSTER_C2_CONTROLLABLE
    from experiments.phase19d_experiments import CLUSTER_C3_DYN_ONLY
    from models.probabilistic_diagnostics import run_iterative_probabilistic_inference
    from prototype.ops_env import CLUSTER_B_MIGRATED

    ag, eid = _build_source_agent(8833)
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    K = src_wm.n_latent
    probe = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)

    cases = []
    # repr_shift=False: C3_dyn_only & C5_bnd_only (exact cases where Stage C.1 had -0.0041 rounding drop!)
    for name, env, soff in [("C3", CLUSTER_C3_DYN_ONLY, 30), ("C5", CLUSTER_C5_BND_ONLY, 50)]:
        lt = env.collect_telemetry_log(SHIFT_BUDGET, 883300 + soff)
        cases.append((name, src_wm.encode(lt["X_t"], eid=eid), lt["A_t"], src_wm.encode(lt["X_next"], eid=eid),
                      np.eye(K), np.zeros((1, K)), False, lt["X_next"]))
    # repr_shift=True: C2_repr_only (clean & perturbed init) & C6_combined
    for name, env, soff in [("C2", CLUSTER_B_MIGRATED, 20), ("C6", CLUSTER_C2_CONTROLLABLE, 60)]:
        lt = env.collect_telemetry_log(SHIFT_BUDGET, 883300 + soff)
        xm = np.mean(lt["X_next"], axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(lt["X_next"] - xm, full_matrices=False)
        W_t = Vt[:K].T
        Z_t = (lt["X_t"] - xm) @ W_t
        Z_n = (lt["X_next"] - xm) @ W_t
        Q0, c0, _ = probe._align_source_dynamics_procrustes(src_dyn, Z_t, lt["A_t"], Z_n)
        cases.append((name, Z_t, lt["A_t"], Z_n, Q0, c0, True, lt["X_next"]))
        if name == "C2":
            cases.append(("C2_pert", Z_t, lt["A_t"], Z_n, Q0, c0 + np.array([[0.15, -0.12, 0.08, -0.08]]), True, lt["X_next"]))

    for alpha in (1.00, 1.02, 1.05):
        for cname, Z_t, A_t, Z_n, Q0, c0, rsh, X_obs in cases:
            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, A_t, Z_n, Q0, c0,
                repr_shift=rsh, max_iters=8, convergence_stopping=False,
                propagate_uncertainty=True, X_obs=X_obs,
                fix_inner_align_cov=True, dirichlet_alpha=alpha,
            )
            assert em.map_monotone_ok is True, f"MAP monotonicity violated on {cname} alpha={alpha}"
            assert em.diverging is False
            for idx, tr in enumerate(em.trace):
                assert abs(sum(tr.pi) - 1.0) < 1e-12
                assert abs((tr.obs_loglik + tr.log_prior) - tr.map_loglik) < 1e-11
                if alpha == 1.00:
                    assert tr.log_prior == 0.0
                    assert abs(tr.map_loglik - tr.obs_loglik) < 1e-12
                if idx >= 1:
                    assert tr.delta_map_loglik >= -1e-10, f"Negative delta_map_loglik={tr.delta_map_loglik} on {cname} alpha={alpha} it={tr.iteration}"


def test_20_pseudocounts_never_conceal_c7_c7b_degeneracy():
    """Task B & D: Verify Dirichlet pseudocounts (alpha in {1.00, 1.02, 1.05}) NEVER conceal
    degenerate responsibilities or create false compatibility on C7 / C7b."""
    from models.probabilistic_diagnostics import run_iterative_probabilistic_inference

    ag, eid = _build_source_agent(8834)
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    K = src_wm.n_latent
    probe = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)

    log_c7 = CLUSTER_D_INCOMPAT.collect_telemetry_log(SHIFT_BUDGET, 883470)
    xm = np.mean(log_c7["X_next"], axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(log_c7["X_next"] - xm, full_matrices=False)
    W_t = Vt[:K].T
    Z_t7 = (log_c7["X_t"] - xm) @ W_t
    Z_n7 = (log_c7["X_next"] - xm) @ W_t
    Q7, c7, _ = probe._align_source_dynamics_procrustes(src_dyn, Z_t7, log_c7["A_t"], Z_n7)

    log_c7b = CLUSTER_C7B_RECONSTRUCT.collect_telemetry_log(SHIFT_BUDGET, 883480)
    Z_t7b = src_wm.encode(log_c7b["X_t"], eid=eid)
    Z_n7b = src_wm.encode(log_c7b["X_next"], eid=eid)

    for alpha in (1.00, 1.02, 1.05):
        r7 = run_iterative_probabilistic_inference(
            src_dyn, Z_t7, log_c7["A_t"], Z_n7, Q7, c7, repr_shift=True, max_iters=5,
            X_obs=log_c7["X_next"], dirichlet_alpha=alpha,
        )
        assert r7.compat_report.compatible is False
        assert r7.constraint_report.decision == "INSUFFICIENT_EVIDENCE"

        r7b = run_iterative_probabilistic_inference(
            src_dyn, Z_t7b, log_c7b["A_t"], Z_n7b, np.eye(K), np.zeros((1, K)), repr_shift=False, max_iters=5,
            dirichlet_alpha=alpha,
        )
        assert r7b.compat_report.compatible is False
        assert r7b.degenerate_responsibilities is True
        assert r7b.constraint_report.decision == "INSUFFICIENT_EVIDENCE"
