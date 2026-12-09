"""Comprehensive 14-Category Independent & Adversarial Test Suite for Caspian-MinUCD-C
(tests/test_caspian_min_ucd.py).

Strictly uses synthetic unit-test seeds (9901..9910) — ZERO reserved seeds (32001..32100)
or confirmatory seeds touched.
"""
import time
import numpy as np
import pytest

from experiments.phase19d_experiments import CORE_CONDITIONS
from experiments.phase19g_stage_d import _align_target_latents
from experiments.phase19h_stage4_confirmatory import CLUSTER_NONLINEAR_MISSPEC
from models.caspian_min_ucd import (
    CaspianMinUCDC,
    StratumCoveredPriorCalibrator,
    compute_projected_geo_interior_icm,
    evaluate_paired_action_transfer_mask,
    fit_pooled_target_sufficient_stats,
    holm_adjust,
    screen_stage0_gauge_invariants,
)
from models.probabilistic_diagnostics import engram_to_dyn_dict
from models.uncertainty_adequacy import estimate_box_orientation_uncertainty
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL


# 1. Mathematical identity: Generalized ridge-PRESS with unpenalized intercepts (< 1e-12 vs brute-force LOO)
def test_01_generalized_ridge_press_exact_identity():
    rng = np.random.default_rng(9901)
    N, K, A = 40, 4, 5
    Z = rng.standard_normal((N, K))
    act = np.array([i % A for i in range(N)])
    A_true = 0.85 * np.eye(K) + 0.05 * rng.standard_normal((K, K))
    B_true = rng.standard_normal((A, K))
    Zn = Z @ A_true.T + B_true[act] + 0.04 * rng.standard_normal((N, K))
    st = fit_pooled_target_sufficient_stats(Z, act, Zn, n_actions=A, ridge_slope=1e-2, intercept_eps=1e-8)
    assert st.valid_pooled is True
    assert st.rank == K + A

    Phi = np.hstack([Z, np.eye(A)[act]])
    dZ = Zn - Z
    Lam = np.diag([1e-2] * K + [1e-8] * A)
    brute = np.zeros(N)
    for i in range(N):
        m = np.arange(N) != i
        Th_i = np.linalg.solve(Phi[m].T @ Phi[m] + Lam, Phi[m].T @ dZ[m])
        e_i = dZ[i] - Phi[i] @ Th_i
        brute[i] = float(np.sum(e_i * e_i))
    assert np.max(np.abs(st.press_errs_sq - brute)) < 1e-12


# 2. Numerical equivalence: fast E-step vs original E-step inside CaspianMinUCDC
def test_02_numerical_equivalence_fast_vs_orig_estep():
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, 9901 * 100 + 1)
    ag = CaspianOpsAgent(seed=9901, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    wm, dyn = ag.world_model, ag.world_model.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(wm.encode(la["X_t"], eid=eid), la["A_t"], wm.encode(la["X_next"], eid=eid), dyn)
    lt = CORE_CONDITIONS["C2_repr_only"][0].collect_telemetry_log(80, 9902 * 100 + 20)
    Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)

    r_fast = CaspianMinUCDC(use_fast_kernels=True, icm_n_boot=200).diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, box_unc, X_obs=lt["X_next"], seed=9902)
    r_orig = CaspianMinUCDC(use_fast_kernels=False, icm_n_boot=200).diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, box_unc, X_obs=lt["X_next"], seed=9902)
    assert r_fast.action == r_orig.action
    assert r_fast.boundary_decision == r_orig.boundary_decision
    assert abs(r_fast.details["max_z_stat"] - r_orig.details["max_z_stat"]) < 1e-10


# 3 & 4 & 5. Rank deficiency, singular matrices, and extreme leverage (n_a = 1 -> h_ii = 1.0)
def test_03_rank_deficiency_singular_and_extreme_leverage():
    rng = np.random.default_rng(9903)
    N, K, A = 40, 4, 5
    # Action 0 visited only ONCE -> leverage = 1.0 in OLS -> must set valid_pooled = False
    Z = rng.standard_normal((N, K))
    act_na1 = np.array([0] + [1 + (i % 4) for i in range(N - 1)])
    st1 = fit_pooled_target_sufficient_stats(Z, act_na1, Z + 0.05 * rng.standard_normal((N, K)), n_actions=A)
    assert st1.valid_pooled is False
    assert "small_action_stratum" in st1.reason

    # Singular rank-deficient states (Z[:, 3] = Z[:, 0])
    Z_sing = Z.copy()
    Z_sing[:, 3] = Z_sing[:, 0]
    act_bal = np.array([i % A for i in range(N)])
    st2 = fit_pooled_target_sufficient_stats(Z_sing, act_bal, Z_sing + 0.01 * rng.standard_normal((N, K)), n_actions=A)
    assert st2.valid_pooled is False
    assert "rank_deficient" in st2.reason

    # Extreme outlier leverage row
    Z_out = Z.copy()
    Z_out[0] = 1e4 * np.ones(K)
    st3 = fit_pooled_target_sufficient_stats(Z_out, act_bal, Z_out + 0.01 * rng.standard_normal((N, K)), n_actions=A)
    assert st3.valid_pooled is False
    assert "extreme_leverage" in st3.reason


# 6 & 7. Heteroscedasticity & temporal dependence (AR(1) HAC SE)
def test_04_heteroscedasticity_and_temporal_dependence():
    N, K, A = 80, 4, 5
    dyn_f = {
        "theta_trans": np.tile(np.vstack([np.zeros((1, K)), -0.15 * np.eye(K)]), (A, 1, 1)),
        "U_box": np.eye(K), "z_min": np.full(K, -1.6), "z_max": np.full(K, 1.6),
        "sigma_cov_trans": np.tile((0.05 ** 2) * np.eye(K), (A, 1, 1)),
    }
    # Heteroscedastic linear null across 20 independent draws -> p-values uniform, low FP rate
    ps = []
    for s in range(9901, 9921):
        rng = np.random.default_rng(s)
        Z = rng.uniform(-0.8, 0.8, size=(N, K))
        act = np.array([i % A for i in range(N)])
        het_scale = 0.02 + 0.08 * np.abs(Z[:, 0:1])
        Zn = 0.85 * Z + het_scale * rng.standard_normal((N, K))
        icm = compute_projected_geo_interior_icm(Z, act, Zn, dyn_f, n_boot=300, seed=s)
        assert icm["valid"] is True
        ps.append(icm["p_value"])
    assert 0.25 <= float(np.mean(ps)) <= 0.75
    assert float(np.mean([p < 0.0167 for p in ps])) <= 0.15

    # Strongly positively autocorrelated loss differences -> HAC SE handles temporal dependence
    rng = np.random.default_rng(9904)
    e_ar = np.zeros(50)
    for t in range(1, 50):
        e_ar[t] = 0.7 * e_ar[t - 1] + 0.1 * rng.standard_normal()
    pm = evaluate_paired_action_transfer_mask(
        src_errs_sq=0.2 + e_ar, press_errs_sq=0.2 * np.ones(50),
        A_t=np.zeros(50, dtype=int), n_actions=1, valid_pooled=True, alpha=0.05,
    )
    assert pm["counts"] == [50]


# 8. Small calibration strata -> automatic Mondrian conformal fallback
def test_05_small_calibration_strata_conformal_fallback():
    rng = np.random.default_rng(9905)
    cal = StratumCoveredPriorCalibrator(min_cell_n=25)
    # Only 20 samples total -> min_cell_n=25 not met -> must emit mondrian_conformal_fallback
    z = rng.uniform(0.0, 4.0, size=20)
    N_a = np.full(20, 40.0)
    y = (z > 2.0).astype(int)
    cov = np.ones(20, dtype=bool)
    rs = np.zeros(20, dtype=bool)
    cal.fit(z, N_a, y, cov, rs)
    out = cal.predict(z_val=1.2, N_val=40.0, repr_shift=False, deploy_prior=0.70)
    assert out["mode"] == "mondrian_conformal_fallback"
    assert out["prob_covered"] is None
    assert 0.0 < out["conformal_p_value"] <= 1.0


# 9. Nonlinear dynamics (quadratic, cubic, bilinear on I_geo) detected by projected ICM
def test_06_nonlinear_dynamics_quadratic_cubic_bilinear():
    rng = np.random.default_rng(9906)
    N, K, A = 100, 4, 5
    Z = rng.uniform(-0.9, 0.9, size=(N, K))
    act = np.array([i % A for i in range(N)])
    dyn_f = {
        "theta_trans": np.tile(np.vstack([np.zeros((1, K)), -0.15 * np.eye(K)]), (A, 1, 1)),
        "U_box": np.eye(K), "z_min": np.full(K, -1.6), "z_max": np.full(K, 1.6),
        "sigma_cov_trans": np.tile((0.03 ** 2) * np.eye(K), (A, 1, 1)),
    }
    for name, nl in [
        ("quad", 0.18 * (Z ** 2)),
        ("cubic", 0.25 * (Z ** 3)),
        ("bilinear", 0.25 * np.column_stack([Z[:, 0] * Z[:, 1], Z[:, 1] * Z[:, 2], Z[:, 2] * Z[:, 3], Z[:, 3] * Z[:, 0]])),
    ]:
        Zn = 0.85 * Z + nl + 0.03 * rng.standard_normal((N, K))
        res = compute_projected_geo_interior_icm(Z, act, Zn, dyn_f, n_boot=300, seed=9906)
        assert res["valid"] is True and res["p_value"] < 0.0167, f"ICM missed {name}: {res}"


# 10. Harmful transfer: reversed drift A_T = -A_S caught at Stage 0 & C7 rejected
def test_07_harmful_transfer_reversed_drift_and_c7():
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, 9907 * 100 + 1)
    ag = CaspianOpsAgent(seed=9907, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    wm, dyn = ag.world_model, ag.world_model.dynamics[eid]

    # Counterexample 1: A_T = -A_S with identical B_a -> Stage 0 MUST screen out!
    rng = np.random.default_rng(9907)
    N, K, A = 60, 4, 5
    Z = rng.uniform(-0.8, 0.8, size=(N, K))
    act = np.array([i % A for i in range(N)])
    W_s = np.mean(dyn.theta_trans[:, 1:, :], axis=0)
    A_s = np.eye(K) + W_s.T
    b_s = dyn.theta_trans[:, 0, :]
    Zn_rev = Z @ (-A_s).T + b_s[act] + 0.03 * rng.standard_normal((N, K))
    st_rev = fit_pooled_target_sufficient_stats(Z, act, Zn_rev, n_actions=A)
    s0_rev = screen_stage0_gauge_invariants(dyn, st_rev)
    assert s0_rev["screened_out"] is True

    # Non-isomorphic C7 must be rejected (RECONSTRUCT or ABSTAIN, never TRANSFER)
    box_unc = estimate_box_orientation_uncertainty(wm.encode(la["X_t"], eid=eid), la["A_t"], wm.encode(la["X_next"], eid=eid), dyn)
    lt_c7 = CORE_CONDITIONS["C7_non_isomorphic"][0].collect_telemetry_log(80, 9907 * 100 + 70)
    Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt_c7)
    rep_c7 = CaspianMinUCDC(icm_n_boot=200).diagnose(dyn, Z_t, lt_c7["A_t"], Z_n, Q0, c0, rs, box_unc, X_obs=lt_c7["X_next"], seed=9907)
    assert rep_c7.action in ("RECONSTRUCT", "ABSTAIN")


# 11, 12, 13, 14. Calibration covered-prior shift, Holm multiple testing, & deterministic reproducibility
def test_08_covered_prior_holm_and_reproducibility():
    # Holm monotonicity and step-down exactness
    adj = holm_adjust([0.005, 0.02, 0.04, 0.50, 0.80])
    assert abs(adj[0] - 0.025) < 1e-12
    assert abs(adj[1] - 0.08) < 1e-12
    assert adj[2] >= adj[1]

    # StratumCoveredPriorCalibrator with >= 25/cell computes covered prior shift
    rng = np.random.default_rng(9908)
    z = np.concatenate([rng.normal(0.5, 0.5, 100), rng.normal(3.5, 0.5, 100)])
    y = np.array([0] * 100 + [1] * 100)
    cov = np.array([True] * 60 + [False] * 40 + [True] * 95 + [False] * 5)  # asymmetric abstention!
    rs = np.zeros(200, dtype=bool)
    cal = StratumCoveredPriorCalibrator(min_cell_n=25).fit(z, np.full(200, 40.0), y, cov, rs)
    out = cal.predict(z_val=2.0, N_val=40.0, repr_shift=False, deploy_prior=0.50)
    assert out["mode"] == "stratum_covered_prior_platt"
    # True covered prior at pi=0.50 with q1=0.95, q0=0.60 is 0.95/(0.95+0.60) = 0.613 > 0.50!
    assert out["pi_covered_target"] > 0.58

    # Deterministic reproducibility across two independent calls
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, 9909 * 100 + 1)
    ag = CaspianOpsAgent(seed=9909, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    wm, dyn = ag.world_model, ag.world_model.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(wm.encode(la["X_t"], eid=eid), la["A_t"], wm.encode(la["X_next"], eid=eid), dyn)
    lt = CORE_CONDITIONS["C1_unchanged"][0].collect_telemetry_log(80, 9909 * 100 + 10)
    Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
    eng = CaspianMinUCDC(icm_n_boot=200)
    t0 = time.perf_counter()
    r1 = eng.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, box_unc, X_obs=lt["X_next"], seed=9909)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    r2 = eng.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, box_unc, X_obs=lt["X_next"], seed=9909)
    assert r1.action == r2.action and r1.action_mask == r2.action_mask and r1.icm_report == r2.icm_report
    assert dt_ms < 2000.0  # fast single-pass latency sanity check
