"""Phase 19H Stage 4.6G — Adversarial & Mathematical Verification Tests for Caspian-MinUCD-D
(tests/test_caspian_min_ucd_d.py).

Verifies algebraic identities, non-overridable gates, cross-fitting isolation,
temporal-index DWB preservation, conformal fallback bounds, non-silent escalation
invariants, determinism, and Semantic Firewall compliance.

NOTE: Passing these implementation tests verifies algebraic/algorithmic faithfulness
ONLY — NOT empirical validation (deferred to separately authorized Stage 4.6H).
"""
import ast
import inspect
import math
from pathlib import Path
import numpy as np
import pytest

from models.caspian_min_ucd_d import (
    CalibrationResult,
    CalibrationStatus,
    CaspianMinUCDD,
    NonNumericSentinel,
    StratumPlattConformalCalibrator,
    apply_non_silent_escalation_guard,
    build_bartlett_dwb_matrix,
    compute_dwb_geo_interior_icm,
    compute_rotation_nuisance_variance,
    dwb_block_length,
    estimate_cross_fitted_target_interior,
    fit_pooled_target_sufficient_stats_d,
)
from models.uncertainty_adequacy import estimate_box_orientation_uncertainty
from models.world_model import CaspianWorldModel


def _make_synthetic_cal_data(
    n0_f: int = 40, n1_f: int = 40, n0_t: int = 40, n1_t: int = 40,
    q0_f: float = 0.90, q1_f: float = 0.85, q0_t: float = 0.90, q1_t: float = 0.80,
    sep_f: float = 2.5, sep_t: float = 1.5, seed: int = 123,
):
    rng = np.random.default_rng(seed)
    zs, Ns, ys, covs, rss = [], [], [], [], []
    specs = [
        (False, 0, n0_f, q0_f, 0.0),
        (False, 1, n1_f, q1_f, sep_f),
        (True, 0, n0_t, q0_t, 0.0),
        (True, 1, n1_t, q1_t, sep_t),
    ]
    for rs_flag, y_val, n_cnt, q_rate, shift in specs:
        z_blk = rng.normal(shift, 1.0, size=n_cnt)
        N_blk = rng.choice([40.0, 80.0, 120.0], size=n_cnt)
        y_blk = np.full(n_cnt, y_val, dtype=int)
        n_cov = int(round(n_cnt * q_rate))
        c_blk = np.zeros(n_cnt, dtype=bool)
        c_blk[:n_cov] = True
        rs_blk = np.full(n_cnt, rs_flag, dtype=bool)
        zs.append(z_blk); Ns.append(N_blk); ys.append(y_blk); covs.append(c_blk); rss.append(rs_blk)
    return (
        np.concatenate(zs), np.concatenate(Ns), np.concatenate(ys),
        np.concatenate(covs), np.concatenate(rss),
    )


def _make_linear_dyn_and_data(
    N: int = 80, K: int = 4, A: int = 5, state_bound_src: float = 1.6,
    state_bound_tgt: float = 1.6, noise_s: float = 0.03, nl_mode: str = "linear",
    ma1_alpha: float = 0.0, seed: int = 42,
):
    rng = np.random.default_rng(seed)
    A_true = np.diag([0.82, 0.78, 0.85, 0.75])
    # Fixed deterministic action-effect matrix (shared across source & target in test_18_19)
    B_true = np.array([
        [0.18, -0.10, 0.08, -0.06],
        [-0.16, 0.14, -0.09, 0.07],
        [0.08, 0.16, -0.15, 0.10],
        [-0.09, -0.14, 0.17, -0.12],
        [0.05, -0.05, 0.06, 0.16],
    ], dtype=float)[:A, :K]
    theta_trans = np.zeros((A, K + 1, K), dtype=float)
    sigma_cov = np.zeros((A, K, K), dtype=float)
    for a in range(A):
        theta_trans[a, 0, :] = B_true[a]
        theta_trans[a, 1:, :] = (A_true - np.eye(K)).T
        sigma_cov[a] = (noise_s ** 2) * np.eye(K)

    dyn_f = {
        "theta_trans": theta_trans,
        "sigma_cov_trans": sigma_cov,
        "U_box": np.eye(K),
        "z_min": np.full(K, -state_bound_src),
        "z_max": np.full(K, state_bound_src),
    }
    Z_t = np.zeros((N, K), dtype=float)
    Z_next = np.zeros((N, K), dtype=float)
    A_t = np.arange(N, dtype=int) % A
    # Episodic exploration covering realistic interior support [-1.0, 1.0]
    s = rng.uniform(-0.9, 0.9, size=K)
    prev_eps = np.zeros(K, dtype=float)
    for t in range(N):
        if t > 0 and t % 10 == 0:
            s = rng.uniform(-0.95, 0.95, size=K)
            prev_eps = np.zeros(K, dtype=float)
        Z_t[t] = np.clip(s, -state_bound_tgt, state_bound_tgt)
        a = int(A_t[t])
        eps = rng.normal(0.0, noise_s, size=K)
        nl = np.zeros(K, dtype=float)
        if nl_mode == "quad":
            nl = 0.18 * (Z_t[t] ** 2) * np.array([1.0, -1.0, 1.0, -1.0])
        elif nl_mode == "cubic":
            nl = 0.30 * (Z_t[t] ** 3)
        elif nl_mode == "bilinear":
            nl = 0.30 * np.array([Z_t[t][0] * Z_t[t][1], Z_t[t][1] * Z_t[t][2], Z_t[t][2] * Z_t[t][3], Z_t[t][3] * Z_t[t][0]])
        s_next = np.clip(A_true @ Z_t[t] + B_true[a] + nl + eps + ma1_alpha * prev_eps, -state_bound_tgt, state_bound_tgt)
        Z_next[t] = s_next
        prev_eps = eps
        s = s_next
    return None, dyn_f, Z_t, A_t, Z_next


# 1. Per-stratum calibration isolation
def test_01_per_stratum_calibration_isolation():
    z, N, y, cov, rs = _make_synthetic_cal_data(seed=101)
    cal1 = StratumPlattConformalCalibrator().fit(z, N, y, cov, rs)
    # Perturb ONLY repr_shift=True rows dramatically
    z2 = z.copy()
    z2[rs] += 5.0
    cal2 = StratumPlattConformalCalibrator().fit(z2, N, y, cov, rs)

    r1_f = cal1.predict(1.2, 40.0, repr_shift=False, deploy_prior=0.40, prior_type="covered")
    r2_f = cal2.predict(1.2, 40.0, repr_shift=False, deploy_prior=0.40, prior_type="covered")
    assert r1_f.status == CalibrationStatus.VALID_STRATUM_PLATT
    assert r1_f.prob_covered == r2_f.prob_covered
    assert cal1.strata[False].beta_hat == cal2.strata[False].beta_hat
    # Meanwhile repr_shift=True stratum MUST have changed
    assert cal1.strata[True].alpha_hat != cal2.strata[True].alpha_hat


# 2. Explicit prior_type contract & exact hand-computed Bayes-odds reference
def test_02_prior_type_contract_and_no_mixing():
    z, N, y, cov, rs = _make_synthetic_cal_data(q0_f=0.95, q1_f=0.65, n0_f=60, n1_f=60, seed=102)
    cal = StratumPlattConformalCalibrator().fit(z, N, y, cov, rs)

    with pytest.raises(ValueError):
        cal.predict(1.0, 40.0, False, deploy_prior=0.50, prior_type=None)
    with pytest.raises(ValueError):
        cal.predict(1.0, 40.0, False, deploy_prior=0.50, prior_type="marginal")

    res_unc = cal.predict(1.2, 40.0, False, deploy_prior=0.70, prior_type="unconditional")
    res_cov = cal.predict(1.2, 40.0, False, deploy_prior=0.70, prior_type="covered")
    assert res_unc.status == CalibrationStatus.VALID_STRATUM_PLATT
    assert res_cov.status == CalibrationStatus.VALID_STRATUM_PLATT
    # Because q1 < q0, unconditional prior=0.70 maps to strictly lower covered prior than 0.70
    assert res_unc.pi_covered_target < 0.70
    assert res_cov.pi_covered_target == 0.70
    assert res_unc.prob_covered < res_cov.prob_covered

    # Exact hand-computed reference check
    st = cal.strata[False]
    pi_cov_ref = (0.70 * st.q1_hat) / (0.70 * st.q1_hat + 0.30 * st.q0_hat)
    g_ref = st.alpha_hat + st.beta_hat * 1.2 + st.gamma_hat * math.log(40.0)
    logit_cal = math.log(st.pi_cal_cov / (1.0 - st.pi_cal_cov))
    logit_tgt = math.log(pi_cov_ref / (1.0 - pi_cov_ref))
    p_ref = 1.0 / (1.0 + math.exp(-(g_ref - logit_cal + logit_tgt)))
    assert abs(res_unc.prob_covered - p_ref) <= 1e-5


# 3. Insufficient class counts & non-overridable gate
def test_03_insufficient_class_counts_non_overridable():
    # Verify __init__ exposes no min_cell_n override
    sig = inspect.signature(StratumPlattConformalCalibrator.__init__)
    assert "min_cell_n" not in sig.parameters
    assert StratumPlattConformalCalibrator.MIN_COVERED_CLASS_N == 25

    z, N, y, cov, rs = _make_synthetic_cal_data(n0_f=24, n1_f=40, q0_f=1.0, q1_f=1.0, seed=103)
    cal = StratumPlattConformalCalibrator().fit(z, N, y, cov, rs)
    res = cal.predict(1.0, 40.0, False, deploy_prior=0.50, prior_type="covered")
    # n0_cov=24 < 25 fails Platt, but >= 19 yields MONDRIAN_CONFORMAL_ONLY
    assert res.status == CalibrationStatus.MONDRIAN_CONFORMAL_ONLY
    assert isinstance(res.prob_covered, NonNumericSentinel)
    assert res.confidence_certified is False


# 4. Active delta-method SE(delta_q) > 0.20 gate failure (NO manual mutation!)
def test_04_delta_method_se_gate_failure():
    # n0_f=80, n1_f=80, q=0.35 => k0_cov=28 >= 25, k1_cov=28 >= 25,
    # q_hat = 29/82 = 0.3537 => SE(delta_q) = sqrt(2*(1-0.3537)/(80*0.3537)) = 0.2137 > 0.20!
    z, N, y, cov, rs = _make_synthetic_cal_data(n0_f=80, n1_f=80, q0_f=0.35, q1_f=0.35, seed=104)
    cal = StratumPlattConformalCalibrator().fit(z, N, y, cov, rs)
    st = cal.strata[False]
    assert st.n0_cov >= 25 and st.n1_cov >= 25
    q0_ref = (st.n0_cov + 1.0) / (st.n0_total + 2.0)
    q1_ref = (st.n1_cov + 1.0) / (st.n1_total + 2.0)
    se_ref = math.sqrt((1.0 - q1_ref) / (st.n1_total * q1_ref) + (1.0 - q0_ref) / (st.n0_total * q0_ref))
    assert abs(st.delta_q_se - se_ref) <= 1e-12
    assert st.delta_q_se > StratumPlattConformalCalibrator.MAX_DELTA_Q_SE  # Naturally exceeds 0.20!

    r_unc = cal.predict(1.0, 40.0, False, deploy_prior=0.50, prior_type="unconditional")
    r_cov = cal.predict(1.0, 40.0, False, deploy_prior=0.50, prior_type="covered")
    assert r_unc.status == CalibrationStatus.MONDRIAN_CONFORMAL_ONLY
    assert "delta_q_se" in r_unc.reason
    assert r_cov.status == CalibrationStatus.VALID_STRATUM_PLATT


# 5b. Complete separation & insignificant Wald slope (z <= 2.0) rejected
def test_05b_complete_separation_and_insignificant_wald_slope():
    # Complete separation: all y=0 have z <= -1, all y=1 have z >= +5
    z_sep = np.concatenate([np.linspace(-3.0, -1.0, 30), np.linspace(5.0, 7.0, 30)])
    N_sep = np.full(60, 40.0)
    y_sep = np.array([0] * 30 + [1] * 30, dtype=int)
    cov_sep = np.ones(60, dtype=bool)
    rs_sep = np.zeros(60, dtype=bool)
    cal_sep = StratumPlattConformalCalibrator().fit(z_sep, N_sep, y_sep, cov_sep, rs_sep)
    assert cal_sep.strata[False].platt_fitted is False
    assert "complete_separation" in cal_sep.strata[False].platt_reason

    # Noisy near-zero positive slope (sep_f = 0.05 => Wald z <= 2.0) must be rejected
    z_nz, N_nz, y_nz, c_nz, rs_nz = _make_synthetic_cal_data(n0_f=35, n1_f=35, q0_f=1.0, q1_f=1.0, sep_f=0.05, seed=1051)
    cal_nz = StratumPlattConformalCalibrator().fit(z_nz, N_nz, y_nz, c_nz, rs_nz)
    assert cal_nz.strata[False].platt_fitted is False


# 5c. Out-of-support query rejected to conformal fallback (no blind Platt extrapolation)
def test_05c_out_of_support_query_rejected_to_conformal():
    z, N, y, cov, rs = _make_synthetic_cal_data(n0_f=50, n1_f=50, q0_f=0.90, q1_f=0.90, seed=1052)
    cal = StratumPlattConformalCalibrator().fit(z, N, y, cov, rs)
    st = cal.strata[False]
    r_oos = cal.predict(st.z_max_cal + 2.0, 40.0, False, deploy_prior=0.50, prior_type="covered")
    assert r_oos.status == CalibrationStatus.MONDRIAN_CONFORMAL_ONLY
    assert r_oos.out_of_support is True
    assert isinstance(r_oos.prob_covered, NonNumericSentinel)


# 5. Non-positive Platt slope rejected
def test_05_non_positive_platt_slope_rejected():
    z, N, y, cov, rs = _make_synthetic_cal_data(sep_f=-2.5, seed=105)
    cal = StratumPlattConformalCalibrator().fit(z, N, y, cov, rs)
    assert cal.strata[False].platt_fitted is False
    assert "non_positive_platt_slope" in cal.strata[False].platt_reason
    res = cal.predict(1.0, 40.0, False, deploy_prior=0.50, prior_type="covered")
    assert res.status == CalibrationStatus.MONDRIAN_CONFORMAL_ONLY
    assert isinstance(res.prob_covered, NonNumericSentinel)


# 6. Calibration numerical instability & invalid inputs
@pytest.mark.parametrize("bad_z,bad_N,bad_pi", [
    (float("nan"), 40.0, 0.5),
    (float("inf"), 40.0, 0.5),
    (1.0, -5.0, 0.5),
    (1.0, 40.0, 0.0),
    (1.0, 40.0, 1.0),
    (1.0, 40.0, float("nan")),
])
def test_06_calibration_numerical_instability_and_bad_inputs(bad_z, bad_N, bad_pi):
    z, N, y, cov, rs = _make_synthetic_cal_data(seed=106)
    cal = StratumPlattConformalCalibrator().fit(z, N, y, cov, rs)
    res = cal.predict(bad_z, bad_N, False, deploy_prior=bad_pi, prior_type="covered")
    assert res.status in (CalibrationStatus.CALIBRATION_INVALID, CalibrationStatus.MONDRIAN_CONFORMAL_ONLY)
    assert isinstance(res.prob_covered, NonNumericSentinel)


# 7. Typed NonNumericSentinel forbids silent coercion (prob or 0.5)
def test_07_typed_sentinel_forbids_silent_coercion():
    s = NonNumericSentinel("CALIBRATION_INVALID", "test")
    with pytest.raises(TypeError):
        _ = s or 0.5
    with pytest.raises(TypeError):
        float(s)
    with pytest.raises(TypeError):
        int(s)
    with pytest.raises(TypeError):
        _ = s > 0.5


# 8. Cross-fitting fold isolation & zero leakage (Z_next absent from API!)
def test_08_cross_fitting_fold_isolation_and_zero_leakage():
    sig = inspect.signature(estimate_cross_fitted_target_interior)
    assert "Z_next" not in sig.parameters  # Structural guarantee of zero residual leakage

    _, dyn_f, Z_t, A_t, _ = _make_linear_dyn_and_data(N=80, seed=108)
    sig_al = np.full(4, 0.01)
    S_eps = (0.03 ** 2) * np.eye(4)
    rep1 = estimate_cross_fitted_target_interior(Z_t, A_t, dyn_f, sig_al, S_eps)

    # Mutate sample 0's Z_t massively -> fold 0's own bounds (L_bounds[0], U_bounds[0]) MUST be bit-identical!
    Z_mut = Z_t.copy()
    Z_mut[0] = 999.0
    rep2 = estimate_cross_fitted_target_interior(Z_mut, A_t, dyn_f, sig_al, S_eps)
    assert np.array_equal(rep1.L_bounds[0], rep2.L_bounds[0])
    assert np.array_equal(rep1.U_bounds[0], rep2.U_bounds[0])
    assert len(np.unique(rep1.fold_ids)) == 5


# 9. Target-support estimation under tight wall clipping (1.05 inside 1.60)
def test_09_target_support_under_tight_wall_clipping():
    _, dyn_f, Z_t, A_t, _ = _make_linear_dyn_and_data(N=80, state_bound_src=1.6, state_bound_tgt=1.05, seed=109)
    sig_al = np.full(4, 0.01)
    S_eps = (0.03 ** 2) * np.eye(4)
    rep = estimate_cross_fitted_target_interior(Z_t, A_t, dyn_f, sig_al, S_eps)
    # Intersected upper bounds must be strictly <= 1.05 (tighter than source 1.60!)
    assert float(np.max(rep.U_bounds)) <= 1.05 + 1e-9
    assert float(np.min(rep.L_bounds)) >= -1.05 - 1e-9


# 10. F-03: Non-double-counted sigma_tot = sqrt(max(sigma_trans^2, sigma_eps_box_diag) + sigma_align^2)
def test_10_boundary_measurement_noise_and_combined_sigma_tot():
    _, dyn_f, Z_t, A_t, _ = _make_linear_dyn_and_data(N=80, noise_s=0.04, seed=110)
    sig_al = np.array([0.02, 0.03, 0.01, 0.02])

    # Case 1: Equal process & target residual noise -> NO sqrt(2) double-counting!
    S_eps_eq = (0.04 ** 2) * np.eye(4)
    rep_eq = estimate_cross_fitted_target_interior(Z_t, A_t, dyn_f, sig_al, S_eps_eq)
    expected_eq = np.sqrt(0.04 ** 2 + sig_al ** 2)
    assert np.allclose(rep_eq.sigma_tot[0], expected_eq, atol=1e-12)

    # Case 2: Excess measurement noise (0.06 > 0.04) -> takes max(0.04^2, 0.06^2) + sig_al^2
    S_eps_hi = (0.06 ** 2) * np.eye(4)
    rep_hi = estimate_cross_fitted_target_interior(Z_t, A_t, dyn_f, sig_al, S_eps_hi)
    expected_hi = np.sqrt(0.06 ** 2 + sig_al ** 2)
    assert np.allclose(rep_hi.sigma_tot[0], expected_hi, atol=1e-12)

    # Case 3: Large alignment noise dominates box halfwidth -> ICM_INSUFFICIENT_INTERIOR
    rep_noisy = estimate_cross_fitted_target_interior(Z_t, A_t, dyn_f, np.full(4, 0.60), S_eps_eq)
    assert rep_noisy.valid is False
    assert rep_noisy.status == "ICM_INSUFFICIENT_INTERIOR"
    assert rep_noisy.reason == "alignment_noise_dominates_box_halfwidth"


# 11. Insufficient interior observations (< 20)
def test_11_insufficient_interior_observations():
    _, dyn_f, Z_t, A_t, _ = _make_linear_dyn_and_data(N=18, seed=111)
    rep = estimate_cross_fitted_target_interior(Z_t, A_t, dyn_f, np.full(4, 0.01), (0.03 ** 2) * np.eye(4))
    assert rep.valid is False
    assert rep.status == "ICM_INSUFFICIENT_INTERIOR"


# 12. F-02: Rotation-induced nuisance uncertainty (cov_omega), missing cov_omega, & translation invariance
def test_12_rotation_nuisance_gate_and_missing_cov_omega():
    _, dyn_f, Z_t, A_t, Z_next = _make_linear_dyn_and_data(N=100, noise_s=0.03, seed=112)
    S_eps = (0.03 ** 2) * np.eye(4)
    int_rep = estimate_cross_fitted_target_interior(Z_t, A_t, dyn_f, np.full(4, 0.005), S_eps)
    assert int_rep.valid is True

    # 12a. Missing cov_omega under repr_shift=True MUST fail closed -> ICM_NUISANCE_UNIDENTIFIED
    icm_miss = compute_dwb_geo_interior_icm(Z_t, A_t, Z_next, dyn_f, int_rep, S_eps, cov_omega=None, repr_shift=True, n_boot=50, seed=1)
    assert icm_miss["valid"] is False
    assert icm_miss["status"] == "ICM_NUISANCE_UNIDENTIFIED"

    # 12b. Non-PSD cov_omega MUST fail closed -> ICM_NUISANCE_UNIDENTIFIED
    bad_cov = -0.1 * np.eye(6)
    icm_bad = compute_dwb_geo_interior_icm(Z_t, A_t, Z_next, dyn_f, int_rep, S_eps, cov_omega=bad_cov, repr_shift=True, n_boot=50, seed=1)
    assert icm_bad["valid"] is False
    assert icm_bad["status"] == "ICM_NUISANCE_UNIDENTIFIED"

    # 12c. High rotation uncertainty cov_omega -> ICM_NUISANCE_DOMINATED
    high_cov = 0.05 * np.eye(6)
    icm_hi = compute_dwb_geo_interior_icm(Z_t, A_t, Z_next, dyn_f, int_rep, S_eps, cov_omega=high_cov, repr_shift=True, tau_nuis=0.25, n_boot=50, seed=1)
    assert icm_hi["valid"] is False
    assert icm_hi["status"] == "ICM_NUISANCE_DOMINATED"

    # 12d. Low rotation uncertainty cov_omega -> passes cleanly, independent of translation sigma_pos_box_diag!
    low_cov = 1e-5 * np.eye(6)
    icm_lo = compute_dwb_geo_interior_icm(Z_t, A_t, Z_next, dyn_f, int_rep, S_eps, cov_omega=low_cov, repr_shift=True, tau_nuis=0.25, n_boot=50, seed=1)
    assert icm_lo["valid"] is True
    assert icm_lo["nuisance_ratio"] < 0.25

    # 12e. Exact zero rotation nuisance when repr_shift=False
    ok_ns, _, v_ns = compute_rotation_nuisance_variance(Z_t[int_rep.idx_int], A_t[int_rep.idx_int], dyn_f, cov_omega=None, repr_shift=False)
    assert ok_ns is True and v_ns == 0.0


# 13. Temporal ordering & block-length rule preservation
@pytest.mark.parametrize("n_int,expected_l", [(8, 2), (20, 3), (27, 3), (28, 4), (64, 4), (65, 5)])
def test_13_temporal_ordering_and_block_length(n_int, expected_l):
    assert dwb_block_length(n_int) == expected_l

    # Non-contiguous original indices [0, 1, 5, 6] with l_n = 3:
    # |t_1 - t_2| = |1 - 5| = 4 >= 3 => W[1, 2] MUST be 0.0 (unlike compressed |1 - 2| = 1!)
    W = build_bartlett_dwb_matrix(np.array([0, 1, 5, 6]), block_len=3)
    assert abs(W[0, 1] - (1.0 - 1.0 / 3.0)) <= 1e-12
    assert W[1, 2] == 0.0
    assert abs(W[2, 3] - (1.0 - 1.0 / 3.0)) <= 1e-12


# 14. DWB-ICM behavior under MA(1) dependence & quad/cubic/bilinear nonlinearities
def test_14_dwb_behavior_under_ma1_and_nonlinearity():
    _, dyn_lin, Z_t, A_t, Z_n = _make_linear_dyn_and_data(N=120, noise_s=0.03, ma1_alpha=-0.35, seed=114)
    sig_al = np.full(4, 0.005)
    S_eps = (0.03 ** 2) * np.eye(4)
    int_lin = estimate_cross_fitted_target_interior(Z_t, A_t, dyn_lin, sig_al, S_eps)
    assert int_lin.valid is True
    assert np.all(np.diff(int_lin.idx_int) > 0)
    icm_lin = compute_dwb_geo_interior_icm(Z_t, A_t, Z_n, dyn_lin, int_lin, S_eps, cov_omega=np.zeros((6, 6)), repr_shift=False, n_boot=300, seed=114)
    assert icm_lin["valid"] is True
    assert icm_lin["p_value"] > 0.0167

    # Quad, cubic, AND bilinear nonlinearities must be rejected
    for mode in ("quad", "cubic", "bilinear"):
        _, dyn_nl, Z_nl, A_nl, Zn_nl = _make_linear_dyn_and_data(N=120, noise_s=0.03, nl_mode=mode, seed=115)
        int_nl = estimate_cross_fitted_target_interior(Z_nl, A_nl, dyn_nl, sig_al, S_eps)
        assert int_nl.valid is True
        icm_nl = compute_dwb_geo_interior_icm(Z_nl, A_nl, Zn_nl, dyn_nl, int_nl, S_eps, cov_omega=np.zeros((6, 6)), repr_shift=False, n_boot=300, seed=115)
        assert icm_nl["valid"] is True
        assert icm_nl["p_value"] < 0.05


# 15 & 16. Conformal minimum-count enforcement & brute-force reference + non-posterior contract
def test_15_16_conformal_min_count_and_non_posterior():
    z18, N18, y18, cov18, rs18 = _make_synthetic_cal_data(n0_f=18, n1_f=18, q0_f=1.0, q1_f=1.0, seed=115)
    cal18 = StratumPlattConformalCalibrator().fit(z18, N18, y18, cov18, rs18)
    r18 = cal18.predict(2.0, 40.0, False, deploy_prior=None)
    assert r18.status == CalibrationStatus.CALIBRATION_INVALID
    assert r18.conformal_prediction_set is None
    assert isinstance(r18.prob_covered, NonNumericSentinel)

    z19, N19, y19, cov19, rs19 = _make_synthetic_cal_data(n0_f=19, n1_f=19, q0_f=1.0, q1_f=1.0, seed=116)
    cal19 = StratumPlattConformalCalibrator().fit(z19, N19, y19, cov19, rs19)
    null_ref = z19[(~rs19) & cov19 & (y19 == 0)]
    q_val = float(np.max(null_ref) + 1.0)
    r19 = cal19.predict(q_val, 40.0, False, deploy_prior=None, alpha_conf=0.05)
    assert r19.status == CalibrationStatus.MONDRIAN_CONFORMAL_ONLY
    assert abs(r19.conformal_p_value - (1.0 / 20.0)) <= 1e-12
    assert r19.conformal_prediction_set == (1,)
    assert isinstance(r19.prob_covered, NonNumericSentinel)
    with pytest.raises(TypeError):
        float(r19.prob_covered)


# 15b. Conformal exact tie-handling (conservative >= comparison)
def test_15b_conformal_exact_ties_conservative():
    # All 19 null scores tied at 1.0; querying z=1.0 must include all 19 ties => p_conf = (1+19)/(1+19) = 1.0
    z_t = np.concatenate([np.full(19, 1.0), np.full(19, 3.0)])
    N_t = np.full(38, 40.0)
    y_t = np.array([0] * 19 + [1] * 19, dtype=int)
    c_t = np.ones(38, dtype=bool)
    rs_t = np.zeros(38, dtype=bool)
    cal = StratumPlattConformalCalibrator().fit(z_t, N_t, y_t, c_t, rs_t)
    r_tie = cal.predict(1.0, 40.0, False, deploy_prior=None, alpha_conf=0.05)
    assert r_tie.status == CalibrationStatus.MONDRIAN_CONFORMAL_ONLY
    assert abs(r_tie.conformal_p_value - 1.0) <= 1e-12
    assert r_tie.conformal_prediction_set == (0, 1)


# 17. Exhaustive Non-Silent-Escalation Invariant across ALL 64 combinations + action in safe_set!
@pytest.mark.parametrize("icm_status", ["ok", "ICM_INSUFFICIENT_INTERIOR", "ICM_NUISANCE_DOMINATED", "ICM_NUISANCE_UNIDENTIFIED"])
@pytest.mark.parametrize("cal_status", [None, CalibrationStatus.VALID_STRATUM_PLATT, CalibrationStatus.MONDRIAN_CONFORMAL_ONLY, CalibrationStatus.CALIBRATION_INVALID])
@pytest.mark.parametrize("proposed_action", ["TRANSFER", "PARTIAL_TRANSFER", "RECONSTRUCT", "ABSTAIN"])
def test_17_non_silent_escalation_exhaustive(icm_status, cal_status, proposed_action):
    cal_res = None
    if cal_status is not None:
        cal_res = CalibrationResult(
            status=cal_status, reason="test", repr_shift=False, prior_type="covered",
            prob_covered=0.8 if cal_status == CalibrationStatus.VALID_STRATUM_PLATT else NonNumericSentinel(cal_status.value, "test"),
            pi_covered_target=0.5, conformal_p_value=0.2, conformal_prediction_set=(0, 1),
            stratum_counts={}, delta_q_se=0.1, confidence_certified=(cal_status == CalibrationStatus.VALID_STRATUM_PLATT),
        )
    trace = []
    act, bnd, safe_set, conf_cert, _ = apply_non_silent_escalation_guard(
        proposed_action, "UNCHANGED", icm_status, cal_res, trace
    )
    # F-01 HARD INVARIANT: returned action MUST ALWAYS belong to declared safe_set!
    assert act in safe_set
    forbidden_state = (
        (icm_status != "ok")
        or (cal_status is None)
        or (cal_status in (CalibrationStatus.CALIBRATION_INVALID, CalibrationStatus.MONDRIAN_CONFORMAL_ONLY))
    )
    if forbidden_state:
        assert act not in ("TRANSFER", "PARTIAL_TRANSFER")
        assert conf_cert is False
        assert safe_set == ("RECONSTRUCT", "ABSTAIN")
    if cal_status == CalibrationStatus.CALIBRATION_INVALID:
        assert bnd == "INSUFFICIENT_EVIDENCE"


# 18b & 18c. NaN/Inf at diagnose() boundary & missing calibrator fail-closed
def test_18b_18c_nan_inf_and_missing_calibrator_fail_closed():
    _, _, X_src, A_src, Xn_src = _make_linear_dyn_and_data(N=200, state_bound_src=1.6, state_bound_tgt=1.6, seed=1181)
    wm = CaspianWorldModel(in_dim=4, n_latent=4, n_actions=5, seed=118, boundary_aware=True, basis_sync=True)
    eid = wm.observe_transitions(X_src, A_src, Xn_src, np.zeros(len(X_src)))
    engram = wm.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(wm.encode(X_src, eid=eid), A_src, wm.encode(Xn_src, eid=eid), engram)
    _, _, X_tgt, A_t, Xn_tgt = _make_linear_dyn_and_data(N=80, state_bound_src=1.6, state_bound_tgt=1.6, seed=1182)
    Z_t = wm.encode(X_tgt, eid=eid)
    Z_next = wm.encode(Xn_tgt, eid=eid)
    eng = CaspianMinUCDD(icm_n_boot=100)

    # 18b: NaN in Z_t must return ABSTAIN cleanly (NO LinAlgError crash!)
    Z_nan = Z_t.copy()
    Z_nan[0, 0] = float("nan")
    r_nan = eng.diagnose(engram, Z_nan, A_t, Z_next, np.eye(4), np.zeros((1, 4)), False, box_unc, seed=7)
    assert r_nan.action == "ABSTAIN"
    assert r_nan.action in r_nan.safe_set
    assert r_nan.confidence_certified is False
    assert "non_finite" in r_nan.reason

    # 18c: calibrator=None MUST fail closed (confidence_certified=False, no TRANSFER/PARTIAL_TRANSFER)
    r_nocal = eng.diagnose(engram, Z_t, A_t, Z_next, np.eye(4), np.zeros((1, 4)), False, box_unc, seed=7, calibrator=None)
    assert r_nocal.action in r_nocal.safe_set
    assert r_nocal.confidence_certified is False
    assert r_nocal.action not in ("TRANSFER", "PARTIAL_TRANSFER")


# 18 & 19. End-to-end engine blocks transfer on failed gate + deterministic reproducibility
def test_18_19_end_to_end_gate_and_determinism():
    _, _, X_src, A_src, Xn_src = _make_linear_dyn_and_data(N=200, state_bound_src=1.6, state_bound_tgt=1.6, seed=1180)
    wm = CaspianWorldModel(in_dim=4, n_latent=4, n_actions=5, seed=118, boundary_aware=True, basis_sync=True)
    eid = wm.observe_transitions(X_src, A_src, Xn_src, np.zeros(len(X_src)))
    engram = wm.dynamics[eid]
    Z_src = wm.encode(X_src, eid=eid)
    Zn_src = wm.encode(Xn_src, eid=eid)
    box_unc = estimate_box_orientation_uncertainty(Z_src, A_src, Zn_src, engram)

    _, _, X_tgt, A_t, Xn_tgt = _make_linear_dyn_and_data(N=80, state_bound_src=1.6, state_bound_tgt=1.6, seed=118)
    Z_t = wm.encode(X_tgt, eid=eid)
    Z_next = wm.encode(Xn_tgt, eid=eid)
    eng = CaspianMinUCDD(icm_n_boot=150)

    # Sparse calibrator (n0_cov=10 => CALIBRATION_INVALID) MUST block confident TRANSFER
    z_sp, N_sp, y_sp, c_sp, rs_sp = _make_synthetic_cal_data(n0_f=10, n1_f=10, q0_f=1.0, q1_f=1.0, seed=118)
    cal_inv = StratumPlattConformalCalibrator().fit(z_sp, N_sp, y_sp, c_sp, rs_sp)

    r1 = eng.diagnose(engram, Z_t, A_t, Z_next, np.eye(4), np.zeros((1, 4)), False, box_unc, seed=77, calibrator=cal_inv, deploy_prior=0.5, prior_type="covered")
    r2 = eng.diagnose(engram, Z_t, A_t, Z_next, np.eye(4), np.zeros((1, 4)), False, box_unc, seed=77, calibrator=cal_inv, deploy_prior=0.5, prior_type="covered")

    assert r1.action != "TRANSFER"
    assert r1.confidence_certified is False
    assert len(r1.decision_trace) >= 3
    # Deterministic reproducibility
    assert r1.action == r2.action
    assert r1.reason == r2.reason
    assert r1.icm_report == r2.icm_report
    assert r1.decision_trace == r2.decision_trace


# 20. Semantic Firewall AST compliance
def test_20_semantic_firewall_ast_compliance():
    forbidden = {"food", "hazard", "reward", "beneficial", "harmful", "decode", "unmix_ground_truth", "hidden_state_delta"}
    src = Path("models/caspian_min_ucd_d.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id.lower() in forbidden:
            violations.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr.lower() in forbidden:
            violations.append(node.attr)
    assert violations == []


# 21. Exact generalized ridge-PRESS vs brute-force LOO refit
def test_21_ridge_press_exact_vs_brute_force_loo():
    _, _, Z_t, A_t, Z_next = _make_linear_dyn_and_data(N=40, seed=121)
    K, A = 4, 5
    ridge_s, int_eps = 1e-2, 1e-8
    stats = fit_pooled_target_sufficient_stats_d(Z_t, A_t, Z_next, n_actions=A, ridge_slope=ridge_s, intercept_eps=int_eps)
    assert stats.valid_pooled is True

    dZ = Z_next - Z_t
    Phi = np.hstack([Z_t, np.eye(A)[A_t]])
    Lam = np.diag([ridge_s] * K + [int_eps] * A)
    bf_errs = np.zeros(len(Z_t))
    for i in range(len(Z_t)):
        mask = np.ones(len(Z_t), dtype=bool)
        mask[i] = False
        Th_i = np.linalg.solve(Phi[mask].T @ Phi[mask] + Lam, Phi[mask].T @ dZ[mask])
        e_i = dZ[i] - Phi[i] @ Th_i
        bf_errs[i] = float(np.sum(e_i * e_i))
    max_diff = float(np.max(np.abs(stats.press_errs_sq - bf_errs)))
    assert max_diff <= 1e-12
