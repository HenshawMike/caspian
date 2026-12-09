"""Phase 19H Stage 4.6I — Adversarial & Mathematical Verification Tests for Caspian-MinUCD-E
(tests/test_caspian_min_ucd_e.py).
"""
import ast
import inspect
import math
from pathlib import Path
import numpy as np
import pytest

from models.caspian_min_ucd_d import CalibrationStatus, NonNumericSentinel
from models.caspian_min_ucd_e import (
    CaspianMinUCDE,
    HurdleStratumPlattCalibrator,
    estimate_cross_fitted_target_interior_e,
)
from models.uncertainty_adequacy import compute_debiased_ece_and_ci, estimate_box_orientation_uncertainty
from models.world_model import CaspianWorldModel
from tests.test_caspian_min_ucd_d import _make_linear_dyn_and_data


def _make_zero_inflated_cal_data(n_per_class: int = 120, seed: int = 901):
    """Generates exact U-shaped zero-inflated score distribution (atom at z=0 + monotonic z>0)."""
    rng = np.random.default_rng(seed)
    zs, Ns, ys, covs, rss = [], [], [], [], []
    for rs_flag in (False, True):
        # y=0: 25% at z=0, 75% on positive tail ~ Normal(1.0, 0.4) clipped > 0.05
        n0_z = int(0.25 * n_per_class)
        z0 = np.concatenate([np.zeros(n0_z), np.maximum(0.05, rng.normal(1.0, 0.4, n_per_class - n0_z))])
        # y=1: 30% at z=0 (like C2_exp_205 N=40!), 70% on positive tail ~ Normal(4.0, 0.8)
        n1_z = int(0.30 * n_per_class) if rs_flag else int(0.02 * n_per_class)
        z1 = np.concatenate([np.zeros(n1_z), np.maximum(0.05, rng.normal(4.0, 0.8, n_per_class - n1_z))])

        z_s = np.concatenate([z0, z1])
        y_s = np.array([0] * n_per_class + [1] * n_per_class, dtype=int)
        N_s = rng.choice([40.0, 120.0], size=2 * n_per_class)
        c_s = np.ones(2 * n_per_class, dtype=bool)
        rs_s = np.full(2 * n_per_class, rs_flag, dtype=bool)
        zs.append(z_s); Ns.append(N_s); ys.append(y_s); covs.append(c_s); rss.append(rs_s)
    return np.concatenate(zs), np.concatenate(Ns), np.concatenate(ys), np.concatenate(covs), np.concatenate(rss)


def test_01_hurdle_exact_bayes_atom_and_positive_tail():
    z, N, y, cov, rs = _make_zero_inflated_cal_data(n_per_class=120, seed=901)
    cal = HurdleStratumPlattCalibrator().fit(z, N, y, cov, rs)
    st = cal.strata[True]
    assert st.platt_fitted is True

    # Hand-computed Bayes reference at z = 0.0 atom for deploy_prior = 0.70 (covered)
    r_atom = cal.predict(0.0, 40.0, True, deploy_prior=0.70, prior_type="covered")
    assert r_atom.status == CalibrationStatus.VALID_STRATUM_PLATT
    p_atom_ref = (0.70 * st.r1_zero) / (0.70 * st.r1_zero + 0.30 * st.r0_zero)
    assert abs(r_atom.prob_covered - p_atom_ref) <= 1e-5

    # Hand-computed Bayes reference on positive tail z = 2.0 for deploy_prior = 0.70 (covered)
    r_pos = cal.predict(2.0, 40.0, True, deploy_prior=0.70, prior_type="covered")
    pi_pos_ref = (0.70 * st.r1_pos) / (0.70 * st.r1_pos + 0.30 * st.r0_pos)
    g_ref = st.alpha_hat + st.beta_hat * 2.0 + st.gamma_hat * math.log(40.0)
    logit_cal = math.log(st.pi_cal_pos / (1.0 - st.pi_cal_pos))
    logit_tgt = math.log(pi_pos_ref / (1.0 - pi_pos_ref))
    p_pos_ref = 1.0 / (1.0 + math.exp(-(g_ref - logit_cal + logit_tgt)))
    assert abs(r_pos.prob_covered - p_pos_ref) <= 1e-5


def test_02_hurdle_solves_u_shaped_zero_inflated_calibration():
    z_tr, N_tr, y_tr, c_tr, rs_tr = _make_zero_inflated_cal_data(n_per_class=150, seed=902)
    z_te, N_te, y_te, c_te, rs_te = _make_zero_inflated_cal_data(n_per_class=150, seed=903)
    cal = HurdleStratumPlattCalibrator().fit(z_tr, N_tr, y_tr, c_tr, rs_tr)

    m = rs_te & c_te
    probs = np.array([cal.predict(float(zv), float(Nv), True, deploy_prior=0.50, prior_type="covered").prob_covered for zv, Nv in zip(z_te[m], N_te[m])])
    ece = compute_debiased_ece_and_ci(probs, y_te[m], n_boot=100, seed=904)["ece"]
    assert ece <= 0.05


def test_03_hurdle_preserves_non_overridable_gates_and_sentinels():
    z, N, y, cov, rs = _make_zero_inflated_cal_data(n_per_class=15, seed=905)
    cal = HurdleStratumPlattCalibrator().fit(z, N, y, cov, rs)
    r = cal.predict(1.0, 40.0, True, deploy_prior=0.50, prior_type="covered")
    assert r.status == CalibrationStatus.CALIBRATION_INVALID
    assert isinstance(r.prob_covered, NonNumericSentinel)
    with pytest.raises(TypeError):
        _ = r.prob_covered or 0.5


def test_04_interior_e_cross_fitting_isolation_and_n40_recovery():
    assert "Z_next" not in inspect.signature(estimate_cross_fitted_target_interior_e).parameters
    _, dyn_f, Z_t, A_t, _ = _make_linear_dyn_and_data(N=40, state_bound_src=1.6, state_bound_tgt=1.6, noise_s=0.03, seed=906)
    sig_al = np.full(4, 0.01)
    S_eps = (0.03 ** 2) * np.eye(4)
    rep1 = estimate_cross_fitted_target_interior_e(Z_t, A_t, dyn_f, sig_al, S_eps)
    Z_mut = Z_t.copy(); Z_mut[0] = 999.0
    rep2 = estimate_cross_fitted_target_interior_e(Z_mut, A_t, dyn_f, sig_al, S_eps)
    assert np.array_equal(rep1.L_bounds[0], rep2.L_bounds[0])
    assert np.array_equal(rep1.U_bounds[0], rep2.U_bounds[0])
    # Tighter target wall 1.05 still strictly bounded <= 1.05
    _, dyn_105, Z_105, A_105, _ = _make_linear_dyn_and_data(N=80, state_bound_src=1.6, state_bound_tgt=1.05, noise_s=0.03, seed=907)
    rep_105 = estimate_cross_fitted_target_interior_e(Z_105, A_105, dyn_105, sig_al, S_eps)
    assert float(np.max(rep_105.U_bounds)) <= 1.05 + 1e-9


def test_05_engine_e_fail_closed_and_semantic_firewall():
    _, _, X_src, A_src, Xn_src = _make_linear_dyn_and_data(N=200, seed=908)
    wm = CaspianWorldModel(in_dim=4, n_latent=4, n_actions=5, seed=908, boundary_aware=True, basis_sync=True)
    eid = wm.observe_transitions(X_src, A_src, Xn_src, np.zeros(len(X_src)))
    engram = wm.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(wm.encode(X_src, eid=eid), A_src, wm.encode(Xn_src, eid=eid), engram)
    _, _, X_tgt, A_t, Xn_tgt = _make_linear_dyn_and_data(N=80, seed=909)
    Z_t, Z_next = wm.encode(X_tgt, eid=eid), wm.encode(Xn_tgt, eid=eid)
    eng = CaspianMinUCDE(icm_n_boot=100)

    # Missing calibrator fails closed
    r_nc = eng.diagnose(engram, Z_t, A_t, Z_next, np.eye(4), np.zeros((1, 4)), False, box_unc, seed=1, calibrator=None)
    assert r_nc.action == "ABSTAIN" and (not r_nc.confidence_certified) and (r_nc.action in r_nc.safe_set)

    # NaN fails closed
    Z_nan = Z_t.copy(); Z_nan[0, 0] = float("nan")
    r_nan = eng.diagnose(engram, Z_nan, A_t, Z_next, np.eye(4), np.zeros((1, 4)), False, box_unc, seed=1, calibrator=None)
    assert r_nan.action == "ABSTAIN" and (r_nan.action in r_nan.safe_set)

    # AST Semantic Firewall
    forbidden = {"food", "hazard", "reward", "beneficial", "harmful", "decode", "unmix_ground_truth", "hidden_state_delta"}
    tree = ast.parse(Path("models/caspian_min_ucd_e.py").read_text(encoding="utf-8"))
    viols = [n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id.lower() in forbidden] + [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr.lower() in forbidden]
    assert viols == []
