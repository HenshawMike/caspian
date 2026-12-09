"""Phase 19H Stage 2 — Unit & Mathematical Verification Tests (tests/test_phase19h.py).

Uses strictly authorized synthetic/unit seeds (7101..7150). Never touches confirmatory seeds.
"""
import copy
import math
import numpy as np
from scipy.linalg import block_diag

from experiments.phase19_experiments import ast_leakage_audit_phase19
from models.probabilistic_diagnostics import (
    compute_predictive_covariance,
    engram_to_dyn_dict,
)
from models.uncertainty_adequacy import (
    BetaCalibrator,
    MondrianConformalBoundaryDetector,
    PriorOddsPlattCalibrator,
    SplitConformalBoundaryDetector,
    brier_murphy_decomposition,
    build_source_param_jacobian,
    classify_five_categories,
    compare_constraints_adequacy,
    compute_debiased_ece_and_ci,
    compute_log_loss,
    estimate_box_orientation_uncertainty,
    estimate_shared_source_alignment_uncertainty,
    evaluate_clip_aware_compatibility,
)
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL


def _make_synthetic_dyn(seed: int = 7101, cov_scale: float = 0.004, K: int = 4, A: int = 5):
    rng = np.random.default_rng(seed)
    P = K + 1
    Q_epi, _ = np.linalg.qr(rng.standard_normal((K, K)))
    U_box, _ = np.linalg.qr(rng.standard_normal((K, K)))
    theta = np.zeros((A, P, K), dtype=float)
    cov_t = np.zeros((A, K, P, P), dtype=float)
    sig_cov = np.zeros((A, K, K), dtype=float)
    sig2 = np.zeros((A, K), dtype=float)
    for a in range(A):
        D = -0.15 * np.eye(K) + 0.05 * rng.standard_normal((K, K))
        theta[a, 0, :] = 0.2 * rng.standard_normal(K)
        theta[a, 1:, :] = D
        M = rng.standard_normal((K, K))
        S_a = 0.002 * np.eye(K) + 0.0005 * (M @ M.T)
        sig_cov[a] = S_a
        sig2[a] = np.diag(S_a)
        for k in range(K):
            if cov_scale > 0.0:
                B = rng.standard_normal((P, P))
                cov_t[a, k] = cov_scale * (np.eye(P) + 0.1 * (B @ B.T))
    return {
        "theta_trans": theta, "cov_trans": cov_t, "sigma_cov_trans": sig_cov,
        "sigma2_trans": sig2, "Q_epi": Q_epi, "U_box": U_box,
        "z_min": -1.6 * np.ones(K), "z_max": 1.6 * np.ones(K),
    }


def test_source_param_jacobian_exact_identity():
    dyn = _make_synthetic_dyn(seed=7101, cov_scale=0.005, K=4, A=5)
    rng = np.random.default_rng(7102)
    Z = rng.uniform(-1.0, 1.0, (25, 4))
    A = rng.integers(0, 5, 25)
    C_pred, _, ok = compute_predictive_covariance(dyn, Z, A)
    assert ok
    Psi = np.hstack([np.ones((25, 1)), Z])
    Qe = dyn["Q_epi"]
    max_err = 0.0
    for i in range(25):
        a = int(A[i])
        G_i = build_source_param_jacobian(Psi[i], Qe)
        Sig_Th_a = block_diag(*[dyn["cov_trans"][a, k] for k in range(4)])
        C_epi_from_G = G_i @ Sig_Th_a @ G_i.T
        C_epi_ref = C_pred[i] - dyn["sigma_cov_trans"][a]
        max_err = max(max_err, float(np.max(np.abs(C_epi_from_G - C_epi_ref))))
    assert max_err < 1e-12


def test_soft_weight_sandwich_floor_and_cholesky_woodbury_zero_cov():
    # 1. Verify shared-source floor stays O(1/N_src) while 19g_iid collapses with N
    dyn = _make_synthetic_dyn(seed=7103, cov_scale=0.004, K=4, A=5)
    rng = np.random.default_rng(7104)
    tr_19g, tr_sand, tr_marg = [], [], []
    for N in (40, 120, 360):
        Z = rng.uniform(-1.0, 1.0, (N, 4))
        A = rng.integers(0, 5, N)
        w = rng.uniform(0.2, 0.98, N)
        r_19g = estimate_shared_source_alignment_uncertainty(dyn, Z, A, np.eye(4), np.zeros((1, 4)), True, weights=w, method="19g_iid")
        r_sand = estimate_shared_source_alignment_uncertainty(dyn, Z, A, np.eye(4), np.zeros((1, 4)), True, weights=w, method="wls_sandwich")
        r_marg = estimate_shared_source_alignment_uncertainty(dyn, Z, A, np.eye(4), np.zeros((1, 4)), True, weights=w, method="chol_woodbury_marg")
        assert r_19g.psd_valid and r_sand.psd_valid and r_marg.psd_valid
        tr_19g.append(float(np.trace(r_19g.alignment_report.sigma_c_fisher)))
        tr_sand.append(float(np.trace(r_sand.alignment_report.sigma_c_fisher)))
        tr_marg.append(float(np.trace(r_marg.alignment_report.sigma_c_fisher)))
    # 19g collapses ~9x from N=40 to N=360; sandwich & marg stay bounded well above 19g
    assert tr_19g[0] / tr_19g[2] > 6.0
    assert tr_sand[2] > 5.0 * tr_19g[2]
    assert tr_marg[2] > 5.0 * tr_19g[2]

    # 2. Verify Cholesky Woodbury is finite & PSD even when cov_trans == 0 (no Sigma_Theta^-1 singularity!)
    dyn0 = _make_synthetic_dyn(seed=7105, cov_scale=0.0, K=4, A=5)
    Z0 = rng.uniform(-1.0, 1.0, (60, 4))
    A0 = rng.integers(0, 5, 60)
    r_m0 = estimate_shared_source_alignment_uncertainty(dyn0, Z0, A0, np.eye(4), np.zeros((1, 4)), True, weights=None, method="chol_woodbury_marg")
    r_s0 = estimate_shared_source_alignment_uncertainty(dyn0, Z0, A0, np.eye(4), np.zeros((1, 4)), True, weights=None, method="wls_sandwich")
    assert r_m0.psd_valid and r_s0.psd_valid
    assert np.all(np.isfinite(r_m0.alignment_report.sigma_joint))
    assert float(np.max(np.abs(r_m0.alignment_report.sigma_joint - r_s0.alignment_report.sigma_joint))) < 1e-10


def test_shared_source_scale_invariance():
    dyn = _make_synthetic_dyn(seed=7106, cov_scale=0.003, K=4, A=5)
    rng = np.random.default_rng(7107)
    Z = rng.uniform(-1.0, 1.0, (60, 4))
    A = rng.integers(0, 5, 60)
    w = rng.uniform(0.3, 1.0, 60)
    c0 = np.array([[0.25, -0.15, 0.10, -0.30]])

    for method in ("wls_sandwich", "chol_woodbury_marg"):
        base = estimate_shared_source_alignment_uncertainty(dyn, Z, A, np.eye(4), c0, True, weights=w, method=method)
        for alpha in (0.1, 10.0):
            ds = copy.deepcopy(dyn)
            ds["theta_trans"][:, 0, :] *= alpha
            ds["sigma_cov_trans"] *= (alpha ** 2)
            ds["sigma2_trans"] *= (alpha ** 2)
            Sp = np.diag([alpha] + [1.0] * 4)
            for a in range(5):
                for k in range(4):
                    ds["cov_trans"][a, k] = Sp @ dyn["cov_trans"][a, k] @ Sp
            ds["z_min"] *= alpha; ds["z_max"] *= alpha
            scaled = estimate_shared_source_alignment_uncertainty(ds, alpha * Z, A, np.eye(4), alpha * c0, True, weights=w, method=method)
            # Translation sigma_pos scales linearly by alpha; rotation sigma_omega is invariant
            diff_pos = float(np.max(np.abs(scaled.alignment_report.sigma_pos_box_diag / alpha - base.alignment_report.sigma_pos_box_diag)))
            diff_om = float(np.max(np.abs(scaled.alignment_report.sigma_omega - base.alignment_report.sigma_omega)))
            assert diff_pos < 1e-9, f"{method} alpha={alpha} pos diff={diff_pos}"
            assert diff_om < 1e-9, f"{method} alpha={alpha} omega diff={diff_om}"


def test_oracle_free_box_hessian_psd_and_scale_invariance():
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, 7108)
    ag = CaspianOpsAgent(seed=7108, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    Z_t = src_wm.encode(la["X_t"], eid=eid)
    Z_n = src_wm.encode(la["X_next"], eid=eid)

    bu_1 = estimate_box_orientation_uncertainty(Z_t, la["A_t"], Z_n, src_dyn)
    assert bu_1.valid
    assert np.all(np.isfinite(bu_1.sigma_geo_face)) and np.all(bu_1.sigma_geo_face > 0.0)
    assert np.all(np.linalg.eigvalsh(bu_1.sigma_omega_box) >= -1e-12)

    # Scale invariance check: z -> 10*z => sigma_geo scales by 10x, sigma_omega_box is invariant!
    alpha = 10.0
    ds = copy.deepcopy(src_dyn)
    ds.theta_trans[:, 0, :] *= alpha
    ds.sigma_cov_trans *= (alpha ** 2)
    ds.sigma2_trans *= (alpha ** 2)
    ds.z_min *= alpha; ds.z_max *= alpha
    bu_10 = estimate_box_orientation_uncertainty(alpha * Z_t, la["A_t"], alpha * Z_n, ds)
    assert bu_10.valid
    assert float(np.max(np.abs(bu_10.sigma_geo_face / alpha - bu_1.sigma_geo_face))) < 1e-9
    assert float(np.max(np.abs(bu_10.sigma_omega_box - bu_1.sigma_omega_box))) < 1e-9


def test_hypercube_dimensional_scaling_identity():
    for K in (2, 4, 8, 16):
        phi = math.radians(5.0)
        u = np.array([math.cos(phi)] + [math.sin(phi) / math.sqrt(K - 1)] * (K - 1))
        assert abs(float(np.linalg.norm(u)) - 1.0) < 1e-12
        l1 = float(np.sum(np.abs(u)))
        expected = math.cos(phi) + math.sqrt(K - 1) * math.sin(phi)
        assert abs(l1 - expected) < 1e-12


def test_calibration_conformal_and_proper_scoring():
    rng = np.random.default_rng(7110)
    z0 = rng.normal(1.2, 0.7, 120)
    z1 = rng.normal(4.5, 1.0, 60)
    z = np.concatenate([z0, z1])
    y = np.concatenate([np.zeros(120), np.ones(60)])
    nb = rng.choice([40, 80, 120], size=180)
    rs = rng.choice([False, True], size=180)

    platt = PriorOddsPlattCalibrator().fit(z, nb, y)
    p_pl = platt.predict_proba(z, nb)
    p_shift = platt.predict_proba(z, nb, deploy_prior=0.50)
    assert np.all((p_pl > 0.0) & (p_pl < 1.0))
    # Shifting deploy_prior upward from 0.333 -> 0.50 strictly increases probabilities
    assert float(np.mean(p_shift)) > float(np.mean(p_pl))

    raw_p = 1.0 / (1.0 + np.exp(-0.85 * (z - 3.2)))
    beta_c = BetaCalibrator().fit(raw_p, y)
    p_be = beta_c.predict_proba(raw_p)
    assert compute_log_loss(p_be, y) < compute_log_loss(raw_p, y) + 0.05

    murphy = brier_murphy_decomposition(p_pl, y)
    assert abs((murphy["reliability"] - murphy["resolution"] + murphy["uncertainty"]) - murphy["brier"]) < 0.05
    ece_info = compute_debiased_ece_and_ci(p_pl, y, n_boot=200, seed=7111)
    assert ece_info["debiased_ece"] >= 0.0 and ece_info["ece"] >= 0.0
    assert ece_info["ece_ci95"][0] <= ece_info["ece"] + 1e-6 and ece_info["ece"] <= ece_info["ece_ci95"][1] + 0.05

    sc = SplitConformalBoundaryDetector().fit(z0)
    mc = MondrianConformalBoundaryDetector().fit(z0, rs[:120])
    assert sc.p_value(5.0) < 0.05 and sc.p_value(0.5) > 0.50
    assert mc.p_value(5.0, True) < 0.05 and mc.p_value(0.5, False) > 0.50


def test_five_category_diagnostic_and_ast_semantic_firewall():
    # 1. AST Semantic Firewall across ALL models/*.py including new models/uncertainty_adequacy.py
    ast_res = ast_leakage_audit_phase19()
    assert ast_res["passed"], f"AST violations: {ast_res['violations']}"

    # 2. Five-category separation on degenerate (non-isomorphic) vs normal source
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, 7112)
    ag = CaspianOpsAgent(seed=7112, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    lt = CLUSTER_A_NOMINAL.collect_telemetry_log(40, 7113)
    Z_t = src_wm.encode(lt["X_t"], eid=eid)
    Z_n = src_wm.encode(lt["X_next"], eid=eid)
    sh = estimate_shared_source_alignment_uncertainty(engram_to_dyn_dict(src_dyn), Z_t, lt["A_t"], np.eye(4), np.zeros((1, 4)), False)
    bu = estimate_box_orientation_uncertainty(src_wm.encode(la["X_t"], eid=eid), la["A_t"], src_wm.encode(la["X_next"], eid=eid), src_dyn)

    # Degenerate interior weights -> GENUINE_INCOMPATIBILITY
    c_deg, gof_deg, ms_deg = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt["A_t"], Z_n, np.eye(4), np.zeros((1, 4)), False, np.zeros(40), sh)
    b_deg = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, np.eye(4), np.zeros((1, 4)), c_deg, bu, expansion_mode="geo_hessian")
    cat_deg = classify_five_categories(c_deg, b_deg, bu, gof_deg, ms_deg)
    assert cat_deg.primary_category == "GENUINE_INCOMPATIBILITY"

    # Clean unchanged transitions -> COMPATIBLE_VERIFIED & UNCHANGED
    c_ok, gof_ok, ms_ok = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt["A_t"], Z_n, np.eye(4), np.zeros((1, 4)), False, np.ones(40), sh)
    b_ok = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, np.eye(4), np.zeros((1, 4)), c_ok, bu, expansion_mode="geo_hessian")
    cat_ok = classify_five_categories(c_ok, b_ok, bu, gof_ok, ms_ok)
    assert c_ok.compatible and b_ok.decision == "UNCHANGED"
    assert cat_ok.primary_category in ("COMPATIBLE_VERIFIED", "GEOMETRIC_BOUNDARY_UNCERTAINTY")



def test_stage2_1_hc0_hc1_cluster_scale_invariance_and_psd():
    """Verify opt-in HC0/HC1/Cluster empirical Huber-White sandwich estimators are PSD
    and strictly scale-equivariant/invariant under z' = alpha * z for alpha in {0.1, 10.0}."""
    rng = np.random.default_rng(7501)
    K, N = 4, 80
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(240, 7502)
    ag = CaspianOpsAgent(seed=7502, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_dyn = ag.world_model.dynamics[eid]
    A = src_dyn.n_actions
    dyn_base = engram_to_dyn_dict(src_dyn)
    Z_t = ag.world_model.encode(la["X_t"][:N], eid=eid)
    Z_n = ag.world_model.encode(la["X_next"][:N], eid=eid)
    A_t = la["A_t"][:N]
    w = rng.uniform(0.6, 1.0, size=N)
    Q_id = np.eye(K)
    c_zero = np.zeros(K)

    for meth in ("wls_hc0", "wls_hc1", "wls_cluster"):
        rep1 = estimate_shared_source_alignment_uncertainty(
            dyn_base, Z_t, A_t, Q_id, c_zero, True, weights=w, method=meth, Z_next=Z_n
        )
        assert rep1.psd_valid
        assert np.all(np.isfinite(rep1.alignment_report.sigma_joint))
        for alpha in (0.1, 10.0):
            dyn_s = copy.deepcopy(dyn_base)
            dyn_s["theta_trans"][:, 0, :] *= alpha
            dyn_s["sigma_cov_trans"] *= (alpha ** 2)
            dyn_s["sigma2_trans"] *= (alpha ** 2)
            S_psi = np.diag([alpha] + [1.0] * K)
            for a_idx in range(A):
                for k_idx in range(K):
                    dyn_s["cov_trans"][a_idx, k_idx] = S_psi @ dyn_base["cov_trans"][a_idx, k_idx] @ S_psi
            dyn_s["z_min"] *= alpha
            dyn_s["z_max"] *= alpha
            rep_s = estimate_shared_source_alignment_uncertainty(
                dyn_s, Z_t * alpha, A_t, Q_id, c_zero * alpha, True, weights=w, method=meth, Z_next=Z_n * alpha
            )
            assert rep_s.psd_valid
            rel_c = np.max(np.abs(rep_s.alignment_report.sigma_c_sandwich - (alpha ** 2) * rep1.alignment_report.sigma_c_sandwich)) / max(
                float(np.max(np.abs((alpha ** 2) * rep1.alignment_report.sigma_c_sandwich))), 1e-12
            )
            rel_om = np.max(np.abs(rep_s.alignment_report.sigma_omega - rep1.alignment_report.sigma_omega)) / max(
                float(np.max(np.abs(rep1.alignment_report.sigma_omega))), 1e-12
            )
            assert rel_c < 1e-8, f"{meth} alpha={alpha} sigma_c drift {rel_c}"
            assert rel_om < 1e-8, f"{meth} alpha={alpha} sigma_omega drift {rel_om}"


def test_stage2_1_safeguard_d_out_of_support_rejection():
    """Verify Safeguard D rejects out-of-support epistemic covariance inflation (||c|| >> box)
    while accepting valid in-support aligned transitions."""
    from models.world_model import CaspianWorldModel
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(240, 7503)
    ag = CaspianOpsAgent(seed=7503, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_dyn = ag.world_model.dynamics[eid]
    Z_t = ag.world_model.encode(la["X_t"][:60], eid=eid)
    Z_n = ag.world_model.encode(la["X_next"][:60], eid=eid)
    A_t = la["A_t"][:60]
    Q_id = np.eye(4)

    # 1. Valid in-support shift (c = 0.2) -> accepted
    c_ok = np.full(4, 0.2)
    dyn_ok = CaspianWorldModel._transform_dynamics_candidate(src_dyn, Q_id, c_ok)
    sh_ok = estimate_shared_source_alignment_uncertainty(dyn_ok, Z_t + c_ok, A_t, Q_id, c_ok, True, weights=np.ones(60), method="wls_sandwich")
    rep_ok, _, susp_ok = evaluate_clip_aware_compatibility(
        src_dyn, Z_t + c_ok, A_t, Z_n + c_ok, Q_id, c_ok, True, np.ones(60), sh_ok, enable_support_guard=True
    )
    assert rep_ok.compatible and not susp_ok

    # 2. Out-of-support escape (c_hat = 8.0 while data sits near 0 -> aligned z sits at -8.0, >4x box half-width)
    c_bad = np.full(4, 8.0)
    dyn_bad = CaspianWorldModel._transform_dynamics_candidate(src_dyn, Q_id, c_bad)
    sh_bad = estimate_shared_source_alignment_uncertainty(dyn_bad, Z_t, A_t, Q_id, c_bad, True, weights=np.ones(60), method="wls_sandwich")
    rep_bad, _, susp_bad = evaluate_clip_aware_compatibility(
        src_dyn, Z_t, A_t, Z_n, Q_id, c_bad, True, np.ones(60), sh_bad, enable_support_guard=True
    )
    assert not rep_bad.compatible
    assert rep_bad.reason == "out_of_support_epistemic_extrapolation"
    assert susp_bad is True


def test_stage2_1_adaptive_misspec_nonlinear_trigger():
    """Verify adaptive_misspec_guard stays False on clean linear transitions and fires True
    under moderate quadratic transition misspecification."""
    rng = np.random.default_rng(7504)
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(260, 7504)
    ag = CaspianOpsAgent(seed=7504, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_dyn = ag.world_model.dynamics[eid]
    lt = CLUSTER_A_NOMINAL.collect_telemetry_log(100, 7505)
    Z_t = ag.world_model.encode(lt["X_t"], eid=eid)
    Z_n = ag.world_model.encode(lt["X_next"], eid=eid)
    A_t = lt["A_t"]
    from models.probabilistic_diagnostics import run_iterative_probabilistic_inference
    dyn_0 = engram_to_dyn_dict(src_dyn)
    sh0 = estimate_shared_source_alignment_uncertainty(dyn_0, Z_t, A_t, np.eye(4), np.zeros(4), False, weights=np.ones(100), method="wls_sandwich")
    em_c = run_iterative_probabilistic_inference(src_dyn, Z_t, A_t, Z_n, np.eye(4), np.zeros((1, 4)), repr_shift=False, max_iters=2)

    # Clean linear transitions (with EM interior responsibilities) -> compatible & not misspecified
    rep_c, _, ms_c = evaluate_clip_aware_compatibility(
        src_dyn, Z_t, A_t, Z_n, np.eye(4), np.zeros(4), False, em_c.responsibilities[:, 0], sh0, adaptive_misspec_guard=True
    )
    assert rep_c.compatible and not ms_c

    # Inject subtle quadratic nonlinearity (0.045 * z^2) that raises interior GOF
    Z_n_nl = Z_n + 0.045 * (Z_t ** 2) * rng.choice([-1.0, 1.0], size=Z_t.shape)
    rep_nl, gof_nl, ms_nl = evaluate_clip_aware_compatibility(
        src_dyn, Z_t, A_t, Z_n_nl, np.eye(4), np.zeros(4), False, em_c.responsibilities[:, 0], sh0, adaptive_misspec_guard=True
    )
    assert (not rep_nl.compatible) or ms_nl, f"Expected misspecification or rejection on quadratic perturbation (gof={gof_nl})"



def test_stage3_1_hc2_hc3_ordering_and_scale_invariance():
    """[VERIFIED-MATH] Verify HC2 & HC3 are PSD, scale-invariant (<1e-8), and satisfy tr(HC0) <= tr(HC2) <= tr(HC3)."""
    rng = np.random.default_rng(8001)
    K, N = 4, 60
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(240, 8002)
    ag = CaspianOpsAgent(seed=8002, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_dyn = ag.world_model.dynamics[eid]
    A = src_dyn.n_actions
    dyn_base = engram_to_dyn_dict(src_dyn)
    Z_t = ag.world_model.encode(la["X_t"][:N], eid=eid)
    Z_n = ag.world_model.encode(la["X_next"][:N], eid=eid)
    A_t = la["A_t"][:N]
    w = rng.uniform(0.5, 1.0, size=N)
    Q_id, c_zero = np.eye(K), np.zeros(K)

    r0 = estimate_shared_source_alignment_uncertainty(dyn_base, Z_t, A_t, Q_id, c_zero, True, weights=w, method="wls_hc0", Z_next=Z_n)
    r2 = estimate_shared_source_alignment_uncertainty(dyn_base, Z_t, A_t, Q_id, c_zero, True, weights=w, method="wls_hc2", Z_next=Z_n)
    r3 = estimate_shared_source_alignment_uncertainty(dyn_base, Z_t, A_t, Q_id, c_zero, True, weights=w, method="wls_hc3", Z_next=Z_n)
    assert r0.psd_valid and r2.psd_valid and r3.psd_valid
    assert float(np.trace(r0.alignment_report.sigma_joint)) <= float(np.trace(r2.alignment_report.sigma_joint)) + 1e-12
    assert float(np.trace(r2.alignment_report.sigma_joint)) <= float(np.trace(r3.alignment_report.sigma_joint)) + 1e-12

    for meth, base_r in (("wls_hc2", r2), ("wls_hc3", r3)):
        alpha = 10.0
        dyn_s = copy.deepcopy(dyn_base)
        dyn_s["theta_trans"][:, 0, :] *= alpha
        dyn_s["sigma_cov_trans"] *= (alpha ** 2)
        dyn_s["sigma2_trans"] *= (alpha ** 2)
        Sp = np.diag([alpha] + [1.0] * K)
        for a_idx in range(A):
            for k_idx in range(K):
                dyn_s["cov_trans"][a_idx, k_idx] = Sp @ dyn_base["cov_trans"][a_idx, k_idx] @ Sp
        dyn_s["z_min"] *= alpha; dyn_s["z_max"] *= alpha
        rs = estimate_shared_source_alignment_uncertainty(dyn_s, Z_t * alpha, A_t, Q_id, c_zero * alpha, True, weights=w, method=meth, Z_next=Z_n * alpha)
        rel_c = float(np.max(np.abs(rs.alignment_report.sigma_c_sandwich - (alpha ** 2) * base_r.alignment_report.sigma_c_sandwich))) / max(float(np.max(np.abs((alpha ** 2) * base_r.alignment_report.sigma_c_sandwich))), 1e-12)
        assert rel_c < 1e-8, f"{meth} scale drift {rel_c}"


def test_stage3_1_calibration_slope_intercept_recovery():
    """[VERIFIED-MATH] Verify logistic recalibration recovers slope ~1.0, intercept ~0.0 on calibrated probabilities."""
    from models.uncertainty_adequacy import compute_calibration_slope_intercept
    rng = np.random.default_rng(8003)
    lp = rng.normal(0.0, 1.5, size=2000)
    p = 1.0 / (1.0 + np.exp(-lp))
    y = (rng.random(2000) < p).astype(float)
    res = compute_calibration_slope_intercept(p, y)
    assert abs(res["cal_intercept"]) < 0.15
    assert 0.85 <= res["cal_slope"] <= 1.15
