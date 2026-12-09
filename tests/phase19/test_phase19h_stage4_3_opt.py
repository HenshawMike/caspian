"""Unit & numerical equivalence tests for Phase 19H Stage 4.3 opt-in fast kernels
(tests/test_phase19h_stage4_3_opt.py).

Uses strictly fresh non-confirmatory synthetic seeds (19901..19910).
"""
import numpy as np
import pytest

from experiments.phase19d_experiments import CORE_CONDITIONS
from experiments.phase19g_stage_d import _align_target_latents
from experiments.phase19h_stage4_confirmatory import reml_cluster_permutation_test
from models.probabilistic_diagnostics import (
    compute_mixture_responsibilities,
    compute_predictive_covariance,
    run_iterative_probabilistic_inference,
)
from models.uncertainty_adequacy import (
    compare_constraints_adequacy,
    estimate_box_orientation_uncertainty,
    estimate_shared_source_alignment_uncertainty,
    evaluate_clip_aware_compatibility,
)
from models.uncertainty_adequacy_fast import (
    compute_mixture_responsibilities_fast,
    estimate_shared_source_alignment_uncertainty_fast,
    reml_cluster_permutation_test_fast,
)
from models.world_model import CaspianWorldModel
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL


@pytest.fixture(scope="module")
def synth_case():
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, 19901 * 100 + 1)
    ag = CaspianOpsAgent(seed=19901, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm, src_dyn = ag.world_model, ag.world_model.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(
        src_wm.encode(la["X_t"], eid=eid), la["A_t"], src_wm.encode(la["X_next"], eid=eid), src_dyn
    )
    env_c2 = CORE_CONDITIONS["C2_repr_only"][0]
    lt = env_c2.collect_telemetry_log(120, 19902 * 100 + 20)
    Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
    em = run_iterative_probabilistic_inference(
        src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2,
        convergence_stopping=True, propagate_uncertainty=True, X_obs=lt["X_next"],
        constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
    )
    dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final)
    C_eff, _, _ = compute_predictive_covariance(dyn_f, Z_t, lt["A_t"])
    return {
        "src_dyn": src_dyn, "dyn_f": dyn_f, "Z_t": Z_t, "A_t": lt["A_t"], "Z_n": Z_n,
        "X_next": lt["X_next"], "Q_f": em.Q_final, "c_f": em.c_final, "repr_s": repr_s,
        "w": em.responsibilities[:, 0], "C_eff": C_eff, "box_unc": box_unc,
    }


def test_opt1_batched_estep_numerical_equivalence(synth_case):
    c = synth_case
    r_o, ll_o, inv_o, msg_o = compute_mixture_responsibilities(c["dyn_f"], c["Z_t"], c["A_t"], c["Z_n"], c["C_eff"])
    r_f, ll_f, inv_f, msg_f = compute_mixture_responsibilities_fast(c["dyn_f"], c["Z_t"], c["A_t"], c["Z_n"], c["C_eff"])
    r_f2, ll_f2, _, _ = compute_mixture_responsibilities_fast(c["dyn_f"], c["Z_t"], c["A_t"], c["Z_n"], c["C_eff"])

    assert inv_o == inv_f and msg_o == msg_f
    assert np.max(np.abs(r_o - r_f)) < 1e-12
    assert abs(ll_o - ll_f) < 1e-11
    assert np.max(np.abs(r_f - r_f2)) == 0.0 and ll_f == ll_f2


def test_opt2_batched_wls_sandwich_equivalence_and_decisions(synth_case):
    c = synth_case
    for method in ("wls_sandwich", "19g_iid"):
        o = estimate_shared_source_alignment_uncertainty(
            c["dyn_f"], c["Z_t"], c["A_t"], c["Q_f"], c["c_f"], True,
            weights=c["w"], method=method, X_obs=c["X_next"], Z_next=c["Z_n"],
        )
        f = estimate_shared_source_alignment_uncertainty_fast(
            c["dyn_f"], c["Z_t"], c["A_t"], c["Q_f"], c["c_f"], True,
            weights=c["w"], method=method, X_obs=c["X_next"], Z_next=c["Z_n"],
        )
        assert o.psd_valid == f.psd_valid is True
        assert np.max(np.abs(o.alignment_report.sigma_pos_box_diag - f.alignment_report.sigma_pos_box_diag)) < 1e-12
        assert np.max(np.abs(o.alignment_report.sigma_joint - f.alignment_report.sigma_joint)) < 1e-12
        assert np.max(np.abs(o.alignment_report.sigma_align_dyn - f.alignment_report.sigma_align_dyn)) < 1e-12

    # Downstream decision agreement on wls_sandwich
    o = estimate_shared_source_alignment_uncertainty(
        c["dyn_f"], c["Z_t"], c["A_t"], c["Q_f"], c["c_f"], True,
        weights=c["w"], method="wls_sandwich", X_obs=c["X_next"], Z_next=c["Z_n"],
    )
    f = estimate_shared_source_alignment_uncertainty_fast(
        c["dyn_f"], c["Z_t"], c["A_t"], c["Q_f"], c["c_f"], True,
        weights=c["w"], method="wls_sandwich", X_obs=c["X_next"], Z_next=c["Z_n"],
    )
    co, _, _ = evaluate_clip_aware_compatibility(c["src_dyn"], c["Z_t"], c["A_t"], c["Z_n"], c["Q_f"], c["c_f"], c["repr_s"], c["w"], o, enable_support_guard=True, adaptive_misspec_guard=True)
    cf, _, _ = evaluate_clip_aware_compatibility(c["src_dyn"], c["Z_t"], c["A_t"], c["Z_n"], c["Q_f"], c["c_f"], c["repr_s"], c["w"], f, enable_support_guard=True, adaptive_misspec_guard=True)
    bo = compare_constraints_adequacy(c["src_dyn"], c["Z_t"], c["A_t"], c["Z_n"], c["Q_f"], c["c_f"], co, c["box_unc"], expansion_mode="geo_hessian")
    bf = compare_constraints_adequacy(c["src_dyn"], c["Z_t"], c["A_t"], c["Z_n"], c["Q_f"], c["c_f"], cf, c["box_unc"], expansion_mode="geo_hessian")
    assert co.compatible == cf.compatible
    assert bo.decision == bf.decision
    assert abs(float(bo.max_z_stat) - float(bf.max_z_stat)) < 1e-12


def test_opt3_vectorized_reml_permutation_equivalence():
    rng = np.random.default_rng(19909)
    clusters = [rng.normal(loc=0.1 * (i % 4), scale=0.1, size=10) for i in range(20)]
    r_o = reml_cluster_permutation_test(clusters, n_perm=1000, seed=19910)
    r_f = reml_cluster_permutation_test_fast(clusters, n_perm=1000, seed=19910)
    r_f2 = reml_cluster_permutation_test_fast(clusters, n_perm=1000, seed=19910)
    assert r_o["tau2_src"] == r_f["tau2_src"]
    assert r_o["sigma2_tgt"] == r_f["sigma2_tgt"]
    assert r_o["f_stat"] == r_f["f_stat"]
    assert abs(r_o["perm_p"] - r_f["perm_p"]) < 0.03  # independent MC permutation streams
    assert r_f == r_f2
