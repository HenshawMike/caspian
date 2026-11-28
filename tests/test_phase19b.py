"""Phase 19B (CSP-P19B-E001) Unit & Protocol Verification Tests (tests/test_phase19b.py)."""
import numpy as np

from experiments.phase19_experiments import CONFIRMATORY_SEEDS_19, SMOKE_SEEDS_19, ast_leakage_audit_phase19
from experiments.phase19b_experiments import (
    A_CLUSTER_D,
    B_CLUSTER_C,
    B_CLUSTER_D,
    CLUSTER_C_PARTIAL,
    CLUSTER_D_INCOMPAT,
    CONFIRMATORY_SEEDS_19B,
    LEARNING_CURVE_BUDGETS,
    OVERLOAD_INITS_6,
    SMOKE_SEEDS_19B,
    BalancedCovAblationAgent,
    EqualComputeScratchEnsemble,
    compute_aulc,
    compute_cvar,
    compute_n90,
)
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import A_CLUSTER_NOMINAL, B_CLUSTER_NOMINAL, CLUSTER_A_NOMINAL


def test_phase19b_seed_disjointness():
    """Confirm Phase 19B seeds are strictly disjoint from all prior phases (1..265) and smoke seeds."""
    prior = set(range(1, 266)) | set(SMOKE_SEEDS_19) | set(CONFIRMATORY_SEEDS_19)
    assert len(CONFIRMATORY_SEEDS_19B) == 20
    assert len(SMOKE_SEEDS_19B) == 5
    assert set(CONFIRMATORY_SEEDS_19B).isdisjoint(prior)
    assert set(SMOKE_SEEDS_19B).isdisjoint(prior)
    assert set(CONFIRMATORY_SEEDS_19B).isdisjoint(set(SMOKE_SEEDS_19B))


def test_phase19b_semantic_firewall_on_new_clusters():
    """Verify Cluster_C and Cluster_D strictly pass Observation.assert_semantic_purity()."""
    for env in (CLUSTER_C_PARTIAL, CLUSTER_D_INCOMPAT):
        obs = env.make_neutral_observation(np.array([0.2, -0.3, 0.1, 0.4]), 1.5, 3, 1)
        obs.assert_semantic_purity()
        assert len(obs.entities[0].properties) == 8


def test_cluster_c_partial_mutation_and_boundary():
    """Cluster_C mutates only action a=3 and tightens state_bound to 1.15."""
    assert CLUSTER_C_PARTIAL.state_bound == 1.15
    for a in (0, 1, 2, 4):
        assert np.allclose(B_CLUSTER_C[a], B_CLUSTER_NOMINAL[a])
    assert float(np.linalg.norm(B_CLUSTER_C[3] - B_CLUSTER_NOMINAL[3])) > 0.5


def test_cluster_d_genuinely_non_isomorphic_under_O4():
    """Prove Cluster_D cannot be mapped to Cluster_A by any orthogonal transformation Q in O(4)."""
    # Orthogonal conjugation preserves eigenvalues of A_dyn and singular values of B_act
    eig_a = np.sort(np.abs(np.linalg.eigvals(A_CLUSTER_NOMINAL)))
    eig_d = np.sort(np.abs(np.linalg.eigvals(A_CLUSTER_D)))
    assert float(np.max(np.abs(eig_a - eig_d))) > 0.10

    sv_a = np.sort(np.linalg.svd(B_CLUSTER_NOMINAL, compute_uv=False))
    sv_d = np.sort(np.linalg.svd(B_CLUSTER_D, compute_uv=False))
    assert float(np.max(np.abs(sv_a - sv_d))) > 0.20


def test_locked_cvar_aulc_n90_math():
    """Verify exact locked formulas for CVaR-20%, AULC, and interpolated N_90."""
    vals = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
    # alpha=0.20, n=10 -> k=2 -> mean([10, 20]) = 15.0
    assert abs(compute_cvar(vals, alpha=0.20) - 15.0) < 1e-9

    # AULC of constant 0.8 * oracle is exactly 0.8
    assert abs(compute_aulc(LEARNING_CURVE_BUDGETS, [80.0] * 5, 100.0) - 0.80) < 1e-9

    # N_90 linear interpolation: at N=15 score=80, N=25 score=100 -> 90% of 100 is 90 -> N=20.0
    assert abs(compute_n90([15, 25, 40, 60, 100], [80.0, 100.0, 100.0, 100.0, 100.0], 100.0) - 20.0) < 1e-9
    # Right-censored at 120 when never reached
    assert compute_n90([15, 25, 40, 60, 100], [50.0] * 5, 100.0) == 120.0
    assert len(OVERLOAD_INITS_6) == 6


def test_ablation_wrapper_does_not_mutate_primary_agent():
    """Verify BalancedCovAblationAgent clones the primary world model without mutating it."""
    log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=120, seed=9601)
    log_c = CLUSTER_C_PARTIAL.collect_telemetry_log(n_steps=40, seed=9602)
    ag = CaspianOpsAgent(seed=9601, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    ag.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])
    eid_c = ag.ingest_operational_log(log_c["X_t"], log_c["A_t"], log_c["X_next"], log_c["dE"])

    cov_before = ag.world_model.dynamics[eid_c].cov_trans.copy()
    abl = BalancedCovAblationAgent(ag, eid_target=eid_c, cap_ratio=4.0)
    cov_after = ag.world_model.dynamics[eid_c].cov_trans
    assert np.array_equal(cov_before, cov_after)
    act = abl.recommend_action(log_c["X_t"][0])
    assert act in {0, 1, 2, 3, 4}


def test_equal_compute_scratch_ensemble_and_ast_audit():
    """Verify EqualComputeScratchEnsemble runs cleanly and AST firewall passes with 0 violations."""
    log_b = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=25, seed=9603)
    eq = EqualComputeScratchEnsemble(seed=9603, horizon=3, beta_uncertainty=0.5)
    eq.fit(log_b["X_t"], log_b["A_t"], log_b["X_next"], log_b["dE"], target_budget_ms=50.0, min_members=2, max_members=3)
    assert 2 <= len(eq.members) <= 3
    pred = eq.predict_x_next(log_b["X_t"][:5], log_b["A_t"][:5])
    assert pred.shape == (5, 8)
    assert eq.recommend_action(log_b["X_t"][0]) in {0, 1, 2, 3, 4}

    aud = ast_leakage_audit_phase19()
    assert aud["passed"] and len(aud["violations"]) == 0
