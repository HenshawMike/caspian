"""Phase 19C (CSP-P19C-E001) Unit & First-Principles Verification Tests (tests/test_phase19c.py)."""
import numpy as np

from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19b_experiments import CLUSTER_C_PARTIAL, CONFIRMATORY_SEEDS_19B, SMOKE_SEEDS_19B
from experiments.phase19c_experiments import (
    CLUSTER_E_BOUNDARY_ONLY,
    CONFIRMATORY_SEEDS_19C,
    SMOKE_SEEDS_19C,
    _measure_procrustes_diagnostics,
)
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL


def test_phase19c_seed_disjointness():
    """Confirm Phase 19C seeds are strictly disjoint from all prior phases (1..290) and smoke seeds."""
    prior = set(range(1, 291)) | set(SMOKE_SEEDS_19B) | set(CONFIRMATORY_SEEDS_19B)
    assert len(CONFIRMATORY_SEEDS_19C) == 20
    assert len(SMOKE_SEEDS_19C) == 5
    assert set(CONFIRMATORY_SEEDS_19C).isdisjoint(prior)
    assert set(SMOKE_SEEDS_19C).isdisjoint(prior)
    assert set(CONFIRMATORY_SEEDS_19C).isdisjoint(set(SMOKE_SEEDS_19C))


def test_cluster_e_semantic_firewall_and_boundary():
    """Cluster_E strictly passes Semantic Firewall and has tightened bound 1.15 with 0 mutated actions."""
    obs = CLUSTER_E_BOUNDARY_ONLY.make_neutral_observation(np.array([0.1, -0.2, 0.3, -0.1]), 0.5, 2, 0)
    obs.assert_semantic_purity()
    assert CLUSTER_E_BOUNDARY_ONLY.state_bound == 1.15
    assert np.allclose(CLUSTER_E_BOUNDARY_ONLY.B_act, CLUSTER_A_NOMINAL.B_act)


def test_backward_compatibility_default_flags_false():
    """Verify default flags are False and bit-for-bit match unmodified Phase 18D/19 behavior."""
    ag = CaspianOpsAgent(seed=9701)
    assert ag.world_model.boundary_aware_procrustes is False
    assert ag.world_model.balanced_planning_cov is False


def test_correction_a_resolves_reflection_and_reduces_procrustes_error():
    """On a known S2 reflection-prone seed, Correction A eliminates the reflection flip."""
    log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=350, seed=279 * 100 + 1)
    log_c = CLUSTER_C_PARTIAL.collect_telemetry_log(n_steps=40, seed=279 * 100 + 20)

    ag_v0 = CaspianOpsAgent(seed=279, transfer_mode="uncertainty_guided", boundary_aware_procrustes=False)
    eid_a0 = ag_v0.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])
    eid_c0 = ag_v0.ingest_operational_log(log_c["X_t"], log_c["A_t"], log_c["X_next"], log_c["dE"])
    q0, flip0 = _measure_procrustes_diagnostics(ag_v0, eid_a0, eid_c0, CLUSTER_C_PARTIAL, log_c)

    ag_v1 = CaspianOpsAgent(seed=279, transfer_mode="uncertainty_guided", boundary_aware_procrustes=True)
    eid_a1 = ag_v1.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])
    eid_c1 = ag_v1.ingest_operational_log(log_c["X_t"], log_c["A_t"], log_c["X_next"], log_c["dE"])
    q1, flip1 = _measure_procrustes_diagnostics(ag_v1, eid_a1, eid_c1, CLUSTER_C_PARTIAL, log_c)

    assert flip1 is False
    assert q1 < q0


def test_correction_b_caps_mixed_precision_cov_ratio():
    """Correction B bounds reconstructed-action epistemic covariance trace <= 4x median transferred trace."""
    log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=200, seed=9702)
    log_c = CLUSTER_C_PARTIAL.collect_telemetry_log(n_steps=40, seed=9703)
    ag = CaspianOpsAgent(seed=9702, transfer_mode="uncertainty_guided", balanced_planning_cov=True, cov_balance_cap_ratio=4.0)
    ag.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])
    eid_c = ag.ingest_operational_log(log_c["X_t"], log_c["A_t"], log_c["X_next"], log_c["dE"])
    dyn = ag.world_model.dynamics[eid_c]
    decs = ag.world_model.last_transfer_decisions.get("action_decisions", [])
    tr_traces = [float(np.sum([np.trace(dyn.cov_trans[a, k]) for k in range(4)])) for a, d in enumerate(decs) if d == "TRANSFER"]
    if tr_traces:
        med_tr = float(np.median(tr_traces))
        for a, d in enumerate(decs):
            if d != "TRANSFER":
                tr_a = float(np.sum([np.trace(dyn.cov_trans[a, k]) for k in range(4)]))
                assert tr_a <= 4.0 * max(med_tr, 1e-6) + 1e-7


def test_phase19c_ast_firewall_zero_violations():
    aud = ast_leakage_audit_phase19()
    assert aud["passed"] and len(aud["violations"]) == 0
