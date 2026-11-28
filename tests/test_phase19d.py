"""Phase 19D (CSP-P19D-E001) Unit & First-Principles Verification Tests (tests/test_phase19d.py)."""
import numpy as np

from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19c_experiments import CONFIRMATORY_SEEDS_19C, SMOKE_SEEDS_19C
from experiments.phase19d_experiments import (
    CLUSTER_C3_DYN_ONLY,
    CLUSTER_C5_BND_ONLY,
    CLUSTER_C7B_RECONSTRUCT,
    CLUSTER_U1_REPR_REW_BND,
    CLUSTER_U2_DYN_REW,
    CLUSTER_U3_NONISO_BND,
    CONFIRMATORY_SEEDS_19D,
    SMOKE_SEEDS_19D,
    compute_ece,
)
from models.transfer_decision import TransferDecisionEngine
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_INCIDENT, CLUSTER_A_NOMINAL, CLUSTER_B_MIGRATED


def test_phase19d_seed_disjointness():
    prior = set(range(1, 321)) | set(SMOKE_SEEDS_19C) | set(CONFIRMATORY_SEEDS_19C)
    assert len(CONFIRMATORY_SEEDS_19D) == 20
    assert len(SMOKE_SEEDS_19D) == 5
    assert set(CONFIRMATORY_SEEDS_19D).isdisjoint(prior)
    assert set(SMOKE_SEEDS_19D).isdisjoint(prior)
    assert set(CONFIRMATORY_SEEDS_19D).isdisjoint(set(SMOKE_SEEDS_19D))


def test_phase19d_semantic_firewall_all_conditions():
    for env in (
        CLUSTER_C3_DYN_ONLY,
        CLUSTER_C5_BND_ONLY,
        CLUSTER_C7B_RECONSTRUCT,
        CLUSTER_U1_REPR_REW_BND,
        CLUSTER_U2_DYN_REW,
        CLUSTER_U3_NONISO_BND,
    ):
        obs = env.make_neutral_observation(np.array([0.1, -0.2, 0.3, -0.1]), 0.5, 1, 0)
        obs.assert_semantic_purity()
        assert len(obs.entities[0].properties) == 8


def test_transfer_decision_engine_unchanged_and_dyn_only_detection():
    """Verify engine selects PRESERVE on unchanged Cluster_A and detects C3_dyn_only (fixing silent blindness)."""
    log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=250, seed=9801)
    src_ag = CaspianOpsAgent(seed=9801, transfer_mode="uncertainty_guided")
    eid_a = src_ag.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])
    engine = TransferDecisionEngine()

    # C1 unchanged -> PRESERVE
    log_c1 = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=40, seed=9802)
    _, _, rep1 = engine.diagnose_and_execute(src_ag.world_model, eid_a, log_c1["X_t"], log_c1["A_t"], log_c1["X_next"], log_c1["dE"])
    assert rep1.decision == "PRESERVE"
    assert rep1.transfer_accepted is True
    assert 0.0 < rep1.transfer_confidence < 1.0

    # C3 dynamics-only shift (same schema & reward!) -> dyn_shift must be True!
    log_c3 = CLUSTER_C3_DYN_ONLY.collect_telemetry_log(n_steps=40, seed=9803)
    _, _, rep3 = engine.diagnose_and_execute(src_ag.world_model, eid_a, log_c3["X_t"], log_c3["A_t"], log_c3["X_next"], log_c3["dE"])
    assert rep3.diagnosis["dyn_shift"] is True
    assert rep3.diagnosis["repr_shift"] is False
    assert rep3.diagnosis["rew_shift"] is False

    # C4 reward-only shift -> rew_shift must be True!
    log_c4 = CLUSTER_A_INCIDENT.collect_telemetry_log(n_steps=40, seed=9804)
    _, _, rep4 = engine.diagnose_and_execute(src_ag.world_model, eid_a, log_c4["X_t"], log_c4["A_t"], log_c4["X_next"], log_c4["dE"])
    assert rep4.diagnosis["rew_shift"] is True
    assert rep4.diagnosis["repr_shift"] is False


def test_ece_math_and_ast_firewall():
    # Perfectly calibrated predictions have ECE == 0.0
    probs = np.array([0.0, 0.0, 1.0, 1.0])
    labels = np.array([0.0, 0.0, 1.0, 1.0])
    assert abs(compute_ece(probs, labels, n_bins=5)) < 1e-9

    aud = ast_leakage_audit_phase19()
    assert aud["passed"] and len(aud["violations"]) == 0
