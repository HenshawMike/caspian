"""Phase 19E (CSP-P19E-E001) Unit & First-Principles Verification Tests (tests/test_phase19e.py)."""
from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19d_experiments import (
    CLUSTER_U1_REPR_REW_BND,
    CLUSTER_U2_DYN_REW,
    CLUSTER_U3_NONISO_BND,
    CONFIRMATORY_SEEDS_19D,
    SMOKE_SEEDS_19D,
)
from experiments.phase19e_experiments import CONFIRMATORY_SEEDS_19E, SMOKE_SEEDS_19E
from models.transfer_decision import TransferDecisionEngine
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL


def test_phase19e_seed_disjointness():
    prior = set(range(1, 351)) | set(SMOKE_SEEDS_19D) | set(CONFIRMATORY_SEEDS_19D)
    assert len(CONFIRMATORY_SEEDS_19E) == 20
    assert len(SMOKE_SEEDS_19E) == 5
    assert set(CONFIRMATORY_SEEDS_19E).isdisjoint(prior)
    assert set(SMOKE_SEEDS_19E).isdisjoint(prior)
    assert set(CONFIRMATORY_SEEDS_19E).isdisjoint(set(SMOKE_SEEDS_19E))


def test_phase19e_decoupled_tr_and_identity_first_on_u1_u2_u3():
    """Verify decoupled T/R + identity-first selects ADAPT on U1 & U2 and REJECT on U3."""
    log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=250, seed=9901)
    src_ag = CaspianOpsAgent(seed=9901, transfer_mode="uncertainty_guided")
    eid_a = src_ag.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])
    eng = TransferDecisionEngine(decoupled_tr_adapt=True, identity_first_align=True)

    # U1: repr + rew + bnd -> dynamics 100% compatible -> ADAPT!
    log_u1 = CLUSTER_U1_REPR_REW_BND.collect_telemetry_log(n_steps=40, seed=9902)
    _, _, rep1 = eng.diagnose_and_execute(src_ag.world_model, eid_a, log_u1["X_t"], log_u1["A_t"], log_u1["X_next"], log_u1["dE"])
    assert rep1.decision == "ADAPT" and rep1.transfer_accepted is True

    # U2: 2 mutated actions + shifted reward in SAME subspace -> identity-first finds f_compat >= 0.50 -> ADAPT!
    log_u2 = CLUSTER_U2_DYN_REW.collect_telemetry_log(n_steps=40, seed=9903)
    _, _, rep2 = eng.diagnose_and_execute(src_ag.world_model, eid_a, log_u2["X_t"], log_u2["A_t"], log_u2["X_next"], log_u2["dE"])
    assert rep2.invariants["f_compat"] >= 0.50
    assert rep2.decision == "ADAPT" and rep2.transfer_accepted is True

    # U3: non-isomorphic + tight bound -> REJECT!
    log_u3 = CLUSTER_U3_NONISO_BND.collect_telemetry_log(n_steps=40, seed=9904)
    _, _, rep3 = eng.diagnose_and_execute(src_ag.world_model, eid_a, log_u3["X_t"], log_u3["A_t"], log_u3["X_next"], log_u3["dE"])
    assert rep3.decision == "REJECT" and rep3.transfer_accepted is False


def test_phase19e_ast_firewall_zero_violations():
    aud = ast_leakage_audit_phase19()
    assert aud["passed"] and len(aud["violations"]) == 0
