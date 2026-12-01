"""Unit and contract tests for Phase 19F Stage F: Compatibility-Gated Constraint Diagnosis (M6)."""
import numpy as np

from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19b_experiments import CLUSTER_D_INCOMPAT, SHIFT_BUDGET
from experiments.phase19d_experiments import CLUSTER_C5_BND_ONLY
from experiments.phase19f_stage_bc import collect_controlled_contact_log
from models.constraint_inference import ConstraintInferenceModule
from models.transfer_decision import TransferDecisionEngine
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL


def _build_source_agent(seed: int = 9971):
    log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=350, seed=seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid_a = ag.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])
    return ag, eid_a


def test_compatibility_gate_abstains_without_executing_comparison():
    """When f_compat < min_compat_frac, comparative constraint inference MUST NOT run and MUST return
    INSUFFICIENT_EVIDENCE (never collapsing to UNCHANGED)."""
    ag, eid_a = _build_source_agent(9971)
    log_c7 = CLUSTER_D_INCOMPAT.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=997107)

    ci = ConstraintInferenceModule(mechanism="m5")
    rep = ci.diagnose(
        ag.world_model, eid_a,
        log_c7["X_t"], log_c7["A_t"], log_c7["X_next"],
        f_compat=0.0, min_compat_frac=0.50,
    )
    assert rep.decision == "INSUFFICIENT_EVIDENCE"
    assert rep.reason == "incompatible_representation"
    assert rep.prob_changed == 0.50
    assert rep.confidence == 0.50
    assert rep.n_total_probes == 0
    assert rep.per_face == []


def test_zero_contact_abstention_preserved_when_compatible():
    """When f_compat >= min_compat_frac but transitions never approach boundaries, M6 returns
    INSUFFICIENT_EVIDENCE with reason='insufficient_boundary_contact'."""
    ag, eid_a = _build_source_agent(9971)
    log_zero = collect_controlled_contact_log(CLUSTER_C5_BND_ONLY, SHIFT_BUDGET, 997115, 0.25, 3, True)

    ci = ConstraintInferenceModule(mechanism="m5")
    rep = ci.diagnose(
        ag.world_model, eid_a,
        log_zero["X_t"], log_zero["A_t"], log_zero["X_next"],
        f_compat=1.0, min_compat_frac=0.50,
    )
    assert rep.decision == "INSUFFICIENT_EVIDENCE"
    assert rep.reason == "insufficient_boundary_contact"
    assert rep.prob_changed == 0.50


def test_m6_integrated_non_isomorphic_and_boundary_shift():
    """Downstream TransferDecisionEngine with M6:
    - On C7_non_isomorphic: boundary_status == INSUFFICIENT_EVIDENCE, bnd_shift == False, decision == REJECT.
    - On C5_bnd_only: boundary_status == CHANGED, bnd_shift == True, transfer_accepted == True.
    """
    ag, eid_a = _build_source_agent(9971)
    eng_m6 = TransferDecisionEngine(
        decoupled_tr_adapt=True,
        identity_first_align=True,
        compatibility_gated_constraint_inference=True,
        constraint_mechanism="m5",
    )

    log_c7 = CLUSTER_D_INCOMPAT.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=997107)
    _, _, rep_c7 = eng_m6.diagnose_and_execute(
        ag.world_model, eid_a, log_c7["X_t"], log_c7["A_t"], log_c7["X_next"], log_c7["dE"]
    )
    assert rep_c7.invariants["f_compat"] < 0.50
    assert rep_c7.boundary_status == "INSUFFICIENT_EVIDENCE"
    assert rep_c7.boundary_reason == "incompatible_representation"
    assert rep_c7.diagnosis["bnd_shift"] is False
    assert rep_c7.decision == "REJECT"
    assert rep_c7.transfer_accepted is False

    log_c5 = CLUSTER_C5_BND_ONLY.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=997105)
    _, _, rep_c5 = eng_m6.diagnose_and_execute(
        ag.world_model, eid_a, log_c5["X_t"], log_c5["A_t"], log_c5["X_next"], log_c5["dE"]
    )
    assert rep_c5.boundary_status == "CHANGED"
    assert rep_c5.diagnosis["bnd_shift"] is True
    assert rep_c5.transfer_accepted is True


def test_backward_compatibility_and_determinism_and_ast():
    """Verify default flags preserve Phase 19E behavior, M2/M4/M5/M6 are deterministic, and 0 AST violations."""
    ag, eid_a = _build_source_agent(9972)
    log_c5 = CLUSTER_C5_BND_ONLY.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=997205)

    # Default flags off
    eng_def = TransferDecisionEngine(decoupled_tr_adapt=True, identity_first_align=True)
    assert eng_def.use_constraint_inference is False
    assert eng_def.compatibility_gated_constraint_inference is False

    # Determinism across M2, M4, M5, M6
    for mech, gated in [("m2", False), ("m4", False), ("m5", False), ("m5", True), ("m2", True)]:
        eng = TransferDecisionEngine(
            decoupled_tr_adapt=True,
            identity_first_align=True,
            use_constraint_inference=(not gated),
            compatibility_gated_constraint_inference=gated,
            constraint_mechanism=mech,
        )
        _, _, r1 = eng.diagnose_and_execute(
            ag.world_model, eid_a, log_c5["X_t"], log_c5["A_t"], log_c5["X_next"], log_c5["dE"]
        )
        _, _, r2 = eng.diagnose_and_execute(
            ag.world_model, eid_a, log_c5["X_t"], log_c5["A_t"], log_c5["X_next"], log_c5["dE"]
        )
        assert r1.decision == r2.decision
        assert r1.boundary_status == r2.boundary_status
        assert r1.invariants["rho_bnd"] == r2.invariants["rho_bnd"]

    ast_audit = ast_leakage_audit_phase19()
    assert ast_audit["passed"] is True
    assert len(ast_audit["violations"]) == 0
