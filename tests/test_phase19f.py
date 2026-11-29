"""Phase 19F Stage D Comprehensive Unit & Safety Tests (tests/test_phase19f.py).

Covers all 12 required verification dimensions:
1. Unchanged constraints
2. Boundary-only changes
3. Dynamics-only changes (explicit false-boundary-discovery test)
4. Simultaneous boundary and dynamics changes
5. Representation changes
6. Sparse evidence
7. Zero informative evidence (INSUFFICIENT_EVIDENCE)
8. Noisy observations
9. Mutated actions
10. Deterministic repeatability
11. Numerical stability (degenerate/constant inputs)
12. Backward compatibility (default use_constraint_inference=False) + AST firewall
"""
import numpy as np

from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19c_experiments import CLUSTER_C2_CONTROLLABLE
from experiments.phase19d_experiments import CLUSTER_C3_DYN_ONLY, CLUSTER_C5_BND_ONLY
from experiments.phase19f_stage_bc import collect_controlled_contact_log
from models.constraint_inference import ConstraintInferenceModule
from models.transfer_decision import TransferDecisionEngine
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL, CLUSTER_B_MIGRATED


def _fit_source(seed: int = 9951):
    log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=300, seed=seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])
    return ag.world_model, eid


def test_unchanged_and_boundary_only_and_representation_shift():
    wm, eid = _fit_source(9951)
    ci = ConstraintInferenceModule()

    # 1. Unchanged constraints -> UNCHANGED
    log_u = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=40, seed=995130)
    rep_u = ci.diagnose(wm, eid, log_u["X_t"], log_u["A_t"], log_u["X_next"])
    assert rep_u.decision == "UNCHANGED"
    assert rep_u.prob_changed < 0.50

    # 2. Boundary-only change (1.60 -> 1.15) -> CHANGED
    log_b = CLUSTER_C5_BND_ONLY.collect_telemetry_log(n_steps=40, seed=995131)
    rep_b = ci.diagnose(wm, eid, log_b["X_t"], log_b["A_t"], log_b["X_next"])
    assert rep_b.decision == "CHANGED"
    assert rep_b.prob_changed > 0.50

    # 5. Representation-only shift (Cluster_B, bound still 1.60) -> UNCHANGED
    log_r = CLUSTER_B_MIGRATED.collect_telemetry_log(n_steps=40, seed=995132)
    rep_r = ci.diagnose(wm, eid, log_r["X_t"], log_r["A_t"], log_r["X_next"])
    assert rep_r.decision == "UNCHANGED"


def test_dynamics_only_no_false_boundary_discovery_and_simultaneous_shift():
    """Explicit test for false boundary discovery under dynamics-only shift, plus simultaneous shift."""
    wm, eid = _fit_source(9952)
    ci = ConstraintInferenceModule()

    # 3 & 9. Dynamics-only (mutated a=4, unchanged bound 1.60) -> must filter mutated action & NOT false-alarm!
    log_d = CLUSTER_C3_DYN_ONLY.collect_telemetry_log(n_steps=40, seed=995232)
    rep_d = ci.diagnose(wm, eid, log_d["X_t"], log_d["A_t"], log_d["X_next"])
    assert rep_d.action_interior_ok[4] is False
    assert rep_d.decision != "CHANGED"

    # 4. Simultaneous boundary (1.15) + dynamics (a=4) + representation shift -> CHANGED
    log_both = CLUSTER_C2_CONTROLLABLE.collect_telemetry_log(n_steps=40, seed=995234)
    rep_both = ci.diagnose(wm, eid, log_both["X_t"], log_both["A_t"], log_both["X_next"])
    assert rep_both.decision == "CHANGED"


def test_sparse_and_zero_informative_evidence_abstention():
    wm, eid = _fit_source(9953)
    ci = ConstraintInferenceModule()

    # 7. Zero informative evidence (strictly interior trajectories) -> INSUFFICIENT_EVIDENCE
    log_z = collect_controlled_contact_log(CLUSTER_C5_BND_ONLY, 40, 995314, init_radius=0.25, reset_every=3, enforce_zero_contact=True)
    rep_z = ci.diagnose(wm, eid, log_z["X_t"], log_z["A_t"], log_z["X_next"])
    assert rep_z.decision == "INSUFFICIENT_EVIDENCE"
    assert rep_z.prob_changed == 0.50 and rep_z.confidence == 0.50

    # 6. Sparse evidence (only 5 steps) -> INSUFFICIENT_EVIDENCE
    rep_sp = ci.diagnose(wm, eid, log_z["X_t"][:5], log_z["A_t"][:5], log_z["X_next"][:5])
    assert rep_sp.decision == "INSUFFICIENT_EVIDENCE"


def test_noisy_observations_determinism_numerical_stability_and_backward_compat():
    wm, eid = _fit_source(9954)
    ci = ConstraintInferenceModule()
    rng = np.random.default_rng(9954)

    # 8. Noisy observations on boundary-only shift still finite & stable
    log_b = CLUSTER_C5_BND_ONLY.collect_telemetry_log(n_steps=40, seed=995431)
    X_noisy = log_b["X_t"] + rng.normal(0.0, 0.02, size=log_b["X_t"].shape)
    Xn_noisy = log_b["X_next"] + rng.normal(0.0, 0.02, size=log_b["X_next"].shape)
    rep_n1 = ci.diagnose(wm, eid, X_noisy, log_b["A_t"], Xn_noisy)
    rep_n2 = ci.diagnose(wm, eid, X_noisy, log_b["A_t"], Xn_noisy)
    # 10. Deterministic repeatability
    assert rep_n1.decision == rep_n2.decision
    assert rep_n1.prob_changed == rep_n2.prob_changed
    assert np.isfinite(rep_n1.prob_changed)

    # 11. Numerical stability on degenerate/constant observations
    X_const = np.zeros((12, 8), dtype=float)
    A_const = np.zeros(12, dtype=int)
    rep_deg = ci.diagnose(wm, eid, X_const, A_const, X_const)
    assert rep_deg.decision == "INSUFFICIENT_EVIDENCE"
    assert np.isfinite(rep_deg.prob_changed)

    # 12. Backward compatibility (default use_constraint_inference=False) + AST zero leakage
    eng_default = TransferDecisionEngine()
    assert eng_default.use_constraint_inference is False
    aud = ast_leakage_audit_phase19()
    assert aud["passed"] and len(aud["violations"]) == 0
