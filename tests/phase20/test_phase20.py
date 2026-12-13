"""Phase 20 Stage A — Unit, Mathematical, Circuit-Breaker, Firewall & Integration Tests
(tests/phase20/test_phase20.py).
"""
import math
import numpy as np
import pytest

from experiments.phase19d_experiments import CORE_CONDITIONS
from experiments.phase20.phase20_experiments import (
    ALL_PHASE20_CONFIRMATORY_SEEDS,
    audit_global_semantic_firewall,
    dry_run_audit,
)
from models.phase20_integrated_system import (
    CaspianIntegratedSystem,
    PostTransferCircuitBreaker,
)
from models.world_model import CaspianWorldModel
from prototype.ops_env import CLUSTER_A_NOMINAL


def test_01_circuit_breaker_math_nominal_and_drift_trip():
    rng = np.random.default_rng(2001)
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(250, 200101)
    wm = CaspianWorldModel(in_dim=8, n_latent=4, n_actions=5, seed=2001, boundary_aware=True, basis_sync=True)
    eid = wm.observe_transitions(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    dyn = wm.dynamics[eid]

    # Exact hand-formula verification for u_t on a single transition
    z0 = wm.encode(la["X_t"][:1], eid=eid)[0]
    zn0 = wm.encode(la["X_next"][:1], eid=eid)[0]
    a0 = int(la["A_t"][0])
    cb = PostTransferCircuitBreaker(mu_ref=1.0, slack=1.5, threshold=18.0, var_floor=1e-4)
    st1 = cb.step(z0, a0, zn0, dyn)
    psi = np.concatenate([[1.0], z0])
    u_pred = np.clip((z0 + psi @ dyn.theta_trans[a0]) @ dyn.U_box, dyn.z_min, dyn.z_max)
    r = zn0 - u_pred @ dyn.U_box.T
    S_a = 0.5 * (dyn.sigma_cov_trans[a0] + dyn.sigma_cov_trans[a0].T) + 1e-4 * np.eye(4)
    u_ref = float(r @ np.linalg.solve(S_a, r) / 4.0)
    assert abs(st1.history_u[0] - round(u_ref, 4)) <= 1e-4

    # Clean nominal trajectory stays NOMINAL
    cb.reset()
    la_val = CLUSTER_A_NOMINAL.collect_telemetry_log(60, 200102)
    st_nom = cb.monitor_batch(wm.encode(la_val["X_t"], eid=eid), la_val["A_t"], wm.encode(la_val["X_next"], eid=eid), dyn)
    assert st_nom.tripped is False
    assert st_nom.status == "NOMINAL"

    # Sustained severe drift MUST trip circuit breaker
    cb.reset()
    Zn_drift = wm.encode(la_val["X_next"], eid=eid) + rng.normal(0.6, 0.1, size=(60, 4))
    st_trip = cb.monitor_batch(wm.encode(la_val["X_t"], eid=eid), la_val["A_t"], Zn_drift, dyn)
    assert st_trip.tripped is True
    assert st_trip.status == "TRIPPED_FALLBACK_RECONSTRUCT"
    assert st_trip.step_tripped is not None and st_trip.step_tripped <= 60


def test_02_circuit_breaker_fail_closed_on_nan_and_invalid_action():
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(120, 200201)
    wm = CaspianWorldModel(in_dim=8, n_latent=4, n_actions=5, seed=2002, boundary_aware=True, basis_sync=True)
    eid = wm.observe_transitions(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    dyn = wm.dynamics[eid]

    cb_nan = PostTransferCircuitBreaker()
    st_nan = cb_nan.step(np.array([np.nan, 0.0, 0.0, 0.0]), 0, np.zeros(4), dyn)
    assert st_nan.tripped is True
    assert "non_finite" in st_nan.reason

    cb_act = PostTransferCircuitBreaker()
    st_act = cb_act.step(np.zeros(4), 99, np.zeros(4), dyn)
    assert st_act.tripped is True


def test_03_integrated_system_continual_memory_retention():
    sys_int = CaspianIntegratedSystem(seed=2003, engine_mode="phase19g_default")
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(250, 200301)
    la_val = CLUSTER_A_NOMINAL.collect_telemetry_log(60, 200302)
    eid_src = sys_int.learn_source_world("Cluster_A", la["X_t"], la["A_t"], la["X_next"], la["dE"])
    rmse_before = sys_int.evaluate_one_step_rmse(eid_src, la_val["X_t"], la_val["A_t"], la_val["X_next"])

    for cname in ("C1_unchanged", "C2_repr_only"):
        env, s_off, *_ = CORE_CONDITIONS[cname]
        lt = env.collect_telemetry_log(60, 200300 + s_off)
        res = sys_int.adapt_to_target_world(cname, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"], source_eid=eid_src)
        assert res.engram_count >= 2

    rmse_after = sys_int.evaluate_one_step_rmse(eid_src, la_val["X_t"], la_val["A_t"], la_val["X_next"])
    assert abs(rmse_after - rmse_before) <= 1e-12
    assert len(sys_int.world_model.dynamics) == 3


def test_04_phase20_dry_run_audit_and_semantic_firewall():
    audit = dry_run_audit()
    assert audit["confirmatory_seeds_reserved"] == 60
    assert audit["overlap_all_prior"] == 0
    assert len(ALL_PHASE20_CONFIRMATORY_SEEDS) == 60
    fw = audit_global_semantic_firewall()
    assert fw["passed"] is True and fw["violations"] == []


def test_05_invalid_engine_mode_rejected():
    with pytest.raises(ValueError):
        CaspianIntegratedSystem(engine_mode="unknown_mode")
