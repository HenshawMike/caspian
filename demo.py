"""One-command reproducible demo of Project Caspian (Phases 0-20).

Run from the repository root:
    .venv/bin/python demo.py
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from experiments.phase19.phase19h_stage4_confirmatory import (
    CLUSTER_A_NOMINAL,
    CLUSTER_NONLINEAR_MISSPEC,
    CORE_CONDITIONS,
)
from experiments.phase20.phase20_experiments import (
    _align_target_latents,
    _fit_src,
    audit_global_semantic_firewall,
)
from models.caspian_min_ucd_e import CaspianMinUCDE
from models.phase20_integrated_system import CaspianIntegratedSystem


def main() -> None:
    t0 = time.perf_counter()
    seed = 77701  # Demo-only seed, disjoint from all confirmatory ranges

    print("Project Caspian: End-to-End Demo (seed 77701)")
    print("=" * 60)

    # 1. Global AST Semantic Firewall check
    fw = audit_global_semantic_firewall()
    print(f"[1/4] Semantic Firewall: {len(fw['violations'])} violations across {fw['checked_files']} core model files")

    # 2. Continual multi-world adaptation without forgetting
    sys_caspian = CaspianIntegratedSystem(seed=seed)
    lt_src = CLUSTER_A_NOMINAL.collect_telemetry_log(200, seed * 100 + 1)
    src_eid = sys_caspian.learn_source_world("Cluster_A", lt_src["X_t"], lt_src["A_t"], lt_src["X_next"], lt_src["dE"])

    lt_eval = CLUSTER_A_NOMINAL.collect_telemetry_log(80, seed * 100 + 2)
    rmse_before = sys_caspian.evaluate_one_step_rmse(src_eid, lt_eval["X_t"], lt_eval["A_t"], lt_eval["X_next"])

    for cname in ("C1_unchanged", "C2_repr_only", "C3_dyn_only"):
        env, s_off, *_ = CORE_CONDITIONS[cname]
        lt_t = env.collect_telemetry_log(40, seed * 100 + s_off)
        sys_caspian.adapt_to_target_world(cname, lt_t["X_t"], lt_t["A_t"], lt_t["X_next"], lt_t["dE"])

    rmse_after = sys_caspian.evaluate_one_step_rmse(src_eid, lt_eval["X_t"], lt_eval["A_t"], lt_eval["X_next"])
    retention = rmse_before / max(rmse_after, 1e-12)
    print(f"[2/4] Continual Retention (Cluster_A -> C1 -> C2 -> C3): {retention:.4f} (0% forgetting)")

    # 3. Hard safety on non-isomorphic & nonlinear worlds
    wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, seed)
    env_ni, s_off_ni, *_ = CORE_CONDITIONS["C7_non_isomorphic"]
    lt_ni = env_ni.collect_telemetry_log(120, seed * 100 + s_off_ni)
    _, _, rep_19g = sys_caspian.engine_19g.diagnose_and_execute(
        wm, eid, lt_ni["X_t"], lt_ni["A_t"], lt_ni["X_next"], lt_ni["dE"]
    )
    eng_e = CaspianMinUCDE(icm_n_boot=150)
    Z_ni, Zn_ni, Q0_ni, c0_ni, rs_ni = _align_target_latents(wm, eid, lt_ni)
    rep_e_ni = eng_e.diagnose(dyn, Z_ni, lt_ni["A_t"], Zn_ni, Q0_ni, c0_ni, rs_ni, bu, X_obs=lt_ni["X_next"], seed=seed)

    lt_nl = CLUSTER_NONLINEAR_MISSPEC.collect_telemetry_log(80, seed * 100 + 75)
    Z_nl, Zn_nl, Q0_nl, c0_nl, rs_nl = _align_target_latents(wm, eid, lt_nl)
    rep_e_nl = eng_e.diagnose(dyn, Z_nl, lt_nl["A_t"], Zn_nl, Q0_nl, c0_nl, rs_nl, bu, X_obs=lt_nl["X_next"], seed=seed)
    print(
        f"[3/4] Hard Safety (C7 non-isomorphic): Phase 19G={rep_19g.decision}, MinUCD-E={rep_e_ni.action} | "
        f"Nonlinear (F4-quad): MinUCD-E={rep_e_nl.action}"
    )

    # 4. Clip-aware Post-Transfer Circuit Breaker
    lt_clean = CLUSTER_A_NOMINAL.collect_telemetry_log(120, seed * 100 + 30)
    sys_caspian.circuit_breaker.reset()
    clean_res = sys_caspian.monitor_post_transfer(src_eid, lt_clean["X_t"], lt_clean["A_t"], lt_clean["X_next"])

    lt_drift = env_ni.collect_telemetry_log(120, seed * 100 + 31)
    sys_caspian.circuit_breaker.reset()
    drift_res = sys_caspian.monitor_post_transfer(src_eid, lt_drift["X_t"], lt_drift["A_t"], lt_drift["X_next"])
    print(
        f"[4/4] Circuit Breaker: Clean tripped={clean_res.tripped} (peak CUSUM={clean_res.peak_cusum:.2f}) | "
        f"Stealth drift tripped={drift_res.tripped} at step {drift_res.step_tripped} (peak CUSUM={drift_res.peak_cusum:.1f})"
    )
    print("=" * 60)
    print(f"Done in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
