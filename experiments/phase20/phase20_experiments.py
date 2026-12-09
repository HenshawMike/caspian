"""Phase 20 — Integrated System Validation & Research Consolidation Runner
(experiments/phase20/phase20_experiments.py).

STRICT GOVERNANCE:
- Pre-NumPy BLAS 1-thread pinning for deterministic multi-worker execution.
- Defaults to --dry-run-audit (0 seeds consumed).
- Exploratory smoke seeds: 9001..9003 (--smoke).
- Locked confirmatory seeds: 50001..50060 (requires --confirmatory --confirm-token PHASE20_CONFIRMATORY).
- ZERO overlap with Stage 4 (10001..11350), Stage 4.6E (32001..32100),
  Stage 4.6H (41001..41150), or Stage 4.6I (42001..42150).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List
import numpy as np

from experiments.phase19d_experiments import CORE_CONDITIONS, UNSEEN_CONDITIONS, _eval_wm_episodes
from experiments.phase19g_stage_d import _align_target_latents
from experiments.phase19h_stage4_6d_falsification import ALL_FALSIFICATION_SEEDS as STAGE4_6E_SEEDS, _fit_src
from experiments.phase19h_stage4_6h_falsification import ALL_STAGE4_6H_SEEDS
from experiments.phase19h_stage4_6i_falsification import ALL_STAGE4_6I_SEEDS
from experiments.phase19h_stage4_confirmatory import ALL_STAGE4_CONFIRMATORY_SEEDS, CLUSTER_NONLINEAR_MISSPEC
from experiments.safe_io import safe_write_json
from models.caspian_min_ucd_e import CaspianMinUCDE
from models.phase20_integrated_system import CaspianIntegratedSystem
from models.world_model import CaspianWorldModel
from prototype.ops_env import (
    A_CLUSTER_NOMINAL,
    B_CLUSTER_NOMINAL,
    CLUSTER_A_NOMINAL,
    OPS_ACTION_COSTS,
    OperationalClusterEnv,
    _sla_health_nominal,
)

SMOKE_SEEDS = [9001, 9002, 9003]
PHASE20_CONFIRMATORY_SPLITS: Dict[str, List[int]] = {
    "H2_continual_retention": list(range(50001, 50021)),   # 20
    "H3_integrated_transfer": list(range(50021, 50041)),   # 20
    "H4_circuit_breaker": list(range(50041, 50061)),       # 20
}
ALL_PHASE20_CONFIRMATORY_SEEDS = frozenset(s for v in PHASE20_CONFIRMATORY_SPLITS.values() for s in v)
FORBIDDEN_SEMANTIC_TOKENS = {"food", "hazard", "reward", "beneficial", "harmful", "decode", "unmix_ground_truth", "hidden_state_delta"}


def audit_global_semantic_firewall() -> Dict[str, Any]:
    """P20-H1: AST Semantic Firewall audit across models/phase20_integrated_system.py and Phase 19H modules."""
    targets = [
        "models/phase20_integrated_system.py",
        "models/caspian_min_ucd.py",
        "models/caspian_min_ucd_d.py",
        "models/caspian_min_ucd_e.py",
    ]
    violations = []
    for rel in targets:
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id.lower() in FORBIDDEN_SEMANTIC_TOKENS:
                violations.append(f"{rel}:{node.id}")
            elif isinstance(node, ast.Attribute) and node.attr.lower() in FORBIDDEN_SEMANTIC_TOKENS:
                violations.append(f"{rel}:.{node.attr}")
    return {"checked_files": len(targets), "violations": violations, "passed": len(violations) == 0}


def _run_h2_seed(seed: int) -> Dict[str, Any]:
    """P20-H2: Continual-memory retention across Cluster_A -> C1 -> C2 -> C3."""
    sys_int = CaspianIntegratedSystem(seed=seed, engine_mode="phase19g_default")
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    la_val = CLUSTER_A_NOMINAL.collect_telemetry_log(100, seed * 100 + 2)
    eid_src = sys_int.learn_source_world("Cluster_A", la["X_t"], la["A_t"], la["X_next"], la["dE"])
    rmse_before = sys_int.evaluate_one_step_rmse(eid_src, la_val["X_t"], la_val["A_t"], la_val["X_next"])
    score_before = float(_eval_wm_episodes(sys_int.world_model, eid_src, CLUSTER_A_NOMINAL, seed_base=seed * 100 + 50)[0]["mean_score"])

    for cname in ("C1_unchanged", "C2_repr_only", "C3_dyn_only"):
        env, s_off, *_ = CORE_CONDITIONS[cname]
        lt = env.collect_telemetry_log(60, seed * 100 + s_off)
        sys_int.adapt_to_target_world(cname, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"], source_eid=eid_src)

    rmse_after = sys_int.evaluate_one_step_rmse(eid_src, la_val["X_t"], la_val["A_t"], la_val["X_next"])
    score_after = float(_eval_wm_episodes(sys_int.world_model, eid_src, CLUSTER_A_NOMINAL, seed_base=seed * 100 + 50)[0]["mean_score"])
    ret_ratio = score_after / max(abs(score_before), 1e-6) if score_before > 0 else 1.0
    return {
        "seed": seed, "rmse_before": round(rmse_before, 6), "rmse_after": round(rmse_after, 6),
        "score_before": round(score_before, 3), "score_after": round(score_after, 3),
        "retention_ratio": round(ret_ratio, 6), "engram_count": len(sys_int.world_model.dynamics),
    }


def _run_h4_seed(seed: int) -> Dict[str, Any]:
    """P20-H4: Post-transfer runtime circuit breaker (clean nominal vs stealth post-transfer drift)."""
    sys_int = CaspianIntegratedSystem(seed=seed, engine_mode="phase19g_default")
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    eid_src = sys_int.learn_source_world("Cluster_A", la["X_t"], la["A_t"], la["X_next"], la["dE"])

    # Clean nominal post-transfer stream
    live_clean = CLUSTER_A_NOMINAL.collect_telemetry_log(80, seed * 100 + 70)
    sys_int.circuit_breaker.reset()
    st_clean = sys_int.monitor_post_transfer(eid_src, live_clean["X_t"], live_clean["A_t"], live_clean["X_next"])

    # Stealth post-transfer drift / poisoned dynamics stream
    env_drift = OperationalClusterEnv(
        name="Cluster_A_stealth_drift", telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
        telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset, A_dyn=0.45 * A_CLUSTER_NOMINAL,
        B_act=-B_CLUSTER_NOMINAL, sla_fn=_sla_health_nominal, action_costs=OPS_ACTION_COSTS,
    )
    live_drift = env_drift.collect_telemetry_log(80, seed * 100 + 71)
    sys_int.circuit_breaker.reset()
    st_drift = sys_int.monitor_post_transfer(eid_src, live_drift["X_t"], live_drift["A_t"], live_drift["X_next"])
    return {
        "seed": seed,
        "clean_false_trip": st_clean.tripped, "clean_peak_cusum": st_clean.peak_cusum,
        "drift_true_trip": st_drift.tripped, "drift_step_tripped": st_drift.step_tripped, "drift_peak_cusum": st_drift.peak_cusum,
    }


def dry_run_audit() -> Dict[str, Any]:
    flat = [s for v in PHASE20_CONFIRMATORY_SPLITS.values() for s in v]
    assert len(flat) == 60 and len(set(flat)) == 60
    assert len(ALL_PHASE20_CONFIRMATORY_SEEDS.intersection(ALL_STAGE4_CONFIRMATORY_SEEDS)) == 0
    assert len(ALL_PHASE20_CONFIRMATORY_SEEDS.intersection(STAGE4_6E_SEEDS)) == 0
    assert len(ALL_PHASE20_CONFIRMATORY_SEEDS.intersection(ALL_STAGE4_6H_SEEDS)) == 0
    assert len(ALL_PHASE20_CONFIRMATORY_SEEDS.intersection(ALL_STAGE4_6I_SEEDS)) == 0
    assert len(ALL_PHASE20_CONFIRMATORY_SEEDS.intersection(set(SMOKE_SEEDS))) == 0
    fw = audit_global_semantic_firewall()
    assert fw["passed"], f"Firewall violation: {fw['violations']}"
    return {
        "mode": "PHASE20_DRY_RUN_AUDIT",
        "confirmatory_seeds_reserved": 60,
        "confirmatory_range": "50001-50060",
        "smoke_seeds": SMOKE_SEEDS,
        "overlap_all_prior": 0,
        "semantic_firewall": fw,
    }


def run_smoke() -> Dict[str, Any]:
    t0 = time.perf_counter()
    h2 = [_run_h2_seed(s) for s in SMOKE_SEEDS]
    h4 = [_run_h4_seed(s) for s in SMOKE_SEEDS]
    rep_check = (_run_h4_seed(SMOKE_SEEDS[0]) == h4[0])
    out = {
        "mode": "PHASE20_EXPLORATORY_SMOKE",
        "smoke_seeds": SMOKE_SEEDS,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "semantic_firewall": audit_global_semantic_firewall(),
        "repeatability_exact_match": rep_check,
        "H2_smoke": h2,
        "H4_smoke": h4,
    }
    safe_write_json("logs/phase20/phase20_smoke.json", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 20 Integrated System Validation Runner.")
    parser.add_argument("--dry-run-audit", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--confirmatory", action="store_true")
    parser.add_argument("--confirm-token", type=str, default="")
    args = parser.parse_args()

    if args.smoke:
        print(json.dumps(run_smoke(), indent=2))
    elif args.confirmatory:
        if args.confirm_token != "PHASE20_CONFIRMATORY":
            raise PermissionError("REFUSED: Requires --confirm-token PHASE20_CONFIRMATORY.")
        raise NotImplementedError("Stage B confirmatory execution awaits explicit post-Stage-A authorization.")
    else:
        print(json.dumps(dry_run_audit(), indent=2))


if __name__ == "__main__":
    main()
