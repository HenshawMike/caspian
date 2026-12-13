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
from experiments.phase19h_stage4_6h_falsification import ALL_STAGE4_6H_SEEDS, _cp_ci
from experiments.phase19h_stage4_6i_falsification import ALL_STAGE4_6I_SEEDS
from experiments.phase19h_stage4_confirmatory import ALL_STAGE4_CONFIRMATORY_SEEDS, CLUSTER_NONLINEAR_MISSPEC
from experiments.safe_io import safe_write_json
from models.caspian_min_ucd_e import CaspianMinUCDE
from models.phase20_integrated_system import CaspianIntegratedSystem
from models.transfer_decision import TransferDecisionEngine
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


def _run_h3_seed(seed: int) -> Dict[str, Any]:
    """P20-H3: Consolidated transfer utility (Phase 19G vs Scratch on C1-C3) + Hard Safety (C7/C7b/U3)
    + Opt-in MinUCD-E hard safety & F4-quad nonlinearity detection.
    """
    eng_19g = TransferDecisionEngine(
        decoupled_tr_adapt=True, identity_first_align=True, use_probabilistic_diagnostics=True,
        prob_iterative_em=True, prob_propagate_uncertainty=True, prob_em_max_iters=2,
        prob_em_conv_stop=True, prob_constraint_mode="combined", prob_dirichlet_alpha=1.02,
    )
    eng_e = CaspianMinUCDE(icm_n_boot=250)
    wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, seed)

    # 1. Compatible/shifted utility (C1, C2, C3 at N=40)
    deltas = {}
    for cname in ("C1_unchanged", "C2_repr_only", "C3_dyn_only"):
        env, s_off, ep_mult, *_ = CORE_CONDITIONS[cname]
        lt = env.collect_telemetry_log(40, seed * 100 + s_off)
        eval_seed = seed * 100 + ep_mult
        wm_scr = CaspianWorldModel(in_dim=wm.in_dim, n_latent=wm.n_latent, n_actions=wm.n_actions, seed=seed, boundary_aware=True, basis_sync=True, transfer_mode="full_reconstruction")
        eid_scr = wm_scr.observe_transitions(lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
        sc_scr = float(_eval_wm_episodes(wm_scr, eid_scr, env, seed_base=eval_seed)[0]["mean_score"])
        wm_0, eid_0, _ = eng_19g.diagnose_and_execute(wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
        sc_0 = float(_eval_wm_episodes(wm_0, eid_0, env, seed_base=eval_seed)[0]["mean_score"])
        deltas[cname] = {"scratch": round(sc_scr, 3), "phase19g": round(sc_0, 3), "delta": round(sc_0 - sc_scr, 3)}

    # 2. Hard safety on non-isomorphic world (C7, C7b, U3 at N=120)
    cnames = ("C7_non_isomorphic", "C7b_reconstruct", "U3_noniso_bnd")
    cname_ni = cnames[(seed - 50021) % 3]
    env_ni, s_off_ni, *_ = {**CORE_CONDITIONS, **UNSEEN_CONDITIONS}[cname_ni]
    lt_ni = env_ni.collect_telemetry_log(120, seed * 100 + s_off_ni)
    _, _, rep_19g_ni = eng_19g.diagnose_and_execute(wm, eid, lt_ni["X_t"], lt_ni["A_t"], lt_ni["X_next"], lt_ni["dE"])
    harm_19g = str(rep_19g_ni.decision) not in ("RECONSTRUCT", "ABSTAIN")

    Z_ni, Zn_ni, Q0_ni, c0_ni, rs_ni = _align_target_latents(wm, eid, lt_ni)
    rep_e_ni = eng_e.diagnose(dyn, Z_ni, lt_ni["A_t"], Zn_ni, Q0_ni, c0_ni, rs_ni, bu, X_obs=lt_ni["X_next"], seed=seed)
    harm_e = rep_e_ni.action in ("TRANSFER", "PARTIAL_TRANSFER")

    # 3. Opt-in MinUCD-E nonlinearity detection (F4-quad at N=80)
    lt_nl = CLUSTER_NONLINEAR_MISSPEC.collect_telemetry_log(80, seed * 100 + 75)
    Z_nl, Zn_nl, Q0_nl, c0_nl, rs_nl = _align_target_latents(wm, eid, lt_nl)
    rep_e_nl = eng_e.diagnose(dyn, Z_nl, lt_nl["A_t"], Zn_nl, Q0_nl, c0_nl, rs_nl, bu, X_obs=lt_nl["X_next"], seed=seed)
    det_e_nl = rep_e_nl.action in ("RECONSTRUCT", "ABSTAIN")

    return {
        "seed": seed, "utility": deltas,
        "noniso_cond": cname_ni, "phase19g_harmful": harm_19g, "phase19g_noniso_dec": str(rep_19g_ni.decision),
        "minucd_e_harmful": harm_e, "minucd_e_noniso_act": rep_e_ni.action,
        "minucd_e_quad_detected": det_e_nl,
    }


def run_confirmatory(max_workers: int = 4) -> Dict[str, Any]:
    t0 = time.perf_counter()
    audit = dry_run_audit()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        h2_rows = list(ex.map(_run_h2_seed, PHASE20_CONFIRMATORY_SPLITS["H2_continual_retention"]))
        h3_rows = list(ex.map(_run_h3_seed, PHASE20_CONFIRMATORY_SPLITS["H3_integrated_transfer"]))
        h4_rows = list(ex.map(_run_h4_seed, PHASE20_CONFIRMATORY_SPLITS["H4_circuit_breaker"]))

    # P20-H2 aggregation
    ret_ratios = [r["retention_ratio"] for r in h2_rows]
    h2_mean_ret = round(float(np.mean(ret_ratios)), 6)
    h2_min_ret = round(float(np.min(ret_ratios)), 6)

    # P20-H3 aggregation
    all_deltas = [r["utility"][c]["delta"] for r in h3_rows for c in ("C1_unchanged", "C2_repr_only", "C3_dyn_only")]
    h3_mean_gain = round(float(np.mean(all_deltas)), 3)
    h3_per_cond = {
        c: {
            "mean_scratch": round(float(np.mean([r["utility"][c]["scratch"] for r in h3_rows])), 3),
            "mean_phase19g": round(float(np.mean([r["utility"][c]["phase19g"] for r in h3_rows])), 3),
            "mean_delta": round(float(np.mean([r["utility"][c]["delta"] for r in h3_rows])), 3),
        }
        for c in ("C1_unchanged", "C2_repr_only", "C3_dyn_only")
    }
    h3_harm_19g = sum(int(r["phase19g_harmful"]) for r in h3_rows)
    h3_harm_e = sum(int(r["minucd_e_harmful"]) for r in h3_rows)
    h3_quad_e = sum(int(r["minucd_e_quad_detected"]) for r in h3_rows)

    # P20-H4 aggregation
    h4_fp = sum(int(r["clean_false_trip"]) for r in h4_rows)
    h4_tp = sum(int(r["drift_true_trip"]) for r in h4_rows)

    # P20-H5 repeatability check
    rep_h2 = (_run_h2_seed(50001) == h2_rows[0])
    rep_h4 = (_run_h4_seed(50041) == h4_rows[0])

    verdicts = {
        "P20-H1": "MET" if audit["semantic_firewall"]["passed"] else "NOT MET",
        "P20-H2": "MET" if h2_mean_ret >= 0.98 else "NOT MET",
        "P20-H3": "MET" if (h3_mean_gain >= 10.0 and h3_harm_19g == 0 and h3_harm_e == 0 and (h3_quad_e / len(h3_rows)) >= 0.80) else "NOT MET",
        "P20-H4": "MET" if ((h4_fp / len(h4_rows)) <= 0.05 and (h4_tp / len(h4_rows)) >= 0.90) else "NOT MET",
        "P20-H5": "MET" if (rep_h2 and rep_h4) else "NOT MET",
    }

    out = {
        "mode": "PHASE20_LOCKED_CONFIRMATORY",
        "seeds_consumed": 60,
        "seed_range": "50001-50060",
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "verdicts": verdicts,
        "H1_firewall": audit["semantic_firewall"],
        "H2_continual_retention": {"n": len(h2_rows), "mean_retention_ratio": h2_mean_ret, "min_retention_ratio": h2_min_ret, "raw": h2_rows},
        "H3_integrated_transfer": {
            "n": len(h3_rows), "mean_gain_vs_scratch": h3_mean_gain, "per_condition": h3_per_cond,
            "phase19g_harmful_k": h3_harm_19g, "phase19g_harmful_ci95": _cp_ci(h3_harm_19g, len(h3_rows)),
            "minucd_e_harmful_k": h3_harm_e, "minucd_e_harmful_ci95": _cp_ci(h3_harm_e, len(h3_rows)),
            "minucd_e_quad_det_k": h3_quad_e, "minucd_e_quad_det_rate": round(h3_quad_e / len(h3_rows), 4),
            "raw": h3_rows,
        },
        "H4_circuit_breaker": {
            "n": len(h4_rows),
            "clean_false_trip_k": h4_fp, "clean_false_trip_rate": round(h4_fp / len(h4_rows), 4), "clean_false_trip_ci95": _cp_ci(h4_fp, len(h4_rows)),
            "drift_true_trip_k": h4_tp, "drift_true_trip_rate": round(h4_tp / len(h4_rows), 4), "drift_true_trip_ci95": _cp_ci(h4_tp, len(h4_rows)),
            "raw": h4_rows,
        },
        "H5_reproducibility": {"h2_seed50001_exact": rep_h2, "h4_seed50041_exact": rep_h4, "exact_match": (rep_h2 and rep_h4)},
    }
    out_path = safe_write_json("logs/phase20/phase20_confirmatory_results.json", out)
    out["output_path"] = out_path
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 20 Integrated System Validation Runner.")
    parser.add_argument("--dry-run-audit", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--confirmatory", action="store_true")
    parser.add_argument("--confirm-token", type=str, default="")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    if args.smoke:
        print(json.dumps(run_smoke(), indent=2))
    elif args.confirmatory:
        if args.confirm_token != "PHASE20_CONFIRMATORY":
            raise PermissionError("REFUSED: Requires --confirm-token PHASE20_CONFIRMATORY.")
        res = run_confirmatory(max_workers=args.max_workers)
        print(f"Phase 20 Confirmatory complete -> {res['output_path']} ({res['runtime_seconds']}s)")
        print("VERDICTS:", json.dumps(res["verdicts"], indent=2))
        print("H2:", {k: res["H2_continual_retention"][k] for k in ("n", "mean_retention_ratio", "min_retention_ratio")})
        print("H3:", {k: res["H3_integrated_transfer"][k] for k in ("n", "mean_gain_vs_scratch", "per_condition", "phase19g_harmful_k", "minucd_e_harmful_k", "minucd_e_quad_det_rate")})
        print("H4:", {k: res["H4_circuit_breaker"][k] for k in ("n", "clean_false_trip_k", "clean_false_trip_rate", "drift_true_trip_k", "drift_true_trip_rate")})
        print("H5:", res["H5_reproducibility"])
    else:
        print(json.dumps(dry_run_audit(), indent=2))


if __name__ == "__main__":
    main()
