"""Phase 19C (CSP-P19C-E001): Boundary-Shift Robustness & Integrated Transfer Correction.

2x2 Factorial First-Principles Validation across 4 shift regimes (S1, S2, S3, S4) at N = 40:
- V0_baseline:        boundary_aware_procrustes=False, balanced_planning_cov=False (Phase 18D/19 baseline)
- V1_procrustes_only: boundary_aware_procrustes=True,  balanced_planning_cov=False (Correction A only)
- V2_cov_cal_only:    boundary_aware_procrustes=False, balanced_planning_cov=True  (Correction B only)
- V3_integrated:      boundary_aware_procrustes=True,  balanced_planning_cov=True  (Correction A + B)

Plus matched external comparators: scratch_caspian, unconditional_transfer, and diagnostic oracle.
Fresh disjoint seeds: Exploratory 9701..9705 (n=5), Locked Confirmatory 301..320 (n=20).
"""
import copy
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import numpy as np

from experiments.phase18_experiments import holm_bonferroni, paired_stats
from experiments.phase19_experiments import ast_leakage_audit_phase19, oracle_ops_action
from experiments.phase19b_experiments import (
    CLUSTER_C_PARTIAL,
    CLUSTER_D_INCOMPAT,
    SHIFT_BUDGET,
    _eval_cluster_episodes,
    compute_cvar,
    exploratory_sensitivity_stats,
)
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import (
    A_CLUSTER_NOMINAL,
    B_CLUSTER_NOMINAL,
    CLUSTER_A_NOMINAL,
    CLUSTER_B_MIGRATED,
    OPS_ACTION_COSTS,
    OPS_IN_DIM,
    OperationalClusterEnv,
    _sla_health_nominal,
    _telemetry_projection,
)

SMOKE_SEEDS_19C = [9701, 9702, 9703, 9704, 9705]
CONFIRMATORY_SEEDS_19C = list(range(301, 321))  # 20 strictly disjoint seeds (301..320)

# --- Shift S4: Cluster_E (Pure Boundary Tightening 1.15, Zero Action Mutation) ---
TELEMETRY_SCHEMA_E = _telemetry_projection(1905)
MIGRATION_OFFSET_E = np.full((1, OPS_IN_DIM), 0.30, dtype=float)

CLUSTER_E_BOUNDARY_ONLY = OperationalClusterEnv(
    name="Cluster_E_boundary_only",
    telemetry_matrix=TELEMETRY_SCHEMA_E,
    telemetry_offset=MIGRATION_OFFSET_E,
    A_dyn=A_CLUSTER_NOMINAL,
    B_act=B_CLUSTER_NOMINAL,
    sla_fn=_sla_health_nominal,
    action_costs=OPS_ACTION_COSTS,
    state_bound=1.15,
)

# --- Shift S2b: Controllable Boundary (1.15) + Partial Action Mutation (a=4 mutated, H=3 oracle solvable) ---
TELEMETRY_SCHEMA_C2 = _telemetry_projection(1906)
MIGRATION_OFFSET_C2 = np.full((1, OPS_IN_DIM), -0.25, dtype=float)
B_CLUSTER_C2 = B_CLUSTER_NOMINAL.copy()
B_CLUSTER_C2[4] = np.array([-0.20, 0.00, 0.45, -0.60], dtype=float)  # Large mutation on a=4; H=3 oracle remains solvable

CLUSTER_C2_CONTROLLABLE = OperationalClusterEnv(
    name="Cluster_C2_controllable_partial_bnd",
    telemetry_matrix=TELEMETRY_SCHEMA_C2,
    telemetry_offset=MIGRATION_OFFSET_C2,
    A_dyn=A_CLUSTER_NOMINAL,
    B_act=B_CLUSTER_C2,
    sla_fn=_sla_health_nominal,
    action_costs=OPS_ACTION_COSTS,
    state_bound=1.15,
)

FACTORIAL_VARIANTS: Dict[str, Tuple[bool, bool]] = {
    "V0_baseline": (False, False),
    "V1_procrustes_only": (True, False),
    "V2_cov_cal_only": (False, True),
    "V3_integrated": (True, True),
}


def _clone_variant(
    src_bytes: bytes,
    seed: int,
    transfer_mode: str = "uncertainty_guided",
    boundary_aware_procrustes: bool = False,
    balanced_planning_cov: bool = False,
) -> CaspianOpsAgent:
    ag = CaspianOpsAgent(
        seed=seed,
        horizon=3,
        beta_uncertainty=0.5,
        transfer_mode=transfer_mode,
        boundary_aware_procrustes=boundary_aware_procrustes,
        balanced_planning_cov=balanced_planning_cov,
    )
    ag.world_model = ag.world_model.from_bytes(src_bytes)
    ag.world_model.transfer_mode = transfer_mode
    ag.world_model.boundary_aware_procrustes = bool(boundary_aware_procrustes)
    ag.world_model.balanced_planning_cov = bool(balanced_planning_cov)
    ag.world_model.cov_balance_cap_ratio = 4.0
    ag.planner.world_model = ag.world_model
    return ag


def _measure_procrustes_diagnostics(
    ag: CaspianOpsAgent,
    eid_src: int,
    eid_tgt: int,
    env_tgt: OperationalClusterEnv,
    log_tgt: Dict[str, np.ndarray],
) -> Tuple[float, bool]:
    """Read-only diagnostic measuring ||Q_hat - Q_true||_F and determinant/reflection flip."""
    ma_wa = CLUSTER_A_NOMINAL.telemetry_matrix @ ag.world_model._get_engram(eid_src).model.W_adapter
    mt_wt = env_tgt.telemetry_matrix @ ag.world_model._get_engram(eid_tgt).model.W_adapter
    Q_true = ma_wa.T @ mt_wt
    src_dyn = ag.world_model.dynamics[eid_src]
    Z_t = ag.world_model.encode(log_tgt["X_t"], eid=eid_tgt)
    Z_n = ag.world_model.encode(log_tgt["X_next"], eid=eid_tgt)
    Q_hat, _, _ = ag.world_model._align_source_dynamics_procrustes(src_dyn, Z_t, log_tgt["A_t"], Z_n)
    q_err = float(np.linalg.norm(Q_hat - Q_true, ord="fro"))
    det_flip = bool(float(np.linalg.det(Q_hat)) * float(np.linalg.det(Q_true)) < 0.0)
    return q_err, det_flip


def run_single_seed_19c(seed: int) -> Dict[str, Any]:
    t_seed0 = time.perf_counter()

    # Semantic Firewall check on all 6 environments
    for env in (CLUSTER_A_NOMINAL, CLUSTER_B_MIGRATED, CLUSTER_C_PARTIAL, CLUSTER_C2_CONTROLLABLE, CLUSTER_D_INCOMPAT, CLUSTER_E_BOUNDARY_ONLY):
        env.make_neutral_observation(np.zeros(4), 0.0, 0, None)

    # Fit shared source engram on Cluster_A (N_src = 350) once per seed
    log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=350, seed=seed * 100 + 1)
    t_src0 = time.perf_counter()
    src_ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid_a = src_ag.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])
    source_fit_ms = (time.perf_counter() - t_src0) * 1000.0
    src_bytes = src_ag.world_model.to_bytes()

    shift_specs = {
        "S1_repr": (CLUSTER_B_MIGRATED, 10, seed * 8100),
        "S2_partial_bnd": (CLUSTER_C_PARTIAL, 20, seed * 8200),
        "S2b_ctrl_partial": (CLUSTER_C2_CONTROLLABLE, 50, seed * 8500),
        "S3_incompat": (CLUSTER_D_INCOMPAT, 30, seed * 8300),
        "S4_boundary_only": (CLUSTER_E_BOUNDARY_ONLY, 40, seed * 8400),
    }

    shifts: Dict[str, Any] = {}
    for skey, (env, soff, sbase) in shift_specs.items():
        log_s = env.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=seed * 100 + soff)
        te_s = env.collect_telemetry_log(n_steps=100, seed=seed * 100 + soff + 1)
        xscale = float(np.std(te_s["X_t"])) + 1e-8
        Xs, As, Xns, dEs = log_s["X_t"], log_s["A_t"], log_s["X_next"], log_s["dE"]

        entry: Dict[str, Any] = {}

        # 4 factorial variants
        for vname, (use_a, use_b) in FACTORIAL_VARIANTS.items():
            ag = _clone_variant(
                src_bytes,
                seed=seed,
                transfer_mode="uncertainty_guided",
                boundary_aware_procrustes=use_a,
                balanced_planning_cov=use_b,
            )
            t0 = time.perf_counter()
            eid_t = ag.ingest_operational_log(Xs, As, Xns, dEs)
            t_adapt_ms = (time.perf_counter() - t0) * 1000.0
            dec = copy.deepcopy(ag.world_model.last_transfer_decisions)
            pred = ag.world_model.predict_step(te_s["X_t"], te_s["A_t"], eid=eid_t)["x_next"]
            ev = _eval_cluster_episodes(env, lambda x, s, t: ag.recommend_action(x, eid=eid_t)[0], seed_base=sbase)
            q_err, det_flip = (
                _measure_procrustes_diagnostics(ag, eid_a, eid_t, env, log_s)
                if skey != "S3_incompat"
                else (float("nan"), False)
            )
            acts = dec.get("action_decisions", [])
            unchanged_false_rec = (
                float(sum(1 for a_i in (0, 1, 2, 4) if a_i < len(acts) and acts[a_i] == "RECONSTRUCT") / 4.0)
                if skey == "S2_partial_bnd"
                else (
                    float(sum(1 for a_i in (0, 1, 2, 3) if a_i < len(acts) and acts[a_i] == "RECONSTRUCT") / 4.0)
                    if skey == "S2b_ctrl_partial"
                    else float(sum(1 for d in acts if d == "RECONSTRUCT") / max(len(acts), 1))
                )
            )
            entry[vname] = {
                "score": ev["mean_score"],
                "breach": ev["mean_breach"],
                "episode_scores": ev["episode_scores"],
                "nrmse": float(np.sqrt(np.mean((pred - te_s["X_next"]) ** 2)) / xscale),
                "target_adapt_ms": round(t_adapt_ms, 3),
                "mean_inference_ms": round(ag.mean_latency_ms(), 4),
                "procrustes_err": round(q_err, 5) if np.isfinite(q_err) else None,
                "reflection_flip": det_flip,
                "unchanged_false_reconstruct_rate": round(unchanged_false_rec, 4),
                "transfer_decisions": dec,
            }

        # Matched scratch_caspian
        ag_sc = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="full_reconstruction")
        t1 = time.perf_counter()
        eid_sc = ag_sc.ingest_operational_log(Xs, As, Xns, dEs)
        t_sc_ms = (time.perf_counter() - t1) * 1000.0
        p_sc = ag_sc.world_model.predict_step(te_s["X_t"], te_s["A_t"], eid=eid_sc)["x_next"]
        ev_sc = _eval_cluster_episodes(env, lambda x, s, t: ag_sc.recommend_action(x, eid=eid_sc)[0], seed_base=sbase)
        entry["scratch_caspian"] = {
            "score": ev_sc["mean_score"],
            "breach": ev_sc["mean_breach"],
            "episode_scores": ev_sc["episode_scores"],
            "nrmse": float(np.sqrt(np.mean((p_sc - te_s["X_next"]) ** 2)) / xscale),
            "target_adapt_ms": round(t_sc_ms, 3),
            "mean_inference_ms": round(ag_sc.mean_latency_ms(), 4),
        }

        # Unconditional transfer
        ag_un = _clone_variant(src_bytes, seed=seed, transfer_mode="dynamics_and_boundary")
        t2 = time.perf_counter()
        eid_un = ag_un.ingest_operational_log(Xs, As, Xns, dEs)
        t_un_ms = (time.perf_counter() - t2) * 1000.0
        p_un = ag_un.world_model.predict_step(te_s["X_t"], te_s["A_t"], eid=eid_un)["x_next"]
        ev_un = _eval_cluster_episodes(env, lambda x, s, t: ag_un.recommend_action(x, eid=eid_un)[0], seed_base=sbase)
        entry["unconditional_transfer"] = {
            "score": ev_un["mean_score"],
            "breach": ev_un["mean_breach"],
            "episode_scores": ev_un["episode_scores"],
            "nrmse": float(np.sqrt(np.mean((p_un - te_s["X_next"]) ** 2)) / xscale),
            "target_adapt_ms": round(t_un_ms, 3),
        }

        # Diagnostic oracle
        ev_or = _eval_cluster_episodes(env, lambda x, s, t: oracle_ops_action(env, s, horizon=3), seed_base=sbase)
        entry["oracle"] = {"score": ev_or["mean_score"], "episode_scores": ev_or["episode_scores"]}

        shifts[skey] = entry

    return {
        "seed": int(seed),
        "source_fit_ms": round(source_fit_ms, 3),
        "wall_time_seed_s": round(time.perf_counter() - t_seed0, 3),
        "shifts": shifts,
    }


def aggregate_phase19c(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    seeds = [r["seed"] for r in rows]

    def vec(skey: str, model: str, field: str) -> np.ndarray:
        return np.array([r["shifts"][skey][model][field] for r in rows], dtype=float)

    # --- P19C-H1: Correction A Mechanism (V1 vs V0 on S2 & S4 Procrustes + false reconstruct) ---
    q_v0_s2 = vec("S2_partial_bnd", "V0_baseline", "procrustes_err")
    q_v1_s2 = vec("S2_partial_bnd", "V1_procrustes_only", "procrustes_err")
    q_v0_s4 = vec("S4_boundary_only", "V0_baseline", "procrustes_err")
    q_v1_s4 = vec("S4_boundary_only", "V1_procrustes_only", "procrustes_err")
    fr_v0_s2 = vec("S2_partial_bnd", "V0_baseline", "unchanged_false_reconstruct_rate")
    fr_v1_s2 = vec("S2_partial_bnd", "V1_procrustes_only", "unchanged_false_reconstruct_rate")

    h1_q_s2 = paired_stats(q_v1_s2, q_v0_s2, higher_is_better=False, seed=101)
    h1_q_s4 = paired_stats(q_v1_s4, q_v0_s4, higher_is_better=False, seed=102)
    h1_fr_s2 = paired_stats(fr_v1_s2, fr_v0_s2, higher_is_better=False, seed=103)
    h1_holm = holm_bonferroni({"q_s2": h1_q_s2["perm_p"], "q_s4": h1_q_s4["perm_p"], "fr_s2": h1_fr_s2["perm_p"]})

    q_red_s2 = float(1.0 - np.mean(q_v1_s2) / max(float(np.mean(q_v0_s2)), 1e-8))
    fr_red_s2 = float(1.0 - np.mean(fr_v1_s2) / max(float(np.mean(fr_v0_s2)), 1e-8))
    flips_v0_s2 = int(sum(1 for r in rows if r["shifts"]["S2_partial_bnd"]["V0_baseline"]["reflection_flip"]))
    flips_v1_s2 = int(sum(1 for r in rows if r["shifts"]["S2_partial_bnd"]["V1_procrustes_only"]["reflection_flip"]))
    flips_v1_s4 = int(sum(1 for r in rows if r["shifts"]["S4_boundary_only"]["V1_procrustes_only"]["reflection_flip"]))
    h1_met = bool(
        q_red_s2 >= 0.50
        and h1_q_s2["ci_strictly_positive"]
        and h1_holm["q_s2"] < 0.05
        and flips_v1_s2 == 0
        and flips_v1_s4 == 0
        and fr_red_s2 >= 0.50
    )

    # --- P19C-H2: Correction B Mechanism (V2 vs V0 on S2, non-degradation on S1/S3) ---
    s2_v0 = vec("S2_partial_bnd", "V0_baseline", "score")
    s2_v2 = vec("S2_partial_bnd", "V2_cov_cal_only", "score")
    s1_v0 = vec("S1_repr", "V0_baseline", "score")
    s1_v2 = vec("S1_repr", "V2_cov_cal_only", "score")
    s3_v0 = vec("S3_incompat", "V0_baseline", "score")
    s3_v2 = vec("S3_incompat", "V2_cov_cal_only", "score")
    h2_s2 = paired_stats(s2_v2, s2_v0, higher_is_better=True, seed=201)
    h2_s1 = paired_stats(s1_v2, s1_v0, higher_is_better=True, seed=202)
    h2_s3 = paired_stats(s3_v2, s3_v0, higher_is_better=True, seed=203)
    cvar_s2_v0 = compute_cvar(s2_v0, 0.20)
    cvar_s2_v2 = compute_cvar(s2_v2, 0.20)
    h2_met = bool(
        h2_s2["ci_strictly_positive"]
        and h2_s2["perm_p"] < 0.05
        and cvar_s2_v2 >= cvar_s2_v0
        and h2_s1["mean_delta"] >= -2.0
        and h2_s3["mean_delta"] >= -2.0
    )

    # --- P19C-H3: Integrated V3 Resolution of Simultaneous Boundary + Partial Action Shift ---
    # Evaluated on BOTH S2 (Phase 19B Cluster_C telemetry nRMSE, where H=3 oracle itself is myopically trapped at ~125)
    # AND S2b (Cluster_C2 controllable boundary 1.15 + mutated a=4, where H=3 oracle solves all 6 episodes)
    n2_v0 = vec("S2_partial_bnd", "V0_baseline", "nrmse")
    n2_v3 = vec("S2_partial_bnd", "V3_integrated", "nrmse")
    n2_sc = vec("S2_partial_bnd", "scratch_caspian", "nrmse")
    s2b_v0 = vec("S2b_ctrl_partial", "V0_baseline", "score")
    s2b_v3 = vec("S2b_ctrl_partial", "V3_integrated", "score")
    s2b_sc = vec("S2b_ctrl_partial", "scratch_caspian", "score")
    s2b_un = vec("S2b_ctrl_partial", "unconditional_transfer", "score")
    n2b_v3 = vec("S2b_ctrl_partial", "V3_integrated", "nrmse")
    n2b_sc = vec("S2b_ctrl_partial", "scratch_caspian", "nrmse")

    h3_s2_nrmse_v0 = paired_stats(n2_v3, n2_v0, higher_is_better=False, seed=301)
    h3_s2_nrmse_sc = paired_stats(n2_v3, n2_sc, higher_is_better=False, seed=302)
    h3_s2b_sc = paired_stats(s2b_v3, s2b_sc, higher_is_better=True, seed=303)
    h3_s2b_un = paired_stats(s2b_v3, s2b_un, higher_is_better=True, seed=304)
    h3_s2b_nsc = paired_stats(n2b_v3, n2b_sc, higher_is_better=False, seed=305)
    h3_holm = holm_bonferroni({
        "s2_nrmse_vs_v0": h3_s2_nrmse_v0["perm_p"],
        "s2_nrmse_vs_scratch": h3_s2_nrmse_sc["perm_p"],
        "s2b_score_vs_scratch": h3_s2b_sc["perm_p"],
        "s2b_score_vs_uncond": h3_s2b_un["perm_p"],
        "s2b_nrmse_vs_scratch": h3_s2b_nsc["perm_p"],
    })
    cvar_s2b_v3 = compute_cvar(s2b_v3, 0.20)
    cvar_s2b_v0 = compute_cvar(s2b_v0, 0.20)
    cvar_s2b_sc = compute_cvar(s2b_sc, 0.20)
    h3_met = bool(
        all(c["ci_strictly_positive"] for c in (h3_s2_nrmse_v0, h3_s2_nrmse_sc, h3_s2b_sc, h3_s2b_un, h3_s2b_nsc))
        and all(p < 0.05 for p in h3_holm.values())
        and cvar_s2b_v3 >= cvar_s2b_v0
        and cvar_s2b_v3 > cvar_s2b_sc
    )

    # --- P19C-H4: Boundary-Only Robustness S4 ---
    s4_v0 = vec("S4_boundary_only", "V0_baseline", "score")
    s4_v3 = vec("S4_boundary_only", "V3_integrated", "score")
    s4_sc = vec("S4_boundary_only", "scratch_caspian", "score")
    s4_un = vec("S4_boundary_only", "unconditional_transfer", "score")
    n4_v3 = vec("S4_boundary_only", "V3_integrated", "nrmse")
    n4_sc = vec("S4_boundary_only", "scratch_caspian", "nrmse")
    n4_un = vec("S4_boundary_only", "unconditional_transfer", "nrmse")

    h4_sc = paired_stats(s4_v3, s4_sc, higher_is_better=True, seed=401)
    h4_un = paired_stats(s4_v3, s4_un, higher_is_better=True, seed=402)
    h4_nsc = paired_stats(n4_v3, n4_sc, higher_is_better=False, seed=403)
    h4_nun = paired_stats(n4_v3, n4_un, higher_is_better=False, seed=404)
    h4_holm = holm_bonferroni({
        "score_vs_scratch": h4_sc["perm_p"], "score_vs_uncond": h4_un["perm_p"],
        "nrmse_vs_scratch": h4_nsc["perm_p"], "nrmse_vs_uncond": h4_nun["perm_p"],
    })
    cvar_s4_v3 = compute_cvar(s4_v3, 0.20)
    cvar_s4_v0 = compute_cvar(s4_v0, 0.20)
    h4_met = bool(
        all(c["ci_strictly_positive"] for c in (h4_sc, h4_un, h4_nsc, h4_nun))
        and all(p < 0.05 for p in h4_holm.values())
        and cvar_s4_v3 >= cvar_s4_v0
    )

    # --- P19C-H5: Zero Regression on S1 & S3 ---
    s1_v3 = vec("S1_repr", "V3_integrated", "score")
    s1_sc = vec("S1_repr", "scratch_caspian", "score")
    s3_v3 = vec("S3_incompat", "V3_integrated", "score")
    s3_sc = vec("S3_incompat", "scratch_caspian", "score")
    s3_un = vec("S3_incompat", "unconditional_transfer", "score")

    h5_s1_sc = paired_stats(s1_v3, s1_sc, higher_is_better=True, seed=501)
    h5_s1_v0 = paired_stats(s1_v3, s1_v0, higher_is_better=True, seed=502)
    h5_s3_un = paired_stats(s3_v3, s3_un, higher_is_better=True, seed=503)
    h5_s3_sc = paired_stats(s3_v3, s3_sc, higher_is_better=True, seed=504)
    h5_holm = holm_bonferroni({"s1_vs_scratch": h5_s1_sc["perm_p"], "s3_vs_uncond": h5_s3_un["perm_p"]})
    h5_met = bool(
        h5_s1_sc["ci_strictly_positive"]
        and h5_holm["s1_vs_scratch"] < 0.05
        and h5_s1_v0["ci95_low"] > -5.0
        and h5_s3_un["ci_strictly_positive"]
        and h5_holm["s3_vs_uncond"] < 0.05
        and h5_s3_sc["mean_delta"] >= -10.0
    )

    # --- P19C-H6: Integrity, Compute & Determinism ---
    det_r = run_single_seed_19c(seeds[0])
    det_diff = abs(
        det_r["shifts"]["S2_partial_bnd"]["V3_integrated"]["score"]
        - rows[0]["shifts"]["S2_partial_bnd"]["V3_integrated"]["score"]
    )
    ast_aud = ast_leakage_audit_phase19()
    mean_inf = float(np.mean([
        r["shifts"][sk]["V3_integrated"]["mean_inference_ms"]
        for r in rows for sk in shift_keys_all()
    ]))
    mean_ad_v3 = float(np.mean([
        r["shifts"][sk]["V3_integrated"]["target_adapt_ms"]
        for r in rows for sk in shift_keys_all()
    ]))
    h6_met = bool(det_diff == 0.0 and mean_inf < 15.0 and mean_ad_v3 < 2000.0 and ast_aud["passed"])

    # Full 2x2 factorial summary matrix across all 4 shifts
    matrix: Dict[str, Any] = {}
    for sk in shift_keys_all():
        matrix[sk] = {}
        for m in ("V0_baseline", "V1_procrustes_only", "V2_cov_cal_only", "V3_integrated", "scratch_caspian", "unconditional_transfer", "oracle"):
            sc_v = vec(sk, m, "score")
            entry_m = {
                "mean_score": round(float(np.mean(sc_v)), 4),
                "cvar20_seed": round(compute_cvar(sc_v, 0.20), 4),
            }
            if m != "oracle":
                entry_m["mean_nrmse"] = round(float(np.mean(vec(sk, m, "nrmse"))), 5)
            if m in FACTORIAL_VARIANTS and sk != "S3_incompat":
                entry_m["mean_procrustes_err"] = round(float(np.mean(vec(sk, m, "procrustes_err"))), 4)
                entry_m["reflection_flips"] = int(sum(1 for r in rows if r["shifts"][sk][m]["reflection_flip"]))
                entry_m["unchanged_false_reconstruct_rate"] = round(float(np.mean(vec(sk, m, "unchanged_false_reconstruct_rate"))), 4)
            matrix[sk][m] = entry_m

    verdicts = {
        "P19C-H1": h1_met,
        "P19C-H2": h2_met,
        "P19C-H3": h3_met,
        "P19C-H4": h4_met,
        "P19C-H5": h5_met,
        "P19C-H6": h6_met,
    }
    return {
        "experiment_id": "CSP-P19C-E001",
        "split": label,
        "seeds": seeds,
        "n_seeds": len(seeds),
        "hypotheses_met_count": f"{sum(verdicts.values())}/6",
        "verdicts": verdicts,
        "factorial_matrix": matrix,
        "H1": {
            "met": h1_met,
            "q_err_reduction_s2": round(q_red_s2, 4),
            "false_reconstruct_reduction_s2": round(fr_red_s2, 4),
            "flips_v0_s2": flips_v0_s2,
            "flips_v1_s2": flips_v1_s2,
            "flips_v1_s4": flips_v1_s4,
            "q_s2": h1_q_s2,
            "q_s4": h1_q_s4,
            "fr_s2": h1_fr_s2,
            "holm_p": h1_holm,
        },
        "H2": {
            "met": h2_met,
            "cvar20_s2_v0": round(cvar_s2_v0, 4),
            "cvar20_s2_v2": round(cvar_s2_v2, 4),
            "s2_v2_vs_v0": h2_s2,
            "s1_v2_vs_v0": h2_s1,
            "s3_v2_vs_v0": h2_s3,
        },
        "H3": {
            "met": h3_met,
            "cvar20_s2b_v3": round(cvar_s2b_v3, 4),
            "cvar20_s2b_v0": round(cvar_s2b_v0, 4),
            "cvar20_s2b_scratch": round(cvar_s2b_sc, 4),
            "s2_nrmse_vs_v0": h3_s2_nrmse_v0,
            "s2_nrmse_vs_scratch": h3_s2_nrmse_sc,
            "s2b_score_vs_scratch": h3_s2b_sc,
            "s2b_score_vs_uncond": h3_s2b_un,
            "s2b_nrmse_vs_scratch": h3_s2b_nsc,
            "sensitivity_s2b_vs_scratch": exploratory_sensitivity_stats(s2b_v3, s2b_sc, higher_is_better=True),
            "holm_p": h3_holm,
        },
        "H4": {
            "met": h4_met,
            "cvar20_s4_v3": round(cvar_s4_v3, 4),
            "cvar20_s4_v0": round(cvar_s4_v0, 4),
            "score_vs_scratch": h4_sc,
            "score_vs_uncond": h4_un,
            "nrmse_vs_scratch": h4_nsc,
            "nrmse_vs_uncond": h4_nun,
            "holm_p": h4_holm,
        },
        "H5": {
            "met": h5_met,
            "s1_vs_scratch": h5_s1_sc,
            "s1_vs_v0_ni": h5_s1_v0,
            "s3_vs_uncond": h5_s3_un,
            "s3_vs_scratch": h5_s3_sc,
            "holm_p": h5_holm,
        },
        "H6": {
            "met": h6_met,
            "mean_inference_ms": round(mean_inf, 4),
            "mean_target_adapt_v3_ms": round(mean_ad_v3, 2),
            "determinism_diff": float(det_diff),
            "ast_passed": ast_aud["passed"],
            "ast_violations": ast_aud["violations"],
        },
        "per_seed": rows,
    }


def shift_keys_all() -> Tuple[str, ...]:
    return ("S1_repr", "S2_partial_bnd", "S2b_ctrl_partial", "S3_incompat", "S4_boundary_only")


def run_phase19c(seeds: List[int], label: str, out_path: str) -> Dict[str, Any]:
    rows = [run_single_seed_19c(s) for s in seeds]
    summary = aggregate_phase19c(rows, label=label)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke":
        s = run_phase19c(SMOKE_SEEDS_19C, "exploratory_smoke", "logs/phase19c/p19c_smoke_results.json")
    elif mode == "confirmatory":
        s = run_phase19c(CONFIRMATORY_SEEDS_19C, "confirmatory", "logs/phase19c/p19c_confirmatory_results.json")
    else:
        raise ValueError(f"Unknown mode: {mode}")
    print(f"=== Phase 19C ({s['split']}, n={s['n_seeds']}) ===")
    print("Verdicts:", s["hypotheses_met_count"], s["verdicts"])
    for sk in shift_keys_all():
        m = s["factorial_matrix"][sk]
        print(f"  {sk}: V0={m['V0_baseline']['mean_score']:.2f} V1={m['V1_procrustes_only']['mean_score']:.2f} V2={m['V2_cov_cal_only']['mean_score']:.2f} V3={m['V3_integrated']['mean_score']:.2f} | scr={m['scratch_caspian']['mean_score']:.2f} unc={m['unconditional_transfer']['mean_score']:.2f}")
    print("H1 Procrustes S2 red:", s["H1"]["q_err_reduction_s2"], "flips V0->V1:", s["H1"]["flips_v0_s2"], "->", s["H1"]["flips_v1_s2"], "FR red:", s["H1"]["false_reconstruct_reduction_s2"])
    print("H6:", s["H6"])
