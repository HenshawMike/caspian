"""Phase 19D (CSP-P19D-E001): Transfer Acceptance, Environmental Change Diagnosis & Decision Reliability.

Evaluates TransferDecisionEngine (models/transfer_decision.py) across all 8 experimental dimensions:
- C1_unchanged:       identical to Cluster_A -> PRESERVE
- C2_repr_only:       TELEMETRY_SCHEMA_B + offset -> ADAPT
- C3_dyn_only:        same schema/reward/bound, mutated a=4 -> ADAPT (tests silent dynamics-shift fix!)
- C4_rew_only:        same schema/dynamics/bound, inverted SLA -> ADAPT
- C5_bnd_only:        same schema/dynamics/reward, tighter bound 1.15 -> ADAPT
- C6_combined:        schema C2 + bound 1.15 + mutated a=4 -> ADAPT
- C7_non_isomorphic:  schema D + non-isomorphic A_D, B_D -> REJECT
- C7b_reconstruct:    same schema A + non-isomorphic A_D, B_D -> RECONSTRUCT
- Condition 8 (Held-Out Unseen Combinations):
    U1_repr_rew_bnd:  schema F + shifted SLA + bound 1.20 -> ADAPT
    U2_dyn_rew:       same schema A + 2 mutated actions (a=2,4) + shifted SLA -> ACCEPT/DECLINE
    U3_noniso_bnd:    schema G + non-isomorphic A_D, B_D + bound 1.15 -> REJECT

Disjoint seeds: Exploratory 9801..9805 (n=5), Locked Confirmatory 331..350 (n=20).
"""
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Tuple
import numpy as np

from experiments.phase18_experiments import compute_auroc, holm_bonferroni, paired_stats
from experiments.phase19_experiments import ast_leakage_audit_phase19, oracle_ops_action
from experiments.phase19b_experiments import (
    A_CLUSTER_D,
    B_CLUSTER_D,
    CLUSTER_D_INCOMPAT,
    SHIFT_BUDGET,
    _eval_cluster_episodes,
)
from experiments.phase19c_experiments import B_CLUSTER_C2, CLUSTER_C2_CONTROLLABLE, _clone_variant
from models.planner import AutonomousPlanner
from models.transfer_decision import TransferDecisionEngine
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import (
    A_CLUSTER_NOMINAL,
    B_CLUSTER_NOMINAL,
    CLUSTER_A_INCIDENT,
    CLUSTER_A_NOMINAL,
    CLUSTER_B_MIGRATED,
    OPS_ACTION_COSTS,
    OPS_IN_DIM,
    OperationalClusterEnv,
    _sla_health_nominal,
    _telemetry_projection,
)

SMOKE_SEEDS_19D = [9801, 9802, 9803, 9804, 9805]
CONFIRMATORY_SEEDS_19D = list(range(331, 351))  # 20 strictly disjoint seeds (331..350)


def _sla_health_shifted_u(s: np.ndarray) -> np.ndarray:
    """Shifted SLA consequence rule for unseen Condition 8 combinations (U1, U2)."""
    return (
        1.5 * s[:, 0]
        - 2.8 * s[:, 1]
        - 3.5 * s[:, 0] * s[:, 1]
        + 2.4 * s[:, 2]
        + 2.0 * s[:, 3]
        - 0.45 * (s[:, 0] ** 2 + s[:, 1] ** 2)
    )


# --- Conditions C3, C5, C7b ---
CLUSTER_C3_DYN_ONLY = OperationalClusterEnv(
    name="C3_dyn_only",
    telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
    telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
    A_dyn=A_CLUSTER_NOMINAL,
    B_act=B_CLUSTER_C2,
    sla_fn=_sla_health_nominal,
    action_costs=OPS_ACTION_COSTS,
    state_bound=1.60,
)

CLUSTER_C5_BND_ONLY = OperationalClusterEnv(
    name="C5_bnd_only",
    telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
    telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
    A_dyn=A_CLUSTER_NOMINAL,
    B_act=B_CLUSTER_NOMINAL,
    sla_fn=_sla_health_nominal,
    action_costs=OPS_ACTION_COSTS,
    state_bound=1.15,
)

CLUSTER_C7B_RECONSTRUCT = OperationalClusterEnv(
    name="C7b_reconstruct_local",
    telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
    telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
    A_dyn=A_CLUSTER_D,
    B_act=B_CLUSTER_D,
    sla_fn=_sla_health_nominal,
    action_costs=OPS_ACTION_COSTS,
    state_bound=1.60,
)

# --- Condition 8: Three Held-Out Unseen Shift Combinations (U1, U2, U3) ---
CLUSTER_U1_REPR_REW_BND = OperationalClusterEnv(
    name="U1_repr_rew_bnd",
    telemetry_matrix=_telemetry_projection(1907),
    telemetry_offset=np.full((1, OPS_IN_DIM), -0.40, dtype=float),
    A_dyn=A_CLUSTER_NOMINAL,
    B_act=B_CLUSTER_NOMINAL,
    sla_fn=_sla_health_shifted_u,
    action_costs=OPS_ACTION_COSTS,
    state_bound=1.20,
)

B_CLUSTER_U2 = B_CLUSTER_NOMINAL.copy()
B_CLUSTER_U2[2] = np.array([0.40, -0.50, -0.35, 0.25], dtype=float)
B_CLUSTER_U2[4] = np.array([-0.20, 0.00, 0.45, -0.60], dtype=float)
CLUSTER_U2_DYN_REW = OperationalClusterEnv(
    name="U2_dyn_rew",
    telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
    telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
    A_dyn=A_CLUSTER_NOMINAL,
    B_act=B_CLUSTER_U2,
    sla_fn=_sla_health_shifted_u,
    action_costs=OPS_ACTION_COSTS,
    state_bound=1.60,
)

CLUSTER_U3_NONISO_BND = OperationalClusterEnv(
    name="U3_noniso_bnd",
    telemetry_matrix=_telemetry_projection(1908),
    telemetry_offset=np.full((1, OPS_IN_DIM), 0.35, dtype=float),
    A_dyn=A_CLUSTER_D,
    B_act=B_CLUSTER_D,
    sla_fn=_sla_health_nominal,
    action_costs=OPS_ACTION_COSTS,
    state_bound=1.15,
)

# (env, seed_offset, ep_base_mult, true_sig (repr,dyn,rew,bnd), expected_decision, expected_accept)
CORE_CONDITIONS: Dict[str, Tuple[OperationalClusterEnv, int, int, Tuple[int, int, int, int], str, bool]] = {
    "C1_unchanged":      (CLUSTER_A_NOMINAL,       10, 9100, (0, 0, 0, 0), "PRESERVE",    True),
    "C2_repr_only":      (CLUSTER_B_MIGRATED,      20, 9200, (1, 0, 0, 0), "ADAPT",       True),
    "C3_dyn_only":       (CLUSTER_C3_DYN_ONLY,     30, 9300, (0, 1, 0, 0), "ADAPT",       True),
    "C4_rew_only":       (CLUSTER_A_INCIDENT,      40, 9400, (0, 0, 1, 0), "ADAPT",       True),
    "C5_bnd_only":       (CLUSTER_C5_BND_ONLY,     50, 9500, (0, 0, 0, 1), "ADAPT",       True),
    "C6_combined":       (CLUSTER_C2_CONTROLLABLE, 60, 9600, (1, 1, 0, 1), "ADAPT",       True),
    "C7_non_isomorphic": (CLUSTER_D_INCOMPAT,      70, 9700, (1, 1, 0, 0), "REJECT",      False),
    "C7b_reconstruct":   (CLUSTER_C7B_RECONSTRUCT, 80, 9800, (0, 1, 0, 0), "RECONSTRUCT", False),
}

UNSEEN_CONDITIONS: Dict[str, Tuple[OperationalClusterEnv, int, int, Tuple[int, int, int, int], str, bool]] = {
    "U1_repr_rew_bnd":   (CLUSTER_U1_REPR_REW_BND, 90,  9900,  (1, 0, 1, 1), "ADAPT",       True),
    "U2_dyn_rew":        (CLUSTER_U2_DYN_REW,      100, 10000, (0, 1, 1, 0), "ADAPT",       True),
    "U3_noniso_bnd":     (CLUSTER_U3_NONISO_BND,   110, 10100, (1, 1, 0, 1), "REJECT",      False),
}


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 5) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / max(n, 1)) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def _eval_wm_episodes(
    wm, eid: int, env: OperationalClusterEnv, seed_base: int
) -> Tuple[Dict[str, Any], float]:
    planner = AutonomousPlanner(wm, horizon=3, gamma=0.95, beta_uncertainty=0.5)
    lats = []

    def _pol(x, s, t):
        t0 = time.perf_counter()
        a, _ = planner.plan_action(x, eid=eid)
        lats.append((time.perf_counter() - t0) * 1000.0)
        return int(a)

    ev = _eval_cluster_episodes(env, _pol, seed_base=seed_base)
    return ev, float(np.mean(lats)) if lats else 0.0


def run_single_seed_19d(seed: int) -> Dict[str, Any]:
    t_seed0 = time.perf_counter()
    all_conds = {**CORE_CONDITIONS, **UNSEEN_CONDITIONS}

    # Semantic Firewall check on every condition environment
    for env, *_ in all_conds.values():
        env.make_neutral_observation(np.zeros(4), 0.0, 0, None)

    # Fit shared source world model on Cluster_A (N_src = 350)
    log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=350, seed=seed * 100 + 1)
    t_s0 = time.perf_counter()
    src_ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid_a = src_ag.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])
    source_fit_ms = (time.perf_counter() - t_s0) * 1000.0
    src_bytes = src_ag.world_model.to_bytes()

    engine = TransferDecisionEngine()
    results_cond: Dict[str, Any] = {}

    for ckey, (env, soff, epmult, true_sig, exp_dec, exp_acc) in all_conds.items():
        log_t = env.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=seed * 100 + soff)
        te_t = env.collect_telemetry_log(n_steps=100, seed=seed * 100 + soff + 1)
        Xt, At, Xnt, dEt = log_t["X_t"], log_t["A_t"], log_t["X_next"], log_t["dE"]
        var_x = max(float(np.var(te_t["X_next"])), 1e-6)
        var_de = max(float(np.var(te_t["dE"])), 1e-6)
        sbase = seed * epmult

        # 1. Phase 19D TransferDecisionEngine
        wm_d, eid_d, rep = engine.diagnose_and_execute(src_ag.world_model, eid_a, Xt, At, Xnt, dEt)
        ev_d, lat_d = _eval_wm_episodes(wm_d, eid_d, env, seed_base=sbase)
        pr_d = wm_d.predict_step(te_t["X_t"], te_t["A_t"], eid=eid_d)
        loss_d = 0.65 * float(np.mean((pr_d["x_next"] - te_t["X_next"]) ** 2)) / var_x + 0.35 * float(np.mean((pr_d["de_mean"] - te_t["dE"]) ** 2)) / var_de

        # 2. always_preserve (blind source reuse)
        ev_pres, _ = _eval_wm_episodes(src_ag.world_model, eid_a, env, seed_base=sbase)

        # 3. always_scratch (matched full_reconstruction)
        ag_sc = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="full_reconstruction")
        ts0 = time.perf_counter()
        eid_sc = ag_sc.ingest_operational_log(Xt, At, Xnt, dEt)
        t_sc_ms = (time.perf_counter() - ts0) * 1000.0
        ev_sc, _ = _eval_wm_episodes(ag_sc.world_model, eid_sc, env, seed_base=sbase)
        pr_sc = ag_sc.world_model.predict_step(te_t["X_t"], te_t["A_t"], eid=eid_sc)
        loss_sc = 0.65 * float(np.mean((pr_sc["x_next"] - te_t["X_next"]) ** 2)) / var_x + 0.35 * float(np.mean((pr_sc["de_mean"] - te_t["dE"]) ** 2)) / var_de

        # 4. always_adapt_p19c (Phase 19C V3_integrated without global guard / CV)
        ag_p19c = _clone_variant(src_bytes, seed=seed, transfer_mode="uncertainty_guided", boundary_aware_procrustes=True, balanced_planning_cov=True)
        eid_c = ag_p19c.ingest_operational_log(Xt, At, Xnt, dEt)
        ev_p19c, _ = _eval_wm_episodes(ag_p19c.world_model, eid_c, env, seed_base=sbase)
        pr_c = ag_p19c.world_model.predict_step(te_t["X_t"], te_t["A_t"], eid=eid_c)
        loss_c = 0.65 * float(np.mean((pr_c["x_next"] - te_t["X_next"]) ** 2)) / var_x + 0.35 * float(np.mean((pr_c["de_mean"] - te_t["dE"]) ** 2)) / var_de

        # 5. unconditional_transfer
        ag_un = _clone_variant(src_bytes, seed=seed, transfer_mode="dynamics_and_boundary")
        eid_u = ag_un.ingest_operational_log(Xt, At, Xnt, dEt)
        ev_un, _ = _eval_wm_episodes(ag_un.world_model, eid_u, env, seed_base=sbase)

        # True held-out superiority event E for calibration (H4): did actual transfer (preserve or unconditional/aligned dynamics transfer) beat scratch on held-out dynamics+reward loss?
        pr_p = src_ag.world_model.predict_step(te_t["X_t"], te_t["A_t"], eid=eid_a)
        loss_p = 0.65 * float(np.mean((pr_p["x_next"] - te_t["X_next"]) ** 2)) / var_x + 0.35 * float(np.mean((pr_p["de_mean"] - te_t["dE"]) ** 2)) / var_de
        pr_u = ag_un.world_model.predict_step(te_t["X_t"], te_t["A_t"], eid=eid_u)
        loss_u = 0.65 * float(np.mean((pr_u["x_next"] - te_t["X_next"]) ** 2)) / var_x + 0.35 * float(np.mean((pr_u["de_mean"] - te_t["dE"]) ** 2)) / var_de
        # Note: on non-isomorphic C7/C7b, p19c falls back to scratch reconstruction; compare against true transfer benefit (exp_acc or loss_c < loss_sc when compatible)
        heldout_transfer_better = bool(min(loss_p, loss_c if exp_acc else loss_u) < loss_sc)

        results_cond[ckey] = {
            "expected_decision": exp_dec,
            "expected_accept": exp_acc,
            "true_signature": list(true_sig),
            "decision": rep.decision,
            "transfer_accepted": rep.transfer_accepted,
            "escalation_flag": rep.escalation_flag,
            "transfer_confidence": rep.transfer_confidence,
            "diagnosis": rep.diagnosis,
            "invariants": rep.invariants,
            "expected_utilities": rep.expected_utilities,
            "compute_ms": rep.compute_ms,
            "scratch_adapt_ms": round(t_sc_ms, 3),
            "mean_inference_ms": round(lat_d, 4),
            "heldout_transfer_better": heldout_transfer_better,
            "scores": {
                "decision_engine": ev_d["mean_score"],
                "always_preserve": ev_pres["mean_score"],
                "always_scratch": ev_sc["mean_score"],
                "always_adapt_p19c": ev_p19c["mean_score"],
                "unconditional_transfer": ev_un["mean_score"],
            },
            "losses": {
                "decision_engine": round(loss_d, 5),
                "always_scratch": round(loss_sc, 5),
                "always_adapt_p19c": round(loss_c, 5),
            },
        }

    return {
        "seed": int(seed),
        "source_fit_ms": round(source_fit_ms, 3),
        "wall_time_seed_s": round(time.perf_counter() - t_seed0, 3),
        "conditions": results_cond,
    }


def aggregate_phase19d(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    seeds = [r["seed"] for r in rows]
    core_keys = list(CORE_CONDITIONS.keys())
    unseen_keys = list(UNSEEN_CONDITIONS.keys())

    # --- P19D-H1: Transfer Acceptance Reliability (C1–C7b) ---
    acc_hits = [
        1.0 if r["conditions"][k]["transfer_accepted"] == r["conditions"][k]["expected_accept"] else 0.0
        for r in rows for k in core_keys
    ]
    bin_acc_core = float(np.mean(acc_hits))
    c7_de = np.array([r["conditions"]["C7_non_isomorphic"]["scores"]["decision_engine"] for r in rows])
    c7_sc = np.array([r["conditions"]["C7_non_isomorphic"]["scores"]["always_scratch"] for r in rows])
    c7_un = np.array([r["conditions"]["C7_non_isomorphic"]["scores"]["unconditional_transfer"] for r in rows])
    h1_c7_sc = paired_stats(c7_de, c7_sc, higher_is_better=True, seed=101)
    h1_c7_un = paired_stats(c7_de, c7_un, higher_is_better=True, seed=102)
    h1_met = bool(
        bin_acc_core >= 0.85
        and h1_c7_sc["mean_delta"] >= -5.0
        and h1_c7_un["ci_strictly_positive"]
        and h1_c7_un["perm_p"] < 0.05
    )

    # --- P19D-H2: Environmental Change Diagnosis (Macro-F1 on C1–C7) ---
    diag_keys = ["C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only", "C5_bnd_only", "C6_combined", "C7_non_isomorphic"]
    axis_names = ["repr_shift", "dyn_shift", "rew_shift", "bnd_shift"]
    axis_f1: Dict[str, float] = {}
    for ai, aname in enumerate(axis_names):
        tp = fp = fn = 0
        for r in rows:
            for k in diag_keys:
                yt = bool(r["conditions"][k]["true_signature"][ai])
                yp = bool(r["conditions"][k]["diagnosis"][aname])
                if yt and yp:
                    tp += 1
                elif (not yt) and yp:
                    fp += 1
                elif yt and (not yp):
                    fn += 1
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        axis_f1[aname] = round(float(2 * prec * rec / max(prec + rec, 1e-8)), 4)
    macro_f1 = float(np.mean(list(axis_f1.values())))
    c3_dyn_recall = float(np.mean([1.0 if r["conditions"]["C3_dyn_only"]["diagnosis"]["dyn_shift"] else 0.0 for r in rows]))
    # Confusion rate across single-shift conditions C2 (repr), C3 (dyn), C4 (rew)
    conf_errs = 0
    conf_tot = 0
    for r in rows:
        d2 = r["conditions"]["C2_repr_only"]["diagnosis"]
        d3 = r["conditions"]["C3_dyn_only"]["diagnosis"]
        d4 = r["conditions"]["C4_rew_only"]["diagnosis"]
        # C2 should have repr=1, rew=0; C3 should have dyn=1, repr=0, rew=0; C4 should have rew=1, repr=0
        conf_errs += int(not (d2["repr_shift"] and not d2["rew_shift"]))
        conf_errs += int(not (d3["dyn_shift"] and not d3["repr_shift"] and not d3["rew_shift"]))
        conf_errs += int(not (d4["rew_shift"] and not d4["repr_shift"]))
        conf_tot += 3
    single_conf_rate = float(conf_errs / max(conf_tot, 1))
    h2_met = bool(macro_f1 >= 0.80 and c3_dyn_recall >= 0.90 and single_conf_rate < 0.15)

    # --- P19D-H3: 4-Way Decision Selection & Downstream Operational Utility ---
    exact_hits = [
        1.0 if r["conditions"][k]["decision"] == r["conditions"][k]["expected_decision"] else 0.0
        for r in rows for k in core_keys
    ]
    exact_4way_acc = float(np.mean(exact_hits))
    comb_de = np.array([np.mean([r["conditions"][k]["scores"]["decision_engine"] for k in core_keys]) for r in rows])
    comb_pr = np.array([np.mean([r["conditions"][k]["scores"]["always_preserve"] for k in core_keys]) for r in rows])
    comb_sc = np.array([np.mean([r["conditions"][k]["scores"]["always_scratch"] for k in core_keys]) for r in rows])
    comb_un = np.array([np.mean([r["conditions"][k]["scores"]["unconditional_transfer"] for k in core_keys]) for r in rows])
    comb_19c = np.array([np.mean([r["conditions"][k]["scores"]["always_adapt_p19c"] for k in core_keys]) for r in rows])

    h3_pr = paired_stats(comb_de, comb_pr, higher_is_better=True, seed=301)
    h3_sc = paired_stats(comb_de, comb_sc, higher_is_better=True, seed=302)
    h3_un = paired_stats(comb_de, comb_un, higher_is_better=True, seed=303)
    h3_19c = paired_stats(comb_de, comb_19c, higher_is_better=True, seed=304)
    h3_holm = holm_bonferroni({"vs_preserve": h3_pr["perm_p"], "vs_scratch": h3_sc["perm_p"], "vs_uncond": h3_un["perm_p"]})
    h3_met = bool(
        exact_4way_acc >= 0.75
        and all(c["ci_strictly_positive"] for c in (h3_pr, h3_sc, h3_un))
        and all(p < 0.05 for p in h3_holm.values())
    )

    # --- P19D-H4: Confidence Calibration (AUROC, Brier, ECE) ---
    probs = np.array([r["conditions"][k]["transfer_confidence"] for r in rows for k in core_keys], dtype=float)
    labels = np.array([1.0 if r["conditions"][k]["heldout_transfer_better"] else 0.0 for r in rows for k in core_keys], dtype=float)
    cal_auroc = float(compute_auroc(probs, labels.astype(int)))
    cal_brier = float(np.mean((probs - labels) ** 2))
    cal_ece = compute_ece(probs, labels, n_bins=5)
    h4_met = bool(cal_auroc >= 0.80 and cal_brier <= 0.18 and cal_ece <= 0.12)

    # --- P19D-H5: Unseen Environmental Combinations (Condition 8: U1, U2, U3) ---
    u_acc_hits = [
        1.0 if r["conditions"][k]["transfer_accepted"] == r["conditions"][k]["expected_accept"] else 0.0
        for r in rows for k in unseen_keys
    ]
    u_bin_acc = float(np.mean(u_acc_hits))
    u3_de = np.array([r["conditions"]["U3_noniso_bnd"]["scores"]["decision_engine"] for r in rows])
    u3_sc = np.array([r["conditions"]["U3_noniso_bnd"]["scores"]["always_scratch"] for r in rows])
    h5_u3_sc = paired_stats(u3_de, u3_sc, higher_is_better=True, seed=501)

    u_comb_de = np.array([np.mean([r["conditions"][k]["scores"]["decision_engine"] for k in unseen_keys]) for r in rows])
    u_comb_pr = np.array([np.mean([r["conditions"][k]["scores"]["always_preserve"] for k in unseen_keys]) for r in rows])
    u_comb_un = np.array([np.mean([r["conditions"][k]["scores"]["unconditional_transfer"] for k in unseen_keys]) for r in rows])
    h5_pr = paired_stats(u_comb_de, u_comb_pr, higher_is_better=True, seed=502)
    h5_un = paired_stats(u_comb_de, u_comb_un, higher_is_better=True, seed=503)
    h5_holm = holm_bonferroni({"vs_preserve": h5_pr["perm_p"], "vs_uncond": h5_un["perm_p"]})
    h5_met = bool(
        u_bin_acc >= 0.80
        and h5_u3_sc["mean_delta"] >= -5.0
        and h5_pr["ci_strictly_positive"]
        and h5_un["ci_strictly_positive"]
        and all(p < 0.05 for p in h5_holm.values())
    )

    # --- P19D-H6: Safety, Compute, Determinism & Compatibility ---
    det_r = run_single_seed_19d(seeds[0])
    det_diff = abs(
        det_r["conditions"]["C6_combined"]["scores"]["decision_engine"]
        - rows[0]["conditions"]["C6_combined"]["scores"]["decision_engine"]
    )
    ast_aud = ast_leakage_audit_phase19()
    all_keys = core_keys + unseen_keys
    mean_inf = float(np.mean([r["conditions"][k]["mean_inference_ms"] for r in rows for k in all_keys]))
    mean_tot_ms = float(np.mean([r["conditions"][k]["compute_ms"]["total_decision_adapt_ms"] for r in rows for k in all_keys]))
    mean_diag_ms = float(np.mean([r["conditions"][k]["compute_ms"]["diagnosis_ms"] for r in rows for k in all_keys]))
    mean_cv_ms = float(np.mean([r["conditions"][k]["compute_ms"]["cv_utility_ms"] for r in rows for k in all_keys]))
    mean_sc_ms = float(np.mean([r["conditions"][k]["scratch_adapt_ms"] for r in rows for k in all_keys]))
    h6_met = bool(det_diff == 0.0 and ast_aud["passed"] and mean_inf < 15.0 and mean_tot_ms < 3000.0)

    # Per-condition summary table
    cond_summary: Dict[str, Any] = {}
    for k in all_keys:
        decs = [r["conditions"][k]["decision"] for r in rows]
        dec_counts = {d: decs.count(d) for d in ("PRESERVE", "ADAPT", "RECONSTRUCT", "REJECT")}
        cond_summary[k] = {
            "expected_decision": rows[0]["conditions"][k]["expected_decision"],
            "decision_counts": dec_counts,
            "exact_acc": round(float(np.mean([1.0 if d == rows[0]["conditions"][k]["expected_decision"] else 0.0 for d in decs])), 4),
            "mean_confidence": round(float(np.mean([r["conditions"][k]["transfer_confidence"] for r in rows])), 4),
            "mean_score_engine": round(float(np.mean([r["conditions"][k]["scores"]["decision_engine"] for r in rows])), 2),
            "mean_score_preserve": round(float(np.mean([r["conditions"][k]["scores"]["always_preserve"] for r in rows])), 2),
            "mean_score_scratch": round(float(np.mean([r["conditions"][k]["scores"]["always_scratch"] for r in rows])), 2),
            "mean_score_p19c": round(float(np.mean([r["conditions"][k]["scores"]["always_adapt_p19c"] for r in rows])), 2),
            "mean_score_uncond": round(float(np.mean([r["conditions"][k]["scores"]["unconditional_transfer"] for r in rows])), 2),
        }

    verdicts = {
        "P19D-H1": h1_met,
        "P19D-H2": h2_met,
        "P19D-H3": h3_met,
        "P19D-H4": h4_met,
        "P19D-H5": h5_met,
        "P19D-H6": h6_met,
    }
    return {
        "experiment_id": "CSP-P19D-E001",
        "split": label,
        "seeds": seeds,
        "n_seeds": len(seeds),
        "hypotheses_met_count": f"{sum(verdicts.values())}/6",
        "verdicts": verdicts,
        "condition_summary": cond_summary,
        "H1": {"met": h1_met, "binary_acceptance_acc_core": round(bin_acc_core, 4), "c7_vs_scratch": h1_c7_sc, "c7_vs_uncond": h1_c7_un},
        "H2": {"met": h2_met, "macro_f1": round(macro_f1, 4), "axis_f1": axis_f1, "c3_dyn_recall": round(c3_dyn_recall, 4), "single_shift_confusion_rate": round(single_conf_rate, 4)},
        "H3": {"met": h3_met, "exact_4way_acc": round(exact_4way_acc, 4), "vs_preserve": h3_pr, "vs_scratch": h3_sc, "vs_uncond": h3_un, "vs_p19c": h3_19c, "holm_p": h3_holm},
        "H4": {"met": h4_met, "auroc": round(cal_auroc, 4), "brier": round(cal_brier, 4), "ece_5bin": round(cal_ece, 4), "n_pairs": len(probs), "base_rate_transfer_better": round(float(np.mean(labels)), 4)},
        "H5": {"met": h5_met, "unseen_binary_acc": round(u_bin_acc, 4), "u3_vs_scratch": h5_u3_sc, "vs_preserve": h5_pr, "vs_uncond": h5_un, "holm_p": h5_holm},
        "H6": {
            "met": h6_met,
            "mean_inference_ms": round(mean_inf, 4),
            "mean_diagnosis_ms": round(mean_diag_ms, 2),
            "mean_cv_utility_ms": round(mean_cv_ms, 2),
            "mean_total_decision_adapt_ms": round(mean_tot_ms, 2),
            "mean_scratch_adapt_ms": round(mean_sc_ms, 2),
            "determinism_diff": float(det_diff),
            "ast_passed": ast_aud["passed"],
            "ast_violations": ast_aud["violations"],
        },
        "per_seed": rows,
    }


def run_phase19d(seeds: List[int], label: str, out_path: str) -> Dict[str, Any]:
    rows = [run_single_seed_19d(s) for s in seeds]
    summary = aggregate_phase19d(rows, label=label)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke":
        s = run_phase19d(SMOKE_SEEDS_19D, "exploratory_smoke", "logs/phase19d/p19d_smoke_results.json")
    elif mode == "confirmatory":
        s = run_phase19d(CONFIRMATORY_SEEDS_19D, "confirmatory", "logs/phase19d/p19d_confirmatory_results.json")
    else:
        raise ValueError(f"Unknown mode: {mode}")
    print(f"=== Phase 19D ({s['split']}, n={s['n_seeds']}) ===")
    print("Verdicts:", s["hypotheses_met_count"], s["verdicts"])
    print("H1 acc:", s["H1"]["binary_acceptance_acc_core"], "C7 vs scr:", s["H1"]["c7_vs_scratch"]["mean_delta"])
    print("H2 macro_f1:", s["H2"]["macro_f1"], s["H2"]["axis_f1"], "C3 rec:", s["H2"]["c3_dyn_recall"], "conf:", s["H2"]["single_shift_confusion_rate"])
    print("H3 4way:", s["H3"]["exact_4way_acc"], "vs_scr:", s["H3"]["vs_scratch"]["mean_delta"], "vs_19c:", s["H3"]["vs_p19c"]["mean_delta"])
    print("H4 cal:", s["H4"])
    print("H5 unseen:", s["H5"]["unseen_binary_acc"], "U3 vs scr:", s["H5"]["u3_vs_scratch"]["mean_delta"])
    print("H6:", s["H6"])
