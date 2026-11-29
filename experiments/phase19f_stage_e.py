"""Phase 19F Stage E (CSP-P19F-E001): Independent Confirmatory Validation on Fresh Seeds 391..410 (n=20).

Evaluates all 6 constraint-inference mechanisms (M0, M1, M2, M3, M4, M5_constraint_inference) across:
1. Stage B Observability Suite (B1_high, B2_low, B3_zero)
2. Stage C 2x2 Constraint x Dynamics Separation Suite (C00, C10, C01, C11_same, C11_repr)
3. Downstream Transfer Performance & Phase 19E H4 Macro-F1 Resolution (C1–C7b) comparing
   TransferDecisionEngine(..., use_constraint_inference=True) vs Phase 19E baseline (False) & scratch.

Locked confirmatory seeds: 391..410 (n=20, strictly disjoint from all prior seeds 1..380 & 9001..9965).
"""
import json
from pathlib import Path
import time
from typing import Any, Dict, List
import numpy as np

from experiments.phase18_experiments import holm_bonferroni, paired_stats
from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19b_experiments import SHIFT_BUDGET
from experiments.phase19c_experiments import B_CLUSTER_C2, CLUSTER_C2_CONTROLLABLE
from experiments.phase19d_experiments import (
    CLUSTER_C3_DYN_ONLY,
    CLUSTER_C5_BND_ONLY,
    CORE_CONDITIONS,
    _eval_wm_episodes,
    compute_ece,
)
from experiments.phase19f_stage_bc import (
    MECHANISMS,
    _align_into_source_box_frame,
    _detection_latency,
    collect_controlled_contact_log,
)
from models.constraint_inference import ConstraintInferenceModule
from models.transfer_decision import TransferDecisionEngine
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL, OperationalClusterEnv

CONFIRMATORY_SEEDS_19F = list(range(391, 411))  # 20 strictly disjoint seeds (391..410)


def _m5_wrapper(ci: ConstraintInferenceModule):
    def _fn(V_t, V_tgt, V_unc, A_t, l_s, u_s, act_ok):
        rep = ci.diagnose_from_box_frame(V_t, V_tgt, V_unc, A_t, l_s, u_s, act_ok)
        return {
            "decision": rep.decision,
            "prob_changed": rep.prob_changed,
            "stat": rep.max_z_m2,
            "n_probes": rep.n_total_probes,
        }
    return _fn


def run_single_seed_19f(seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ci = ConstraintInferenceModule()
    m5_fn = _m5_wrapper(ci)
    all_mech_fns = {**MECHANISMS, "M5_constraint_inference": m5_fn}

    eng_19e = TransferDecisionEngine(decoupled_tr_adapt=True, identity_first_align=True, use_constraint_inference=False)
    eng_19f = TransferDecisionEngine(decoupled_tr_adapt=True, identity_first_align=True, use_constraint_inference=True)

    log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=350, seed=seed * 100 + 1)
    src_ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid_a = src_ag.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])

    # --- 1. Stage B Observability Suite ---
    stage_b_specs = [
        ("B1_high_changed",    CLUSTER_C5_BND_ONLY, 1.20, 12, False, "CHANGED"),
        ("B1_high_unchanged",  CLUSTER_A_NOMINAL,   1.20, 12, False, "UNCHANGED"),
        ("B2_low_changed",     CLUSTER_C5_BND_ONLY, 0.55,  8, False, "CHANGED"),
        ("B2_low_unchanged",   CLUSTER_A_NOMINAL,   0.55,  8, False, "UNCHANGED"),
        ("B3_zero_changed",    CLUSTER_C5_BND_ONLY, 0.25,  3, True,  "INSUFFICIENT_EVIDENCE"),
        ("B3_zero_unchanged",  CLUSTER_A_NOMINAL,   0.25,  3, True,  "INSUFFICIENT_EVIDENCE"),
    ]
    sb_out: Dict[str, Any] = {}
    m5_diag_times_ms: List[float] = []
    for idx, (rname, env, irad, rstep, zflag, exp3) in enumerate(stage_b_specs):
        log_t = collect_controlled_contact_log(env, SHIFT_BUDGET, seed * 100 + 10 + idx, irad, rstep, zflag)
        n_contacts = int(np.sum(np.any(np.abs(log_t["S_next"]) >= env.state_bound - 1e-6, axis=1)))
        V_t, V_tgt, V_unc, l_s, u_s, act_ok = _align_into_source_box_frame(
            src_ag.world_model, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"]
        )
        _, _, rep0 = eng_19e.diagnose_and_execute(
            src_ag.world_model, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"], log_t["dE"]
        )
        m_res = {
            "M0_current_19e": {
                "decision": "CHANGED" if rep0.diagnosis["bnd_shift"] else "UNCHANGED",
                "prob_changed": 1.0 if rep0.diagnosis["bnd_shift"] else 0.0,
                "stat": rep0.invariants["rho_bnd"],
                "latency": 40 if rep0.diagnosis["bnd_shift"] else 41,
            }
        }
        for mname, mfn in all_mech_fns.items():
            tm0 = time.perf_counter()
            r_m = mfn(V_t, V_tgt, V_unc, log_t["A_t"], l_s, u_s, act_ok)
            if mname == "M5_constraint_inference":
                m5_diag_times_ms.append((time.perf_counter() - tm0) * 1000.0)
            r_m["latency"] = _detection_latency(mfn, V_t, V_tgt, V_unc, log_t["A_t"], l_s, u_s, act_ok)
            m_res[mname] = r_m
        sb_out[rname] = {"expected": exp3, "n_contacts": n_contacts, "mechanisms": m_res}

    # --- 2. Stage C 2x2 Constraint x Dynamics Separation Suite ---
    c11_same = OperationalClusterEnv(
        name="C11_both_same_sub",
        telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
        telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
        A_dyn=CLUSTER_A_NOMINAL.A_dyn,
        B_act=B_CLUSTER_C2,
        sla_fn=CLUSTER_A_NOMINAL.sla_fn,
        action_costs=CLUSTER_A_NOMINAL.action_costs,
        state_bound=1.15,
    )
    stage_c_specs = [
        ("C00_neither",       CLUSTER_A_NOMINAL,       "UNCHANGED"),
        ("C10_bnd_only",      CLUSTER_C5_BND_ONLY,     "CHANGED"),
        ("C01_dyn_only",      CLUSTER_C3_DYN_ONLY,     "UNCHANGED"),
        ("C11_both_same_sub", c11_same,                "CHANGED"),
        ("C11_both_repr",     CLUSTER_C2_CONTROLLABLE, "CHANGED"),
    ]
    sc_out: Dict[str, Any] = {}
    for idx, (cname, env, exp3) in enumerate(stage_c_specs):
        log_t = env.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=seed * 100 + 30 + idx)
        n_contacts = int(np.sum(np.any(np.abs(log_t["S_next"]) >= env.state_bound - 1e-6, axis=1)))
        V_t, V_tgt, V_unc, l_s, u_s, act_ok = _align_into_source_box_frame(
            src_ag.world_model, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"]
        )
        _, _, rep0 = eng_19e.diagnose_and_execute(
            src_ag.world_model, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"], log_t["dE"]
        )
        m_res = {
            "M0_current_19e": {
                "decision": "CHANGED" if rep0.diagnosis["bnd_shift"] else "UNCHANGED",
                "prob_changed": 1.0 if rep0.diagnosis["bnd_shift"] else 0.0,
                "stat": rep0.invariants["rho_bnd"],
                "latency": 40 if rep0.diagnosis["bnd_shift"] else 41,
            }
        }
        for mname, mfn in all_mech_fns.items():
            r_m = mfn(V_t, V_tgt, V_unc, log_t["A_t"], l_s, u_s, act_ok)
            r_m["latency"] = _detection_latency(mfn, V_t, V_tgt, V_unc, log_t["A_t"], l_s, u_s, act_ok)
            m_res[mname] = r_m
        sc_out[cname] = {"expected": exp3, "n_contacts": n_contacts, "mechanisms": m_res}

    # --- 3. Downstream Transfer & Phase 19E H4 Macro-F1 Resolution (C1–C7) ---
    diag_keys = ["C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only", "C5_bnd_only", "C6_combined", "C7_non_isomorphic"]
    down_out: Dict[str, Any] = {}
    for ckey in diag_keys:
        env, soff, epmult, true_sig, exp_dec, _ = CORE_CONDITIONS[ckey]
        log_t = env.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=seed * 100 + soff)
        Xt, At, Xnt, dEt = log_t["X_t"], log_t["A_t"], log_t["X_next"], log_t["dE"]
        sbase = seed * epmult

        wm_f, eid_f, rep_f = eng_19f.diagnose_and_execute(src_ag.world_model, eid_a, Xt, At, Xnt, dEt)
        ev_f, lat_f = _eval_wm_episodes(wm_f, eid_f, env, seed_base=sbase)

        wm_e, eid_e, rep_e = eng_19e.diagnose_and_execute(src_ag.world_model, eid_a, Xt, At, Xnt, dEt)
        ev_e, _ = _eval_wm_episodes(wm_e, eid_e, env, seed_base=sbase)

        ag_sc = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="full_reconstruction")
        eid_sc = ag_sc.ingest_operational_log(Xt, At, Xnt, dEt)
        ev_sc, _ = _eval_wm_episodes(ag_sc.world_model, eid_sc, env, seed_base=sbase)

        down_out[ckey] = {
            "true_signature": list(true_sig),
            "diagnosis_19f": rep_f.diagnosis,
            "diagnosis_19e": rep_e.diagnosis,
            "decision_19f": rep_f.decision,
            "decision_19e": rep_e.decision,
            "score_19f": ev_f["mean_score"],
            "score_19e": ev_e["mean_score"],
            "score_scratch": ev_sc["mean_score"],
            "total_adapt_ms_19f": rep_f.compute_ms["total_decision_adapt_ms"],
            "mean_inference_ms_19f": round(lat_f, 4),
        }

    return {
        "seed": int(seed),
        "wall_time_seed_s": round(time.perf_counter() - t0, 3),
        "mean_m5_diag_ms": round(float(np.mean(m5_diag_times_ms)), 3),
        "stage_b": sb_out,
        "stage_c": sc_out,
        "downstream": down_out,
    }


def aggregate_phase19f(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    seeds = [r["seed"] for r in rows]
    all_mechs = ["M0_current_19e", "M1_direct_contact", "M2_transition_residual", "M3_reachability_support", "M4_action_contrast_truncation", "M5_constraint_inference"]
    sb_names = ["B1_high_changed", "B1_high_unchanged", "B2_low_changed", "B2_low_unchanged", "B3_zero_changed", "B3_zero_unchanged"]
    sc_names = ["C00_neither", "C10_bnd_only", "C01_dyn_only", "C11_both_same_sub", "C11_both_repr"]

    def summarize(suite_key: str, cnames: List[str]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for m in all_mechs:
            tp = fp = fn = tn = ins_ok = ins_tot = ins_emit = 0
            probs, labels, lats = [], [], []
            per_cond: Dict[str, Any] = {}
            per_seed_acc = []
            for r in rows:
                s_hits = 0; s_tot = 0
                for cn in cnames:
                    exp = r[suite_key][cn]["expected"]
                    d = r[suite_key][cn]["mechanisms"][m]["decision"]
                    s_tot += 1; s_hits += int(d == exp)
                per_seed_acc.append(s_hits / max(s_tot, 1))
            for cn in cnames:
                decs = [r[suite_key][cn]["mechanisms"][m]["decision"] for r in rows]
                exp = rows[0][suite_key][cn]["expected"]
                per_cond[cn] = {
                    "expected": exp,
                    "mean_contacts": round(float(np.mean([r[suite_key][cn]["n_contacts"] for r in rows])), 2),
                    "counts": {d: decs.count(d) for d in ("CHANGED", "UNCHANGED", "INSUFFICIENT_EVIDENCE")},
                    "mean_latency": round(float(np.mean([r[suite_key][cn]["mechanisms"][m]["latency"] for r in rows])), 2),
                }
                for r in rows:
                    d = r[suite_key][cn]["mechanisms"][m]["decision"]
                    p = r[suite_key][cn]["mechanisms"][m]["prob_changed"]
                    if d == "INSUFFICIENT_EVIDENCE":
                        ins_emit += 1
                    if exp == "INSUFFICIENT_EVIDENCE":
                        ins_tot += 1
                        if d == "INSUFFICIENT_EVIDENCE":
                            ins_ok += 1
                    else:
                        yt = (exp == "CHANGED"); yp = (d == "CHANGED")
                        tp += int(yt and yp); fp += int((not yt) and yp)
                        fn += int(yt and (not yp)); tn += int((not yt) and (not yp))
                        probs.append(p); labels.append(1.0 if yt else 0.0)
                        if yt:
                            lats.append(r[suite_key][cn]["mechanisms"][m]["latency"])
            prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-8)
            out[m] = {
                "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "fpr": round(fp / max(fp + tn, 1), 4),
                "fnr": round(fn / max(fn + tp, 1), 4),
                "brier": round(float(np.mean((np.array(probs) - np.array(labels)) ** 2)), 4),
                "ece_5bin": round(compute_ece(np.array(probs), np.array(labels), n_bins=5), 4),
                "mean_latency_pos": round(float(np.mean(lats)), 2) if lats else 0.0,
                "insufficient_emitted": ins_emit,
                "insufficient_correct_rate": round(ins_ok / max(ins_tot, 1), 4) if ins_tot > 0 else None,
                "per_seed_acc": per_seed_acc,
                "per_condition": per_cond,
            }
        return out

    sb = summarize("stage_b", sb_names)
    sc = summarize("stage_c", sc_names)

    # --- P19F-H1 ---
    m5_c = sc["M5_constraint_inference"]
    m0_c = sc["M0_current_19e"]
    h1_vs_m0 = paired_stats(np.array(m5_c["per_seed_acc"]), np.array(m0_c["per_seed_acc"]), higher_is_better=True, seed=101)
    h1_met = bool(
        m5_c["f1"] >= 0.85
        and m5_c["recall"] >= 0.85
        and h1_vs_m0["ci_strictly_positive"]
        and h1_vs_m0["perm_p"] < 0.05
        and m5_c["mean_latency_pos"] < 20.0
    )

    # --- P19F-H2 ---
    c01_fp = m5_c["per_condition"]["C01_dyn_only"]["counts"]["CHANGED"]
    c01_fpr = float(c01_fp / len(rows))
    h2_met = bool(
        m5_c["fpr"] <= 0.15
        and m5_c["fpr"] < sc["M3_reachability_support"]["fpr"]
        and c01_fpr <= 0.20
    )

    # --- P19F-H3 ---
    m5_b = sb["M5_constraint_inference"]
    h3_met = bool(
        (m5_b["insufficient_correct_rate"] or 0.0) >= 0.95
        and m5_b["f1"] >= 0.88
        and m5_b["brier"] <= 0.10
        and m5_b["ece_5bin"] <= 0.12
    )

    # --- P19F-H4 ---
    h4_met = bool(
        m5_c["brier"] <= 0.10
        and m5_c["brier"] < m0_c["brier"]
        and m5_c["brier"] < sc["M3_reachability_support"]["brier"]
        and m5_c["ece_5bin"] <= 0.12
    )

    # --- P19F-H5: Downstream Transfer + Phase 19E H4 Macro-F1 Resolution ---
    diag_keys = ["C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only", "C5_bnd_only", "C6_combined", "C7_non_isomorphic"]
    axis_f1_19f: Dict[str, float] = {}
    for ai, aname in enumerate(["repr_shift", "dyn_shift", "rew_shift", "bnd_shift"]):
        tp = fp = fn = 0
        for r in rows:
            for k in diag_keys:
                yt = bool(r["downstream"][k]["true_signature"][ai])
                yp = bool(r["downstream"][k]["diagnosis_19f"][aname])
                tp += int(yt and yp); fp += int((not yt) and yp); fn += int(yt and (not yp))
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        axis_f1_19f[aname] = round(float(2 * prec * rec / max(prec + rec, 1e-8)), 4)
    macro_f1_19f = float(np.mean(list(axis_f1_19f.values())))

    sc_f = np.array([np.mean([r["downstream"][k]["score_19f"] for k in diag_keys]) for r in rows])
    sc_e = np.array([np.mean([r["downstream"][k]["score_19e"] for k in diag_keys]) for r in rows])
    sc_s = np.array([np.mean([r["downstream"][k]["score_scratch"] for k in diag_keys]) for r in rows])
    c7_f = np.array([r["downstream"]["C7_non_isomorphic"]["score_19f"] for r in rows])
    c7_s = np.array([r["downstream"]["C7_non_isomorphic"]["score_scratch"] for r in rows])
    h5_vs_19e = paired_stats(sc_f, sc_e, higher_is_better=True, seed=501)
    h5_vs_scr = paired_stats(sc_f, sc_s, higher_is_better=True, seed=502)
    h5_c7_scr = paired_stats(c7_f, c7_s, higher_is_better=True, seed=503)
    neg_transfer_rate_c7 = float(np.mean([1.0 if r["downstream"]["C7_non_isomorphic"]["score_19f"] < r["downstream"]["C7_non_isomorphic"]["score_scratch"] - 5.0 else 0.0 for r in rows]))
    h5_met = bool(
        axis_f1_19f["bnd_shift"] >= 0.80
        and macro_f1_19f >= 0.88
        and h5_vs_19e["ci95_low"] > -5.0
        and h5_vs_scr["ci_strictly_positive"]
        and h5_vs_scr["perm_p"] < 0.05
        and h5_c7_scr["mean_delta"] >= -5.0
    )

    # --- P19F-H6: Safety, Compute, Determinism & Backward Compatibility ---
    det_r = run_single_seed_19f(seeds[0])
    det_diff = abs(
        det_r["downstream"]["C5_bnd_only"]["score_19f"]
        - rows[0]["downstream"]["C5_bnd_only"]["score_19f"]
    )
    ast_aud = ast_leakage_audit_phase19()
    mean_m5_ms = float(np.mean([r["mean_m5_diag_ms"] for r in rows]))
    mean_tot_ms = float(np.mean([r["downstream"][k]["total_adapt_ms_19f"] for r in rows for k in diag_keys]))
    mean_inf_ms = float(np.mean([r["downstream"][k]["mean_inference_ms_19f"] for r in rows for k in diag_keys]))
    h6_met = bool(det_diff == 0.0 and ast_aud["passed"] and mean_m5_ms < 50.0 and mean_tot_ms < 3000.0 and mean_inf_ms < 15.0)

    verdicts = {"P19F-H1": h1_met, "P19F-H2": h2_met, "P19F-H3": h3_met, "P19F-H4": h4_met, "P19F-H5": h5_met, "P19F-H6": h6_met}
    return {
        "experiment_id": "CSP-P19F-E001",
        "split": "confirmatory",
        "seeds": seeds,
        "n_seeds": len(seeds),
        "hypotheses_met_count": f"{sum(verdicts.values())}/6",
        "verdicts": verdicts,
        "stage_b_summary": sb,
        "stage_c_summary": sc,
        "H1": {"met": h1_met, "m5_f1": m5_c["f1"], "m5_recall": m5_c["recall"], "m5_latency": m5_c["mean_latency_pos"], "vs_m0_acc": h1_vs_m0},
        "H2": {"met": h2_met, "m5_fpr": m5_c["fpr"], "m3_fpr": sc["M3_reachability_support"]["fpr"], "c01_dyn_only_fpr": round(c01_fpr, 4)},
        "H3": {"met": h3_met, "zero_contact_ins_rate": m5_b["insufficient_correct_rate"], "stage_b_f1": m5_b["f1"], "stage_b_brier": m5_b["brier"], "stage_b_ece": m5_b["ece_5bin"]},
        "H4": {"met": h4_met, "m5_brier": m5_c["brier"], "m5_ece": m5_c["ece_5bin"], "m0_brier": m0_c["brier"], "m3_brier": sc["M3_reachability_support"]["brier"]},
        "H5": {
            "met": h5_met,
            "macro_f1_19f": round(macro_f1_19f, 4),
            "axis_f1_19f": axis_f1_19f,
            "vs_19e_score": h5_vs_19e,
            "vs_scratch_score": h5_vs_scr,
            "c7_vs_scratch": h5_c7_scr,
            "c7_negative_transfer_rate": round(neg_transfer_rate_c7, 4),
        },
        "H6": {
            "met": h6_met,
            "mean_m5_diag_ms": round(mean_m5_ms, 3),
            "mean_total_adapt_ms": round(mean_tot_ms, 2),
            "mean_inference_ms": round(mean_inf_ms, 4),
            "determinism_diff": float(det_diff),
            "ast_passed": ast_aud["passed"],
            "ast_violations": ast_aud["violations"],
        },
        "per_seed": rows,
    }


def run_stage_e_confirmatory(out_path: str = "logs/phase19f/p19f_confirmatory_results.json") -> Dict[str, Any]:
    rows = [run_single_seed_19f(s) for s in CONFIRMATORY_SEEDS_19F]
    summary = aggregate_phase19f(rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    s = run_stage_e_confirmatory()
    print(f"=== Phase 19F Stage E Confirmatory (n={s['n_seeds']}, seeds {s['seeds'][0]}–{s['seeds'][-1]}) ===")
    print("Verdicts:", s["hypotheses_met_count"], s["verdicts"])
    print("Stage C M5:", {k: s["stage_c_summary"]["M5_constraint_inference"][k] for k in ("confusion", "precision", "recall", "f1", "fpr", "fnr", "brier", "ece_5bin", "mean_latency_pos")})
    print("Stage B M5:", {k: s["stage_b_summary"]["M5_constraint_inference"][k] for k in ("confusion", "f1", "brier", "ece_5bin", "insufficient_correct_rate")})
    print("H5 downstream:", s["H5"]["macro_f1_19f"], s["H5"]["axis_f1_19f"], "vs_19e:", s["H5"]["vs_19e_score"]["mean_delta"], "vs_scr:", s["H5"]["vs_scratch_score"]["mean_delta"], "C7:", s["H5"]["c7_vs_scratch"]["mean_delta"])
    print("H6:", s["H6"])
