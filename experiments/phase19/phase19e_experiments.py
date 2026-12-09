"""Phase 19E (CSP-P19E-E001): Decoupled T/R Transfer & Identity-First Action-Contrast Alignment.

Tests whether decoupled T-transfer + fresh R-reconstruction (decoupled_tr_adapt=True)
and identity-first action-contrast alignment (identity_first_align=True) resolve Phase 19D's
NOT MET P19D-H5 (Unseen Shift Generalization U1–U3) without regressing on C1–C7b.

Fresh disjoint seeds: Exploratory 9901..9905 (n=5), Locked Confirmatory 361..380 (n=20).
"""
import json
from pathlib import Path
import time
from typing import Any, Dict, List
import numpy as np

from experiments.phase18_experiments import compute_auroc, holm_bonferroni, paired_stats
from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19b_experiments import SHIFT_BUDGET
from experiments.phase19c_experiments import _clone_variant
from experiments.phase19d_experiments import (
    CORE_CONDITIONS,
    UNSEEN_CONDITIONS,
    _eval_wm_episodes,
    compute_ece,
)
from models.transfer_decision import TransferDecisionEngine
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL

SMOKE_SEEDS_19E = [9901, 9902, 9903, 9904, 9905]
CONFIRMATORY_SEEDS_19E = list(range(361, 381))  # 20 strictly disjoint seeds (361..380)


def run_single_seed_19e(seed: int) -> Dict[str, Any]:
    t_seed0 = time.perf_counter()
    all_conds = {**CORE_CONDITIONS, **UNSEEN_CONDITIONS}

    for env, *_ in all_conds.values():
        env.make_neutral_observation(np.zeros(4), 0.0, 0, None)

    log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=350, seed=seed * 100 + 1)
    t_s0 = time.perf_counter()
    src_ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid_a = src_ag.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])
    source_fit_ms = (time.perf_counter() - t_s0) * 1000.0
    src_bytes = src_ag.world_model.to_bytes()

    eng_19e = TransferDecisionEngine(decoupled_tr_adapt=True, identity_first_align=True)
    eng_19d = TransferDecisionEngine(decoupled_tr_adapt=False, identity_first_align=False)
    results_cond: Dict[str, Any] = {}

    for ckey, (env, soff, epmult, true_sig, exp_dec, exp_acc) in all_conds.items():
        log_t = env.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=seed * 100 + soff)
        te_t = env.collect_telemetry_log(n_steps=100, seed=seed * 100 + soff + 1)
        Xt, At, Xnt, dEt = log_t["X_t"], log_t["A_t"], log_t["X_next"], log_t["dE"]
        var_x = max(float(np.var(te_t["X_next"])), 1e-6)
        var_de = max(float(np.var(te_t["dE"])), 1e-6)
        sbase = seed * epmult

        # 1. Phase 19E Engine (decoupled_tr_adapt=True, identity_first_align=True)
        wm_e, eid_e, rep_e = eng_19e.diagnose_and_execute(src_ag.world_model, eid_a, Xt, At, Xnt, dEt)
        ev_e, lat_e = _eval_wm_episodes(wm_e, eid_e, env, seed_base=sbase)
        pr_e = wm_e.predict_step(te_t["X_t"], te_t["A_t"], eid=eid_e)
        loss_e = 0.65 * float(np.mean((pr_e["x_next"] - te_t["X_next"]) ** 2)) / var_x + 0.35 * float(np.mean((pr_e["de_mean"] - te_t["dE"]) ** 2)) / var_de

        # 2. Phase 19D Baseline Engine (for direct paired comparison on U1–U3)
        if ckey in UNSEEN_CONDITIONS:
            wm_d, eid_d, _ = eng_19d.diagnose_and_execute(src_ag.world_model, eid_a, Xt, At, Xnt, dEt)
            ev_d, _ = _eval_wm_episodes(wm_d, eid_d, env, seed_base=sbase)
            sc_19d = ev_d["mean_score"]
        else:
            sc_19d = ev_e["mean_score"]

        # 3. always_preserve
        ev_pres, _ = _eval_wm_episodes(src_ag.world_model, eid_a, env, seed_base=sbase)
        pr_p = src_ag.world_model.predict_step(te_t["X_t"], te_t["A_t"], eid=eid_a)
        loss_p = 0.65 * float(np.mean((pr_p["x_next"] - te_t["X_next"]) ** 2)) / var_x + 0.35 * float(np.mean((pr_p["de_mean"] - te_t["dE"]) ** 2)) / var_de

        # 4. always_scratch
        ag_sc = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="full_reconstruction")
        ts0 = time.perf_counter()
        eid_sc = ag_sc.ingest_operational_log(Xt, At, Xnt, dEt)
        t_sc_ms = (time.perf_counter() - ts0) * 1000.0
        ev_sc, _ = _eval_wm_episodes(ag_sc.world_model, eid_sc, env, seed_base=sbase)
        pr_sc = ag_sc.world_model.predict_step(te_t["X_t"], te_t["A_t"], eid=eid_sc)
        loss_sc = 0.65 * float(np.mean((pr_sc["x_next"] - te_t["X_next"]) ** 2)) / var_x + 0.35 * float(np.mean((pr_sc["de_mean"] - te_t["dE"]) ** 2)) / var_de

        # 5. always_adapt_p19c
        ag_p19c = _clone_variant(src_bytes, seed=seed, transfer_mode="uncertainty_guided", boundary_aware_procrustes=True, balanced_planning_cov=True)
        eid_c = ag_p19c.ingest_operational_log(Xt, At, Xnt, dEt)
        ev_p19c, _ = _eval_wm_episodes(ag_p19c.world_model, eid_c, env, seed_base=sbase)
        pr_c = ag_p19c.world_model.predict_step(te_t["X_t"], te_t["A_t"], eid=eid_c)
        loss_c = 0.65 * float(np.mean((pr_c["x_next"] - te_t["X_next"]) ** 2)) / var_x + 0.35 * float(np.mean((pr_c["de_mean"] - te_t["dE"]) ** 2)) / var_de

        # 6. unconditional_transfer
        ag_un = _clone_variant(src_bytes, seed=seed, transfer_mode="dynamics_and_boundary")
        eid_u = ag_un.ingest_operational_log(Xt, At, Xnt, dEt)
        ev_un, _ = _eval_wm_episodes(ag_un.world_model, eid_u, env, seed_base=sbase)
        pr_u = ag_un.world_model.predict_step(te_t["X_t"], te_t["A_t"], eid=eid_u)
        loss_u = 0.65 * float(np.mean((pr_u["x_next"] - te_t["X_next"]) ** 2)) / var_x + 0.35 * float(np.mean((pr_u["de_mean"] - te_t["dE"]) ** 2)) / var_de

        heldout_transfer_better = bool(min(loss_p, loss_e if exp_acc else loss_u) < loss_sc)

        results_cond[ckey] = {
            "expected_decision": exp_dec,
            "expected_accept": exp_acc,
            "true_signature": list(true_sig),
            "decision": rep_e.decision,
            "transfer_accepted": rep_e.transfer_accepted,
            "escalation_flag": rep_e.escalation_flag,
            "transfer_confidence": rep_e.transfer_confidence,
            "diagnosis": rep_e.diagnosis,
            "invariants": rep_e.invariants,
            "compute_ms": rep_e.compute_ms,
            "scratch_adapt_ms": round(t_sc_ms, 3),
            "mean_inference_ms": round(lat_e, 4),
            "heldout_transfer_better": heldout_transfer_better,
            "scores": {
                "engine_19e": ev_e["mean_score"],
                "engine_19d": sc_19d,
                "always_preserve": ev_pres["mean_score"],
                "always_scratch": ev_sc["mean_score"],
                "always_adapt_p19c": ev_p19c["mean_score"],
                "unconditional_transfer": ev_un["mean_score"],
            },
            "losses": {
                "engine_19e": round(loss_e, 5),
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


def aggregate_phase19e(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    seeds = [r["seed"] for r in rows]
    core_keys = list(CORE_CONDITIONS.keys())
    unseen_keys = list(UNSEEN_CONDITIONS.keys())

    # --- P19E-H1: Unseen Shift Generalization (U1–U3) ---
    u_acc = float(np.mean([
        1.0 if r["conditions"][k]["transfer_accepted"] == r["conditions"][k]["expected_accept"] else 0.0
        for r in rows for k in unseen_keys
    ]))
    u3_e = np.array([r["conditions"]["U3_noniso_bnd"]["scores"]["engine_19e"] for r in rows])
    u3_sc = np.array([r["conditions"]["U3_noniso_bnd"]["scores"]["always_scratch"] for r in rows])
    h1_u3_sc = paired_stats(u3_e, u3_sc, higher_is_better=True, seed=101)

    u_e = np.array([np.mean([r["conditions"][k]["scores"]["engine_19e"] for k in unseen_keys]) for r in rows])
    u_pr = np.array([np.mean([r["conditions"][k]["scores"]["always_preserve"] for k in unseen_keys]) for r in rows])
    u_un = np.array([np.mean([r["conditions"][k]["scores"]["unconditional_transfer"] for k in unseen_keys]) for r in rows])
    u_19d = np.array([np.mean([r["conditions"][k]["scores"]["engine_19d"] for k in unseen_keys]) for r in rows])
    h1_pr = paired_stats(u_e, u_pr, higher_is_better=True, seed=102)
    h1_un = paired_stats(u_e, u_un, higher_is_better=True, seed=103)
    h1_19d = paired_stats(u_e, u_19d, higher_is_better=True, seed=104)
    h1_holm = holm_bonferroni({"vs_preserve": h1_pr["perm_p"], "vs_uncond": h1_un["perm_p"], "vs_19d": h1_19d["perm_p"]})
    h1_met = bool(
        u_acc >= 0.80
        and h1_u3_sc["mean_delta"] >= -5.0
        and all(c["ci_strictly_positive"] for c in (h1_pr, h1_un, h1_19d))
        and all(p < 0.05 for p in h1_holm.values())
    )

    # --- P19E-H2: Decoupled T/R Adaptation on U1 & U2 ---
    u1_e = np.array([r["conditions"]["U1_repr_rew_bnd"]["scores"]["engine_19e"] for r in rows])
    u1_c = np.array([r["conditions"]["U1_repr_rew_bnd"]["scores"]["always_adapt_p19c"] for r in rows])
    u1_le = np.array([r["conditions"]["U1_repr_rew_bnd"]["losses"]["engine_19e"] for r in rows])
    u1_ls = np.array([r["conditions"]["U1_repr_rew_bnd"]["losses"]["always_scratch"] for r in rows])
    u2_e = np.array([r["conditions"]["U2_dyn_rew"]["scores"]["engine_19e"] for r in rows])
    u2_c = np.array([r["conditions"]["U2_dyn_rew"]["scores"]["always_adapt_p19c"] for r in rows])
    u2_le = np.array([r["conditions"]["U2_dyn_rew"]["losses"]["engine_19e"] for r in rows])
    u2_ls = np.array([r["conditions"]["U2_dyn_rew"]["losses"]["always_scratch"] for r in rows])

    h2_u1_sc = paired_stats(u1_e, u1_c, higher_is_better=True, seed=201)
    h2_u1_lo = paired_stats(u1_le, u1_ls, higher_is_better=False, seed=202)
    h2_u2_sc = paired_stats(u2_e, u2_c, higher_is_better=True, seed=203)
    h2_u2_lo = paired_stats(u2_le, u2_ls, higher_is_better=False, seed=204)
    h2_holm = holm_bonferroni({
        "u1_score_vs_p19c": h2_u1_sc["perm_p"], "u1_loss_vs_scratch": h2_u1_lo["perm_p"],
        "u2_score_vs_p19c": h2_u2_sc["perm_p"], "u2_loss_vs_scratch": h2_u2_lo["perm_p"],
    })
    h2_met = bool(
        all(c["ci_strictly_positive"] for c in (h2_u1_sc, h2_u1_lo, h2_u2_sc, h2_u2_lo))
        and all(p < 0.05 for p in h2_holm.values())
    )

    # --- P19E-H3: Core C1–C7b Non-Regression ---
    bin_acc = float(np.mean([
        1.0 if r["conditions"][k]["transfer_accepted"] == r["conditions"][k]["expected_accept"] else 0.0
        for r in rows for k in core_keys
    ]))
    exact_4 = float(np.mean([
        1.0 if r["conditions"][k]["decision"] == r["conditions"][k]["expected_decision"] else 0.0
        for r in rows for k in core_keys
    ]))
    c7_e = np.array([r["conditions"]["C7_non_isomorphic"]["scores"]["engine_19e"] for r in rows])
    c7_sc = np.array([r["conditions"]["C7_non_isomorphic"]["scores"]["always_scratch"] for r in rows])
    h3_c7 = paired_stats(c7_e, c7_sc, higher_is_better=True, seed=300)

    c_e = np.array([np.mean([r["conditions"][k]["scores"]["engine_19e"] for k in core_keys]) for r in rows])
    c_pr = np.array([np.mean([r["conditions"][k]["scores"]["always_preserve"] for k in core_keys]) for r in rows])
    c_sc = np.array([np.mean([r["conditions"][k]["scores"]["always_scratch"] for k in core_keys]) for r in rows])
    c_un = np.array([np.mean([r["conditions"][k]["scores"]["unconditional_transfer"] for k in core_keys]) for r in rows])
    h3_pr = paired_stats(c_e, c_pr, higher_is_better=True, seed=301)
    h3_sc = paired_stats(c_e, c_sc, higher_is_better=True, seed=302)
    h3_un = paired_stats(c_e, c_un, higher_is_better=True, seed=303)
    h3_holm = holm_bonferroni({"vs_preserve": h3_pr["perm_p"], "vs_scratch": h3_sc["perm_p"], "vs_uncond": h3_un["perm_p"]})
    h3_met = bool(
        bin_acc >= 0.85 and exact_4 >= 0.75 and h3_c7["mean_delta"] >= -5.0
        and all(c["ci_strictly_positive"] for c in (h3_pr, h3_sc, h3_un))
        and all(p < 0.05 for p in h3_holm.values())
    )

    # --- P19E-H4: Diagnosis Non-Regression ---
    diag_keys = ["C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only", "C5_bnd_only", "C6_combined", "C7_non_isomorphic"]
    axis_f1: Dict[str, float] = {}
    for ai, aname in enumerate(["repr_shift", "dyn_shift", "rew_shift", "bnd_shift"]):
        tp = fp = fn = 0
        for r in rows:
            for k in diag_keys:
                yt = bool(r["conditions"][k]["true_signature"][ai])
                yp = bool(r["conditions"][k]["diagnosis"][aname])
                tp += int(yt and yp); fp += int((not yt) and yp); fn += int(yt and (not yp))
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        axis_f1[aname] = round(float(2 * prec * rec / max(prec + rec, 1e-8)), 4)
    macro_f1 = float(np.mean(list(axis_f1.values())))
    c3_rec = float(np.mean([1.0 if r["conditions"]["C3_dyn_only"]["diagnosis"]["dyn_shift"] else 0.0 for r in rows]))
    conf_errs = sum(
        int(not (r["conditions"]["C2_repr_only"]["diagnosis"]["repr_shift"] and not r["conditions"]["C2_repr_only"]["diagnosis"]["rew_shift"]))
        + int(not (r["conditions"]["C3_dyn_only"]["diagnosis"]["dyn_shift"] and not r["conditions"]["C3_dyn_only"]["diagnosis"]["repr_shift"] and not r["conditions"]["C3_dyn_only"]["diagnosis"]["rew_shift"]))
        + int(not (r["conditions"]["C4_rew_only"]["diagnosis"]["rew_shift"] and not r["conditions"]["C4_rew_only"]["diagnosis"]["repr_shift"]))
        for r in rows
    )
    conf_rate = float(conf_errs / max(3 * len(rows), 1))
    h4_met = bool(macro_f1 >= 0.80 and c3_rec >= 0.90 and conf_rate < 0.15)

    # --- P19E-H5: Confidence Calibration ---
    probs = np.array([r["conditions"][k]["transfer_confidence"] for r in rows for k in core_keys], dtype=float)
    labels = np.array([1.0 if r["conditions"][k]["heldout_transfer_better"] else 0.0 for r in rows for k in core_keys], dtype=float)
    cal_auroc = float(compute_auroc(probs, labels.astype(int)))
    cal_brier = float(np.mean((probs - labels) ** 2))
    cal_ece = compute_ece(probs, labels, n_bins=5)
    h5_met = bool(cal_auroc >= 0.80 and cal_brier <= 0.18 and cal_ece <= 0.12)

    # --- P19E-H6: Safety, Compute & Determinism ---
    det_r = run_single_seed_19e(seeds[0])
    det_diff = abs(det_r["conditions"]["U1_repr_rew_bnd"]["scores"]["engine_19e"] - rows[0]["conditions"]["U1_repr_rew_bnd"]["scores"]["engine_19e"])
    ast_aud = ast_leakage_audit_phase19()
    all_keys = core_keys + unseen_keys
    mean_inf = float(np.mean([r["conditions"][k]["mean_inference_ms"] for r in rows for k in all_keys]))
    mean_tot = float(np.mean([r["conditions"][k]["compute_ms"]["total_decision_adapt_ms"] for r in rows for k in all_keys]))
    h6_met = bool(det_diff == 0.0 and ast_aud["passed"] and mean_inf < 15.0 and mean_tot < 3000.0)

    cond_summary: Dict[str, Any] = {}
    for k in all_keys:
        decs = [r["conditions"][k]["decision"] for r in rows]
        cond_summary[k] = {
            "expected_decision": rows[0]["conditions"][k]["expected_decision"],
            "decision_counts": {d: decs.count(d) for d in ("PRESERVE", "ADAPT", "RECONSTRUCT", "REJECT")},
            "mean_confidence": round(float(np.mean([r["conditions"][k]["transfer_confidence"] for r in rows])), 4),
            "score_19e": round(float(np.mean([r["conditions"][k]["scores"]["engine_19e"] for r in rows])), 2),
            "score_19d": round(float(np.mean([r["conditions"][k]["scores"]["engine_19d"] for r in rows])), 2),
            "score_scratch": round(float(np.mean([r["conditions"][k]["scores"]["always_scratch"] for r in rows])), 2),
            "score_p19c": round(float(np.mean([r["conditions"][k]["scores"]["always_adapt_p19c"] for r in rows])), 2),
            "loss_19e": round(float(np.mean([r["conditions"][k]["losses"]["engine_19e"] for r in rows])), 4),
            "loss_scratch": round(float(np.mean([r["conditions"][k]["losses"]["always_scratch"] for r in rows])), 4),
        }

    verdicts = {"P19E-H1": h1_met, "P19E-H2": h2_met, "P19E-H3": h3_met, "P19E-H4": h4_met, "P19E-H5": h5_met, "P19E-H6": h6_met}
    return {
        "experiment_id": "CSP-P19E-E001",
        "split": label,
        "seeds": seeds,
        "n_seeds": len(seeds),
        "hypotheses_met_count": f"{sum(verdicts.values())}/6",
        "verdicts": verdicts,
        "condition_summary": cond_summary,
        "H1": {"met": h1_met, "unseen_binary_acc": round(u_acc, 4), "u3_vs_scratch": h1_u3_sc, "vs_preserve": h1_pr, "vs_uncond": h1_un, "vs_19d": h1_19d, "holm_p": h1_holm},
        "H2": {"met": h2_met, "u1_score_vs_p19c": h2_u1_sc, "u1_loss_vs_scratch": h2_u1_lo, "u2_score_vs_p19c": h2_u2_sc, "u2_loss_vs_scratch": h2_u2_lo, "holm_p": h2_holm},
        "H3": {"met": h3_met, "binary_acc_core": round(bin_acc, 4), "exact_4way_acc": round(exact_4, 4), "c7_vs_scratch": h3_c7, "vs_preserve": h3_pr, "vs_scratch": h3_sc, "vs_uncond": h3_un, "holm_p": h3_holm},
        "H4": {"met": h4_met, "macro_f1": round(macro_f1, 4), "axis_f1": axis_f1, "c3_dyn_recall": round(c3_rec, 4), "single_shift_confusion_rate": round(conf_rate, 4)},
        "H5": {"met": h5_met, "auroc": round(cal_auroc, 4), "brier": round(cal_brier, 4), "ece_5bin": round(cal_ece, 4)},
        "H6": {"met": h6_met, "mean_inference_ms": round(mean_inf, 4), "mean_total_decision_adapt_ms": round(mean_tot, 2), "determinism_diff": float(det_diff), "ast_passed": ast_aud["passed"], "ast_violations": ast_aud["violations"]},
        "per_seed": rows,
    }


def run_phase19e(seeds: List[int], label: str, out_path: str) -> Dict[str, Any]:
    rows = [run_single_seed_19e(s) for s in seeds]
    summary = aggregate_phase19e(rows, label=label)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke":
        s = run_phase19e(SMOKE_SEEDS_19E, "exploratory_smoke", "logs/phase19e/p19e_smoke_results.json")
    elif mode == "confirmatory":
        s = run_phase19e(CONFIRMATORY_SEEDS_19E, "confirmatory", "logs/phase19e/p19e_confirmatory_results.json")
    else:
        raise ValueError(f"Unknown mode: {mode}")
    print(f"=== Phase 19E ({s['split']}, n={s['n_seeds']}) ===")
    print("Verdicts:", s["hypotheses_met_count"], s["verdicts"])
    for k in ("U1_repr_rew_bnd", "U2_dyn_rew", "U3_noniso_bnd"):
        print(f"  {k}: {s['condition_summary'][k]}")
    print("H1 unseen:", s["H1"]["unseen_binary_acc"], "vs_19d:", s["H1"]["vs_19d"]["mean_delta"], "U3:", s["H1"]["u3_vs_scratch"]["mean_delta"])
    print("H3 core:", s["H3"]["binary_acc_core"], "4way:", s["H3"]["exact_4way_acc"])
    print("H4 f1:", s["H4"]["macro_f1"], "H5 cal:", s["H5"])
