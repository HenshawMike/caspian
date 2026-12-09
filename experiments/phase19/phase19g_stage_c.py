"""Phase 19G — Stage C Development & Ablation Benchmark (experiments/phase19g_stage_c.py).

Evaluates configurations A (Phase 19F-F M6 baseline), B (Stage B uncertainty only),
C (Stage C iterative only), and D (Combined Stage B + Stage C), plus iteration count sweep
{1, 2, 3, 5, conv} on strictly disjoint Stage C dev/validation seeds 8851..8860 (n=10).
Confirmatory seeds 421..440 and 451..470 are NEVER touched here.
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from typing import Any, Dict, List
import numpy as np

from experiments.phase19b_experiments import SHIFT_BUDGET
from experiments.phase19d_experiments import CORE_CONDITIONS
from models.probabilistic_diagnostics import run_iterative_probabilistic_inference
from models.transfer_decision import TransferDecisionEngine
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL

DEV_SEEDS_19G_C = list(range(8851, 8861))  # n = 10 strictly disjoint dev seeds

ABLATION_SPECS: Dict[str, Dict[str, Any]] = {
    "A_baseline_19ff": {
        "compatibility_gated_constraint_inference": True,
        "use_probabilistic_diagnostics": False,
    },
    "B_uncertainty_only": {
        "use_probabilistic_diagnostics": True,
        "prob_iterative_em": False,
        "prob_propagate_uncertainty": True,
    },
    "C_iterative_only": {
        "use_probabilistic_diagnostics": True,
        "prob_iterative_em": True,
        "prob_propagate_uncertainty": False,
        "prob_em_max_iters": 3,
        "prob_em_conv_stop": True,
    },
    "D_combined": {
        "use_probabilistic_diagnostics": True,
        "prob_iterative_em": True,
        "prob_propagate_uncertainty": True,
        "prob_em_max_iters": 3,
        "prob_em_conv_stop": True,
    },
}


def run_single_dev_seed(seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    K = src_wm.n_latent

    engines = {
        k: TransferDecisionEngine(decoupled_tr_adapt=True, identity_first_align=True, **kw)
        for k, kw in ABLATION_SPECS.items()
    }

    # 1. A/B/C/D Ablation across all 8 conditions
    ablation_out: Dict[str, Any] = {}
    iter_sweep_out: Dict[str, Any] = {}

    for cname, (env, s_off, _, true_sig, exp_dec, _) in CORE_CONDITIONS.items():
        lt = env.collect_telemetry_log(SHIFT_BUDGET, seed * 100 + s_off)
        true_bnd = bool(true_sig[3])
        rec_c: Dict[str, Any] = {"true_bnd": true_bnd, "expected_decision": exp_dec, "configs": {}}
        for cfg_name, eng in engines.items():
            _, _, rep = eng.diagnose_and_execute(
                src_wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"]
            )
            rec_c["configs"][cfg_name] = {
                "decision": rep.decision,
                "transfer_accepted": rep.transfer_accepted,
                "boundary_status": rep.boundary_status,
                "boundary_reason": rep.boundary_reason,
                "f_compat": rep.invariants["f_compat"],
                "rho_bnd": rep.invariants["rho_bnd"],
                "diag_ms": rep.compute_ms["diagnosis_ms"],
            }
        ablation_out[cname] = rec_c

        # 2. Iteration count sweep {1, 2, 3, 5, conv} on Config D (isolated diagnostic layer)
        if cname in ("C2_repr_only", "C3_dyn_only", "C5_bnd_only", "C6_combined", "C7_non_isomorphic", "C7b_reconstruct"):
            r_sub = float(np.mean(src_wm.subspace_ood_score(lt["X_t"], eid=eid)))
            repr_s = bool(r_sub > 0.12)
            if not repr_s:
                Z_t = src_wm.encode(lt["X_t"], eid=eid)
                Z_n = src_wm.encode(lt["X_next"], eid=eid)
                Q0, c0 = np.eye(K), np.zeros((1, K))
            else:
                xm = np.mean(lt["X_next"], axis=0, keepdims=True)
                _, _, Vt = np.linalg.svd(lt["X_next"] - xm, full_matrices=False)
                W_t = Vt[:K].T
                Z_t = (lt["X_t"] - xm) @ W_t
                Z_n = (lt["X_next"] - xm) @ W_t
                probe = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)
                Q0, c0, _ = probe._align_source_dynamics_procrustes(src_dyn, Z_t, lt["A_t"], Z_n)

            sw_rec: Dict[str, Any] = {}
            for label, max_it, conv_st in [("iter_1", 1, False), ("iter_2", 2, False), ("iter_3", 3, False), ("iter_5", 5, False), ("conv_10", 10, True)]:
                em = run_iterative_probabilistic_inference(
                    src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0,
                    repr_shift=repr_s, max_iters=max_it, convergence_stopping=conv_st,
                    propagate_uncertainty=True, X_obs=lt["X_next"],
                )
                sw_rec[label] = {
                    "bnd_status": em.constraint_report.decision,
                    "bnd_reason": em.constraint_report.reason,
                    "compatible": em.compat_report.compatible,
                    "f_compat": em.compat_report.f_compat_prob,
                    "iters_run": em.iterations_run,
                    "converged": em.converged,
                    "oscillating": em.oscillating,
                    "diverging": em.diverging,
                    "degenerate": em.degenerate_responsibilities,
                    "singular": em.singular_update,
                    "stop_reason": em.stop_reason,
                }
            iter_sweep_out[cname] = {"true_bnd": true_bnd, "runs": sw_rec}

    return {
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ablation": ablation_out,
        "iter_sweep": iter_sweep_out,
    }


def _summarize_ablation(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    conds = list(per_seed[0]["ablation"].keys())
    summary: Dict[str, Any] = {}
    for cfg in ABLATION_SPECS.keys():
        per_cond: Dict[str, Any] = {}
        tp = fp = fn = tn = 0
        cov_n = tot_n = errs_cov = 0
        for c in conds:
            tb = per_seed[0]["ablation"][c]["true_bnd"]
            ch = un = ins = 0
            reasons: Dict[str, int] = {}
            c_compat = 0
            for r in per_seed:
                rec = r["ablation"][c]["configs"][cfg]
                st = rec["boundary_status"]
                if st == "CHANGED": ch += 1
                elif st == "UNCHANGED": un += 1
                else:
                    ins += 1
                    rsn = rec["boundary_reason"]
                    reasons[rsn] = reasons.get(rsn, 0) + 1
                if rec["f_compat"] >= 0.50:
                    c_compat += 1
                tot_n += 1
                if st != "INSUFFICIENT_EVIDENCE":
                    cov_n += 1
                    pred_b = (st == "CHANGED")
                    if pred_b != tb:
                        errs_cov += 1
                # Full-matrix binary accounting (CHANGED=1 vs else=0)
                p = 1 if st == "CHANGED" else 0
                y = 1 if tb else 0
                if y == 1 and p == 1: tp += 1
                elif y == 0 and p == 1: fp += 1
                elif y == 1 and p == 0: fn += 1
                else: tn += 1
            n_c = len(per_seed)
            per_cond[c] = {
                "true_bnd": tb,
                "CHANGED": ch, "UNCHANGED": un, "INSUFFICIENT_EVIDENCE": ins,
                "fpr": round(ch / n_c, 4) if not tb else None,
                "recall": round(ch / n_c, 4) if tb else None,
                "abstention_rate": round(ins / n_c, 4),
                "compat_rate": round(c_compat / n_c, 4),
                "abstention_reasons": reasons,
            }
        prec = tp / max(tp + fp, 1)
        rec_v = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec_v / max(prec + rec_v, 1e-12)
        summary[cfg] = {
            "overall": {
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(prec, 4), "recall": round(rec_v, 4), "f1": round(f1, 4),
                "coverage": round(cov_n / max(tot_n, 1), 4),
                "abstention_rate": round(1.0 - cov_n / max(tot_n, 1), 4),
                "selective_risk": round(errs_cov / max(cov_n, 1), 4),
            },
            "per_condition": per_cond,
        }
    return summary


def _summarize_iter_sweep(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    labels = ["iter_1", "iter_2", "iter_3", "iter_5", "conv_10"]
    conds = list(per_seed[0]["iter_sweep"].keys())
    out: Dict[str, Any] = {}
    for lab in labels:
        conv_c = osc_c = div_c = deg_c = sing_c = tot_c = 0
        c2_fp = c3_fp = c5_tp = c6_tp = c7_fp = c7b_fp = 0
        iters_list = []
        for r in per_seed:
            for c in conds:
                rec = r["iter_sweep"][c]["runs"][lab]
                tot_c += 1
                iters_list.append(rec["iters_run"])
                if rec["converged"]: conv_c += 1
                if rec["oscillating"]: osc_c += 1
                if rec["diverging"]: div_c += 1
                if rec["degenerate"]: deg_c += 1
                if rec["singular"]: sing_c += 1
                st = rec["bnd_status"]
                if c == "C2_repr_only" and st == "CHANGED": c2_fp += 1
                if c == "C3_dyn_only" and st == "CHANGED": c3_fp += 1
                if c == "C5_bnd_only" and st == "CHANGED": c5_tp += 1
                if c == "C6_combined" and st == "CHANGED": c6_tp += 1
                if c == "C7_non_isomorphic" and st == "CHANGED": c7_fp += 1
                if c == "C7b_reconstruct" and st == "CHANGED": c7b_fp += 1
        n = len(per_seed)
        out[lab] = {
            "mean_iters": round(float(np.mean(iters_list)), 2),
            "converged_rate": round(conv_c / max(tot_c, 1), 4),
            "oscillating_rate": round(osc_c / max(tot_c, 1), 4),
            "diverging_rate": round(div_c / max(tot_c, 1), 4),
            "degenerate_rate": round(deg_c / max(tot_c, 1), 4),
            "singular_rate": round(sing_c / max(tot_c, 1), 4),
            "C2_fpr": round(c2_fp / n, 4),
            "C3_fpr": round(c3_fp / n, 4),
            "C5_recall": round(c5_tp / n, 4),
            "C6_recall": round(c6_tp / n, 4),
            "C7_fpr": round(c7_fp / n, 4),
            "C7b_fpr": round(c7b_fp / n, 4),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== Phase 19G Stage C Dev Benchmark ({len(DEV_SEEDS_19G_C)} seeds: {DEV_SEEDS_19G_C[0]}..{DEV_SEEDS_19G_C[-1]}) ===")
    with ProcessPoolExecutor(max_workers=4) as ex:
        per_seed = list(ex.map(run_single_dev_seed, DEV_SEEDS_19G_C))
    per_seed.sort(key=lambda d: d["seed"])

    payload = {
        "phase": "19G_stage_c_dev",
        "seeds": DEV_SEEDS_19G_C,
        "n_seeds": len(DEV_SEEDS_19G_C),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ablation_summary": _summarize_ablation(per_seed),
        "iter_sweep_summary": _summarize_iter_sweep(per_seed),
        "per_seed": per_seed,
    }
    out_p = Path("logs/phase19g/p19g_stage_c_dev_results.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_p} in {payload['elapsed_s']}s")


if __name__ == "__main__":
    main()
