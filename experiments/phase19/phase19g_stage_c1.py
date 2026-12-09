"""Phase 19G — Stage C.1 Targeted Refinement Dev Benchmark (experiments/phase19g_stage_c1.py).

Strictly uses development seeds ONLY (8851..8860, n=10; NEVER touches confirmatory seeds
421..440 or 451..470).

Evaluates:
  1. Task A: Constraint diagnostic comparison on Config D:
       - D_one_sided   (Stage B/C one-sided only)
       - D_span_only   (Translation-invariant span only)
       - D_combined    (One-sided + translation-invariant span)
     against Baseline A (Phase 19F-F M6) across C1..C7b.
  2. Task B: Inner-loop covariance stability across iteration counts {1, 2, 3, 5, conv_10}
     comparing fix_inner_align_cov=True (Task B) vs fix_inner_align_cov=False (Stage C).
"""
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import numpy as np

from experiments.phase19b_experiments import SHIFT_BUDGET
from experiments.phase19d_experiments import CORE_CONDITIONS
from models.probabilistic_diagnostics import run_iterative_probabilistic_inference
from models.transfer_decision import TransferDecisionEngine
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL

DEV_SEEDS_19G_C1 = list(range(8851, 8861))  # n = 10 strictly dev seeds

MODE_SPECS: Dict[str, Dict[str, Any]] = {
    "A_baseline_19ff": {
        "compatibility_gated_constraint_inference": True,
        "use_probabilistic_diagnostics": False,
    },
    "D_one_sided": {
        "use_probabilistic_diagnostics": True,
        "prob_iterative_em": True,
        "prob_propagate_uncertainty": True,
        "prob_em_max_iters": 5,
        "prob_em_conv_stop": True,
        "prob_constraint_mode": "one_sided",
    },
    "D_span_only": {
        "use_probabilistic_diagnostics": True,
        "prob_iterative_em": True,
        "prob_propagate_uncertainty": True,
        "prob_em_max_iters": 5,
        "prob_em_conv_stop": True,
        "prob_constraint_mode": "span_only",
    },
    "D_combined": {
        "use_probabilistic_diagnostics": True,
        "prob_iterative_em": True,
        "prob_propagate_uncertainty": True,
        "prob_em_max_iters": 5,
        "prob_em_conv_stop": True,
        "prob_constraint_mode": "combined",
    },
}


def _wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    rad = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return (round(max(0.0, cen - rad), 4), round(min(1.0, cen + rad), 4))


def run_single_c1_seed(seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    K = src_wm.n_latent

    engines = {
        k: TransferDecisionEngine(decoupled_tr_adapt=True, identity_first_align=True, **kw)
        for k, kw in MODE_SPECS.items()
    }

    mode_out: Dict[str, Any] = {}
    iter_out: Dict[str, Any] = {}

    for cname, (env, s_off, _, true_sig, exp_dec, _) in CORE_CONDITIONS.items():
        lt = env.collect_telemetry_log(SHIFT_BUDGET, seed * 100 + s_off)
        true_bnd = bool(true_sig[3])
        rec_c: Dict[str, Any] = {"true_bnd": true_bnd, "modes": {}}
        for mname, eng in engines.items():
            _, _, rep = eng.diagnose_and_execute(
                src_wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"]
            )
            rec_c["modes"][mname] = {
                "decision": rep.decision,
                "boundary_status": rep.boundary_status,
                "boundary_reason": rep.boundary_reason,
                "f_compat": rep.invariants["f_compat"],
                "rho_bnd": rep.invariants["rho_bnd"],
            }
        mode_out[cname] = rec_c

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
                    constraint_mode="combined", fix_inner_align_cov=True,
                )
                ll_traj = [tr.obs_loglik for tr in em.trace]
                min_dll = min([tr.delta_loglik for tr in em.trace[1:]], default=0.0)
                sw_rec[label] = {
                    "bnd_status": em.constraint_report.decision,
                    "bnd_reason": em.constraint_report.reason,
                    "compatible": em.compat_report.compatible,
                    "iters_run": em.iterations_run,
                    "converged": em.converged,
                    "oscillating": em.oscillating,
                    "diverging": em.diverging,
                    "degenerate": em.degenerate_responsibilities,
                    "singular": em.singular_update,
                    "stop_reason": em.stop_reason,
                    "ll_traj": ll_traj,
                    "min_delta_ll": round(min_dll, 5),
                }
            iter_out[cname] = {"true_bnd": true_bnd, "runs": sw_rec}

    return {
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "modes": mode_out,
        "iter_sweep": iter_out,
    }


def _summarize_modes(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    conds = list(per_seed[0]["modes"].keys())
    out: Dict[str, Any] = {}
    for mname in MODE_SPECS.keys():
        tp = fp = fn = tn = 0
        cov_n = tot_n = errs_cov = 0
        per_c: Dict[str, Any] = {}
        for c in conds:
            tb = per_seed[0]["modes"][c]["true_bnd"]
            ch = un = ins = 0
            reasons: Dict[str, int] = {}
            for r in per_seed:
                rec = r["modes"][c]["modes"][mname]
                st = rec["boundary_status"]
                if st == "CHANGED": ch += 1
                elif st == "UNCHANGED": un += 1
                else:
                    ins += 1
                    rsn = rec["boundary_reason"]
                    reasons[rsn] = reasons.get(rsn, 0) + 1
                tot_n += 1
                if st != "INSUFFICIENT_EVIDENCE":
                    cov_n += 1
                    if (st == "CHANGED") != tb:
                        errs_cov += 1
                p = 1 if st == "CHANGED" else 0
                y = 1 if tb else 0
                if y == 1 and p == 1: tp += 1
                elif y == 0 and p == 1: fp += 1
                elif y == 1 and p == 0: fn += 1
                else: tn += 1
            n = len(per_seed)
            per_c[c] = {
                "true_bnd": tb,
                "CHANGED": ch, "UNCHANGED": un, "INSUFFICIENT_EVIDENCE": ins,
                "rate": round(ch / n, 4),
                "rate_ci95": _wilson_ci(ch, n),
                "abstention_rate": round(ins / n, 4),
                "abstention_reasons": reasons,
            }
        prec = tp / max(tp + fp, 1)
        rec_v = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec_v / max(prec + rec_v, 1e-12)
        out[mname] = {
            "overall": {
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(prec, 4), "recall": round(rec_v, 4), "f1": round(f1, 4),
                "coverage": round(cov_n / max(tot_n, 1), 4),
                "abstention_rate": round(1.0 - cov_n / max(tot_n, 1), 4),
                "selective_risk": round(errs_cov / max(cov_n, 1), 4),
                "selective_risk_ci95": _wilson_ci(errs_cov, cov_n),
            },
            "per_condition": per_c,
        }
    return out


def _summarize_iters(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    labels = ["iter_1", "iter_2", "iter_3", "iter_5", "conv_10"]
    conds = list(per_seed[0]["iter_sweep"].keys())
    out: Dict[str, Any] = {}
    for lab in labels:
        conv_c = osc_c = div_c = deg_c = sing_c = tot_c = 0
        c2_fp = c3_fp = c5_tp = c6_tp = c7_fp = c7b_fp = 0
        min_dlls, iters_l = [], []
        for r in per_seed:
            for c in conds:
                rec = r["iter_sweep"][c]["runs"][lab]
                tot_c += 1
                iters_l.append(rec["iters_run"])
                min_dlls.append(rec["min_delta_ll"])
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
            "mean_iters": round(float(np.mean(iters_l)), 2),
            "converged_rate": round(conv_c / max(tot_c, 1), 4),
            "oscillating_rate": round(osc_c / max(tot_c, 1), 4),
            "diverging_rate": round(div_c / max(tot_c, 1), 4),
            "degenerate_rate": round(deg_c / max(tot_c, 1), 4),
            "singular_rate": round(sing_c / max(tot_c, 1), 4),
            "worst_delta_ll": round(float(np.min(min_dlls)), 5),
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
    print(f"=== Phase 19G Stage C.1 Dev Benchmark ({len(DEV_SEEDS_19G_C1)} seeds: {DEV_SEEDS_19G_C1[0]}..{DEV_SEEDS_19G_C1[-1]}) ===")
    with ProcessPoolExecutor(max_workers=4) as ex:
        per_seed = list(ex.map(run_single_c1_seed, DEV_SEEDS_19G_C1))
    per_seed.sort(key=lambda d: d["seed"])

    payload = {
        "phase": "19G_stage_c1_dev",
        "seeds": DEV_SEEDS_19G_C1,
        "n_seeds": len(DEV_SEEDS_19G_C1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mode_summary": _summarize_modes(per_seed),
        "iter_sweep_summary": _summarize_iters(per_seed),
        "per_seed": per_seed,
    }
    out_p = Path("logs/phase19g/p19g_stage_c1_dev_results.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_p} in {payload['elapsed_s']}s")


if __name__ == "__main__":
    main()
