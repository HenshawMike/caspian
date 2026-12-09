"""Phase 19G — Stage C.2b Prior Sensitivity & Exact ECM Monotonicity Benchmark
(experiments/phase19g_stage_c2b.py).

Strictly uses development seeds ONLY (8851..8860, n=10; NEVER touches locked confirmatory
seeds 421..440 or 451..470).

Compares symmetric Dirichlet prior alpha in {1.00 (unregularized MLE), 1.02 (proposed weak
prior), 1.05 (sensitivity check)} across all 8 conditions (C1..C7b) and iteration settings
(iter_2, iter_5, conv_10), reporting INDEPENDENTLY:
  - L_MAP monotonicity (worst delta_map_loglik, violation count)
  - Raw L_observed trajectories (worst delta_obs_loglik)
  - Mixture-weight stability (min pi_j, max simplex sum drift)
  - C7/C7b degeneracy detection & abstention
  - C5/C6 recall, C1-C4 FPR, coverage, abstention, and selective risk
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

DEV_SEEDS_19G_C2B = list(range(8851, 8861))  # n = 10 strictly dev seeds
ALPHAS = (1.00, 1.02, 1.05)


def _wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    rad = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return (round(max(0.0, cen - rad), 4), round(min(1.0, cen + rad), 4))


def run_single_c2b_seed(seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    K = src_wm.n_latent
    probe = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)

    out_seed: Dict[str, Any] = {}
    for cname, (env, s_off, _, true_sig, _, _) in CORE_CONDITIONS.items():
        lt = env.collect_telemetry_log(SHIFT_BUDGET, seed * 100 + s_off)
        true_bnd = bool(true_sig[3])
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
            Q0, c0, _ = probe._align_source_dynamics_procrustes(src_dyn, Z_t, lt["A_t"], Z_n)

        cond_alphas: Dict[str, Any] = {}
        for alpha in ALPHAS:
            ak = f"alpha_{alpha:.2f}"
            runs: Dict[str, Any] = {}
            for rlab, max_it, conv_st in [("iter_2", 2, False), ("iter_5", 5, False), ("conv_10", 10, True)]:
                em = run_iterative_probabilistic_inference(
                    src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0,
                    repr_shift=repr_s, max_iters=max_it, convergence_stopping=conv_st,
                    propagate_uncertainty=True, X_obs=lt["X_next"],
                    constraint_mode="combined", fix_inner_align_cov=True,
                    dirichlet_alpha=alpha,
                )
                d_maps = [tr.delta_map_loglik for tr in em.trace[1:]]
                d_obs = [tr.delta_obs_loglik for tr in em.trace[1:]]
                simplex_err = max([abs(sum(tr.pi) - 1.0) for tr in em.trace], default=0.0)
                min_pi = min([min(tr.pi) for tr in em.trace], default=0.0)
                runs[rlab] = {
                    "bnd_status": em.constraint_report.decision,
                    "bnd_reason": em.constraint_report.reason,
                    "compatible": em.compat_report.compatible,
                    "iters_run": em.iterations_run,
                    "converged": em.converged,
                    "oscillating": em.oscillating,
                    "diverging": em.diverging,
                    "degenerate": em.degenerate_responsibilities,
                    "singular": em.singular_update,
                    "map_monotone_ok": em.map_monotone_ok,
                    "worst_delta_map_ll": float(min(d_maps)) if d_maps else 0.0,
                    "worst_delta_obs_ll": float(min(d_obs)) if d_obs else 0.0,
                    "max_simplex_err": float(simplex_err),
                    "min_pi": float(min_pi),
                    "pi_final": [float(x) for x in em.pi_final],
                }
            cond_alphas[ak] = runs
        out_seed[cname] = {"true_bnd": true_bnd, "alphas": cond_alphas}

    return {"seed": seed, "elapsed_s": round(time.perf_counter() - t0, 2), "conditions": out_seed}


def summarize_c2b(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    conds = list(per_seed[0]["conditions"].keys())
    out: Dict[str, Any] = {}
    for alpha in ALPHAS:
        ak = f"alpha_{alpha:.2f}"
        out[ak] = {}
        for rlab in ("iter_2", "iter_5", "conv_10"):
            tp = fp = fn = tn = 0
            cov_n = tot_n = errs_cov = 0
            mono_viol = osc_c = div_c = deg_c = sing_c = conv_c = 0
            worst_dmap = 0.0
            worst_dobs = 0.0
            max_simp = 0.0
            min_pi_all = 1.0
            c_rates: Dict[str, Dict[str, Any]] = {}
            for c in conds:
                tb = per_seed[0]["conditions"][c]["true_bnd"]
                ch = ins = deg_this = 0
                for r in per_seed:
                    rec = r["conditions"][c]["alphas"][ak][rlab]
                    tot_n += 1
                    st = rec["bnd_status"]
                    if st == "CHANGED": ch += 1
                    if st == "INSUFFICIENT_EVIDENCE": ins += 1
                    else:
                        cov_n += 1
                        if (st == "CHANGED") != tb:
                            errs_cov += 1
                    p = 1 if st == "CHANGED" else 0
                    y = 1 if tb else 0
                    if y == 1 and p == 1: tp += 1
                    elif y == 0 and p == 1: fp += 1
                    elif y == 1 and p == 0: fn += 1
                    else: tn += 1
                    if not rec["map_monotone_ok"]: mono_viol += 1
                    if rec["oscillating"]: osc_c += 1
                    if rec["diverging"]: div_c += 1
                    if rec["degenerate"]:
                        deg_c += 1
                        deg_this += 1
                    if rec["singular"]: sing_c += 1
                    if rec["converged"]: conv_c += 1
                    worst_dmap = min(worst_dmap, rec["worst_delta_map_ll"])
                    worst_dobs = min(worst_dobs, rec["worst_delta_obs_ll"])
                    max_simp = max(max_simp, rec["max_simplex_err"])
                    min_pi_all = min(min_pi_all, rec["min_pi"])
                n = len(per_seed)
                c_rates[c] = {
                    "rate": round(ch / n, 4),
                    "insuff": ins,
                    "deg": deg_this,
                }
            prec = tp / max(tp + fp, 1)
            rec_v = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec_v / max(prec + rec_v, 1e-12)
            out[ak][rlab] = {
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(prec, 4), "recall": round(rec_v, 4), "f1": round(f1, 4),
                "coverage": round(cov_n / max(tot_n, 1), 4),
                "abstention_rate": round(1.0 - cov_n / max(tot_n, 1), 4),
                "selective_risk": round(errs_cov / max(cov_n, 1), 4),
                "selective_risk_ci95": _wilson_ci(errs_cov, cov_n),
                "map_monotone_violations": mono_viol,
                "worst_delta_map_ll": worst_dmap,
                "worst_delta_obs_ll": worst_dobs,
                "max_simplex_err": max_simp,
                "min_pi_observed": min_pi_all,
                "converged_rate": round(conv_c / max(tot_n, 1), 4),
                "oscillating_rate": round(osc_c / max(tot_n, 1), 4),
                "diverging_rate": round(div_c / max(tot_n, 1), 4),
                "degenerate_rate": round(deg_c / max(tot_n, 1), 4),
                "singular_rate": round(sing_c / max(tot_n, 1), 4),
                "per_condition": c_rates,
            }
    return out


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== Phase 19G Stage C.2b Prior Sensitivity ({len(DEV_SEEDS_19G_C2B)} dev seeds: {DEV_SEEDS_19G_C2B[0]}..{DEV_SEEDS_19G_C2B[-1]}) ===")
    with ProcessPoolExecutor(max_workers=4) as ex:
        per_seed = list(ex.map(run_single_c2b_seed, DEV_SEEDS_19G_C2B))
    per_seed.sort(key=lambda d: d["seed"])

    payload = {
        "phase": "19G_stage_c2b_dev",
        "seeds": DEV_SEEDS_19G_C2B,
        "n_seeds": len(DEV_SEEDS_19G_C2B),
        "alphas": list(ALPHAS),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": summarize_c2b(per_seed),
        "per_seed": per_seed,
    }
    out_p = Path("logs/phase19g/p19g_stage_c2b_dev_results.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_p} in {payload['elapsed_s']}s")


if __name__ == "__main__":
    main()
