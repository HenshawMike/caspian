"""Phase 19G — Stage D: Independent Confirmatory Validation (experiments/phase19g_stage_d.py).

Locked Base Commit: dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6
Locked Confirmatory Seeds: 451..470 (n=20, verified 0 prior evaluations across all logs)
Primary Config D (Frozen): dirichlet_alpha=1.02, max_iters=2, fix_inner_align_cov=True,
                           constraint_mode="combined", use_probabilistic_diagnostics=True.

Executes:
  - Task A: Confirmatory A/B/C/D ablation + always_scratch downstream utility (N=40, C1..C7b)
  - Task B: Sample-budget evaluation N in {40, 80, 120} (Config D, C1..C7b)
  - Task C: Iteration sensitivity {1, 2, 3, 5, conv_10} (Config D, N=40, C1..C7b)
  - Task D & H1-H8: Critical condition checks, scale-invariance, MC covariance calibration,
                    determinism, AST semantic purity, and locked H1..H8 verdicts.
"""
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np
import scipy

from experiments.phase18_experiments import holm_bonferroni, paired_stats
from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19d_experiments import CORE_CONDITIONS, _eval_wm_episodes, compute_ece
from models.probabilistic_diagnostics import (
    cholesky_mahalanobis_sq,
    estimate_alignment_uncertainty,
    evaluate_probabilistic_compatibility,
    run_iterative_probabilistic_inference,
)
from models.transfer_decision import TransferDecisionEngine
from models.world_model import CaspianWorldModel
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL

CONFIRMATORY_SEEDS_19G = list(range(451, 471))  # n = 20 locked disjoint confirmatory seeds
SAMPLE_BUDGETS = (40, 80, 120)

ABLATION_CONFIGS: Dict[str, Dict[str, Any]] = {
    "A_baseline_19ff": {
        "compatibility_gated_constraint_inference": True,
        "use_probabilistic_diagnostics": False,
    },
    "B_uncertainty_only": {
        "use_probabilistic_diagnostics": True,
        "prob_iterative_em": False,
        "prob_propagate_uncertainty": True,
        "prob_constraint_mode": "combined",
    },
    "C_iterative_only": {
        "use_probabilistic_diagnostics": True,
        "prob_iterative_em": True,
        "prob_propagate_uncertainty": False,
        "prob_em_max_iters": 2,
        "prob_em_conv_stop": True,
        "prob_constraint_mode": "combined",
        "prob_dirichlet_alpha": 1.02,
    },
    "D_combined": {
        "use_probabilistic_diagnostics": True,
        "prob_iterative_em": True,
        "prob_propagate_uncertainty": True,
        "prob_em_max_iters": 2,
        "prob_em_conv_stop": True,
        "prob_constraint_mode": "combined",
        "prob_dirichlet_alpha": 1.02,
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


def _bootstrap_ci(vals: List[float], n_boot: int = 2000, seed: int = 45100) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    if len(arr) < 2:
        m = float(np.mean(arr)) if len(arr) else 0.0
        return (round(m, 4), round(m, 4))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def _prob_from_z(z_stat: float, status: str, z_crit: float = 3.2) -> float:
    if status == "INSUFFICIENT_EVIDENCE":
        return 0.50
    x = max(-20.0, min(20.0, 0.85 * (float(z_stat) - z_crit)))
    return float(1.0 / (1.0 + math.exp(-x)))


def _align_target_latents(src_wm: CaspianWorldModel, eid: int, lt: Dict[str, Any]):
    src_dyn = src_wm.dynamics[eid]
    K = src_wm.n_latent
    r_sub = float(np.mean(src_wm.subspace_ood_score(lt["X_t"], eid=eid)))
    repr_s = bool(r_sub > 0.12)
    if not repr_s:
        Z_t = src_wm.encode(lt["X_t"], eid=eid)
        Z_n = src_wm.encode(lt["X_next"], eid=eid)
        return Z_t, Z_n, np.eye(K), np.zeros((1, K)), False
    xm = np.mean(lt["X_next"], axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(lt["X_next"] - xm, full_matrices=False)
    W_t = Vt[:K].T
    Z_t = (lt["X_t"] - xm) @ W_t
    Z_n = (lt["X_next"] - xm) @ W_t
    probe = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)
    Q0, c0, _ = probe._align_source_dynamics_procrustes(src_dyn, Z_t, lt["A_t"], Z_n)
    return Z_t, Z_n, Q0, c0, True


def run_single_confirmatory_seed(seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    K = src_wm.n_latent

    engines = {
        k: TransferDecisionEngine(decoupled_tr_adapt=True, identity_first_align=True, **kw)
        for k, kw in ABLATION_CONFIGS.items()
    }

    # --- Task A: Confirmatory A/B/C/D Ablation + Downstream Utility at N = 40 ---
    task_a: Dict[str, Any] = {}
    task_c: Dict[str, Any] = {}
    logs_40: Dict[str, Dict[str, Any]] = {}

    for cname, (env, s_off, ep_mult, true_sig, exp_dec, exp_acc) in CORE_CONDITIONS.items():
        lt40 = env.collect_telemetry_log(40, seed * 100 + s_off)
        logs_40[cname] = lt40
        eval_seed = seed * 100 + ep_mult
        true_bnd = bool(true_sig[3])

        # Always-scratch reference at N=40
        wm_scr = CaspianWorldModel(
            in_dim=src_wm.in_dim, n_latent=K, n_actions=src_wm.n_actions,
            seed=seed, boundary_aware=True, basis_sync=True, transfer_mode="full_reconstruction",
        )
        eid_scr = wm_scr.observe_transitions(lt40["X_t"], lt40["A_t"], lt40["X_next"], lt40["dE"])
        ev_scr, _ = _eval_wm_episodes(wm_scr, eid_scr, env, seed_base=eval_seed)
        sc_scr = float(ev_scr["mean_score"])

        cfgs_out: Dict[str, Any] = {}
        for cfg_name, eng in engines.items():
            wm_m, eid_m, rep = eng.diagnose_and_execute(
                src_wm, eid, lt40["X_t"], lt40["A_t"], lt40["X_next"], lt40["dE"]
            )
            sc_m = None
            inf_ms = None
            if cfg_name in ("A_baseline_19ff", "D_combined"):
                ev_m, inf_ms_v = _eval_wm_episodes(wm_m, eid_m, env, seed_base=eval_seed)
                sc_m = round(float(ev_m["mean_score"]), 4)
                inf_ms = round(float(inf_ms_v), 4)
            prob_est = (
                float(rep.invariants["rho_bnd"])
                if cfg_name == "A_baseline_19ff"
                else _prob_from_z(rep.invariants["rho_bnd"], rep.boundary_status)
            )
            cfgs_out[cfg_name] = {
                "decision": rep.decision,
                "transfer_accepted": rep.transfer_accepted,
                "boundary_status": rep.boundary_status,
                "boundary_reason": rep.boundary_reason,
                "f_compat": rep.invariants["f_compat"],
                "rho_bnd": rep.invariants["rho_bnd"],
                "prob_bnd": round(prob_est, 5),
                "score": sc_m,
                "infer_ms": inf_ms,
                "diag_ms": rep.compute_ms["diagnosis_ms"],
                "adapt_ms": rep.compute_ms["total_decision_adapt_ms"],
            }
        task_a[cname] = {
            "true_bnd": true_bnd,
            "expected_decision": exp_dec,
            "expected_accept": exp_acc,
            "scratch_score": round(sc_scr, 4),
            "configs": cfgs_out,
        }

        # --- Task C: Iteration Sensitivity {1, 2, 3, 5, conv_10} at N = 40 (Config D) ---
        Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt40)
        it_runs: Dict[str, Any] = {}
        for lab, max_it, conv_st in [("iter_1", 1, False), ("iter_2", 2, False), ("iter_3", 3, False), ("iter_5", 5, False), ("conv_10", 10, True)]:
            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, lt40["A_t"], Z_n, Q0, c0,
                repr_shift=repr_s, max_iters=max_it, convergence_stopping=conv_st,
                propagate_uncertainty=True, X_obs=lt40["X_next"],
                constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
            )
            d_maps = [tr.delta_map_loglik for tr in em.trace[1:]]
            d_obs = [tr.delta_obs_loglik for tr in em.trace[1:]]
            simplex_err = max([abs(sum(tr.pi) - 1.0) for tr in em.trace], default=0.0)
            min_pi = min([min(tr.pi) for tr in em.trace], default=0.0)
            it_runs[lab] = {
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
                "map_monotone_ok": em.map_monotone_ok,
                "worst_delta_map_ll": float(min(d_maps)) if d_maps else 0.0,
                "worst_delta_obs_ll": float(min(d_obs)) if d_obs else 0.0,
                "max_simplex_err": float(simplex_err),
                "min_pi": float(min_pi),
            }
        task_c[cname] = {"true_bnd": true_bnd, "runs": it_runs}

    # --- Task B: Sample-Budget Evaluation N in {40, 80, 120} (Config D across C1..C7b) ---
    task_b: Dict[str, Any] = {}
    eng_d = engines["D_combined"]
    for N_bud in SAMPLE_BUDGETS:
        nb_key = f"N_{N_bud}"
        task_b[nb_key] = {}
        for cname, (env, s_off, ep_mult, true_sig, exp_dec, exp_acc) in CORE_CONDITIONS.items():
            lt = logs_40[cname] if N_bud == 40 else env.collect_telemetry_log(N_bud, seed * 100 + s_off)
            Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0,
                repr_shift=repr_s, max_iters=2, convergence_stopping=True,
                propagate_uncertainty=True, X_obs=lt["X_next"],
                constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
            )
            # Full decision & score on N=80,120 (reuse N=40 from Task A!)
            if N_bud == 40:
                dec_d = task_a[cname]["configs"]["D_combined"]["decision"]
                acc_d = task_a[cname]["configs"]["D_combined"]["transfer_accepted"]
                sc_d = task_a[cname]["configs"]["D_combined"]["score"]
            else:
                wm_d, eid_d, rep_d = eng_d.diagnose_and_execute(
                    src_wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"]
                )
                dec_d = rep_d.decision
                acc_d = rep_d.transfer_accepted
                sc_d = None
                if cname in ("C2_repr_only", "C5_bnd_only", "C6_combined", "C7_non_isomorphic"):
                    ev_d, _ = _eval_wm_episodes(wm_d, eid_d, env, seed_base=seed * 100 + ep_mult)
                    sc_d = round(float(ev_d["mean_score"]), 4)

            sig_pos = em.compat_report.alignment_uncertainty.sigma_pos_box_diag
            mean_sig_pos = float(np.mean(sig_pos)) if np.all(np.isfinite(sig_pos)) else float("inf")

            # Compute aligned dynamics transition MSE on interior-weighted points (proxy for alignment error)
            dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final) if repr_s else {"theta_trans": src_dyn.theta_trans}
            Psi = np.hstack([np.ones((len(Z_t), 1)), Z_t])
            sq_res = np.zeros(len(Z_t), dtype=float)
            for a_i in range(src_wm.n_actions):
                ia = np.where(lt["A_t"] == a_i)[0]
                if len(ia) > 0:
                    sq_res[ia] = np.mean((Z_n[ia] - (Z_t[ia] + Psi[ia] @ dyn_f["theta_trans"][a_i])) ** 2, axis=1)
            align_med_rmse = float(math.sqrt(float(np.median(sq_res))))

            task_b[nb_key][cname] = {
                "true_bnd": bool(true_sig[3]),
                "expected_decision": exp_dec,
                "bnd_status": em.constraint_report.decision,
                "bnd_reason": em.constraint_report.reason,
                "compatible": em.compat_report.compatible,
                "f_compat": em.compat_report.f_compat_prob,
                "mean_sigma_pos_align": (round(mean_sig_pos, 5) if np.isfinite(mean_sig_pos) else None),
                "align_med_rmse": round(align_med_rmse, 5),
                "decision": dec_d,
                "transfer_accepted": acc_d,
                "score": sc_d,
                "map_monotone_ok": em.map_monotone_ok,
            }

    # Determinism check on Config D (C6_combined)
    lt_det = logs_40["C6_combined"]
    _, _, rd1 = eng_d.diagnose_and_execute(src_wm, eid, lt_det["X_t"], lt_det["A_t"], lt_det["X_next"], lt_det["dE"])
    _, _, rd2 = eng_d.diagnose_and_execute(src_wm, eid, lt_det["X_t"], lt_det["A_t"], lt_det["X_next"], lt_det["dE"])
    det_diff = abs(rd1.invariants["rho_bnd"] - rd2.invariants["rho_bnd"]) + (
        0.0 if rd1.boundary_status == rd2.boundary_status and rd1.decision == rd2.decision else 1.0
    )

    return {
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "task_a": task_a,
        "task_b": task_b,
        "task_c": task_c,
        "determinism_diff": float(det_diff),
    }


def _check_scale_invariance_and_mc() -> Dict[str, Any]:
    """Verify H1 (scale invariance at 0.1x, 1x, 10x) and H7 (analytical vs MC offset covariance)."""
    rng = np.random.default_rng(45199)
    # 1. Raw Cholesky D^2 scale invariance
    M = rng.standard_normal((4, 4)); S = M @ M.T + 0.1 * np.eye(4); R = rng.standard_normal((40, 4))
    d2_1, _, _, _, _ = cholesky_mahalanobis_sq(R, S)
    d2_01, _, _, _, _ = cholesky_mahalanobis_sq(0.1 * R, 0.01 * S)
    d2_10, _, _, _, _ = cholesky_mahalanobis_sq(10.0 * R, 100.0 * S)
    raw_diff_01 = float(np.max(np.abs(d2_01 - d2_1)))
    raw_diff_10 = float(np.max(np.abs(d2_10 - d2_1)))

    # Full compatibility scale invariance on confirmatory seed 451
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, 45101)
    ag = CaspianOpsAgent(seed=451, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_dyn = ag.world_model.dynamics[eid]
    lt = CLUSTER_A_NOMINAL.collect_telemetry_log(40, 45110)
    Z_t = ag.world_model.encode(lt["X_t"], eid=eid)
    Z_n = ag.world_model.encode(lt["X_next"], eid=eid)
    K = src_dyn.n_latent
    d2_s = {}
    for alpha in (0.1, 1.0, 10.0):
        ds = copy.deepcopy(src_dyn)
        ds.theta_trans[:, 0, :] *= alpha
        ds.sigma_cov_trans *= (alpha ** 2)
        ds.sigma2_trans *= (alpha ** 2)
        Sp = np.diag([alpha] + [1.0] * K)
        for a in range(src_dyn.n_actions):
            for k in range(K):
                ds.cov_trans[a, k] = Sp @ src_dyn.cov_trans[a, k] @ Sp
        ds.z_min *= alpha; ds.z_max *= alpha
        rep = evaluate_probabilistic_compatibility(ds, alpha * Z_t, lt["A_t"], alpha * Z_n, np.eye(K), np.zeros((1, K)), False)
        d2_s[alpha] = np.asarray(rep.per_action_d2_per_dim, dtype=float)
    compat_diff_max = float(max(np.nanmax(np.abs(d2_s[0.1] - d2_s[1.0])), np.nanmax(np.abs(d2_s[10.0] - d2_s[1.0]))))

    # 2. Analytical vs Monte Carlo offset covariance (M=500 independent draws)
    D_true = np.array([[-0.14,0,0.08,0],[0.18,-0.16,0,0],[0.14,0,-0.18,-0.08],[0,-0.10,0,-0.12]], dtype=float)
    sig_cov = np.diag([0.0009, 0.0016, 0.0012, 0.0020])
    A, N = 5, 60
    th = np.zeros((A, K + 1, K)); th[:, 1:, :] = D_true
    dyn_t = {"theta_trans": th, "cov_trans": np.zeros((A, K, K+1, K+1)), "sigma_cov_trans": np.tile(sig_cov, (A, 1, 1)),
             "sigma2_trans": np.tile(np.diag(sig_cov), (A, 1)), "Q_epi": np.eye(K), "U_box": np.eye(K), "z_min": -1.6*np.ones(K), "z_max": 1.6*np.ones(K)}
    Zm = rng.uniform(-1, 1, (N, K)); Am = rng.integers(0, A, N); c_tr = np.array([0.35, -0.25, 0.40, -0.15])
    rw = estimate_alignment_uncertainty(dyn_t, Zm, Am, np.eye(K), c_tr, True, ridge_lambda=0.0, use_joint_fisher=False)
    Sig_inv = np.linalg.inv(sig_cov); I_c = N * (D_true @ Sig_inv @ D_true.T); L_ch = np.linalg.cholesky(sig_cov)
    cw = np.zeros((500, K))
    for m in range(500):
        rhs = np.tile((c_tr @ D_true).reshape(1, K), (N, 1)) - rng.standard_normal((N, K)) @ L_ch.T
        cw[m] = np.linalg.solve(I_c, D_true @ Sig_inv @ np.sum(rhs, axis=0))
    mc_ratios = [round(float(x), 4) for x in (np.diag(rw.sigma_c_fisher) / np.diag(np.cov(cw.T)))]

    return {
        "raw_d2_max_diff_01x": raw_diff_01,
        "raw_d2_max_diff_10x": raw_diff_10,
        "compat_d2_max_diff": compat_diff_max,
        "mc_fisher_var_ratios_M500": mc_ratios,
    }


def _agg_task_a(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    conds = list(per_seed[0]["task_a"].keys())
    out: Dict[str, Any] = {}
    for cfg in ABLATION_CONFIGS.keys():
        tp = fp = fn = tn = 0
        cov_tp = cov_fp = cov_fn = cov_tn = 0
        cov_n = tot_n = errs_cov = 0
        probs_all, labels_all = [], []
        probs_cov, labels_cov = [], []
        c7_neg_tr = 0
        per_c: Dict[str, Any] = {}
        seed_f1s, seed_scores, seed_scr_scores = [], [], []
        diag_ms_l, adapt_ms_l, infer_ms_l = [], [], []

        for c in conds:
            tb = per_seed[0]["task_a"][c]["true_bnd"]
            ch = un = ins = c_compat = dec_ok = 0
            reasons: Dict[str, int] = {}
            for r in per_seed:
                rec = r["task_a"][c]["configs"][cfg]
                st = rec["boundary_status"]
                if st == "CHANGED": ch += 1
                elif st == "UNCHANGED": un += 1
                else:
                    ins += 1
                    rsn = rec["boundary_reason"]
                    reasons[rsn] = reasons.get(rsn, 0) + 1
                if rec["f_compat"] >= 0.50: c_compat += 1
                if rec["decision"] == r["task_a"][c]["expected_decision"]: dec_ok += 1
                if c == "C7_non_isomorphic" and rec["transfer_accepted"]: c7_neg_tr += 1
                diag_ms_l.append(rec["diag_ms"]); adapt_ms_l.append(rec["adapt_ms"])
                if rec["infer_ms"] is not None: infer_ms_l.append(rec["infer_ms"])

                y = 1 if tb else 0
                p = 1 if st == "CHANGED" else 0
                probs_all.append(rec["prob_bnd"]); labels_all.append(y)
                tot_n += 1
                if y == 1 and p == 1: tp += 1
                elif y == 0 and p == 1: fp += 1
                elif y == 1 and p == 0: fn += 1
                else: tn += 1
                if st != "INSUFFICIENT_EVIDENCE":
                    cov_n += 1
                    probs_cov.append(rec["prob_bnd"]); labels_cov.append(y)
                    if p != y: errs_cov += 1
                    if y == 1 and p == 1: cov_tp += 1
                    elif y == 0 and p == 1: cov_fp += 1
                    elif y == 1 and p == 0: cov_fn += 1
                    else: cov_tn += 1
            n = len(per_seed)
            per_c[c] = {
                "true_bnd": tb,
                "CHANGED": ch, "UNCHANGED": un, "INSUFFICIENT_EVIDENCE": ins,
                "n": n,
                "rate": round(ch / n, 4),
                "rate_ci95": _wilson_ci(ch, n),
                "compat_rate": round(c_compat / n, 4),
                "compat_ci95": _wilson_ci(c_compat, n),
                "abstention_rate": round(ins / n, 4),
                "abstention_ci95": _wilson_ci(ins, n),
                "decision_acc": round(dec_ok / n, 4),
                "abstention_reasons": reasons,
            }

        for r in per_seed:
            stp = sfp = sfn = 0
            s_sc, s_scr = [], []
            for c in conds:
                tb = r["task_a"][c]["true_bnd"]
                rec = r["task_a"][c]["configs"][cfg]
                p = 1 if rec["boundary_status"] == "CHANGED" else 0
                y = 1 if tb else 0
                if y == 1 and p == 1: stp += 1
                elif y == 0 and p == 1: sfp += 1
                elif y == 1 and p == 0: sfn += 1
                if rec["score"] is not None:
                    s_sc.append(rec["score"]); s_scr.append(r["task_a"][c]["scratch_score"])
            sp = stp / max(stp + sfp, 1); sr = stp / max(stp + sfn, 1)
            seed_f1s.append(2 * sp * sr / max(sp + sr, 1e-12))
            if s_sc:
                seed_scores.append(float(np.mean(s_sc)))
                seed_scr_scores.append(float(np.mean(s_scr)))

        prec = tp / max(tp + fp, 1); rec_v = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec_v / max(prec + rec_v, 1e-12)
        c_prec = cov_tp / max(cov_tp + cov_fp, 1); c_rec = cov_tp / max(cov_tp + cov_fn, 1)
        cov_f1 = 2 * c_prec * c_rec / max(c_prec + c_rec, 1e-12)
        brier_all = float(np.mean((np.asarray(probs_all) - np.asarray(labels_all)) ** 2))
        ece_all = compute_ece(np.asarray(probs_all), np.asarray(labels_all), n_bins=5)
        brier_cov = float(np.mean((np.asarray(probs_cov) - np.asarray(labels_cov)) ** 2)) if probs_cov else 0.0
        ece_cov = compute_ece(np.asarray(probs_cov), np.asarray(labels_cov), n_bins=5) if probs_cov else 0.0

        out[cfg] = {
            "overall": {
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(prec, 4), "precision_ci95": _wilson_ci(tp, tp + fp),
                "recall": round(rec_v, 4), "recall_ci95": _wilson_ci(tp, tp + fn),
                "f1": round(f1, 4), "seed_f1_mean": round(float(np.mean(seed_f1s)), 4),
                "seed_f1_sd": round(float(np.std(seed_f1s, ddof=1)), 4),
                "fpr": round(fp / max(fp + tn, 1), 4), "fpr_ci95": _wilson_ci(fp, fp + tn),
                "coverage": round(cov_n / max(tot_n, 1), 4), "coverage_ci95": _wilson_ci(cov_n, tot_n),
                "abstention_rate": round(1.0 - cov_n / max(tot_n, 1), 4),
                "selective_risk": round(errs_cov / max(cov_n, 1), 4),
                "selective_risk_ci95": _wilson_ci(errs_cov, cov_n),
                "covered_f1": round(cov_f1, 4),
                "brier_all": round(brier_all, 4), "ece_all": round(ece_all, 4),
                "brier_covered": round(brier_cov, 4), "ece_covered": round(ece_cov, 4),
                "c7_neg_transfer_count": c7_neg_tr,
                "c7_neg_transfer_rate": round(c7_neg_tr / len(per_seed), 4),
                "mean_score": round(float(np.mean(seed_scores)), 4) if seed_scores else None,
                "mean_score_ci95": _bootstrap_ci(seed_scores) if seed_scores else None,
                "scratch_mean_score": round(float(np.mean(seed_scr_scores)), 4) if seed_scr_scores else None,
                "per_seed_scores": [round(x, 4) for x in seed_scores],
                "per_seed_scratch_scores": [round(x, 4) for x in seed_scr_scores],
                "mean_diag_ms": round(float(np.mean(diag_ms_l)), 3),
                "mean_adapt_ms": round(float(np.mean(adapt_ms_l)), 2),
                "mean_infer_ms": round(float(np.mean(infer_ms_l)), 4) if infer_ms_l else None,
            },
            "per_condition": per_c,
        }
    return out


def _agg_task_b(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    conds = list(per_seed[0]["task_b"]["N_40"].keys())
    out: Dict[str, Any] = {}
    for N_bud in SAMPLE_BUDGETS:
        nk = f"N_{N_bud}"
        tp = fp = fn = tn = cov_n = tot_n = errs_cov = cov_tp = cov_fp = cov_fn = dec_ok = 0
        sig_c2, sig_c6, rmse_c2 = [], [], []
        per_c: Dict[str, Any] = {}
        for c in conds:
            tb = per_seed[0]["task_b"][nk][c]["true_bnd"]
            ch = ins = comp = dok = 0
            for r in per_seed:
                rec = r["task_b"][nk][c]
                st = rec["bnd_status"]
                if st == "CHANGED": ch += 1
                if st == "INSUFFICIENT_EVIDENCE": ins += 1
                if rec["compatible"]: comp += 1
                if rec["decision"] == rec["expected_decision"]: dok += 1; dec_ok += 1
                if c == "C2_repr_only":
                    if rec["mean_sigma_pos_align"] is not None: sig_c2.append(rec["mean_sigma_pos_align"])
                    rmse_c2.append(rec["align_med_rmse"])
                if c == "C6_combined" and rec["mean_sigma_pos_align"] is not None:
                    sig_c6.append(rec["mean_sigma_pos_align"])
                y = 1 if tb else 0; p = 1 if st == "CHANGED" else 0
                tot_n += 1
                if y == 1 and p == 1: tp += 1
                elif y == 0 and p == 1: fp += 1
                elif y == 1 and p == 0: fn += 1
                else: tn += 1
                if st != "INSUFFICIENT_EVIDENCE":
                    cov_n += 1
                    if p != y: errs_cov += 1
                    if y == 1 and p == 1: cov_tp += 1
                    elif y == 0 and p == 1: cov_fp += 1
                    elif y == 1 and p == 0: cov_fn += 1
            n = len(per_seed)
            per_c[c] = {
                "rate": round(ch / n, 4), "rate_ci95": _wilson_ci(ch, n),
                "compat_rate": round(comp / n, 4), "abstention_rate": round(ins / n, 4),
                "decision_acc": round(dok / n, 4),
            }
        prec = tp / max(tp + fp, 1); rec_v = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec_v / max(prec + rec_v, 1e-12)
        cp = cov_tp / max(cov_tp + cov_fp, 1); cr = cov_tp / max(cov_tp + cov_fn, 1)
        out[nk] = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4), "recall": round(rec_v, 4), "f1": round(f1, 4),
            "covered_f1": round(2 * cp * cr / max(cp + cr, 1e-12), 4),
            "coverage": round(cov_n / max(tot_n, 1), 4),
            "abstention_rate": round(1.0 - cov_n / max(tot_n, 1), 4),
            "selective_risk": round(errs_cov / max(cov_n, 1), 4),
            "selective_risk_ci95": _wilson_ci(errs_cov, cov_n),
            "decision_acc_all": round(dec_ok / max(tot_n, 1), 4),
            "mean_sigma_pos_C2": round(float(np.mean(sig_c2)), 5) if sig_c2 else None,
            "mean_sigma_pos_C6": round(float(np.mean(sig_c6)), 5) if sig_c6 else None,
            "mean_align_rmse_C2": round(float(np.mean(rmse_c2)), 5) if rmse_c2 else None,
            "per_condition": per_c,
        }
    return out


def _agg_task_c(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    conds = list(per_seed[0]["task_c"].keys())
    out: Dict[str, Any] = {}
    for lab in ("iter_1", "iter_2", "iter_3", "iter_5", "conv_10"):
        tp = fp = fn = tn = cov_n = tot_n = errs_cov = 0
        viol = conv_c = osc_c = div_c = deg_c = sing_c = 0
        wdmap = wdobs = msimp = 0.0
        min_pi = 1.0
        iters_l = []
        c_rates: Dict[str, float] = {}
        for c in conds:
            tb = per_seed[0]["task_c"][c]["true_bnd"]
            ch = 0
            for r in per_seed:
                rec = r["task_c"][c]["runs"][lab]
                tot_n += 1; iters_l.append(rec["iters_run"])
                if not rec["map_monotone_ok"]: viol += 1
                if rec["converged"]: conv_c += 1
                if rec["oscillating"]: osc_c += 1
                if rec["diverging"]: div_c += 1
                if rec["degenerate"]: deg_c += 1
                if rec["singular"]: sing_c += 1
                wdmap = min(wdmap, rec["worst_delta_map_ll"])
                wdobs = min(wdobs, rec["worst_delta_obs_ll"])
                msimp = max(msimp, rec["max_simplex_err"])
                min_pi = min(min_pi, rec["min_pi"])
                st = rec["bnd_status"]
                if st == "CHANGED": ch += 1
                y = 1 if tb else 0; p = 1 if st == "CHANGED" else 0
                if y == 1 and p == 1: tp += 1
                elif y == 0 and p == 1: fp += 1
                elif y == 1 and p == 0: fn += 1
                else: tn += 1
                if st != "INSUFFICIENT_EVIDENCE":
                    cov_n += 1
                    if p != y: errs_cov += 1
            c_rates[c] = round(ch / len(per_seed), 4)
        prec = tp / max(tp + fp, 1); rec_v = tp / max(tp + fn, 1)
        out[lab] = {
            "mean_iters": round(float(np.mean(iters_l)), 2),
            "map_monotone_violations": viol,
            "worst_delta_map_ll": wdmap, "worst_delta_obs_ll": wdobs,
            "max_simplex_err": msimp, "min_pi": min_pi,
            "converged_rate": round(conv_c / max(tot_n, 1), 4),
            "oscillating_rate": round(osc_c / max(tot_n, 1), 4),
            "diverging_rate": round(div_c / max(tot_n, 1), 4),
            "degenerate_rate": round(deg_c / max(tot_n, 1), 4),
            "singular_rate": round(sing_c / max(tot_n, 1), 4),
            "precision": round(prec, 4), "recall": round(rec_v, 4),
            "f1": round(2 * prec * rec_v / max(prec + rec_v, 1e-12), 4),
            "coverage": round(cov_n / max(tot_n, 1), 4),
            "selective_risk": round(errs_cov / max(cov_n, 1), 4),
            "per_condition_rate": c_rates,
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== Phase 19G Stage D Confirmatory Validation ({len(CONFIRMATORY_SEEDS_19G)} seeds: 451..470, workers=4) ===")
    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    file_hashes = {
        fp: hashlib.sha256(Path(fp).read_bytes()).hexdigest()
        for fp in ["models/probabilistic_diagnostics.py", "models/transfer_decision.py", "models/world_model.py", "docs/phase19g/EXPERIMENT_REGISTRY.md"]
    }

    with ProcessPoolExecutor(max_workers=4) as ex:
        per_seed = list(ex.map(run_single_confirmatory_seed, CONFIRMATORY_SEEDS_19G))
    per_seed.sort(key=lambda d: d["seed"])

    ta = _agg_task_a(per_seed)
    tb = _agg_task_b(per_seed)
    tc = _agg_task_c(per_seed)
    checks = _check_scale_invariance_and_mc()
    ast_aud = ast_leakage_audit_phase19()
    max_det = max(float(r["determinism_diff"]) for r in per_seed)

    # Paired statistical tests for downstream score (Config D vs scratch, Config D vs Config A)
    s_d = np.asarray(ta["D_combined"]["overall"]["per_seed_scores"], dtype=float)
    s_a = np.asarray(ta["A_baseline_19ff"]["overall"]["per_seed_scores"], dtype=float)
    s_scr = np.asarray(ta["D_combined"]["overall"]["per_seed_scratch_scores"], dtype=float)
    pt = {
        "D_vs_scratch": paired_stats(s_d, s_scr, higher_is_better=True, seed=701),
        "D_vs_A": paired_stats(s_d, s_a, higher_is_better=True, seed=702),
    }
    holm_m = holm_bonferroni({k: pt[k]["perm_p"] for k in pt})
    for k in pt:
        pt[k]["p_holm"] = holm_m[k]

    # Evaluate Pre-Registered H1..H8 strictly against docs/phase19g/EXPERIMENT_REGISTRY.md!
    d_ov = ta["D_combined"]["overall"]
    d_pc = ta["D_combined"]["per_condition"]
    h1 = bool(checks["raw_d2_max_diff_01x"] < 1e-10 and checks["raw_d2_max_diff_10x"] < 1e-10 and checks["compat_d2_max_diff"] < 1e-4)
    h2 = bool(
        d_pc["C7_non_isomorphic"]["rate"] <= 0.05
        and d_pc["C7b_reconstruct"]["rate"] <= 0.05
        and (1.0 - d_pc["C7_non_isomorphic"]["compat_rate"]) >= 0.95
        and (1.0 - d_pc["C7b_reconstruct"]["compat_rate"]) >= 0.95
        and d_ov["c7_neg_transfer_rate"] == 0.0
    )
    h3 = bool(d_pc["C2_repr_only"]["rate"] <= 0.15)
    h4 = bool(d_pc["C3_dyn_only"]["rate"] <= 0.10)
    h5 = bool(
        (d_ov["covered_f1"] >= 0.80 or (d_ov["f1"] >= 0.78 and d_ov["selective_risk"] <= 0.10))
        and d_pc["C5_bnd_only"]["rate"] >= 0.90
        and d_pc["C1_unchanged"]["compat_rate"] >= 0.95
        and d_pc["C4_rew_only"]["compat_rate"] >= 0.95
    )
    h6 = bool(
        (tb["N_120"]["mean_sigma_pos_C2"] < tb["N_40"]["mean_sigma_pos_C2"])
        and (tb["N_120"]["coverage"] >= tb["N_40"]["coverage"] or tb["N_120"]["f1"] > tb["N_40"]["f1"])
    )
    h7 = bool(
        all(0.75 <= x <= 1.30 for x in checks["mc_fisher_var_ratios_M500"])
        and d_ov["brier_covered"] <= 0.15
    )
    h8 = bool(
        tc["iter_2"]["diverging_rate"] == 0.0
        and tc["iter_2"]["oscillating_rate"] <= 0.05
        and tc["iter_2"]["map_monotone_violations"] == 0
        and tc["conv_10"]["diverging_rate"] == 0.0
        and tc["conv_10"]["oscillating_rate"] <= 0.05
        and tc["conv_10"]["map_monotone_violations"] == 0
    )
    verdicts = {
        "P19G-H1": "MET" if h1 else "NOT MET",
        "P19G-H2": "MET" if h2 else "NOT MET",
        "P19G-H3": "MET" if h3 else "NOT MET",
        "P19G-H4": "MET" if h4 else "NOT MET",
        "P19G-H5": "MET" if h5 else "NOT MET",
        "P19G-H6": "MET" if h6 else "NOT MET",
        "P19G-H7": "MET" if h7 else "NOT MET",
        "P19G-H8": "MET" if h8 else "NOT MET",
    }

    payload = {
        "phase": "19G_stage_d_confirmatory",
        "report_id": "CSP-P19G-E001",
        "git_commit_locked": git_hash,
        "file_sha256": file_hashes,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "os": platform.platform(),
        },
        "seeds": CONFIRMATORY_SEEDS_19G,
        "n_seeds": len(CONFIRMATORY_SEEDS_19G),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "verdicts": verdicts,
        "hypotheses_met": f"{sum(1 for v in verdicts.values() if v == 'MET')}/8",
        "task_a_ablation": ta,
        "task_b_sample_budget": tb,
        "task_c_iteration_sensitivity": tc,
        "paired_tests": pt,
        "mathematical_checks": {
            **checks,
            "determinism_max_diff": max_det,
            "ast_passed": ast_aud["passed"],
            "ast_violations": ast_aud["violations"],
        },
        "per_seed": per_seed,
    }
    out_p = Path("logs/phase19g/p19g_stage_d_confirmatory_results.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_p} in {payload['elapsed_s']}s | Verdicts ({payload['hypotheses_met']}): {verdicts}")


if __name__ == "__main__":
    main()
