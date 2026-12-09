"""Phase 19H Stage 3.1 — Targeted Statistical Resolution & Independent Robustness
(experiments/phase19h_stage3_1_investigations.py).

STRICTLY EXPLORATORY. Uses ONLY newly verified collision-free seeds in 8001..8499:
  - s31_inv_a:      8001..8015 x 8051..8056 (90 fresh nested pairs, 15 source clusters)
  - s31_inv_b_d:    8101..8150 (50 fresh seeds for Inv B; 8101..8140 for Inv D utility)
  - s31_inv_c_fit:  8201..8240 (40 strict calibration-fit seeds)
  - s31_inv_c_val:  8251..8275 (25 strict calibration-validation seeds)
  - s31_inv_c_test: 8301..8340 (40 strict held-out test seeds across 5 base-rate shifts)
  - s31_inv_d_safe: 8401..8460 (60 independent C7/C7b safety stress seeds)

Hard runtime guard forbids ANY access to Stage 3 confirmatory seeds, Stage 2/2.1 seeds,
or spent Phase 19G seeds. Never modifies frozen Phase 19G or Stage 3 results.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.stats import binom

from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19b_experiments import compute_cvar
from experiments.phase19d_experiments import CORE_CONDITIONS, _eval_wm_episodes
from experiments.phase19g_stage_d import _align_target_latents, _prob_from_z
from experiments.phase19h_investigations import (
    CLUSTER_C2_EXP_205,
    CLUSTER_C_EXP_205,
    _compute_true_c2_offset,
)
from experiments.phase19h_stage2_1_investigations import wilson_ci
from experiments.phase19h_stage3_confirmatory import clopper_pearson_upper
from models.probabilistic_diagnostics import (
    engram_to_dyn_dict,
    run_iterative_probabilistic_inference,
)
from models.transfer_decision import TransferDecisionEngine
from models.uncertainty_adequacy import (
    PriorOddsPlattCalibrator,
    brier_murphy_decomposition,
    compare_constraints_adequacy,
    compute_calibration_slope_intercept,
    compute_debiased_ece_and_ci,
    compute_log_loss,
    estimate_box_orientation_uncertainty,
    estimate_shared_source_alignment_uncertainty,
    evaluate_clip_aware_compatibility,
)
from models.world_model import CaspianWorldModel
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL

ALLOWED_S31_SEEDS = set(range(8001, 8500))
FORBIDDEN_SEEDS = (
    set(range(451, 471))
    | set(range(501, 531))
    | set(range(1101, 1151))
    | set(range(1201, 1261))
    | set(range(1401, 1951))
    | set(range(7101, 7950))
)


def assert_s31_seeds(seeds: List[int]) -> None:
    for s in seeds:
        if s in FORBIDDEN_SEEDS or s not in ALLOWED_S31_SEEDS:
            raise PermissionError(f"Seed {s} is outside authorized Stage 3.1 fresh exploratory range 8001..8499!")


# ---------------------------------------------------------------------------
# Investigation A: HC0/HC1/HC2/HC3/Cluster vs Source-Only WLS Sandwich (90 pairs)
# ---------------------------------------------------------------------------

def _worker_inv_a(args: Tuple[int, List[int]]) -> Dict[str, Any]:
    s_src, tgt_seeds = args
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, s_src * 100 + 1)
    ag = CaspianOpsAgent(seed=s_src, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    env_c2 = CORE_CONDITIONS["C2_repr_only"][0]

    methods = ("19g_iid", "wls_sandwich", "wls_hc0", "wls_hc1", "wls_hc2", "wls_hc3", "wls_cluster", "chol_woodbury_marg")
    rows = []
    for N_bud in (40, 80, 120):
        for s_tgt in tgt_seeds:
            lt = env_c2.collect_telemetry_log(N_bud, s_tgt * 100 + 20)
            Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
            Q_true, c_true = _compute_true_c2_offset(src_wm, eid, env_c2, lt)
            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2,
                convergence_stopping=True, propagate_uncertainty=True, X_obs=lt["X_next"],
                constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
            )
            dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final)
            dc_box = ((em.c_final - c_true) @ dyn_f["U_box"]).reshape(-1)
            w = em.responsibilities[:, 0]
            sum_w = float(np.sum(w))
            n_kish = float((sum_w ** 2) / max(float(np.sum(w ** 2)), 1e-12))

            m_stats = {}
            for m in methods:
                sh = estimate_shared_source_alignment_uncertainty(
                    dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, True,
                    weights=w, method=m, X_obs=lt["X_next"], Z_next=Z_n, cluster_size=20,
                )
                tr_al = float(np.trace(sh.sigma_joint_aleatoric)) if np.all(np.isfinite(sh.sigma_joint_aleatoric)) else 0.0
                tr_sh = float(np.trace(sh.sigma_joint_shared_src)) if np.all(np.isfinite(sh.sigma_joint_shared_src)) else 0.0
                m_stats[m] = {
                    "sig_pos": [round(float(v), 6) for v in sh.alignment_report.sigma_pos_box_diag],
                    "psd": bool(sh.psd_valid),
                    "shared_frac": round(tr_sh / max(tr_al + tr_sh, 1e-12), 4),
                }
            rows.append({
                "s_src": s_src, "s_tgt": s_tgt, "N": N_bud,
                "sum_w": round(sum_w, 3), "n_kish": round(n_kish, 3),
                "dc_box": [round(float(v), 6) for v in dc_box],
                "methods": m_stats,
            })
    return {"s_src": s_src, "rows": rows}


def run_investigation_a() -> Dict[str, Any]:
    src_seeds = list(range(8001, 8016))  # 15 fresh source clusters
    tgt_seeds = list(range(8051, 8057))  # 6 fresh targets -> 90 nested pairs
    assert_s31_seeds(src_seeds + tgt_seeds)
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(_worker_inv_a, [(s, tgt_seeds) for s in src_seeds]))
    all_rows = [row for r in res for row in r["rows"]]

    methods = ("19g_iid", "wls_sandwich", "wls_hc0", "wls_hc1", "wls_hc2", "wls_hc3", "wls_cluster", "chol_woodbury_marg")
    rng = np.random.default_rng(8099)
    n_src = len(src_seeds)
    boot_idx = rng.integers(0, n_src, size=(1500, n_src))

    by_N: Dict[str, Any] = {}
    for N_bud in (40, 80, 120):
        sub = [r for r in all_rows if r["N"] == N_bud]
        src_groups = {s: [r for r in sub if r["s_src"] == s] for s in src_seeds}
        src_dc = [np.array([r["dc_box"] for r in src_groups[s]], dtype=float) for s in src_seeds]
        by_N[f"N_{N_bud}"] = {
            "effective_sample_diagnostics": {
                "mean_sum_w": round(float(np.mean([r["sum_w"] for r in sub])), 3),
                "mean_n_kish": round(float(np.mean([r["n_kish"] for r in sub])), 3),
                "mean_hc1_var_mult": round(float(np.mean([r["sum_w"] / max(r["sum_w"] - 10.0, 1.0) for r in sub])), 4),
                "mean_abs_bias_dc": round(float(np.mean(np.abs(np.mean(np.concatenate(src_dc, axis=0), axis=0)))), 5),
            }
        }
        for m in methods:
            src_sg = [np.array([r["methods"][m]["sig_pos"] for r in src_groups[s]], dtype=float) for s in src_seeds]
            dc_all = np.concatenate(src_dc, axis=0).reshape(-1)
            sg_all = np.concatenate(src_sg, axis=0).reshape(-1)
            emp_rmse = math.sqrt(float(np.mean(dc_all ** 2)))
            pred_rms = math.sqrt(float(np.mean(sg_all ** 2)))
            z_all = np.abs(dc_all) / sg_all
            b_ratios, b_covs = [], []
            for bi in boot_idx:
                b_dc = np.concatenate([src_dc[i] for i in bi], axis=0).reshape(-1)
                b_sg = np.concatenate([src_sg[i] for i in bi], axis=0).reshape(-1)
                b_ratios.append(math.sqrt(float(np.mean(b_dc ** 2))) / max(math.sqrt(float(np.mean(b_sg ** 2))), 1e-12))
                b_covs.append(float(np.mean(np.abs(b_dc) / b_sg <= 1.96)))
            by_N[f"N_{N_bud}"][m] = {
                "n_pairs": len(sub), "n_clusters": n_src,
                "emp_rmse": round(emp_rmse, 5), "pred_rms": round(pred_rms, 5),
                "ratio": round(emp_rmse / max(pred_rms, 1e-12), 4),
                "ratio_cluster_ci95": [round(float(np.percentile(b_ratios, 2.5)), 4), round(float(np.percentile(b_ratios, 97.5)), 4)],
                "cov_95": round(float(np.mean(z_all <= 1.96)), 4),
                "cov_95_cluster_ci95": [round(float(np.percentile(b_covs, 2.5)), 4), round(float(np.percentile(b_covs, 97.5)), 4)],
                "mean_shared_var_frac": round(float(np.mean([r["methods"][m]["shared_frac"] for r in sub])), 4),
                "psd_all_valid": bool(all(r["methods"][m]["psd"] for r in sub)),
            }
    return {"summary_by_N": by_N, "n_raw_rows": len(all_rows)}


# ---------------------------------------------------------------------------
# Investigations B, C, D Worker
# ---------------------------------------------------------------------------

def _worker_bcd_seed(args: Tuple[int, bool, bool]) -> Dict[str, Any]:
    seed, run_all_budgets, run_utility = args
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(src_wm.encode(la["X_t"], eid=eid), la["A_t"], src_wm.encode(la["X_next"], eid=eid), src_dyn)

    conds: Dict[str, Any] = dict(CORE_CONDITIONS)
    conds["C_exp_205"] = (CLUSTER_C_EXP_205, 120, 10200, (0, 0, 0, 1), "ADAPT", True)
    conds["C2_exp_205"] = (CLUSTER_C2_EXP_205, 130, 10300, (1, 0, 0, 1), "ADAPT", True)

    eng_19g = TransferDecisionEngine(
        decoupled_tr_adapt=True, identity_first_align=True, use_probabilistic_diagnostics=True,
        prob_iterative_em=True, prob_propagate_uncertainty=True, prob_em_max_iters=2,
        prob_em_conv_stop=True, prob_constraint_mode="combined", prob_dirichlet_alpha=1.02,
    )

    budgets = (40, 80, 120) if run_all_budgets else (40, 120)
    records = []
    utility = {}
    for N_bud in budgets:
        for cname, (env, s_off, ep_mult, true_sig, exp_dec, exp_acc) in conds.items():
            if (not run_all_budgets) and cname in ("C7_non_isomorphic", "C7b_reconstruct"):
                continue
            lt = env.collect_telemetry_log(N_bud, seed * 100 + s_off)
            Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2,
                convergence_stopping=True, propagate_uncertainty=True, X_obs=lt["X_next"],
                constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
            )
            dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final) if repr_s else engram_to_dyn_dict(src_dyn)
            sh_sand = estimate_shared_source_alignment_uncertainty(dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s, weights=em.responsibilities[:, 0], method="wls_sandwich", X_obs=lt["X_next"])
            c_compat, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], sh_sand, enable_support_guard=True, adaptive_misspec_guard=True)

            # Compare D2_sand (source-only wls_sandwich + geo_hessian) vs D1_hc1 (wls_hc1 + geo_hessian)
            b_sand = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_compat, box_unc, expansion_mode="geo_hessian")
            sh_hc1 = estimate_shared_source_alignment_uncertainty(dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s, weights=em.responsibilities[:, 0], method="wls_hc1", X_obs=lt["X_next"], Z_next=Z_n) if c_compat.compatible else sh_sand
            c_hc1 = type(c_compat)(**{**vars(c_compat), "alignment_uncertainty": sh_hc1.alignment_report})
            b_hc1 = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_hc1, box_unc, expansion_mode="geo_hessian")

            records.append({
                "seed": seed, "N": N_bud, "condition": cname, "true_bnd": bool(true_sig[3]), "repr_shift": bool(repr_s),
                "19g_status": em.constraint_report.decision, "19g_z": round(float(em.constraint_report.max_z_stat), 4),
                "sand_status": b_sand.decision, "sand_z": round(float(b_sand.max_z_stat), 4),
                "hc1_status": b_hc1.decision, "hc1_z": round(float(b_hc1.max_z_stat), 4),
                "compat": bool(c_compat.compatible),
            })

            if run_utility and N_bud == 40 and cname in CORE_CONDITIONS:
                eval_seed = seed * 100 + ep_mult
                wm_scr = CaspianWorldModel(in_dim=src_wm.in_dim, n_latent=src_wm.n_latent, n_actions=src_wm.n_actions, seed=seed, boundary_aware=True, basis_sync=True, transfer_mode="full_reconstruction")
                eid_scr = wm_scr.observe_transitions(lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
                sc_scr = float(_eval_wm_episodes(wm_scr, eid_scr, env, seed_base=eval_seed)[0]["mean_score"])
                wm_0, eid_0, rep_0 = eng_19g.diagnose_and_execute(src_wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
                sc_0 = float(_eval_wm_episodes(wm_0, eid_0, env, seed_base=eval_seed)[0]["mean_score"])

                def _exec_cand(b_dec: str) -> Tuple[float, bool]:
                    if (not c_compat.compatible) and rep_0.transfer_accepted:
                        return sc_scr, False
                    if rep_0.decision == "RECONSTRUCT" and c_compat.compatible and (not repr_s):
                        wm_c = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)
                        eid_c = eng_19g._fit_adapted_model(wm_c, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"], repr_s, rep_0.diagnosis["dyn_shift"], rep_0.diagnosis["rew_shift"], (b_dec == "CHANGED"), True)
                        return float(_eval_wm_episodes(wm_c, eid_c, env, seed_base=eval_seed)[0]["mean_score"]), True
                    return sc_0, bool(rep_0.transfer_accepted)

                sc_hc1, acc_hc1 = _exec_cand(b_hc1.decision)
                sc_sand, acc_sand = _exec_cand(b_sand.decision)
                utility[cname] = {
                    "scratch": round(sc_scr, 3), "D0_19g": round(sc_0, 3), "D1_hc1": round(sc_hc1, 3), "D2_sand": round(sc_sand, 3),
                    "D0_acc": bool(rep_0.transfer_accepted), "D1_acc": acc_hc1, "D2_acc": acc_sand, "expected_acc": bool(exp_acc),
                }
    return {"seed": seed, "records": records, "utility": utility}


def _worker_safety_stress(args: Tuple[int, str]) -> Dict[str, Any]:
    seed, cname = args
    env, s_off, *_ = CORE_CONDITIONS[cname]
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm, src_dyn = ag.world_model, ag.world_model.dynamics[eid]
    eng_19g = TransferDecisionEngine(
        decoupled_tr_adapt=True, identity_first_align=True, use_probabilistic_diagnostics=True,
        prob_iterative_em=True, prob_propagate_uncertainty=True, prob_em_max_iters=2,
        prob_em_conv_stop=True, prob_constraint_mode="combined", prob_dirichlet_alpha=1.02,
    )
    out = {}
    for N_bud in (40, 120):
        lt = env.collect_telemetry_log(N_bud, seed * 100 + s_off)
        Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
        em = run_iterative_probabilistic_inference(src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2, convergence_stopping=True, propagate_uncertainty=True, X_obs=lt["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02)
        dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final) if repr_s else engram_to_dyn_dict(src_dyn)
        sh_sand = estimate_shared_source_alignment_uncertainty(dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s, weights=em.responsibilities[:, 0], method="wls_sandwich", X_obs=lt["X_next"])
        c_compat, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], sh_sand, enable_support_guard=True, adaptive_misspec_guard=True)
        _, _, rep_0 = eng_19g.diagnose_and_execute(src_wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
        d2_acc = bool(rep_0.transfer_accepted and c_compat.compatible) or bool((rep_0.decision == "RECONSTRUCT") and c_compat.compatible and (not repr_s))
        out[f"N_{N_bud}"] = {"D0_acc": bool(rep_0.transfer_accepted), "D2_acc": d2_acc, "compat": bool(c_compat.compatible)}
    return {"seed": seed, "condition": cname, "res": out}


def run_investigations_bcd() -> Dict[str, Any]:
    b_seeds = list(range(8101, 8151))       # 50 seeds for Inv B (8101..8140 also Inv D utility)
    c_fit_seeds = list(range(8201, 8241))   # 40 strict fit seeds
    c_val_seeds = list(range(8251, 8276))   # 25 strict validation seeds
    c_test_seeds = list(range(8301, 8341))  # 40 strict test seeds
    safe_c7 = list(range(8401, 8431))       # 30 independent C7
    safe_c7b = list(range(8431, 8461))      # 30 independent C7b
    assert_s31_seeds(b_seeds + c_fit_seeds + c_val_seeds + c_test_seeds + safe_c7 + safe_c7b)

    jobs = (
        [(s, True, s <= 8140) for s in b_seeds]
        + [(s, False, False) for s in c_fit_seeds + c_val_seeds + c_test_seeds]
    )
    with ProcessPoolExecutor(max_workers=4) as ex:
        all_res = list(ex.map(_worker_bcd_seed, jobs))
        safe_res = list(ex.map(_worker_safety_stress, [(s, "C7_non_isomorphic") for s in safe_c7] + [(s, "C7b_reconstruct") for s in safe_c7b]))

    by_seed = {r["seed"]: r for r in all_res}
    b_recs = [row for s in b_seeds for row in by_seed[s]["records"]]

    # --- Investigation B: Individual C1..C4, C5, C2_exp_205, C7, C7b + Exact Power Curves ---
    inv_b_rates: Dict[str, Any] = {}
    for N_bud in (40, 80, 120):
        inv_b_rates[f"N_{N_bud}"] = {}
        for cname in ("C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only", "C5_bnd_only", "C6_combined", "C_exp_205", "C2_exp_205", "C7_non_isomorphic", "C7b_reconstruct"):
            sub = [r for r in b_recs if r["N"] == N_bud and r["condition"] == cname]
            n = len(sub)
            k0 = sum(int(r["19g_status"] == "CHANGED") for r in sub)
            ks = sum(int(r["sand_status"] == "CHANGED") for r in sub)
            kh = sum(int(r["hc1_status"] == "CHANGED") for r in sub)
            inv_b_rates[f"N_{N_bud}"][cname] = {
                "n": n, "19g": round(k0 / n, 4), "D2_sand": round(ks / n, 4), "D2_sand_ci95": list(wilson_ci(ks, n)),
                "D1_hc1": round(kh / n, 4), "D1_hc1_ci95": list(wilson_ci(kh, n)),
            }
    # Analytical H3 power table (exact binomial power to observe >= k_crit discordant seeds for 2^-k < alpha)
    power_table = {}
    for p0_per_cond in (0.025, 0.04, 0.06):
        p_disc_seed = 1.0 - (1.0 - p0_per_cond) ** 4  # prob >= 1 FP among 4 unchanged conditions per seed
        power_table[f"p0_{p0_per_cond}"] = {
            f"n_{n_s}": {
                "power_alpha_005_k_ge_5": round(float(1.0 - binom.cdf(4, n_s, p_disc_seed)), 4),
                "power_holm_00083_k_ge_7": round(float(1.0 - binom.cdf(6, n_s, p_disc_seed)), 4),
            } for n_s in (30, 50, 75, 100, 150)
        }

    # --- Investigation C: Strict 3-way split (Fit 40 / Val 25 / Test 40) across 5 Base-Rate Shifts ---
    fit_recs = [r for s in c_fit_seeds for r in by_seed[s]["records"] if r["sand_status"] != "INSUFFICIENT_EVIDENCE"]
    val_recs = [r for s in c_val_seeds for r in by_seed[s]["records"] if r["sand_status"] != "INSUFFICIENT_EVIDENCE"]
    test_recs = [r for s in c_test_seeds for r in by_seed[s]["records"] if r["N"] == 40]

    platt_sand = PriorOddsPlattCalibrator().fit(
        np.array([r["sand_z"] for r in fit_recs], dtype=float),
        np.array([r["N"] for r in fit_recs], dtype=float),
        np.array([int(r["true_bnd"]) for r in fit_recs], dtype=int),
    )

    def _eval_cal(rows_in: List[Dict[str, Any]], stat_k: str, p_fn, seed_b: int) -> Dict[str, Any]:
        cov_r = [r for r in rows_in if r[stat_k] != "INSUFFICIENT_EVIDENCE"]
        y = np.array([int(r["true_bnd"]) for r in cov_r], dtype=int)
        p = np.array([float(p_fn(r)) for r in cov_r], dtype=float)
        pred = (p >= 0.5).astype(int)
        tp = int(np.sum((pred == 1) & (y == 1))); fp = int(np.sum((pred == 1) & (y == 0))); fn = int(np.sum((pred == 0) & (y == 1)))
        bm = brier_murphy_decomposition(p, y)
        ec = compute_debiased_ece_and_ci(p, y, seed=seed_b)
        si = compute_calibration_slope_intercept(p, y)
        return {
            "n_cov": len(cov_r), "coverage": round(len(cov_r) / max(len(rows_in), 1), 4),
            "selective_risk": round(float(np.mean(pred != y)), 4),
            "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(tp + fn, 1), 4),
            "brier": round(bm["brier"], 4), "log_loss": round(compute_log_loss(p, y), 4),
            "ece": round(ec["ece"], 4), "ece_ci95": [round(ec["ece_ci95"][0], 4), round(ec["ece_ci95"][1], 4)],
            "cal_intercept": si["cal_intercept"], "cal_slope": si["cal_slope"],
        }

    val_check = _eval_cal(val_recs, "sand_status", lambda r: platt_sand.predict_proba(np.array([r["sand_z"]]), np.array([r["N"]]))[0], 8299)
    pos_pool = [r for r in test_recs if r["true_bnd"]]
    neg_pool = [r for r in test_recs if not r["true_bnd"]]
    rng_c = np.random.default_rng(8399)
    base_rate_results: Dict[str, Any] = {}
    for pi_tgt in (0.15, 0.30, 0.50, 0.70, 0.85):
        n_tot = 200
        n_pos = int(round(n_tot * pi_tgt))
        n_neg = n_tot - n_pos
        samp = [pos_pool[i] for i in rng_c.integers(0, len(pos_pool), size=n_pos)] + [neg_pool[i] for i in rng_c.integers(0, len(neg_pool), size=n_neg)]
        base_rate_results[f"pi_{pi_tgt:.2f}"] = {
            "C0_19g": _eval_cal(samp, "19g_status", lambda r: _prob_from_z(r["19g_z"], r["19g_status"]), 8350 + n_pos),
            "C2a_unadj": _eval_cal(samp, "sand_status", lambda r: platt_sand.predict_proba(np.array([r["sand_z"]]), np.array([r["N"]]))[0], 8360 + n_pos),
            "C2a_prior_adj": _eval_cal(samp, "sand_status", lambda r: platt_sand.predict_proba(np.array([r["sand_z"]]), np.array([r["N"]]), deploy_prior=pi_tgt)[0], 8370 + n_pos),
        }

    # --- Investigation D: Integrated Decision Safety (40 utility seeds + 60 independent C7/C7b seeds) ---
    d_seeds = list(range(8101, 8141))
    conds_core = list(CORE_CONDITIONS.keys())
    per_cond_d = {}
    m_scr, m_d0, m_d1, m_d2 = [], [], [], []
    fp0 = fp1 = fp2 = fn0 = fn1 = fn2 = nt0 = nt1 = nt2 = 0
    for c in conds_core:
        s_scr = np.array([by_seed[s]["utility"][c]["scratch"] for s in d_seeds])
        s_0 = np.array([by_seed[s]["utility"][c]["D0_19g"] for s in d_seeds])
        s_1 = np.array([by_seed[s]["utility"][c]["D1_hc1"] for s in d_seeds])
        s_2 = np.array([by_seed[s]["utility"][c]["D2_sand"] for s in d_seeds])
        m_scr.append(s_scr); m_d0.append(s_0); m_d1.append(s_1); m_d2.append(s_2)
        exp_a = by_seed[d_seeds[0]]["utility"][c]["expected_acc"]
        for s in d_seeds:
            row = by_seed[s]["utility"][c]
            if not exp_a:
                fp0 += int(row["D0_acc"]); fp1 += int(row["D1_acc"]); fp2 += int(row["D2_acc"])
            else:
                fn0 += int(not row["D0_acc"]); fn1 += int(not row["D1_acc"]); fn2 += int(not row["D2_acc"])
            nt0 += int(row["D0_acc"] and row["D0_19g"] < row["scratch"] - 5.0)
            nt1 += int(row["D1_acc"] and row["D1_hc1"] < row["scratch"] - 5.0)
            nt2 += int(row["D2_acc"] and row["D2_sand"] < row["scratch"] - 5.0)
        per_cond_d[c] = {
            "scratch": round(float(np.mean(s_scr)), 3),
            "D0_19g": round(float(np.mean(s_0)), 3),
            "D1_hc1": round(float(np.mean(s_1)), 3),
            "D2_sand": round(float(np.mean(s_2)), 3),
            "D2_minus_D0": round(float(np.mean(s_2 - s_0)), 3),
        }
    sd0 = np.mean(np.stack(m_d0, axis=1), axis=1)
    sd1 = np.mean(np.stack(m_d1, axis=1), axis=1)
    sd2 = np.mean(np.stack(m_d2, axis=1), axis=1)
    sscr = np.mean(np.stack(m_scr, axis=1), axis=1)

    safe_summary = {}
    for N_bud in (40, 120):
        nk = f"N_{N_bud}"
        k0 = sum(int(r["res"][nk]["D0_acc"]) for r in safe_res)
        k2 = sum(int(r["res"][nk]["D2_acc"]) for r in safe_res)
        kc = sum(int(r["res"][nk]["compat"]) for r in safe_res)
        safe_summary[nk] = {
            "n_independent": len(safe_res),
            "D0_19g_false_accept_k": k0,
            "D2_sand_false_accept_k": k2,
            "D2_sand_cp95_1sided_upper": round(clopper_pearson_upper(k2, len(safe_res), 0.05), 4),
            "standalone_compat_k": kc,
        }

    return {
        "investigation_b": {"rates_by_N_n50": inv_b_rates, "h3_analytical_power_table": power_table},
        "investigation_c": {"platt_pi_cal": round(float(platt_sand.pi_cal), 4), "val_split_check": val_check, "base_rate_shift_test": base_rate_results},
        "investigation_d": {
            "utility_n40": {
                "scratch": round(float(np.mean(sscr)), 3), "D0_19g": round(float(np.mean(sd0)), 3),
                "D1_hc1": round(float(np.mean(sd1)), 3), "D2_sand": round(float(np.mean(sd2)), 3),
                "cvar20_D0": round(float(compute_cvar(sd0, 0.2)), 3),
                "cvar20_D1": round(float(compute_cvar(sd1, 0.2)), 3),
                "cvar20_D2": round(float(compute_cvar(sd2, 0.2)), 3),
                "fp_transfer_D0_D1_D2": [fp0, fp1, fp2],
                "fn_transfer_rate_D0_D1_D2": [round(fn0 / (6 * len(d_seeds)), 4), round(fn1 / (6 * len(d_seeds)), 4), round(fn2 / (6 * len(d_seeds)), 4)],
                "neg_transfer_freq_D0_D1_D2": [round(nt0 / (8 * len(d_seeds)), 4), round(nt1 / (8 * len(d_seeds)), 4), round(nt2 / (8 * len(d_seeds)), 4)],
            },
            "per_condition": per_cond_d,
            "independent_60seed_c7_c7b_safety": safe_summary,
        },
    }


def main() -> None:
    t0 = time.time()
    print("[Phase 19H Stage 3.1] Running AST Semantic Firewall audit...")
    ast_res = ast_leakage_audit_phase19()
    assert ast_res["passed"], f"AST violation: {ast_res['violations']}"
    print(f"  AST PASS ({len(ast_res['files_scanned'])} files, 0 violations).")

    print("[Phase 19H Stage 3.1] Running Investigation A (HC0/HC1/HC2/HC3/Cluster vs WLS Sandwich, 90 fresh pairs)...")
    inv_a = run_investigation_a()
    print("  Inv A N=40 ratios:", {m: inv_a["summary_by_N"]["N_40"][m]["ratio"] for m in ("19g_iid", "wls_sandwich", "wls_hc0", "wls_hc1", "wls_hc2", "wls_hc3")})
    print("  Inv A N=120 ratios:", {m: inv_a["summary_by_N"]["N_120"][m]["ratio"] for m in ("19g_iid", "wls_sandwich", "wls_hc0", "wls_hc1", "wls_hc2", "wls_hc3")})

    print("[Phase 19H Stage 3.1] Running Investigations B, C, D (fresh seeds 8101..8460)...")
    bcd = run_investigations_bcd()

    out = {
        "phase": "19H_stage3_1_exploratory_statistical_resolution",
        "status": "EXPLORATORY_ONLY_STAGE3_VERDICTS_UNCHANGED",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "candidate_module_sha256": hashlib.sha256(Path("models/uncertainty_adequacy.py").read_bytes()).hexdigest(),
        "elapsed_s": round(time.time() - t0, 2),
        "seeds_used": {
            "s31_inv_a": "8001..8015 x 8051..8056 (90 pairs)",
            "s31_inv_b_d": "8101..8150 (50 seeds)",
            "s31_inv_c_fit": "8201..8240 (40 seeds)",
            "s31_inv_c_val": "8251..8275 (25 seeds)",
            "s31_inv_c_test": "8301..8340 (40 seeds)",
            "s31_inv_d_safe": "8401..8460 (60 seeds)",
            "confirmatory_seeds_reused": 0,
        },
        "ast_semantic_firewall": ast_res,
        "investigation_a": inv_a,
        "investigation_b": bcd["investigation_b"],
        "investigation_c": bcd["investigation_c"],
        "investigation_d": bcd["investigation_d"],
    }
    out_path = Path("logs/phase19h/p19h_stage3_1_exploratory_results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Phase 19H Stage 3.1] DONE in {out['elapsed_s']}s. Saved {out_path}.")


if __name__ == "__main__":
    main()
