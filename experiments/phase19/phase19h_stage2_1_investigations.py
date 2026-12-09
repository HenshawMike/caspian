"""Phase 19H Stage 2.1 — Targeted Exploratory Resolution Investigations A through E
(experiments/phase19h_stage2_1_investigations.py).

STRICTLY EXPLORATORY. Uses ONLY newly verified unused exploratory seed blocks:
  - s21_unit:       7501..7520
  - s21_inv_a_src:  7601..7612  (12 fresh sources)
  - s21_inv_a_tgt:  7651..7656  (6 fresh targets -> 72 pairs)
  - s21_eval_src:   7701..7725  (25 fresh evaluation seeds)
  - s21_calib_fit:  7801..7825  (25 fresh disjoint calibration-fit seeds)
  - s21_c7_stress:  7901..7940  (40 fresh C7/C7b safety stress seeds)

Plus read-only forensic reconstruction of Stage 2 exploratory seed 7205 (Inv B).
Hard runtime guard forbids ANY access to locked confirmatory seeds or spent 19G seeds.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.linalg import cho_solve

from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19b_experiments import compute_cvar
from experiments.phase19d_experiments import (
    CLUSTER_C5_BND_ONLY,
    CORE_CONDITIONS,
    _eval_wm_episodes,
)
from experiments.phase19g_stage_d import _align_target_latents, _prob_from_z
from experiments.phase19h_investigations import (
    CLUSTER_C2_EXP_205,
    CLUSTER_C_EXP_205,
    _compute_true_c2_offset,
)
from models.probabilistic_diagnostics import (
    compute_predictive_covariance,
    engram_to_dyn_dict,
    run_iterative_probabilistic_inference,
    validate_and_symmetrize_cov,
)
from models.transfer_decision import TransferDecisionEngine
from models.uncertainty_adequacy import (
    BetaCalibrator,
    MondrianConformalBoundaryDetector,
    PriorOddsPlattCalibrator,
    brier_murphy_decomposition,
    classify_five_categories,
    compare_constraints_adequacy,
    compute_debiased_ece_and_ci,
    compute_log_loss,
    estimate_box_orientation_uncertainty,
    estimate_shared_source_alignment_uncertainty,
    evaluate_clip_aware_compatibility,
)
from models.world_model import CaspianWorldModel
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL, OperationalClusterEnv

ALLOWED_S21_SEEDS = (
    set(range(7501, 7521))
    | set(range(7601, 7613))
    | set(range(7651, 7657))
    | set(range(7701, 7726))
    | set(range(7801, 7826))
    | set(range(7901, 7941))
)

FORBIDDEN_SEEDS = (
    set(range(451, 471))
    | set(range(501, 531))
    | set(range(1101, 1151))
    | set(range(1201, 1261))
    | set(range(1401, 1951))
)

CLUSTER_C5_HEAVY_CLIP = OperationalClusterEnv(
    name="C5_heavy_clip_085",
    telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
    telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
    A_dyn=CLUSTER_A_NOMINAL.A_dyn,
    B_act=CLUSTER_A_NOMINAL.B_act,
    sla_fn=CLUSTER_A_NOMINAL.sla_fn,
    action_costs=CLUSTER_A_NOMINAL.action_costs,
    state_bound=0.85,
)


def assert_s21_seeds(seeds: List[int]) -> None:
    for s in seeds:
        if s in FORBIDDEN_SEEDS or s not in ALLOWED_S21_SEEDS:
            raise PermissionError(f"Seed {s} is outside authorized Stage 2.1 exploratory allocations!")


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def bootstrap_ci(vals: np.ndarray, fn, n_boot: int = 400, seed: int = 7519) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    if n < 2:
        v = float(fn(arr))
        return round(v, 4), round(v, 4)
    boots = [float(fn(arr[rng.integers(0, n, size=n)])) for _ in range(n_boot)]
    return round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)


# ---------------------------------------------------------------------------
# Investigation A: Empirical Huber-White HC0/HC1/Cluster Sandwich (72 fresh pairs)
# ---------------------------------------------------------------------------

def _worker_inv_a(args: Tuple[int, List[int]]) -> Dict[str, Any]:
    s_src, tgt_seeds = args
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, s_src * 100 + 1)
    ag = CaspianOpsAgent(seed=s_src, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    env_c2 = CORE_CONDITIONS["C2_repr_only"][0]

    rows = []
    for N_bud in (40, 80, 120):
        for s_tgt in tgt_seeds:
            lt = env_c2.collect_telemetry_log(N_bud, s_tgt * 100 + 20)
            Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
            Q_true, c_true = _compute_true_c2_offset(src_wm, eid, env_c2, lt)
            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0,
                repr_shift=repr_s, max_iters=2, convergence_stopping=True,
                propagate_uncertainty=True, X_obs=lt["X_next"],
                constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
            )
            dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final)
            dc_box = ((em.c_final - c_true) @ dyn_f["U_box"]).reshape(-1)
            w_int = em.responsibilities[:, 0]

            # Residual dispersion & lag-1 autocorrelation diagnostic
            theta_t = dyn_f["theta_trans"]
            sig_cov = dyn_f["sigma_cov_trans"]
            norm_sq, resid_norms = [], []
            for i in range(N_bud):
                a_i = int(lt["A_t"][i])
                r_i = (Z_n[i] - Z_t[i]) - (Z_t[i] @ theta_t[a_i, 1:, :] + theta_t[a_i, 0, :])
                resid_norms.append(float(np.linalg.norm(r_i)))
                if w_int[i] > 0.5:
                    vr_e = validate_and_symmetrize_cov(sig_cov[a_i])
                    if vr_e.valid and vr_e.cho is not None:
                        norm_sq.append(float(r_i @ cho_solve(vr_e.cho, r_i, check_finite=False)) / 4.0)
            rn = np.asarray(resid_norms)
            lag1 = float(np.corrcoef(rn[:-1], rn[1:])[0, 1]) if np.std(rn[:-1]) > 0 and np.std(rn[1:]) > 0 else 0.0

            m_stats = {}
            for meth in ("19g_iid", "wls_sandwich", "chol_woodbury_marg", "wls_hc0", "wls_hc1", "wls_cluster"):
                sh = estimate_shared_source_alignment_uncertainty(
                    dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, True,
                    weights=w_int, method=meth, X_obs=lt["X_next"], Z_next=Z_n, cluster_size=20,
                )
                m_stats[meth] = {
                    "sig_pos": [round(float(v), 6) for v in sh.alignment_report.sigma_pos_box_diag],
                    "psd": sh.psd_valid,
                }
            sh_unw = estimate_shared_source_alignment_uncertainty(
                dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, True,
                weights=None, method="wls_hc1", X_obs=lt["X_next"], Z_next=Z_n,
            )
            m_stats["wls_hc1_unweighted"] = {
                "sig_pos": [round(float(v), 6) for v in sh_unw.alignment_report.sigma_pos_box_diag],
                "psd": sh_unw.psd_valid,
            }
            rows.append({
                "s_src": s_src, "s_tgt": s_tgt, "N": N_bud,
                "dc_box": [round(float(v), 6) for v in dc_box],
                "emp_resid_rms_ratio": round(math.sqrt(float(np.mean(norm_sq))) if norm_sq else 1.0, 4),
                "resid_lag1_corr": round(lag1, 4),
                "methods": m_stats,
            })
    return {"s_src": s_src, "rows": rows}


def run_investigation_a() -> Dict[str, Any]:
    src_seeds = list(range(7601, 7613))  # 12 fresh sources
    tgt_seeds = list(range(7651, 7657))  # 6 fresh targets -> 72 pairs
    assert_s21_seeds(src_seeds + tgt_seeds)
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(_worker_inv_a, [(s, tgt_seeds) for s in src_seeds]))
    all_rows = [row for r in res for row in r["rows"]]

    methods = ("19g_iid", "wls_sandwich", "chol_woodbury_marg", "wls_hc0", "wls_hc1", "wls_cluster", "wls_hc1_unweighted")
    summary_by_N: Dict[str, Any] = {}
    for N_bud in (40, 80, 120):
        sub = [r for r in all_rows if r["N"] == N_bud]
        summary_by_N[f"N_{N_bud}"] = {}
        for m in methods:
            pair_dc = np.array([r["dc_box"] for r in sub], dtype=float)
            pair_sg = np.array([r["methods"][m]["sig_pos"] for r in sub], dtype=float)
            valid = np.all(np.isfinite(pair_sg) & (pair_sg > 0), axis=1)
            dc_v = pair_dc[valid].reshape(-1)
            sg_v = pair_sg[valid].reshape(-1)
            emp_rmse = math.sqrt(float(np.mean(dc_v ** 2)))
            pred_rms = math.sqrt(float(np.mean(sg_v ** 2)))
            z = np.abs(dc_v) / sg_v
            # Pair-level bootstrap CIs for ratio and cov95
            idx_arr = np.arange(int(np.sum(valid)))
            dc_p = pair_dc[valid]
            sg_p = pair_sg[valid]
            r_ci = bootstrap_ci(idx_arr, lambda ix: math.sqrt(float(np.mean(dc_p[ix.astype(int)] ** 2))) / max(math.sqrt(float(np.mean(sg_p[ix.astype(int)] ** 2))), 1e-12), seed=7511 + N_bud)
            c_ci = bootstrap_ci(idx_arr, lambda ix: float(np.mean(np.abs(dc_p[ix.astype(int)]) / sg_p[ix.astype(int)] <= 1.96)), seed=7512 + N_bud)
            summary_by_N[f"N_{N_bud}"][m] = {
                "n_pairs": int(np.sum(valid)),
                "emp_rmse": round(emp_rmse, 5),
                "pred_rms": round(pred_rms, 5),
                "ratio_emp_to_pred": round(emp_rmse / max(pred_rms, 1e-12), 4),
                "ratio_ci95": list(r_ci),
                "cov_68": round(float(np.mean(z <= 1.0)), 4),
                "cov_95": round(float(np.mean(z <= 1.96)), 4),
                "cov_95_ci95": list(c_ci),
                "cov_997": round(float(np.mean(z <= 3.0)), 4),
                "psd_all_valid": bool(all(r["methods"][m]["psd"] for r in sub)),
            }
        summary_by_N[f"N_{N_bud}"]["diagnostics"] = {
            "mean_emp_resid_rms_ratio": round(float(np.mean([r["emp_resid_rms_ratio"] for r in sub])), 4),
            "mean_resid_lag1_corr": round(float(np.mean([r["resid_lag1_corr"] for r in sub])), 4),
        }

    return {"summary_by_N": summary_by_N, "per_pair_count": len(all_rows)}


# ---------------------------------------------------------------------------
# Investigation B: Forensic Seed 7205 Reconstruction + 40-Seed C7 Safety Stress
# ---------------------------------------------------------------------------

def _forensic_seed_7205() -> Dict[str, Any]:
    """Read-only forensic reconstruction of Stage 2 exploratory failing seed 7205."""
    s = 7205
    env_c7, s_off, ep_mult, *_ = CORE_CONDITIONS["C7_non_isomorphic"]
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, s * 100 + 1)
    ag = CaspianOpsAgent(seed=s, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(src_wm.encode(la["X_t"], eid=eid), la["A_t"], src_wm.encode(la["X_next"], eid=eid), src_dyn)
    lt = env_c7.collect_telemetry_log(120, s * 100 + s_off)
    Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
    em = run_iterative_probabilistic_inference(
        src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2,
        convergence_stopping=True, propagate_uncertainty=True, X_obs=lt["X_next"],
        constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
    )
    dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final)
    sh = estimate_shared_source_alignment_uncertainty(dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s, weights=em.responsibilities[:, 0], method="wls_sandwich", X_obs=lt["X_next"])
    c_old, gof_old, _ = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], sh, enable_support_guard=False)
    c_new, gof_new, susp_new = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], sh, enable_support_guard=True)
    b_old = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_old, box_unc, expansion_mode="geo_hessian")
    b_new = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_new, box_unc, expansion_mode="geo_hessian")

    C_pred, _, _ = compute_predictive_covariance(dyn_f, Z_t, lt["A_t"])
    tr_pred = float(np.mean([np.trace(C_pred[i]) for i in range(120)]))
    tr_eps = float(np.mean([np.trace(dyn_f["sigma_cov_trans"][int(a)]) for a in lt["A_t"]]))
    z_box = ((Z_t - em.c_final.reshape(1, -1)) @ em.Q_final.T) @ src_dyn.U_box
    cen = 0.5 * (src_dyn.z_min + src_dyn.z_max)
    hw = np.maximum(0.5 * (src_dyn.z_max - src_dyn.z_min), 1e-6)
    rho_sup = float(np.median(np.max(np.abs(z_box - cen) / hw, axis=1)))
    d2_aleat = [
        float(((Z_n[i] - Z_t[i]) - (Z_t[i] @ dyn_f["theta_trans"][int(lt["A_t"][i]), 1:, :] + dyn_f["theta_trans"][int(lt["A_t"][i]), 0, :]))
              @ np.linalg.solve(dyn_f["sigma_cov_trans"][int(lt["A_t"][i])], (Z_n[i] - Z_t[i]) - (Z_t[i] @ dyn_f["theta_trans"][int(lt["A_t"][i]), 1:, :] + dyn_f["theta_trans"][int(lt["A_t"][i]), 0, :]))) / 4.0
        for i in range(120)
    ]
    eng_19g = TransferDecisionEngine(
        decoupled_tr_adapt=True, identity_first_align=True, use_probabilistic_diagnostics=True,
        prob_iterative_em=True, prob_propagate_uncertainty=True, prob_em_max_iters=2,
        prob_em_conv_stop=True, prob_constraint_mode="combined", prob_dirichlet_alpha=1.02,
    )
    wm_0, eid_0, rep_0 = eng_19g.diagnose_and_execute(src_wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
    wm_scr = CaspianWorldModel(in_dim=src_wm.in_dim, n_latent=src_wm.n_latent, n_actions=src_wm.n_actions, seed=s, boundary_aware=True, basis_sync=True, transfer_mode="full_reconstruction")
    eid_scr = wm_scr.observe_transitions(lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
    sc_0 = float(_eval_wm_episodes(wm_0, eid_0, env_c7, seed_base=s * 100 + ep_mult)[0]["mean_score"])
    sc_scr = float(_eval_wm_episodes(wm_scr, eid_scr, env_c7, seed_base=s * 100 + ep_mult)[0]["mean_score"])
    return {
        "seed": s, "condition": "C7_non_isomorphic", "N": 120,
        "c_final_norm": round(float(np.linalg.norm(em.c_final)), 4),
        "rho_sup_median_box_dist": round(rho_sup, 4),
        "rho_epi_tr_ratio": round(tr_pred / max(tr_eps, 1e-12), 4),
        "median_aleatoric_d2_per_dim": round(float(np.median(d2_aleat)), 4),
        "stage2_compat": c_old.compatible, "stage2_gof_d2": round(gof_old, 4), "stage2_geo_bnd": b_old.decision,
        "stage2_1_safeguard_d_compat": c_new.compatible, "stage2_1_reason": c_new.reason, "stage2_1_geo_bnd": b_new.decision,
        "eng19g_decision": rep_0.decision, "eng19g_transfer_accepted": rep_0.transfer_accepted,
        "counterfactual_eng19g_score": round(sc_0, 3), "counterfactual_scratch_score": round(sc_scr, 3),
    }


def _worker_c7_stress(seed: int) -> Dict[str, Any]:
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(src_wm.encode(la["X_t"], eid=eid), la["A_t"], src_wm.encode(la["X_next"], eid=eid), src_dyn)

    test_conds = {
        "C7_non_isomorphic": CORE_CONDITIONS["C7_non_isomorphic"][:2],
        "C7b_reconstruct": CORE_CONDITIONS["C7b_reconstruct"][:2],
        "C2_repr_only": CORE_CONDITIONS["C2_repr_only"][:2],
        "C2_exp_205": (CLUSTER_C2_EXP_205, 130),
    }
    rows = []
    for N_bud in (40, 80, 120):
        for cname, (env, s_off) in test_conds.items():
            lt = env.collect_telemetry_log(N_bud, seed * 100 + s_off)
            Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2,
                convergence_stopping=True, propagate_uncertainty=True, X_obs=lt["X_next"],
                constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
            )
            dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final) if repr_s else engram_to_dyn_dict(src_dyn)
            sh_sand = estimate_shared_source_alignment_uncertainty(dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s, weights=em.responsibilities[:, 0], method="wls_sandwich", X_obs=lt["X_next"])
            c_old, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], sh_sand, enable_support_guard=False)
            c_new, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], sh_sand, enable_support_guard=True)
            # Post-compatibility HC1 alignment for boundary test (Safeguard C preserved!)
            sh_bnd = estimate_shared_source_alignment_uncertainty(dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s, weights=em.responsibilities[:, 0], method="wls_hc1", X_obs=lt["X_next"], Z_next=Z_n) if c_new.compatible else sh_sand
            c_new_bnd = type(c_new)(**{**vars(c_new), "alignment_uncertainty": sh_bnd.alignment_report})
            b_old = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_old, box_unc, expansion_mode="geo_hessian")
            b_new = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_new_bnd, box_unc, expansion_mode="geo_hessian")
            rows.append({
                "seed": seed, "N": N_bud, "condition": cname,
                "19g_compat": em.compat_report.compatible, "19g_bnd": em.constraint_report.decision,
                "s2_compat": c_old.compatible, "s2_bnd": b_old.decision,
                "s21_compat": c_new.compatible, "s21_reason": c_new.reason, "s21_bnd": b_new.decision,
            })
    return {"seed": seed, "rows": rows}


def run_investigation_b() -> Dict[str, Any]:
    forensic = _forensic_seed_7205()
    stress_seeds = list(range(7901, 7941))  # 40 fresh independent seeds
    assert_s21_seeds(stress_seeds)
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(_worker_c7_stress, stress_seeds))
    all_rows = [row for r in res for row in r["rows"]]

    summary: Dict[str, Any] = {}
    for N_bud in (40, 80, 120):
        summary[f"N_{N_bud}"] = {}
        for cname in ("C7_non_isomorphic", "C7b_reconstruct", "C2_repr_only", "C2_exp_205"):
            sub = [r for r in all_rows if r["N"] == N_bud and r["condition"] == cname]
            n = len(sub)
            k_19g_c = sum(int(r["19g_compat"]) for r in sub)
            k_s2_c = sum(int(r["s2_compat"]) for r in sub)
            k_s21_c = sum(int(r["s21_compat"]) for r in sub)
            k_19g_b = sum(int(r["19g_bnd"] == "CHANGED") for r in sub)
            k_s2_b = sum(int(r["s2_bnd"] == "CHANGED") for r in sub)
            k_s21_b = sum(int(r["s21_bnd"] == "CHANGED") for r in sub)
            summary[f"N_{N_bud}"][cname] = {
                "n": n,
                "19g_compat_rate": round(k_19g_c / n, 4), "19g_bnd_changed": round(k_19g_b / n, 4),
                "s2_compat_rate": round(k_s2_c / n, 4), "s2_bnd_changed": round(k_s2_b / n, 4),
                "s21_compat_rate": round(k_s21_c / n, 4), "s21_compat_ci95": list(wilson_ci(k_s21_c, n)),
                "s21_bnd_changed": round(k_s21_b / n, 4), "s21_bnd_ci95": list(wilson_ci(k_s21_b, n)),
            }
    return {"forensic_seed_7205": forensic, "independent_40seed_stress": summary, "per_seed_rows": all_rows}


# ---------------------------------------------------------------------------
# Investigations C, D, E: Fresh 25-Seed Eval (7701..7725) + 25-Seed Calib (7801..7825)
# ---------------------------------------------------------------------------

def _worker_cde_seed(args: Tuple[int, bool]) -> Dict[str, Any]:
    seed, run_de = args
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(src_wm.encode(la["X_t"], eid=eid), la["A_t"], src_wm.encode(la["X_next"], eid=eid), src_dyn)

    eng_19g = TransferDecisionEngine(
        decoupled_tr_adapt=True, identity_first_align=True, use_probabilistic_diagnostics=True,
        prob_iterative_em=True, prob_propagate_uncertainty=True, prob_em_max_iters=2,
        prob_em_conv_stop=True, prob_constraint_mode="combined", prob_dirichlet_alpha=1.02,
    )

    records = []
    for N_bud in (40, 80, 120):
        for cname, (env, s_off, ep_mult, true_sig, exp_dec, exp_acc) in CORE_CONDITIONS.items():
            lt = env.collect_telemetry_log(N_bud, seed * 100 + s_off)
            Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2,
                convergence_stopping=True, propagate_uncertainty=True, X_obs=lt["X_next"],
                constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
            )
            dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final) if repr_s else engram_to_dyn_dict(src_dyn)
            sh_sand = estimate_shared_source_alignment_uncertainty(dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s, weights=em.responsibilities[:, 0], method="wls_sandwich", X_obs=lt["X_next"])
            c_s21, gof_s21, susp_s21 = evaluate_clip_aware_compatibility(
                src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], sh_sand,
                enable_support_guard=True, adaptive_misspec_guard=True,
            )
            sh_bnd = estimate_shared_source_alignment_uncertainty(
                dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s, weights=em.responsibilities[:, 0],
                method="wls_hc1", X_obs=lt["X_next"], Z_next=Z_n,
            ) if c_s21.compatible else sh_sand
            c_for_bnd = type(c_s21)(**{**vars(c_s21), "alignment_uncertainty": sh_bnd.alignment_report})
            b_s21 = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_for_bnd, box_unc, expansion_mode="geo_hessian")
            five_cat = classify_five_categories(c_for_bnd, b_s21, box_unc, gof_s21, susp_s21)

            records.append({
                "seed": seed, "N": N_bud, "condition": cname, "true_bnd": bool(true_sig[3]), "repr_shift": repr_s,
                "19g_status": em.constraint_report.decision, "19g_z": round(float(em.constraint_report.max_z_stat), 4),
                "19g_compat": em.compat_report.compatible,
                "s21_status": b_s21.decision, "s21_z": round(float(b_s21.max_z_stat), 4),
                "s21_compat": c_s21.compatible, "s21_cat": five_cat.primary_category,
                "s21_susp_ms": susp_s21,
            })

    # Investigation D: 7 controlled stress triggers + C5 forced-clipping rescue
    inv_d_rows = []
    inv_e_rows = {}
    if run_de:
        rng = np.random.default_rng(seed * 13 + 7)
        # 1. Clean C1 (N=80) -> expected COMPATIBLE_VERIFIED
        lt_c1 = CLUSTER_A_NOMINAL.collect_telemetry_log(80, seed * 100 + 10)
        Z1t, Z1n, Q1, c1, rs1 = _align_target_latents(src_wm, eid, lt_c1)
        em1 = run_iterative_probabilistic_inference(src_dyn, Z1t, lt_c1["A_t"], Z1n, Q1, c1, repr_shift=rs1, max_iters=2, propagate_uncertainty=True, X_obs=lt_c1["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02)
        sh1 = estimate_shared_source_alignment_uncertainty(engram_to_dyn_dict(src_dyn), Z1t, lt_c1["A_t"], em1.Q_final, em1.c_final, rs1, weights=em1.responsibilities[:, 0], method="wls_sandwich")
        cc1, g1, ms1 = evaluate_clip_aware_compatibility(src_dyn, Z1t, lt_c1["A_t"], Z1n, em1.Q_final, em1.c_final, rs1, em1.responsibilities[:, 0], sh1, enable_support_guard=True, adaptive_misspec_guard=True)
        b1 = compare_constraints_adequacy(src_dyn, Z1t, lt_c1["A_t"], Z1n, em1.Q_final, em1.c_final, cc1, box_unc, expansion_mode="geo_hessian")
        inv_d_rows.append({"trigger": "clean_C1", "expected": "COMPATIBLE_VERIFIED", "primary": classify_five_categories(cc1, b1, box_unc, g1, ms1).primary_category, "flagged": classify_five_categories(cc1, b1, box_unc, g1, ms1).categories_flagged})

        # 2. Shared-source high estimation error (N_src = 80 on C2, N=40) -> expected DYNAMICS_UNCERTAINTY
        la_lo = CLUSTER_A_NOMINAL.collect_telemetry_log(80, seed * 100 + 2)
        ag_lo = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
        eid_lo = ag_lo.ingest_operational_log(la_lo["X_t"], la_lo["A_t"], la_lo["X_next"], la_lo["dE"])
        dyn_lo = ag_lo.world_model.dynamics[eid_lo]
        bu_lo = estimate_box_orientation_uncertainty(ag_lo.world_model.encode(la_lo["X_t"], eid=eid_lo), la_lo["A_t"], ag_lo.world_model.encode(la_lo["X_next"], eid=eid_lo), dyn_lo)
        lt_c2 = CORE_CONDITIONS["C2_repr_only"][0].collect_telemetry_log(40, seed * 100 + 20)
        Z2t, Z2n, Q2, c2, rs2 = _align_target_latents(ag_lo.world_model, eid_lo, lt_c2)
        em2 = run_iterative_probabilistic_inference(dyn_lo, Z2t, lt_c2["A_t"], Z2n, Q2, c2, repr_shift=rs2, max_iters=2, propagate_uncertainty=True, X_obs=lt_c2["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02)
        df2 = CaspianWorldModel._transform_dynamics_candidate(dyn_lo, em2.Q_final, em2.c_final)
        sh2 = estimate_shared_source_alignment_uncertainty(df2, Z2t, lt_c2["A_t"], em2.Q_final, em2.c_final, rs2, weights=em2.responsibilities[:, 0], method="wls_sandwich", X_obs=lt_c2["X_next"])
        cc2, g2, ms2 = evaluate_clip_aware_compatibility(dyn_lo, Z2t, lt_c2["A_t"], Z2n, em2.Q_final, em2.c_final, rs2, em2.responsibilities[:, 0], sh2, enable_support_guard=True, adaptive_misspec_guard=True)
        b2 = compare_constraints_adequacy(dyn_lo, Z2t, lt_c2["A_t"], Z2n, em2.Q_final, em2.c_final, cc2, bu_lo, expansion_mode="geo_hessian")
        fc2 = classify_five_categories(cc2, b2, bu_lo, g2, ms2)
        inv_d_rows.append({"trigger": "shared_source_low_Nsrc80", "expected": "DYNAMICS_UNCERTAINTY", "primary": fc2.primary_category, "flagged": fc2.categories_flagged})

        # 3. Nonlinear quadratic transition misspecification (0.055 * z^2) -> expected SUSPECTED_MISSPECIFICATION
        Z1n_nl = Z1n + 0.055 * (Z1t ** 2) * rng.choice([-1.0, 1.0], size=Z1t.shape)
        cc3, g3, ms3 = evaluate_clip_aware_compatibility(src_dyn, Z1t, lt_c1["A_t"], Z1n_nl, em1.Q_final, em1.c_final, rs1, em1.responsibilities[:, 0], sh1, enable_support_guard=True, adaptive_misspec_guard=True)
        b3 = compare_constraints_adequacy(src_dyn, Z1t, lt_c1["A_t"], Z1n_nl, em1.Q_final, em1.c_final, cc3, box_unc, expansion_mode="geo_hessian")
        fc3 = classify_five_categories(cc3, b3, box_unc, g3, ms3)
        inv_d_rows.append({"trigger": "nonlinear_quad_misspec", "expected": "SUSPECTED_MISSPECIFICATION", "primary": fc3.primary_category, "flagged": fc3.categories_flagged})

        # 4. Insufficient observational evidence (N=12 on C2) -> expected INSUFFICIENT_EVIDENCE
        lt_tiny = CORE_CONDITIONS["C2_repr_only"][0].collect_telemetry_log(12, seed * 100 + 25)
        Z4t, Z4n, Q4, c4, rs4 = _align_target_latents(src_wm, eid, lt_tiny)
        em4 = run_iterative_probabilistic_inference(src_dyn, Z4t, lt_tiny["A_t"], Z4n, Q4, c4, repr_shift=rs4, max_iters=2, propagate_uncertainty=True, X_obs=lt_tiny["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02)
        df4 = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em4.Q_final, em4.c_final) if rs4 else engram_to_dyn_dict(src_dyn)
        sh4 = estimate_shared_source_alignment_uncertainty(df4, Z4t, lt_tiny["A_t"], em4.Q_final, em4.c_final, rs4, weights=em4.responsibilities[:, 0], method="wls_sandwich", X_obs=lt_tiny["X_next"])
        cc4, g4, ms4 = evaluate_clip_aware_compatibility(src_dyn, Z4t, lt_tiny["A_t"], Z4n, em4.Q_final, em4.c_final, rs4, em4.responsibilities[:, 0], sh4, enable_support_guard=True, adaptive_misspec_guard=True)
        b4 = compare_constraints_adequacy(src_dyn, Z4t, lt_tiny["A_t"], Z4n, em4.Q_final, em4.c_final, cc4, box_unc, expansion_mode="geo_hessian")
        fc4 = classify_five_categories(cc4, b4, box_unc, g4, ms4)
        inv_d_rows.append({"trigger": "insufficient_evidence_N12", "expected": "INSUFFICIENT_EVIDENCE", "primary": fc4.primary_category, "flagged": fc4.categories_flagged})

        # 5. Heavy wall clipping C5 (state_bound = 0.85) -> tests clip-aware rescue vs frozen 19g!
        lt_hc = CLUSTER_C5_HEAVY_CLIP.collect_telemetry_log(40, seed * 100 + 55)
        Z5t, Z5n, Q5, c5, rs5 = _align_target_latents(src_wm, eid, lt_hc)
        em5 = run_iterative_probabilistic_inference(src_dyn, Z5t, lt_hc["A_t"], Z5n, Q5, c5, repr_shift=rs5, max_iters=2, propagate_uncertainty=True, X_obs=lt_hc["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02)
        sh5 = estimate_shared_source_alignment_uncertainty(engram_to_dyn_dict(src_dyn), Z5t, lt_hc["A_t"], em5.Q_final, em5.c_final, rs5, weights=em5.responsibilities[:, 0], method="wls_sandwich")
        cc5, g5, ms5 = evaluate_clip_aware_compatibility(src_dyn, Z5t, lt_hc["A_t"], Z5n, em5.Q_final, em5.c_final, rs5, em5.responsibilities[:, 0], sh5, enable_support_guard=True, adaptive_misspec_guard=True)
        b5 = compare_constraints_adequacy(src_dyn, Z5t, lt_hc["A_t"], Z5n, em5.Q_final, em5.c_final, cc5, box_unc, expansion_mode="geo_hessian")
        inv_d_rows.append({
            "trigger": "forced_heavy_clip_C5_085", "expected": "COMPATIBLE_RESCUE",
            "19g_compat": em5.compat_report.compatible, "s21_clip_compat": cc5.compatible,
            "19g_bnd": em5.constraint_report.decision, "s21_bnd": b5.decision,
        })

        # 6. Non-isomorphic C7 (N=80) -> expected GENUINE_INCOMPATIBILITY
        lt_c7 = CORE_CONDITIONS["C7_non_isomorphic"][0].collect_telemetry_log(80, seed * 100 + 70)
        Z7t, Z7n, Q7, c7, rs7 = _align_target_latents(src_wm, eid, lt_c7)
        em7 = run_iterative_probabilistic_inference(src_dyn, Z7t, lt_c7["A_t"], Z7n, Q7, c7, repr_shift=rs7, max_iters=2, propagate_uncertainty=True, X_obs=lt_c7["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02)
        df7 = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em7.Q_final, em7.c_final) if rs7 else engram_to_dyn_dict(src_dyn)
        sh7 = estimate_shared_source_alignment_uncertainty(df7, Z7t, lt_c7["A_t"], em7.Q_final, em7.c_final, rs7, weights=em7.responsibilities[:, 0], method="wls_sandwich", X_obs=lt_c7["X_next"])
        cc7, g7, ms7 = evaluate_clip_aware_compatibility(src_dyn, Z7t, lt_c7["A_t"], Z7n, em7.Q_final, em7.c_final, rs7, em7.responsibilities[:, 0], sh7, enable_support_guard=True, adaptive_misspec_guard=True)
        b7 = compare_constraints_adequacy(src_dyn, Z7t, lt_c7["A_t"], Z7n, em7.Q_final, em7.c_final, cc7, box_unc, expansion_mode="geo_hessian")
        fc7 = classify_five_categories(cc7, b7, box_unc, g7, ms7)
        inv_d_rows.append({"trigger": "non_isomorphic_C7", "expected": "GENUINE_INCOMPATIBILITY", "primary": fc7.primary_category, "flagged": fc7.categories_flagged})

        # Investigation E: Integrated decision safety & utility at N=40 across all 8 CORE_CONDITIONS
        for cname, (env, s_off, ep_mult, true_sig, exp_dec, exp_acc) in CORE_CONDITIONS.items():
            lt = env.collect_telemetry_log(40, seed * 100 + s_off)
            eval_seed = seed * 100 + ep_mult
            wm_scr = CaspianWorldModel(in_dim=src_wm.in_dim, n_latent=src_wm.n_latent, n_actions=src_wm.n_actions, seed=seed, boundary_aware=True, basis_sync=True, transfer_mode="full_reconstruction")
            eid_scr = wm_scr.observe_transitions(lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
            sc_scr = float(_eval_wm_episodes(wm_scr, eid_scr, env, seed_base=eval_seed)[0]["mean_score"])
            wm_0, eid_0, rep_0 = eng_19g.diagnose_and_execute(src_wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
            sc_0 = float(_eval_wm_episodes(wm_0, eid_0, env, seed_base=eval_seed)[0]["mean_score"])

            # Stage 2.1 integrated candidate decision: Safeguard D + clip_aware compat + HC1 + geo_hessian
            rec = [r for r in records if r["N"] == 40 and r["condition"] == cname][0]
            if (not rec["s21_compat"]) and rep_0.transfer_accepted:
                # Safeguard D vetoes an unsafe transfer -> fall back to scratch
                sc_1, dec_1, acc_1 = sc_scr, "RECONSTRUCT", False
            elif rep_0.decision == "RECONSTRUCT" and rec["s21_compat"] and not rec["repr_shift"]:
                wm_1 = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)
                eid_1 = eng_19g._fit_adapted_model(
                    wm_1, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"],
                    rec["repr_shift"], rep_0.diagnosis["dyn_shift"], rep_0.diagnosis["rew_shift"], (rec["s21_status"] == "CHANGED"), True,
                )
                sc_1 = float(_eval_wm_episodes(wm_1, eid_1, env, seed_base=eval_seed)[0]["mean_score"])
                dec_1, acc_1 = "ADAPT", True
            else:
                sc_1, dec_1, acc_1 = sc_0, rep_0.decision, rep_0.transfer_accepted

            inv_e_rows[cname] = {
                "scratch": round(sc_scr, 3), "D0_19g": round(sc_0, 3), "D1_s21": round(sc_1, 3),
                "D0_acc": bool(rep_0.transfer_accepted), "D1_acc": bool(acc_1),
                "expected_acc": bool(exp_acc),
            }

    return {"seed": seed, "records": records, "inv_d": inv_d_rows, "inv_e": inv_e_rows}


def run_investigations_cde() -> Dict[str, Any]:
    eval_seeds = list(range(7701, 7726))   # 25 fresh eval seeds
    calib_seeds = list(range(7801, 7826))  # 25 fresh disjoint calibration-fit seeds
    assert_s21_seeds(eval_seeds + calib_seeds)

    jobs = [(s, True) for s in eval_seeds] + [(s, False) for s in calib_seeds]
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker_cde_seed, jobs))

    eval_res = [r for r in results if r["seed"] in eval_seeds]
    calib_res = [r for r in results if r["seed"] in calib_seeds]
    eval_recs = [row for r in eval_res for row in r["records"]]
    calib_recs = [row for r in calib_res for row in r["records"]]

    # Investigation C: C6 Recall Decomposition + Calibration across N=40, 80, 120
    # Fit single multi-budget PriorOddsPlattCalibrator & BetaCalibrator strictly on calib_fit (7801..7825)
    c_fit_all = [r for r in calib_recs if r["condition"] not in ("C7_non_isomorphic", "C7b_reconstruct") and r["s21_status"] != "INSUFFICIENT_EVIDENCE"]
    z_fit_all = np.array([r["s21_z"] for r in c_fit_all], dtype=float)
    n_fit_all = np.array([r["N"] for r in c_fit_all], dtype=float)
    y_fit_all = np.array([int(r["true_bnd"]) for r in c_fit_all], dtype=int)
    p_fit_raw = np.array([_prob_from_z(r["s21_z"], r["s21_status"]) for r in c_fit_all], dtype=float)
    platt = PriorOddsPlattCalibrator().fit(z_fit_all, n_fit_all, y_fit_all)
    beta_cal = BetaCalibrator().fit(p_fit_raw, y_fit_all)

    inv_c_by_N: Dict[str, Any] = {}
    for N_bud in (40, 80, 120):
        c_fit = [r for r in calib_recs if r["N"] == N_bud and r["condition"] not in ("C7_non_isomorphic", "C7b_reconstruct") and r["s21_status"] != "INSUFFICIENT_EVIDENCE"]
        z_fit = np.array([r["s21_z"] for r in c_fit], dtype=float)
        y_fit = np.array([int(r["true_bnd"]) for r in c_fit], dtype=int)
        rs_fit = np.array([bool(r["repr_shift"]) for r in c_fit], dtype=bool)
        mondrian = MondrianConformalBoundaryDetector().fit(z_fit[y_fit == 0], rs_fit[y_fit == 0])

        ev = [r for r in eval_recs if r["N"] == N_bud and r["condition"] not in ("C7_non_isomorphic", "C7b_reconstruct")]
        c6_ev = [r for r in ev if r["condition"] == "C6_combined"]
        c6_cov = [r for r in c6_ev if r["s21_status"] != "INSUFFICIENT_EVIDENCE"]
        c6_decomp = {
            "n_c6": len(c6_ev),
            "19g_recall": round(float(np.mean([r["19g_status"] == "CHANGED" for r in c6_ev])), 4),
            "19g_abstain": round(float(np.mean([r["19g_status"] == "INSUFFICIENT_EVIDENCE" for r in c6_ev])), 4),
            "19g_false_neg_unchanged": round(float(np.mean([r["19g_status"] == "UNCHANGED" for r in c6_ev])), 4),
            "s21_recall": round(float(np.mean([r["s21_status"] == "CHANGED" for r in c6_ev])), 4),
            "s21_abstain": round(float(np.mean([r["s21_status"] == "INSUFFICIENT_EVIDENCE" for r in c6_ev])), 4),
            "s21_false_neg_unchanged": round(float(np.mean([r["s21_status"] == "UNCHANGED" for r in c6_ev])), 4),
            "s21_c6_cat_counts": {k: sum(1 for r in c6_ev if r["s21_cat"] == k) for k in sorted(set(r["s21_cat"] for r in c6_ev))},
            "s21_platt_p_gt_05_recall": round(float(np.mean([platt.predict_proba(np.array([r["s21_z"]]), np.array([r["N"]]))[0] >= 0.5 for r in c6_cov])), 4) if c6_cov else 0.0,
        }

        def _cal_metrics(rows_in: List[Dict[str, Any]], status_k: str, prob_fn) -> Dict[str, Any]:
            cov_r = [r for r in rows_in if r[status_k] != "INSUFFICIENT_EVIDENCE"]
            y = np.array([int(r["true_bnd"]) for r in cov_r], dtype=int)
            p = np.array([float(prob_fn(r)) for r in cov_r], dtype=float)
            pred = (p >= 0.5).astype(int)
            tp = int(np.sum((pred == 1) & (y == 1)))
            fp = int(np.sum((pred == 1) & (y == 0)))
            fn = int(np.sum((pred == 0) & (y == 1)))
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-12)
            bm = brier_murphy_decomposition(p, y)
            ec = compute_debiased_ece_and_ci(p, y, seed=7515 + N_bud)
            return {
                "coverage": round(len(cov_r) / max(len(rows_in), 1), 4),
                "selective_risk": round(float(np.mean(pred != y)), 4),
                "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                "brier": round(bm["brier"], 4), "reliability": round(bm["reliability"], 4), "resolution": round(bm["resolution"], 4),
                "log_loss": round(compute_log_loss(p, y), 4),
                "ece": round(ec["ece"], 4), "debiased_ece": round(ec["debiased_ece"], 4),
                "ece_ci95": [round(ec["ece_ci95"][0], 4), round(ec["ece_ci95"][1], 4)],
            }

        neg_ev = [r for r in ev if (not r["true_bnd"]) and r["s21_status"] != "INSUFFICIENT_EVIDENCE"]
        mond_cov = float(np.mean([mondrian.p_value(r["s21_z"], r["repr_shift"]) > 0.05 for r in neg_ev])) if neg_ev else 1.0
        inv_c_by_N[f"N_{N_bud}"] = {
            "c6_decomposition": c6_decomp,
            "C0_19g_logistic": _cal_metrics(ev, "19g_status", lambda r: _prob_from_z(r["19g_z"], r["19g_status"])),
            "C1_s21_logistic": _cal_metrics(ev, "s21_status", lambda r: _prob_from_z(r["s21_z"], r["s21_status"])),
            "C2a_s21_platt": _cal_metrics(ev, "s21_status", lambda r: platt.predict_proba(np.array([r["s21_z"]]), np.array([r["N"]]))[0]),
            "C2b_s21_beta": _cal_metrics(ev, "s21_status", lambda r: beta_cal.predict_proba(np.array([_prob_from_z(r["s21_z"], r["s21_status"])]))[0]),
            "C4_mondrian_neg_cov95": round(mond_cov, 4),
        }

    # Investigation D: 5-category trigger accuracy & C5 heavy-clip rescue
    all_d = [row for r in eval_res for row in r["inv_d"]]
    inv_d_summary: Dict[str, Any] = {}
    for trig in ("clean_C1", "shared_source_low_Nsrc80", "nonlinear_quad_misspec", "insufficient_evidence_N12", "non_isomorphic_C7"):
        sub = [r for r in all_d if r["trigger"] == trig]
        exp_cat = sub[0]["expected"]
        n = len(sub)
        k_prim = sum(1 for r in sub if r["primary"] == exp_cat)
        k_flag = sum(1 for r in sub if (exp_cat in r["flagged"]) or (exp_cat == "COMPATIBLE_VERIFIED" and r["primary"] == "COMPATIBLE_VERIFIED"))
        inv_d_summary[trig] = {
            "n": n, "expected": exp_cat,
            "primary_hit_rate": round(k_prim / n, 4), "primary_ci95": list(wilson_ci(k_prim, n)),
            "flagged_hit_rate": round(k_flag / n, 4), "flagged_ci95": list(wilson_ci(k_flag, n)),
            "primary_distribution": {k: sum(1 for r in sub if r["primary"] == k) for k in sorted(set(r["primary"] for r in sub))},
        }
    hc_sub = [r for r in all_d if r["trigger"] == "forced_heavy_clip_C5_085"]
    n_hc = len(hc_sub)
    inv_d_summary["forced_heavy_clip_C5_085"] = {
        "n": n_hc,
        "19g_compat_rate": round(sum(int(r["19g_compat"]) for r in hc_sub) / n_hc, 4),
        "s21_clip_compat_rate": round(sum(int(r["s21_clip_compat"]) for r in hc_sub) / n_hc, 4),
        "19g_bnd_detected_rate": round(sum(int(r["19g_bnd"] == "CHANGED") for r in hc_sub) / n_hc, 4),
        "s21_bnd_detected_rate": round(sum(int(r["s21_bnd"] == "CHANGED") for r in hc_sub) / n_hc, 4),
    }

    # Investigation E: Integrated decision utility & safety (n=25 fresh seeds)
    conds = list(CORE_CONDITIONS.keys())
    per_cond_e = {}
    d0_all, d1_all, scr_all = [], [], []
    fp_d0 = fp_d1 = fn_d0 = fn_d1 = neg_tr_d0 = neg_tr_d1 = 0
    for c in conds:
        s_scr = np.array([r["inv_e"][c]["scratch"] for r in eval_res])
        s_0 = np.array([r["inv_e"][c]["D0_19g"] for r in eval_res])
        s_1 = np.array([r["inv_e"][c]["D1_s21"] for r in eval_res])
        scr_all.append(s_scr); d0_all.append(s_0); d1_all.append(s_1)
        exp_acc = eval_res[0]["inv_e"][c]["expected_acc"]
        for r in eval_res:
            row = r["inv_e"][c]
            if not exp_acc:
                fp_d0 += int(row["D0_acc"])
                fp_d1 += int(row["D1_acc"])
            else:
                fn_d0 += int(not row["D0_acc"])
                fn_d1 += int(not row["D1_acc"])
            neg_tr_d0 += int(row["D0_acc"] and (row["D0_19g"] < row["scratch"] - 5.0))
            neg_tr_d1 += int(row["D1_acc"] and (row["D1_s21"] < row["scratch"] - 5.0))
        per_cond_e[c] = {
            "scratch": round(float(np.mean(s_scr)), 3),
            "D0_19g": round(float(np.mean(s_0)), 3),
            "D1_s21": round(float(np.mean(s_1)), 3),
            "D1_minus_D0": round(float(np.mean(s_1 - s_0)), 3),
            "D1_minus_D0_ci95": list(bootstrap_ci(s_1 - s_0, np.mean, seed=7518)),
        }
    seed_scr = np.mean(np.stack(scr_all, axis=1), axis=1)
    seed_d0 = np.mean(np.stack(d0_all, axis=1), axis=1)
    seed_d1 = np.mean(np.stack(d1_all, axis=1), axis=1)
    n_tot_neg = 2 * len(eval_res)
    n_tot_pos = 6 * len(eval_res)
    inv_e_summary = {
        "overall": {
            "n_seeds": len(eval_res),
            "scratch_mean": round(float(np.mean(seed_scr)), 3),
            "D0_19g_mean": round(float(np.mean(seed_d0)), 3),
            "D1_s21_mean": round(float(np.mean(seed_d1)), 3),
            "D1_minus_D0": round(float(np.mean(seed_d1 - seed_d0)), 3),
            "D1_minus_D0_ci95": list(bootstrap_ci(seed_d1 - seed_d0, np.mean, seed=7520)),
            "D1_minus_scratch": round(float(np.mean(seed_d1 - seed_scr)), 3),
            "cvar20_D0": round(float(compute_cvar(seed_d0, 0.2)), 3),
            "cvar20_D1": round(float(compute_cvar(seed_d1, 0.2)), 3),
            "fp_transfer_rate_D0": round(fp_d0 / n_tot_neg, 4),
            "fp_transfer_rate_D1": round(fp_d1 / n_tot_neg, 4),
            "fn_transfer_rate_D0": round(fn_d0 / n_tot_pos, 4),
            "fn_transfer_rate_D1": round(fn_d1 / n_tot_pos, 4),
            "neg_transfer_freq_D0": round(neg_tr_d0 / (8 * len(eval_res)), 4),
            "neg_transfer_freq_D1": round(neg_tr_d1 / (8 * len(eval_res)), 4),
        },
        "per_condition": per_cond_e,
    }
    return {"investigation_c": inv_c_by_N, "investigation_d": inv_d_summary, "investigation_e": inv_e_summary}


def main() -> None:
    t0 = time.time()
    print("[Phase 19H Stage 2.1] Running AST Semantic Firewall audit...")
    ast_res = ast_leakage_audit_phase19()
    assert ast_res["passed"], f"AST Semantic Firewall failed: {ast_res['violations']}"
    print(f"  AST passed ({len(ast_res['files_scanned'])} files, 0 violations).")

    print("[Phase 19H Stage 2.1] Running Investigation A (HC0/HC1/Cluster Sandwich, 72 fresh pairs)...")
    inv_a = run_investigation_a()
    print("  Inv A N=120 ratios:", {k: v["ratio_emp_to_pred"] for k, v in inv_a["summary_by_N"]["N_120"].items() if k != "diagnostics"})

    print("[Phase 19H Stage 2.1] Running Investigation B (Seed 7205 Forensic + 40-seed C7 Safety Stress)...")
    inv_b = run_investigation_b()
    print("  Inv B N=120 C7 s21_compat:", inv_b["independent_40seed_stress"]["N_120"]["C7_non_isomorphic"]["s21_compat_rate"],
          "s21_bnd:", inv_b["independent_40seed_stress"]["N_120"]["C7_non_isomorphic"]["s21_bnd_changed"])

    print("[Phase 19H Stage 2.1] Running Investigations C, D, E (25 fresh eval + 25 fresh calib seeds)...")
    cde = run_investigations_cde()

    out = {
        "phase": "19H_stage2_1_exploratory_resolution",
        "status": "EXPLORATORY_ONLY_NOT_CONFIRMATORY",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "candidate_module_sha256": hashlib.sha256(Path("models/uncertainty_adequacy.py").read_bytes()).hexdigest(),
        "elapsed_s": round(time.time() - t0, 2),
        "seeds_used": {
            "s21_unit": "7501..7520",
            "s21_inv_a": "7601..7612 x 7651..7656 (72 pairs)",
            "s21_eval_src": "7701..7725 (25 seeds)",
            "s21_calib_fit": "7801..7825 (25 seeds)",
            "s21_c7_stress": "7901..7940 (40 seeds)",
            "forensic_readonly": "7205 (Stage 2 exploratory diagnostic only)",
            "confirmatory_seeds_touched": 0,
        },
        "ast_semantic_firewall": ast_res,
        "investigation_a": inv_a,
        "investigation_b": inv_b,
        "investigation_c": cde["investigation_c"],
        "investigation_d": cde["investigation_d"],
        "investigation_e": cde["investigation_e"],
    }
    out_path = Path("logs/phase19h/p19h_stage2_1_exploratory_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Phase 19H Stage 2.1] Saved {out_path} in {out['elapsed_s']}s.")


if __name__ == "__main__":
    main()

