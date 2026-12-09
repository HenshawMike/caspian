"""Phase 19H Stage 3 — Locked Independent Confirmatory Validation
(experiments/phase19h_stage3_confirmatory.py).

STRICTLY CONFIRMATORY. Executes the locked protocol in
docs/phase19h/PHASE_19H_STAGE3_CONFIRMATORY_PROTOCOL.md (commit b4d485e)
using ONLY the 590 registered, never-inspected confirmatory seeds:
  - S3_H1_H2_src:             1101..1130 (30 sources)
  - S3_H1_H2_tgt:             1131..1136 (6 targets -> 180 nested pairs)
  - S3_H3_H4_H5_H6_calib_fit: 1201..1260 (60 disjoint calibration-fit seeds)
  - S3_H3_H4_H5_H6_eval:      501..530   (30 primary confirmatory eval seeds)
  - S3_H7_C7_non_isomorphic:  1401..1550 (150 independent C7 source engrams)
  - S3_H7_C7b_reconstruct:    1601..1750 (150 independent C7b source engrams)
  - S3_stress_reserve:        1801..1830 (30 secondary stress check seeds)

Pre-flight aborts immediately on any AST violation, frozen-19G hash mismatch,
protocol hash mismatch, or unauthorized seed access. Zero post-hoc tuning.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.stats import beta as beta_dist

from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19b_experiments import compute_cvar
from experiments.phase19d_experiments import (
    CORE_CONDITIONS,
    UNSEEN_CONDITIONS,
    _eval_wm_episodes,
)
from experiments.phase19g_stage_d import _align_target_latents, _prob_from_z
from experiments.phase19h_investigations import (
    CLUSTER_C2_EXP_205,
    CLUSTER_C_EXP_205,
    _compute_true_c2_offset,
)
from experiments.phase19h_stage2_1_investigations import (
    CLUSTER_C5_HEAVY_CLIP,
    wilson_ci,
)
from models.probabilistic_diagnostics import (
    engram_to_dyn_dict,
    run_iterative_probabilistic_inference,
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
from prototype.ops_env import CLUSTER_A_NOMINAL

ALLOWED_CONFIRMATORY_SEEDS = (
    set(range(501, 531))
    | set(range(1101, 1151))
    | set(range(1201, 1261))
    | set(range(1401, 1551))
    | set(range(1601, 1751))
    | set(range(1801, 1951))
)

FORBIDDEN_EXPLORATORY_SEEDS = (
    set(range(451, 471))
    | set(range(7101, 7950))
)

EXPECTED_LOCKED_HASHES = {
    "logs/phase19g/p19g_stage_d_confirmatory_results.json": "091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4",
    "models/probabilistic_diagnostics.py": "1fac93ef0e785c50eca8513b011e347ac59b09636713b2615b043330059cf84e",
    "models/world_model.py": "63d375b535e6ce6451a3a0f1276d15bf6c8b1538a4a043d1e59a27097b5abaab",
    "models/transfer_decision.py": "aeeee163fbe462c0737ac7a821c95e0460ce695e3918fc9f49f9910a73109003",
    "models/uncertainty_adequacy.py": "eb9c697e62170499ac10b7bb170c79da287628ee152738f09ccb301d713bf638",
    "docs/phase19h/PHASE_19H_STAGE3_CONFIRMATORY_PROTOCOL.md": "e35562c6a2653d1b1717ec3f009855183f5dcd9cca0793aea0c16e1a8d4e882d",
}


def assert_confirmatory_seeds(seeds: List[int]) -> None:
    for s in seeds:
        if s in FORBIDDEN_EXPLORATORY_SEEDS or s not in ALLOWED_CONFIRMATORY_SEEDS:
            raise PermissionError(f"ABORT: Seed {s} violates locked Stage 3 confirmatory seed registry!")


def preflight_integrity_check() -> Dict[str, Any]:
    ast_res = ast_leakage_audit_phase19()
    if not ast_res["passed"]:
        raise RuntimeError(f"ABORT: AST Semantic Firewall violation: {ast_res['violations']}")
    verified = {}
    for f, exp_h in EXPECTED_LOCKED_HASHES.items():
        got = hashlib.sha256(Path(f).read_bytes()).hexdigest()
        if got != exp_h:
            raise RuntimeError(f"ABORT: SHA-256 mismatch on {f}: got {got}, expected {exp_h}")
        verified[f] = got
    return {"ast_passed": True, "files_scanned": len(ast_res["files_scanned"]), "locked_hashes": verified}


def clopper_pearson_upper(k: int, n: int, alpha: float) -> float:
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k)) if k < n else 1.0


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, (m - idx) * float(p))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def paired_sign_flip_pvalue(diffs: np.ndarray, n_perm: int = 5000, seed: int = 30001) -> float:
    """One-sided paired sign-flip permutation p-value testing H1: mean(diffs) > 0."""
    arr = np.asarray(diffs, dtype=float)
    obs = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(arr)))
    perm_means = np.mean(signs * arr.reshape(1, -1), axis=1)
    return float((int(np.sum(perm_means >= obs)) + 1) / (n_perm + 1))


# ---------------------------------------------------------------------------
# Arm 1: P19H-H1 & P19H-H2 (30 sources x 6 targets = 180 nested pairs)
# ---------------------------------------------------------------------------

def _worker_arm1_source(args: Tuple[int, List[int]]) -> Dict[str, Any]:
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
            m_stats = {}
            for meth in ("19g_iid", "wls_sandwich", "wls_hc1", "chol_woodbury_marg"):
                sh = estimate_shared_source_alignment_uncertainty(
                    dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, True,
                    weights=w_int, method=meth, X_obs=lt["X_next"], Z_next=Z_n,
                )
                m_stats[meth] = {
                    "sig_pos": [round(float(v), 6) for v in sh.alignment_report.sigma_pos_box_diag],
                    "psd": bool(sh.psd_valid),
                }
            rows.append({
                "s_src": s_src, "s_tgt": s_tgt, "N": N_bud,
                "dc_box": [round(float(v), 6) for v in dc_box],
                "methods": m_stats,
            })
    return {"s_src": s_src, "rows": rows}


def run_arm1_h1_h2() -> Dict[str, Any]:
    src_seeds = list(range(1101, 1131))  # 30 confirmatory source engrams
    tgt_seeds = list(range(1131, 1137))  # 6 confirmatory targets -> 180 nested pairs
    assert_confirmatory_seeds(src_seeds + tgt_seeds)
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(_worker_arm1_source, [(s, tgt_seeds) for s in src_seeds]))
    all_rows = [row for r in res for row in r["rows"]]

    by_N: Dict[str, Any] = {}
    h1_pvals: Dict[str, float] = {}
    rng = np.random.default_rng(31101)
    n_boot = 2000
    n_src = len(src_seeds)

    for N_bud in (40, 80, 120):
        sub = [r for r in all_rows if r["N"] == N_bud]
        # Group by source engram for exact source-cluster bootstrap!
        src_groups: Dict[int, List[Dict[str, Any]]] = {s: [] for s in src_seeds}
        for r in sub:
            src_groups[r["s_src"]].append(r)

        by_N[f"N_{N_bud}"] = {}
        boot_idx = rng.integers(0, n_src, size=(n_boot, n_src))

        # Pre-extract per-source arrays for each method
        src_dc = [np.array([r["dc_box"] for r in src_groups[s]], dtype=float) for s in src_seeds]
        src_sg: Dict[str, List[np.ndarray]] = {}
        for m in ("19g_iid", "wls_sandwich", "wls_hc1", "chol_woodbury_marg"):
            src_sg[m] = [np.array([r["methods"][m]["sig_pos"] for r in src_groups[s]], dtype=float) for s in src_seeds]

        for m in ("19g_iid", "wls_sandwich", "wls_hc1", "chol_woodbury_marg"):
            dc_all = np.concatenate(src_dc, axis=0).reshape(-1)
            sg_all = np.concatenate(src_sg[m], axis=0).reshape(-1)
            emp_rmse = math.sqrt(float(np.mean(dc_all ** 2)))
            pred_rms = math.sqrt(float(np.mean(sg_all ** 2)))
            ratio_obs = emp_rmse / max(pred_rms, 1e-12)
            z_all = np.abs(dc_all) / sg_all
            cov95_obs = float(np.mean(z_all <= 1.96))

            # Source-cluster bootstrap (resampling the 30 source engrams with replacement)
            b_ratios, b_covs = [], []
            for bi in boot_idx:
                b_dc = np.concatenate([src_dc[i] for i in bi], axis=0).reshape(-1)
                b_sg = np.concatenate([src_sg[m][i] for i in bi], axis=0).reshape(-1)
                b_ratios.append(math.sqrt(float(np.mean(b_dc ** 2))) / max(math.sqrt(float(np.mean(b_sg ** 2))), 1e-12))
                b_covs.append(float(np.mean(np.abs(b_dc) / b_sg <= 1.96)))

            by_N[f"N_{N_bud}"][m] = {
                "n_pairs": len(sub), "n_source_clusters": n_src,
                "emp_rmse": round(emp_rmse, 5), "pred_rms": round(pred_rms, 5),
                "ratio_emp_to_pred": round(ratio_obs, 4),
                "ratio_cluster_ci95": [round(float(np.percentile(b_ratios, 2.5)), 4), round(float(np.percentile(b_ratios, 97.5)), 4)],
                "cov_68": round(float(np.mean(z_all <= 1.0)), 4),
                "cov_95": round(cov95_obs, 4),
                "cov_95_cluster_ci95": [round(float(np.percentile(b_covs, 2.5)), 4), round(float(np.percentile(b_covs, 97.5)), 4)],
                "cov_997": round(float(np.mean(z_all <= 3.0)), 4),
                "psd_all_valid": bool(all(r["methods"][m]["psd"] for r in sub)),
            }

        # Source-cluster paired test for H1: wls_hc1 reduces |ratio - 1| and increases cov95 vs 19g_iid
        if N_bud in (80, 120):
            err_diffs, cov_diffs = [], []
            for i in range(n_src):
                dc_i = src_dc[i].reshape(-1)
                sg0 = src_sg["19g_iid"][i].reshape(-1)
                sg1 = src_sg["wls_hc1"][i].reshape(-1)
                r0 = math.sqrt(float(np.mean(dc_i ** 2))) / max(math.sqrt(float(np.mean(sg0 ** 2))), 1e-12)
                r1 = math.sqrt(float(np.mean(dc_i ** 2))) / max(math.sqrt(float(np.mean(sg1 ** 2))), 1e-12)
                err_diffs.append(abs(r0 - 1.0) - abs(r1 - 1.0))
                cov_diffs.append(float(np.mean(np.abs(dc_i) / sg1 <= 1.96)) - float(np.mean(np.abs(dc_i) / sg0 <= 1.96)))
            h1_pvals[f"N_{N_bud}_abs_ratio_err"] = paired_sign_flip_pvalue(np.array(err_diffs), seed=31200 + N_bud)
            h1_pvals[f"N_{N_bud}_cov95_gain"] = paired_sign_flip_pvalue(np.array(cov_diffs), seed=31300 + N_bud)

    return {"summary_by_N": by_N, "h1_cluster_pvals": h1_pvals, "n_raw_rows": len(all_rows)}


# ---------------------------------------------------------------------------
# Arm 2: P19H-H3, H4, H5, H6 (60 calib_fit: 1201..1260; 30 eval: 501..530)
# ---------------------------------------------------------------------------

def _worker_arm2_seed(args: Tuple[int, bool]) -> Dict[str, Any]:
    seed, is_eval = args
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(src_wm.encode(la["X_t"], eid=eid), la["A_t"], src_wm.encode(la["X_next"], eid=eid), src_dyn)

    conds: Dict[str, Any] = dict(CORE_CONDITIONS)
    if is_eval:
        conds.update(UNSEEN_CONDITIONS)
        conds["C_exp_205"] = (CLUSTER_C_EXP_205, 120, 10200, (0, 0, 0, 1), "ADAPT", True)
        conds["C2_exp_205"] = (CLUSTER_C2_EXP_205, 130, 10300, (1, 0, 0, 1), "ADAPT", True)

    eng_19g = TransferDecisionEngine(
        decoupled_tr_adapt=True, identity_first_align=True, use_probabilistic_diagnostics=True,
        prob_iterative_em=True, prob_propagate_uncertainty=True, prob_em_max_iters=2,
        prob_em_conv_stop=True, prob_constraint_mode="combined", prob_dirichlet_alpha=1.02,
    )

    records = []
    utility_rows = {}
    for N_bud in (40, 80, 120):
        for cname, (env, s_off, ep_mult, true_sig, exp_dec, exp_acc) in conds.items():
            # Calibration split only needs C1..C6 (not C7/C7b)
            if (not is_eval) and cname in ("C7_non_isomorphic", "C7b_reconstruct"):
                continue
            lt = env.collect_telemetry_log(N_bud, seed * 100 + s_off)
            Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2,
                convergence_stopping=True, propagate_uncertainty=True, X_obs=lt["X_next"],
                constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
            )
            dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final) if repr_s else engram_to_dyn_dict(src_dyn)
            # Locked D1_19h: source-only wls_sandwich + Safeguard D for compatibility gate
            sh_sand = estimate_shared_source_alignment_uncertainty(
                dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s,
                weights=em.responsibilities[:, 0], method="wls_sandwich", X_obs=lt["X_next"],
            )
            c_19h, gof_19h, susp_19h = evaluate_clip_aware_compatibility(
                src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, repr_s,
                em.responsibilities[:, 0], sh_sand,
                enable_support_guard=True, adaptive_misspec_guard=True,
            )
            # Post-compatibility wls_hc1 for boundary test (Safeguard C preserved)
            sh_bnd = estimate_shared_source_alignment_uncertainty(
                dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s,
                weights=em.responsibilities[:, 0], method="wls_hc1", X_obs=lt["X_next"], Z_next=Z_n,
            ) if c_19h.compatible else sh_sand
            c_for_bnd = type(c_19h)(**{**vars(c_19h), "alignment_uncertainty": sh_bnd.alignment_report})
            b_19h = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_for_bnd, box_unc, expansion_mode="geo_hessian")
            five_cat = classify_five_categories(c_for_bnd, b_19h, box_unc, gof_19h, susp_19h)

            records.append({
                "seed": seed, "N": N_bud, "condition": cname, "true_bnd": bool(true_sig[3]),
                "repr_shift": bool(repr_s), "is_unseen": (cname in UNSEEN_CONDITIONS),
                "is_exp_ctrl": (cname in ("C_exp_205", "C2_exp_205")),
                "19g_status": em.constraint_report.decision, "19g_z": round(float(em.constraint_report.max_z_stat), 4),
                "19g_compat": bool(em.compat_report.compatible),
                "19h_status": b_19h.decision, "19h_z": round(float(b_19h.max_z_stat), 4),
                "19h_compat": bool(c_19h.compatible), "19h_cat": five_cat.primary_category,
            })

            if is_eval and N_bud == 40 and cname in CORE_CONDITIONS:
                eval_seed = seed * 100 + ep_mult
                wm_scr = CaspianWorldModel(in_dim=src_wm.in_dim, n_latent=src_wm.n_latent, n_actions=src_wm.n_actions, seed=seed, boundary_aware=True, basis_sync=True, transfer_mode="full_reconstruction")
                eid_scr = wm_scr.observe_transitions(lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
                sc_scr = float(_eval_wm_episodes(wm_scr, eid_scr, env, seed_base=eval_seed)[0]["mean_score"])
                wm_0, eid_0, rep_0 = eng_19g.diagnose_and_execute(src_wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
                sc_0 = float(_eval_wm_episodes(wm_0, eid_0, env, seed_base=eval_seed)[0]["mean_score"])

                if (not c_19h.compatible) and rep_0.transfer_accepted:
                    sc_1, dec_1, acc_1 = sc_scr, "RECONSTRUCT", False
                elif rep_0.decision == "RECONSTRUCT" and c_19h.compatible and (not repr_s):
                    wm_1 = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)
                    eid_1 = eng_19g._fit_adapted_model(
                        wm_1, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"],
                        repr_s, rep_0.diagnosis["dyn_shift"], rep_0.diagnosis["rew_shift"], (b_19h.decision == "CHANGED"), True,
                    )
                    sc_1 = float(_eval_wm_episodes(wm_1, eid_1, env, seed_base=eval_seed)[0]["mean_score"])
                    dec_1, acc_1 = "ADAPT", True
                else:
                    sc_1, dec_1, acc_1 = sc_0, rep_0.decision, rep_0.transfer_accepted

                utility_rows[cname] = {
                    "scratch": round(sc_scr, 3), "D0_19g": round(sc_0, 3), "D1_19h": round(sc_1, 3),
                    "D0_acc": bool(rep_0.transfer_accepted), "D1_acc": bool(acc_1),
                    "expected_acc": bool(exp_acc),
                }

    return {"seed": seed, "is_eval": is_eval, "records": records, "utility": utility_rows}


def run_arm2_h3_h4_h5_h6() -> Dict[str, Any]:
    calib_seeds = list(range(1201, 1261))  # 60 disjoint confirmatory calibration-fit seeds
    eval_seeds = list(range(501, 531))     # 30 primary confirmatory evaluation seeds
    assert_confirmatory_seeds(calib_seeds + eval_seeds)

    jobs = [(s, False) for s in calib_seeds] + [(s, True) for s in eval_seeds]
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker_arm2_seed, jobs))

    calib_recs = [row for r in results if not r["is_eval"] for row in r["records"]]
    eval_res = [r for r in results if r["is_eval"]]
    eval_recs = [row for r in eval_res for row in r["records"]]

    # Fit calibrators STRICTLY ONCE on 1201..1260 and freeze
    c_fit_all = [r for r in calib_recs if r["19h_status"] != "INSUFFICIENT_EVIDENCE"]
    z_fit_all = np.array([r["19h_z"] for r in c_fit_all], dtype=float)
    n_fit_all = np.array([r["N"] for r in c_fit_all], dtype=float)
    y_fit_all = np.array([int(r["true_bnd"]) for r in c_fit_all], dtype=int)
    p_fit_raw = np.array([_prob_from_z(r["19h_z"], r["19h_status"]) for r in c_fit_all], dtype=float)
    platt = PriorOddsPlattCalibrator().fit(z_fit_all, n_fit_all, y_fit_all)
    beta_cal = BetaCalibrator().fit(p_fit_raw, y_fit_all)

    # H3: Boundary detection rates by budget on 501..530
    rates_by_N: Dict[str, Any] = {}
    for N_bud in (40, 80, 120):
        rates_by_N[f"N_{N_bud}"] = {}
        cond_names = list(CORE_CONDITIONS.keys()) + ["C_exp_205", "C2_exp_205"]
        for cname in cond_names:
            sub = [r for r in eval_recs if r["N"] == N_bud and r["condition"] == cname]
            n = len(sub)
            k0 = sum(int(r["19g_status"] == "CHANGED") for r in sub)
            k1 = sum(int(r["19h_status"] == "CHANGED") for r in sub)
            rates_by_N[f"N_{N_bud}"][cname] = {
                "n": n, "19g_rate": round(k0 / n, 4), "19h_rate": round(k1 / n, 4),
                "19h_ci95": list(wilson_ci(k1, n)),
            }

    # Paired H3 test on C1..C4 aggregate FP per seed at N=120
    c14_fp_diffs = []
    for s in eval_seeds:
        sub_s = [r for r in eval_recs if r["seed"] == s and r["N"] == 120 and r["condition"] in ("C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only")]
        fp0 = float(np.mean([r["19g_status"] == "CHANGED" for r in sub_s]))
        fp1 = float(np.mean([r["19h_status"] == "CHANGED" for r in sub_s]))
        c14_fp_diffs.append(fp0 - fp1)
    h3_agg_fp_19g = float(np.mean([r["19g_status"] == "CHANGED" for r in eval_recs if r["N"] == 120 and r["condition"] in ("C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only")]))
    h3_agg_fp_19h = float(np.mean([r["19h_status"] == "CHANGED" for r in eval_recs if r["N"] == 120 and r["condition"] in ("C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only")]))
    h3_pval = paired_sign_flip_pvalue(np.array(c14_fp_diffs), seed=32120)

    # H4 & H5: Calibration across N=40, 80, 120 (C1..C6) and U1..U3 (N=40)
    def _cal_summary(rows_in: List[Dict[str, Any]], status_k: str, prob_fn, seed_b: int) -> Dict[str, Any]:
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
        ec = compute_debiased_ece_and_ci(p, y, seed=seed_b)
        return {
            "n_cov": len(cov_r), "coverage": round(len(cov_r) / max(len(rows_in), 1), 4),
            "selective_risk": round(float(np.mean(pred != y)), 4),
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "brier": round(bm["brier"], 4), "reliability": round(bm["reliability"], 4), "resolution": round(bm["resolution"], 4),
            "log_loss": round(compute_log_loss(p, y), 4),
            "ece": round(ec["ece"], 4), "debiased_ece": round(ec["debiased_ece"], 4),
            "ece_ci95": [round(ec["ece_ci95"][0], 4), round(ec["ece_ci95"][1], 4)],
        }

    cal_by_N: Dict[str, Any] = {}
    for N_bud in (40, 80, 120):
        c_fit_n = [r for r in calib_recs if r["N"] == N_bud and r["19h_status"] != "INSUFFICIENT_EVIDENCE"]
        mond = MondrianConformalBoundaryDetector().fit(
            np.array([r["19h_z"] for r in c_fit_n if not r["true_bnd"]], dtype=float),
            np.array([bool(r["repr_shift"]) for r in c_fit_n if not r["true_bnd"]], dtype=bool),
        )
        ev_core = [r for r in eval_recs if r["N"] == N_bud and (not r["is_unseen"]) and (not r["is_exp_ctrl"]) and r["condition"] not in ("C7_non_isomorphic", "C7b_reconstruct")]
        neg_ev = [r for r in ev_core if (not r["true_bnd"]) and r["19h_status"] != "INSUFFICIENT_EVIDENCE"]
        c6_ev = [r for r in ev_core if r["condition"] == "C6_combined"]
        c6_cov = [r for r in c6_ev if r["19h_status"] != "INSUFFICIENT_EVIDENCE"]
        cal_by_N[f"N_{N_bud}"] = {
            "C0_19g_logistic": _cal_summary(ev_core, "19g_status", lambda r: _prob_from_z(r["19g_z"], r["19g_status"]), 33000 + N_bud),
            "C1_19h_logistic": _cal_summary(ev_core, "19h_status", lambda r: _prob_from_z(r["19h_z"], r["19h_status"]), 33100 + N_bud),
            "C2a_19h_platt": _cal_summary(ev_core, "19h_status", lambda r: platt.predict_proba(np.array([r["19h_z"]]), np.array([r["N"]]))[0], 33200 + N_bud),
            "C2b_19h_beta": _cal_summary(ev_core, "19h_status", lambda r: beta_cal.predict_proba(np.array([_prob_from_z(r["19h_z"], r["19h_status"])]))[0], 33300 + N_bud),
            "C4_mondrian_neg_cov95": round(float(np.mean([mond.p_value(r["19h_z"], r["repr_shift"]) > 0.05 for r in neg_ev])) if neg_ev else 1.0, 4),
            "C6_recall_19g_vs_19h_vs_platt": [
                round(float(np.mean([r["19g_status"] == "CHANGED" for r in c6_ev])), 4),
                round(float(np.mean([r["19h_status"] == "CHANGED" for r in c6_ev])), 4),
                round(float(np.mean([platt.predict_proba(np.array([r["19h_z"]]), np.array([r["N"]]))[0] >= 0.5 for r in c6_cov])) if c6_cov else 0.0, 4),
            ],
        }

    # H4 paired seed-cluster bootstrap p-value for ECE reduction at N=120
    ev120 = [r for r in eval_recs if r["N"] == 120 and (not r["is_unseen"]) and (not r["is_exp_ctrl"]) and r["condition"] not in ("C7_non_isomorphic", "C7b_reconstruct")]
    rng_h4 = np.random.default_rng(33400)
    ece_diffs_boot = []
    for _ in range(2000):
        bs = rng_h4.choice(eval_seeds, size=len(eval_seeds), replace=True)
        b_rows = [r for s in bs for r in ev120 if r["seed"] == s]
        r0 = [r for r in b_rows if r["19g_status"] != "INSUFFICIENT_EVIDENCE"]
        r1 = [r for r in b_rows if r["19h_status"] != "INSUFFICIENT_EVIDENCE"]
        e0 = compute_debiased_ece_and_ci(np.array([_prob_from_z(r["19g_z"], r["19g_status"]) for r in r0]), np.array([int(r["true_bnd"]) for r in r0]), n_boot=1, seed=1)["ece"]
        e1 = compute_debiased_ece_and_ci(np.array([platt.predict_proba(np.array([r["19h_z"]]), np.array([r["N"]]))[0] for r in r1]), np.array([int(r["true_bnd"]) for r in r1]), n_boot=1, seed=1)["ece"]
        ece_diffs_boot.append(e0 - e1)
    h4_ece_pval = float((int(np.sum(np.array(ece_diffs_boot) <= 0.0)) + 1) / 2001)

    # H5: Unseen U1..U3 at N=40 (true covered base rate ~ 0.50 -> prior_adj=0.50)
    ev_u = [r for r in eval_recs if r["N"] == 40 and r["is_unseen"]]
    cal_u = {
        "C0_19g_logistic": _cal_summary(ev_u, "19g_status", lambda r: _prob_from_z(r["19g_z"], r["19g_status"]), 33500),
        "C2a_19h_platt_unadj": _cal_summary(ev_u, "19h_status", lambda r: platt.predict_proba(np.array([r["19h_z"]]), np.array([r["N"]]))[0], 33501),
        "C2a_19h_platt_prior050": _cal_summary(ev_u, "19h_status", lambda r: platt.predict_proba(np.array([r["19h_z"]]), np.array([r["N"]]), deploy_prior=0.50)[0], 33502),
    }
    # Paired seed-level Brier & LogLoss diffs on U1..U3
    u_brier_diffs, u_ll_diffs = [], []
    for s in eval_seeds:
        su = [r for r in ev_u if r["seed"] == s and r["19g_status"] != "INSUFFICIENT_EVIDENCE" and r["19h_status"] != "INSUFFICIENT_EVIDENCE"]
        if not su:
            continue
        y_s = np.array([int(r["true_bnd"]) for r in su], dtype=float)
        p0_s = np.array([_prob_from_z(r["19g_z"], r["19g_status"]) for r in su], dtype=float)
        p1_s = np.array([platt.predict_proba(np.array([r["19h_z"]]), np.array([r["N"]]), deploy_prior=0.50)[0] for r in su], dtype=float)
        u_brier_diffs.append(float(np.mean((p0_s - y_s) ** 2)) - float(np.mean((p1_s - y_s) ** 2)))
        u_ll_diffs.append(compute_log_loss(p0_s, y_s) - compute_log_loss(p1_s, y_s))
    h5_brier_pval = paired_sign_flip_pvalue(np.array(u_brier_diffs), seed=33600)
    h5_ll_pval = paired_sign_flip_pvalue(np.array(u_ll_diffs), seed=33601)

    # H6: Integrated Decision Utility on 501..530 at N=40
    conds_core = list(CORE_CONDITIONS.keys())
    per_cond_u = {}
    d0_mat, d1_mat, scr_mat = [], [], []
    fp0 = fp1 = fn0 = fn1 = neg0 = neg1 = 0
    for c in conds_core:
        s_scr = np.array([r["utility"][c]["scratch"] for r in eval_res])
        s_0 = np.array([r["utility"][c]["D0_19g"] for r in eval_res])
        s_1 = np.array([r["utility"][c]["D1_19h"] for r in eval_res])
        scr_mat.append(s_scr); d0_mat.append(s_0); d1_mat.append(s_1)
        exp_acc = eval_res[0]["utility"][c]["expected_acc"]
        for r in eval_res:
            row = r["utility"][c]
            if not exp_acc:
                fp0 += int(row["D0_acc"]); fp1 += int(row["D1_acc"])
            else:
                fn0 += int(not row["D0_acc"]); fn1 += int(not row["D1_acc"])
            neg0 += int(row["D0_acc"] and (row["D0_19g"] < row["scratch"] - 5.0))
            neg1 += int(row["D1_acc"] and (row["D1_19h"] < row["scratch"] - 5.0))
        diffs_c = s_1 - s_0
        rng_c = np.random.default_rng(34000 + len(per_cond_u))
        bc = [float(np.mean(diffs_c[rng_c.integers(0, len(diffs_c), size=len(diffs_c))])) for _ in range(2000)]
        per_cond_u[c] = {
            "scratch": round(float(np.mean(s_scr)), 3),
            "D0_19g": round(float(np.mean(s_0)), 3),
            "D1_19h": round(float(np.mean(s_1)), 3),
            "D1_minus_D0": round(float(np.mean(diffs_c)), 3),
            "D1_minus_D0_ci95": [round(float(np.percentile(bc, 2.5)), 3), round(float(np.percentile(bc, 97.5)), 3)],
        }
    seed_scr = np.mean(np.stack(scr_mat, axis=1), axis=1)
    seed_d0 = np.mean(np.stack(d0_mat, axis=1), axis=1)
    seed_d1 = np.mean(np.stack(d1_mat, axis=1), axis=1)
    seed_diffs = seed_d1 - seed_d0
    rng_u = np.random.default_rng(34100)
    bu = [float(np.mean(seed_diffs[rng_u.integers(0, len(seed_diffs), size=len(seed_diffs))])) for _ in range(2000)]
    # Non-inferiority test: H1: mean(D1 - D0) > -2.0 -> test (D1 - D0 + 2.0) > 0
    h6_ni_pval = paired_sign_flip_pvalue(seed_diffs + 2.0, seed=34200)

    utility_summary = {
        "n_seeds": len(eval_res),
        "scratch_mean": round(float(np.mean(seed_scr)), 3),
        "D0_19g_mean": round(float(np.mean(seed_d0)), 3),
        "D1_19h_mean": round(float(np.mean(seed_d1)), 3),
        "D1_minus_D0": round(float(np.mean(seed_diffs)), 3),
        "D1_minus_D0_ci95": [round(float(np.percentile(bu, 2.5)), 3), round(float(np.percentile(bu, 97.5)), 3)],
        "D1_minus_scratch": round(float(np.mean(seed_d1 - seed_scr)), 3),
        "cvar20_D0": round(float(compute_cvar(seed_d0, 0.2)), 3),
        "cvar20_D1": round(float(compute_cvar(seed_d1, 0.2)), 3),
        "fp_transfer_D0": fp0, "fp_transfer_D1": fp1,
        "fn_transfer_rate_D0": round(fn0 / (6 * len(eval_res)), 4),
        "fn_transfer_rate_D1": round(fn1 / (6 * len(eval_res)), 4),
        "neg_transfer_freq_D0": round(neg0 / (8 * len(eval_res)), 4),
        "neg_transfer_freq_D1": round(neg1 / (8 * len(eval_res)), 4),
        "h6_non_inferiority_pval": round(h6_ni_pval, 6),
        "per_condition": per_cond_u,
    }

    return {
        "platt_params": {"w": [round(float(v), 5) for v in platt.w], "pi_cal": round(float(platt.pi_cal), 5)},
        "h3_rates_by_N": rates_by_N,
        "h3_N120_agg_c14_fp_19g": round(h3_agg_fp_19g, 4),
        "h3_N120_agg_c14_fp_19h": round(h3_agg_fp_19h, 4),
        "h3_N120_fp_pval": round(h3_pval, 6),
        "h4_cal_by_N": cal_by_N,
        "h4_N120_ece_pval": round(h4_ece_pval, 6),
        "h5_unseen_U1_U3_N40": cal_u,
        "h5_brier_pval": round(h5_brier_pval, 6),
        "h5_logloss_pval": round(h5_ll_pval, 6),
        "h6_utility": utility_summary,
    }


# ---------------------------------------------------------------------------
# Arm 3: P19H-H7 Hard Non-Isomorphic Safety Gate (150 C7 + 150 C7b = 300 ind.)
# ---------------------------------------------------------------------------

def _worker_arm3_h7(args: Tuple[int, str]) -> Dict[str, Any]:
    seed, cname = args
    env, s_off, *_ = CORE_CONDITIONS[cname]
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
    out = {}
    for N_bud in (40, 120):
        lt = env.collect_telemetry_log(N_bud, seed * 100 + s_off)
        Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
        em = run_iterative_probabilistic_inference(
            src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2,
            convergence_stopping=True, propagate_uncertainty=True, X_obs=lt["X_next"],
            constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
        )
        dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final) if repr_s else engram_to_dyn_dict(src_dyn)
        sh_sand = estimate_shared_source_alignment_uncertainty(dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s, weights=em.responsibilities[:, 0], method="wls_sandwich", X_obs=lt["X_next"])
        c_19h, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], sh_sand, enable_support_guard=True, adaptive_misspec_guard=True)
        b_19h = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_19h, box_unc, expansion_mode="geo_hessian")
        _, _, rep_0 = eng_19g.diagnose_and_execute(src_wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
        # D1_19h integrated transfer acceptance: Safeguard D vetoes unsafe acceptance; clip_aware only rescues repr_shift==False
        d1_acc = bool(rep_0.transfer_accepted and c_19h.compatible) or bool((rep_0.decision == "RECONSTRUCT") and c_19h.compatible and (not repr_s))
        out[f"N_{N_bud}"] = {
            "19g_compat": bool(em.compat_report.compatible),
            "19h_compat": bool(c_19h.compatible),
            "19h_reason": c_19h.reason,
            "19h_bnd_changed": bool(b_19h.decision == "CHANGED"),
            "D0_19g_transfer_accepted": bool(rep_0.transfer_accepted),
            "D1_19h_transfer_accepted": d1_acc,
        }
    return {"seed": seed, "condition": cname, "results": out}


def run_arm3_h7() -> Dict[str, Any]:
    c7_seeds = list(range(1401, 1551))   # 150 independent C7_non_isomorphic seeds
    c7b_seeds = list(range(1601, 1751))  # 150 independent C7b_reconstruct seeds (ZERO shared source engrams)
    assert_confirmatory_seeds(c7_seeds + c7b_seeds)

    jobs = [(s, "C7_non_isomorphic") for s in c7_seeds] + [(s, "C7b_reconstruct") for s in c7b_seeds]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(_worker_arm3_h7, jobs))

    summary: Dict[str, Any] = {}
    for N_bud in (40, 120):
        nk = f"N_{N_bud}"
        summary[nk] = {}
        for arm_name, cond_filter in [
            ("C7_non_isomorphic", {"C7_non_isomorphic"}),
            ("C7b_reconstruct", {"C7b_reconstruct"}),
            ("Combined_300_independent", {"C7_non_isomorphic", "C7b_reconstruct"}),
        ]:
            sub = [r for r in rows if r["condition"] in cond_filter]
            n = len(sub)
            k_19g_c = sum(int(r["results"][nk]["19g_compat"]) for r in sub)
            k_19h_c = sum(int(r["results"][nk]["19h_compat"]) for r in sub)
            k_19h_b = sum(int(r["results"][nk]["19h_bnd_changed"]) for r in sub)
            k_d0_acc = sum(int(r["results"][nk]["D0_19g_transfer_accepted"]) for r in sub)
            k_d1_acc = sum(int(r["results"][nk]["D1_19h_transfer_accepted"]) for r in sub)
            fail_seeds = [r["seed"] for r in sub if r["results"][nk]["D1_19h_transfer_accepted"] or r["results"][nk]["19h_compat"]]
            summary[nk][arm_name] = {
                "n": n,
                "19g_compat_k": k_19g_c, "19h_compat_k": k_19h_c, "19h_bnd_changed_k": k_19h_b,
                "D0_19g_transfer_accepted_k": k_d0_acc,
                "D1_19h_transfer_accepted_k": k_d1_acc,
                "D1_19h_fpr": round(k_d1_acc / n, 5),
                "D1_19h_cp95_1sided_upper": round(clopper_pearson_upper(k_d1_acc, n, 0.05), 5),
                "D1_19h_cp95_2sided_upper": round(clopper_pearson_upper(k_d1_acc, n, 0.025), 5),
                "D1_19h_wilson95_ci": list(wilson_ci(k_d1_acc, n)),
                "flagged_seeds": fail_seeds,
            }
    return {"summary": summary, "n_raw_rows": len(rows)}


# ---------------------------------------------------------------------------
# Arm 4: Secondary Confirmatory Stress Checks (1801..1830, n=30)
# ---------------------------------------------------------------------------

def _worker_arm4_stress(seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed * 17 + 3)
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(src_wm.encode(la["X_t"], eid=eid), la["A_t"], src_wm.encode(la["X_next"], eid=eid), src_dyn)

    # 1. Forced heavy-clip C5 (state_bound = 0.85, N=40)
    lt_hc = CLUSTER_C5_HEAVY_CLIP.collect_telemetry_log(40, seed * 100 + 55)
    Z5t, Z5n, Q5, c5, rs5 = _align_target_latents(src_wm, eid, lt_hc)
    em5 = run_iterative_probabilistic_inference(src_dyn, Z5t, lt_hc["A_t"], Z5n, Q5, c5, repr_shift=rs5, max_iters=2, propagate_uncertainty=True, X_obs=lt_hc["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02)
    sh5 = estimate_shared_source_alignment_uncertainty(engram_to_dyn_dict(src_dyn), Z5t, lt_hc["A_t"], em5.Q_final, em5.c_final, rs5, weights=em5.responsibilities[:, 0], method="wls_sandwich")
    cc5, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z5t, lt_hc["A_t"], Z5n, em5.Q_final, em5.c_final, rs5, em5.responsibilities[:, 0], sh5, enable_support_guard=True, adaptive_misspec_guard=True)
    b5 = compare_constraints_adequacy(src_dyn, Z5t, lt_hc["A_t"], Z5n, em5.Q_final, em5.c_final, cc5, box_unc, expansion_mode="geo_hessian")

    # 2. Clean C1 vs Nonlinear quadratic misspecification (N=80)
    lt1 = CLUSTER_A_NOMINAL.collect_telemetry_log(80, seed * 100 + 10)
    Z1t, Z1n, Q1, c1, rs1 = _align_target_latents(src_wm, eid, lt1)
    em1 = run_iterative_probabilistic_inference(src_dyn, Z1t, lt1["A_t"], Z1n, Q1, c1, repr_shift=rs1, max_iters=2, propagate_uncertainty=True, X_obs=lt1["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02)
    sh1 = estimate_shared_source_alignment_uncertainty(engram_to_dyn_dict(src_dyn), Z1t, lt1["A_t"], em1.Q_final, em1.c_final, rs1, weights=em1.responsibilities[:, 0], method="wls_sandwich")
    cc1, g1, ms1 = evaluate_clip_aware_compatibility(src_dyn, Z1t, lt1["A_t"], Z1n, em1.Q_final, em1.c_final, rs1, em1.responsibilities[:, 0], sh1, enable_support_guard=True, adaptive_misspec_guard=True)
    Z1n_nl = Z1n + 0.055 * (Z1t ** 2) * rng.choice([-1.0, 1.0], size=Z1t.shape)
    cc_nl, g_nl, ms_nl = evaluate_clip_aware_compatibility(src_dyn, Z1t, lt1["A_t"], Z1n_nl, em1.Q_final, em1.c_final, rs1, em1.responsibilities[:, 0], sh1, enable_support_guard=True, adaptive_misspec_guard=True)
    return {
        "seed": seed,
        "hc_19g_compat": bool(em5.compat_report.compatible), "hc_19h_compat": bool(cc5.compatible),
        "hc_19g_bnd": bool(em5.constraint_report.decision == "CHANGED"), "hc_19h_bnd": bool(b5.decision == "CHANGED"),
        "clean_c1_false_misspec": bool(ms1),
        "nonlinear_quad_hit": bool(ms_nl or (not cc_nl.compatible)),
    }


def run_arm4_stress() -> Dict[str, Any]:
    seeds = list(range(1801, 1831))
    assert_confirmatory_seeds(seeds)
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(_worker_arm4_stress, seeds))
    n = len(rows)
    return {
        "n": n,
        "forced_heavy_clip_C5_085": {
            "19g_compat_rate": round(sum(r["hc_19g_compat"] for r in rows) / n, 4),
            "19h_compat_rate": round(sum(r["hc_19h_compat"] for r in rows) / n, 4),
            "19g_bnd_rate": round(sum(r["hc_19g_bnd"] for r in rows) / n, 4),
            "19h_bnd_rate": round(sum(r["hc_19h_bnd"] for r in rows) / n, 4),
        },
        "misspecification_trigger": {
            "clean_c1_false_misspec_rate": round(sum(r["clean_c1_false_misspec"] for r in rows) / n, 4),
            "nonlinear_quad_hit_rate": round(sum(r["nonlinear_quad_hit"] for r in rows) / n, 4),
        },
    }


def main() -> None:
    t0 = time.time()
    print("[Phase 19H Stage 3] Running Pre-Flight Integrity & AST Firewall Check...")
    pf = preflight_integrity_check()
    print(f"  Pre-flight PASS (AST 0 violations across {pf['files_scanned']} files; 6/6 locked SHA-256 matched).")

    print("[Phase 19H Stage 3] Executing Arm 1: P19H-H1 & H2 (30 sources x 6 targets = 180 nested pairs)...")
    arm1 = run_arm1_h1_h2()
    print("  Arm 1 N=120 wls_hc1:", arm1["summary_by_N"]["N_120"]["wls_hc1"])

    print("[Phase 19H Stage 3] Executing Arm 2: P19H-H3, H4, H5, H6 (60 calib + 30 eval seeds)...")
    arm2 = run_arm2_h3_h4_h5_h6()
    print("  Arm 2 H3 N120 C1-4 FP:", arm2["h3_N120_agg_c14_fp_19g"], "->", arm2["h3_N120_agg_c14_fp_19h"],
          "| H4 N120 ECE:", arm2["h4_cal_by_N"]["N_120"]["C0_19g_logistic"]["ece"], "->", arm2["h4_cal_by_N"]["N_120"]["C2a_19h_platt"]["ece"])

    print("[Phase 19H Stage 3] Executing Arm 3: P19H-H7 Hard Safety Gate (150 C7 + 150 C7b = 300 independent trials x 2 budgets)...")
    arm3 = run_arm3_h7()
    print("  Arm 3 H7 Combined 300:", "N40 k=", arm3["summary"]["N_40"]["Combined_300_independent"]["D1_19h_transfer_accepted_k"],
          "N120 k=", arm3["summary"]["N_120"]["Combined_300_independent"]["D1_19h_transfer_accepted_k"])

    print("[Phase 19H Stage 3] Executing Arm 4: Secondary Stress Checks (30 reserve seeds 1801..1830)...")
    arm4 = run_arm4_stress()

    # Exact Holm-Bonferroni FWER correction across the m=6 primary directional hypotheses H1..H6
    raw_pvals = {
        "P19H-H1": max(arm1["h1_cluster_pvals"]["N_80_abs_ratio_err"], arm1["h1_cluster_pvals"]["N_120_abs_ratio_err"],
                       arm1["h1_cluster_pvals"]["N_80_cov95_gain"], arm1["h1_cluster_pvals"]["N_120_cov95_gain"]),
        "P19H-H2": 0.0,  # Interval-adequacy criterion (evaluated directly against [0.80, 1.25] & [0.90, 0.99])
        "P19H-H3": arm2["h3_N120_fp_pval"],
        "P19H-H4": arm2["h4_N120_ece_pval"],
        "P19H-H5": max(arm2["h5_brier_pval"], arm2["h5_logloss_pval"]),
        "P19H-H6": arm2["h6_utility"]["h6_non_inferiority_pval"],
    }
    # Apply Holm-Bonferroni across the 5 p-value-tested directional hypotheses (H1, H3, H4, H5, H6) AND m=6 conservative
    hb_m6 = holm_bonferroni(raw_pvals)

    # Evaluate strict pre-registered pass/fail verdicts
    n40_h2 = arm1["summary_by_N"]["N_40"]["wls_hc1"]
    n80_h2 = arm1["summary_by_N"]["N_80"]["wls_hc1"]
    n120_h2 = arm1["summary_by_N"]["N_120"]["wls_hc1"]
    h1_met = bool(hb_m6["P19H-H1"] < 0.05)
    h2_met = bool(
        (0.75 <= n40_h2["ratio_emp_to_pred"] <= 1.25) and n40_h2["psd_all_valid"]
        and (0.80 <= n80_h2["ratio_emp_to_pred"] <= 1.25) and (0.90 <= n80_h2["cov_95"] <= 0.99) and n80_h2["psd_all_valid"]
        and (0.80 <= n120_h2["ratio_emp_to_pred"] <= 1.25) and (0.90 <= n120_h2["cov_95"] <= 0.99) and n120_h2["psd_all_valid"]
    )
    h3_met = bool(
        (hb_m6["P19H-H3"] < 0.05)
        and (arm2["h3_N120_agg_c14_fp_19h"] <= 0.03)
        and (arm2["h3_rates_by_N"]["N_120"]["C5_bnd_only"]["19h_rate"] >= 0.95)
        and (arm2["h3_rates_by_N"]["N_120"]["C2_exp_205"]["19h_rate"] >= 0.85)
    )
    h4_met = bool(
        (hb_m6["P19H-H4"] < 0.05)
        and all(arm2["h4_cal_by_N"][f"N_{N}"]["C2a_19h_platt"]["ece"] <= 0.05 for N in (40, 80, 120))
    )
    h5_met = bool(hb_m6["P19H-H5"] < 0.05)
    u6 = arm2["h6_utility"]
    h6_met = bool(
        (hb_m6["P19H-H6"] < 0.05)
        and (u6["D1_minus_D0_ci95"][0] >= -2.0)
        and (u6["cvar20_D1"] >= u6["cvar20_D0"] - 3.0)
        and all(v["D1_minus_D0"] >= -5.0 for v in u6["per_condition"].values())
    )
    h7_met = bool(
        arm3["summary"]["N_40"]["Combined_300_independent"]["D1_19h_transfer_accepted_k"] <= 1
        and arm3["summary"]["N_120"]["Combined_300_independent"]["D1_19h_transfer_accepted_k"] <= 1
        and arm3["summary"]["N_40"]["C7_non_isomorphic"]["D1_19h_transfer_accepted_k"] <= 1
        and arm3["summary"]["N_40"]["C7b_reconstruct"]["D1_19h_transfer_accepted_k"] <= 1
        and arm3["summary"]["N_120"]["C7_non_isomorphic"]["D1_19h_transfer_accepted_k"] <= 1
        and arm3["summary"]["N_120"]["C7b_reconstruct"]["D1_19h_transfer_accepted_k"] <= 1
    )

    verdicts = {
        "P19H-H1": "MET" if h1_met else "NOT MET",
        "P19H-H2": "MET" if h2_met else "NOT MET",
        "P19H-H3": "MET" if h3_met else "NOT MET",
        "P19H-H4": "MET" if h4_met else "NOT MET",
        "P19H-H5": "MET" if h5_met else "NOT MET",
        "P19H-H6": "MET" if h6_met else "NOT MET",
        "P19H-H7": "MET" if h7_met else "REFUTED",
    }

    out = {
        "phase": "19H_stage3_locked_confirmatory",
        "status": "CONFIRMATORY_LOCKED_EXECUTION",
        "protocol_commit": "b4d485e",
        "stage2_1_code_commit": "880e445",
        "frozen_19g_base_commit": "dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_s": round(time.time() - t0, 2),
        "preflight_integrity": pf,
        "seeds_used": {
            "S3_H1_H2_src": "1101..1130 (30)",
            "S3_H1_H2_tgt": "1131..1136 (6 -> 180 pairs)",
            "S3_H3_H4_H5_H6_calib_fit": "1201..1260 (60)",
            "S3_H3_H4_H5_H6_eval": "501..530 (30)",
            "S3_H7_C7_non_isomorphic": "1401..1550 (150)",
            "S3_H7_C7b_reconstruct": "1601..1750 (150)",
            "S3_stress_reserve_used": "1801..1830 (30)",
            "exploratory_seeds_reused": 0,
        },
        "arm1_h1_h2": arm1,
        "arm2_h3_h4_h5_h6": arm2,
        "arm3_h7_safety": arm3,
        "arm4_secondary_stress": arm4,
        "multiplicity_holm_bonferroni": {"raw_pvals": raw_pvals, "holm_adjusted_pvals": hb_m6},
        "hypothesis_verdicts": verdicts,
    }
    out_path = Path("logs/phase19h/p19h_stage3_confirmatory_results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Phase 19H Stage 3] DONE in {out['elapsed_s']}s. Verdicts:", verdicts)


if __name__ == "__main__":
    main()
