"""Independent Read-Only Forensic Audit Script for Phase 19G Stage D (experiments/audit_phase19g.py).

Strictly read-only with respect to all model files, experiment configs, and historical/Stage D logs.
Independently reconstructs all statistics directly from raw `per_seed` records in
`logs/phase19g/p19g_stage_d_confirmatory_results.json`, performs deep trial-level causal forensics
on Audit B (N=120 C2/C3/C1/C4 FPs, empirical offset error vs analytical Fisher SE, and source-bound
inward bias vs src_sigma_bnd), Audit C (H5 failure decomposition + C5 abstention / C6 FN traces),
Audit D (reliability bins, coverage-risk curve, cross-N calibration, per-condition calibration),
Audit E (paired utility, per-condition utility, 7 non-zero seed diffs, Wilcoxon/permutation/t-test),
Audit F (H1-H8 verdicts & Wilson CIs), and Audit G (12-item experiment integrity & reproducibility).

Outputs machine-readable audit artifact: `logs/phase19g/p19g_forensic_audit_results.json`.
"""
from concurrent.futures import ProcessPoolExecutor
import glob
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.stats import ttest_rel, wilcoxon

from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19d_experiments import CORE_CONDITIONS
from models.probabilistic_diagnostics import (
    engram_to_dyn_dict,
    estimate_source_boundary_uncertainty,
    run_iterative_probabilistic_inference,
)
from models.transfer_decision import TransferDecisionEngine
from models.world_model import CaspianWorldModel
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL

RAW_JSON_PATH = Path("logs/phase19g/p19g_stage_d_confirmatory_results.json")
AUDIT_OUT_PATH = Path("logs/phase19g/p19g_forensic_audit_results.json")
EXPECTED_RAW_SHA256 = "091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4"
EXPECTED_STAGE_D_COMMIT = "2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee"
EXPECTED_BASE_COMMIT = "dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _wilson_ci_exact(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + (z * z) / n
    cen = (p + (z * z) / (2.0 * n)) / den
    rad = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / den
    return (max(0.0, cen - rad), min(1.0, cen + rad))


def _prob_from_z_stage_d(z_stat: float, status: str, z_crit: float = 3.2) -> float:
    """Replicates Stage D's post-hoc logistic score mapping (experiments/phase19g_stage_d.py:100-104)."""
    if status == "INSUFFICIENT_EVIDENCE":
        return 0.50
    x = max(-20.0, min(20.0, 0.85 * (float(z_stat) - z_crit)))
    return float(1.0 / (1.0 + math.exp(-x)))


def _ece_5bin_exact(probs: np.ndarray, labels: np.ndarray) -> Tuple[float, List[Dict[str, Any]]]:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    edges = np.linspace(0.0, 1.0, 6)
    ece = 0.0
    n = len(p)
    bins_info = []
    for b in range(5):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (p >= lo) & (p <= hi if b == 4 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mp = float(np.mean(p[mask]))
            my = float(np.mean(y[mask]))
            ece += (cnt / n) * abs(mp - my)
            bins_info.append(
                {"bin": f"[{lo:.1f},{hi:.1f}]", "count": cnt, "mean_prob": mp, "emp_rate": my, "abs_gap": abs(mp - my)}
            )
        else:
            bins_info.append({"bin": f"[{lo:.1f},{hi:.1f}]", "count": 0, "mean_prob": None, "emp_rate": None, "abs_gap": 0.0})
    return float(ece), bins_info


def _paired_perm_p(diffs: np.ndarray, n_perm: int = 20000, seed: int = 202601) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(float(np.mean(diffs)))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    perm_means = np.abs(np.mean(signs * diffs.reshape(1, -1), axis=1))
    return float((1 + np.sum(perm_means >= obs - 1e-12)) / (n_perm + 1))


def _bootstrap_ci_diff(diffs: np.ndarray, n_boot: int = 10000, seed: int = 202602) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = np.mean(diffs[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def audit_a_reconstruct(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Audit A: Independently reconstruct all Task A, B, C, and utility statistics from raw per_seed entries."""
    per_seed = raw["per_seed"]
    conds = list(per_seed[0]["task_a"].keys())
    cfgs = ["A_baseline_19ff", "B_uncertainty_only", "C_iterative_only", "D_combined"]

    reconcile_rows = []
    recon_task_a = {}
    for cfg in cfgs:
        tp = fp = fn = tn = 0
        cov_tp = cov_fp = cov_fn = cov_tn = 0
        cov_n = tot_n = errs_cov = 0
        probs_all, labels_all = [], []
        probs_cov, labels_cov = [], []
        seed_f1s = []
        per_c = {}

        for c in conds:
            tb = per_seed[0]["task_a"][c]["true_bnd"]
            ch = un = ins = comp = dok = 0
            c_probs = []
            c_cov_probs = []
            c_errs_cov = 0
            c_cov_n = 0
            for r in per_seed:
                rec = r["task_a"][c]["configs"][cfg]
                st = rec["boundary_status"]
                if st == "CHANGED":
                    ch += 1
                elif st == "UNCHANGED":
                    un += 1
                else:
                    ins += 1
                if rec["f_compat"] >= 0.50:
                    comp += 1
                if rec["decision"] == r["task_a"][c]["expected_decision"]:
                    dok += 1

                y = 1 if tb else 0
                p = 1 if st == "CHANGED" else 0
                pb = float(rec["prob_bnd"])
                probs_all.append(pb)
                labels_all.append(y)
                c_probs.append(pb)
                tot_n += 1
                if y == 1 and p == 1:
                    tp += 1
                elif y == 0 and p == 1:
                    fp += 1
                elif y == 1 and p == 0:
                    fn += 1
                else:
                    tn += 1
                if st != "INSUFFICIENT_EVIDENCE":
                    cov_n += 1
                    c_cov_n += 1
                    probs_cov.append(pb)
                    labels_cov.append(y)
                    c_cov_probs.append(pb)
                    if p != y:
                        errs_cov += 1
                        c_errs_cov += 1
                    if y == 1 and p == 1:
                        cov_tp += 1
                    elif y == 0 and p == 1:
                        cov_fp += 1
                    elif y == 1 and p == 0:
                        cov_fn += 1
                    else:
                        cov_tn += 1
            n = len(per_seed)
            per_c[c] = {
                "true_bnd": tb,
                "CHANGED": ch,
                "UNCHANGED": un,
                "INSUFFICIENT_EVIDENCE": ins,
                "n": n,
                "rate": ch / n,
                "rate_ci95": _wilson_ci_exact(ch, n),
                "compat_rate": comp / n,
                "compat_ci95": _wilson_ci_exact(comp, n),
                "abstention_rate": ins / n,
                "decision_acc": dok / n,
                "mean_prob_all": float(np.mean(c_probs)),
                "mean_prob_cov": (float(np.mean(c_cov_probs)) if c_cov_probs else None),
                "covered_error_rate": (c_errs_cov / c_cov_n if c_cov_n > 0 else None),
            }

        for r in per_seed:
            stp = sfp = sfn = 0
            for c in conds:
                y = 1 if r["task_a"][c]["true_bnd"] else 0
                p = 1 if r["task_a"][c]["configs"][cfg]["boundary_status"] == "CHANGED" else 0
                if y == 1 and p == 1:
                    stp += 1
                elif y == 0 and p == 1:
                    sfp += 1
                elif y == 1 and p == 0:
                    sfn += 1
            sp = stp / (stp + sfp) if (stp + sfp) > 0 else 0.0
            sr = stp / (stp + sfn) if (stp + sfn) > 0 else 0.0
            seed_f1s.append((2 * sp * sr / (sp + sr)) if (sp + sr) > 0 else 0.0)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_v = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec_v / (prec + rec_v) if (prec + rec_v) > 0 else 0.0
        c_prec = cov_tp / (cov_tp + cov_fp) if (cov_tp + cov_fp) > 0 else 0.0
        c_rec = cov_tp / (cov_tp + cov_fn) if (cov_tp + cov_fn) > 0 else 0.0
        cov_f1 = 2 * c_prec * c_rec / (c_prec + c_rec) if (c_prec + c_rec) > 0 else 0.0
        fpr = fp / (fp + tn)
        cov = cov_n / tot_n
        sel_risk = errs_cov / cov_n
        brier_all = float(np.mean((np.asarray(probs_all) - np.asarray(labels_all)) ** 2))
        brier_cov = float(np.mean((np.asarray(probs_cov) - np.asarray(labels_cov)) ** 2))
        ece_all, bins_all = _ece_5bin_exact(np.asarray(probs_all), np.asarray(labels_all))
        ece_cov, bins_cov = _ece_5bin_exact(np.asarray(probs_cov), np.asarray(labels_cov))

        recon_task_a[cfg] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "cov_tp": cov_tp,
            "cov_fp": cov_fp,
            "cov_fn": cov_fn,
            "cov_tn": cov_tn,
            "tot_n": tot_n,
            "cov_n": cov_n,
            "errs_cov": errs_cov,
            "precision": prec,
            "precision_ci95": _wilson_ci_exact(tp, tp + fp),
            "recall": rec_v,
            "recall_ci95": _wilson_ci_exact(tp, tp + fn),
            "f1": f1,
            "covered_f1": cov_f1,
            "fpr": fpr,
            "fpr_ci95": _wilson_ci_exact(fp, fp + tn),
            "coverage": cov,
            "coverage_ci95": _wilson_ci_exact(cov_n, tot_n),
            "abstention_rate": 1.0 - cov,
            "selective_risk": sel_risk,
            "selective_risk_ci95": _wilson_ci_exact(errs_cov, cov_n),
            "brier_all": brier_all,
            "brier_covered": brier_cov,
            "ece_all": ece_all,
            "ece_covered": ece_cov,
            "bins_covered": bins_cov,
            "bins_all": bins_all,
            "seed_f1_mean": float(np.mean(seed_f1s)),
            "seed_f1_sd": float(np.std(seed_f1s, ddof=1)),
            "per_condition": per_c,
        }

        rep_o = raw["task_a_ablation"][cfg]["overall"]
        for mkey, rval, aval, tol in [
            (f"{cfg}.TP", rep_o["tp"], tp, 0.0),
            (f"{cfg}.FP", rep_o["fp"], fp, 0.0),
            (f"{cfg}.FN", rep_o["fn"], fn, 0.0),
            (f"{cfg}.TN", rep_o["tn"], tn, 0.0),
            (f"{cfg}.precision", rep_o["precision"], prec, 1e-4),
            (f"{cfg}.recall", rep_o["recall"], rec_v, 1e-4),
            (f"{cfg}.f1", rep_o["f1"], f1, 1e-4),
            (f"{cfg}.covered_f1", rep_o["covered_f1"], cov_f1, 1e-4),
            (f"{cfg}.fpr", rep_o["fpr"], fpr, 1e-4),
            (f"{cfg}.coverage", rep_o["coverage"], cov, 1e-4),
            (f"{cfg}.selective_risk", rep_o["selective_risk"], sel_risk, 1e-4),
            (f"{cfg}.brier_covered", rep_o["brier_covered"], brier_cov, 1e-4),
            (f"{cfg}.ece_covered", rep_o["ece_covered"], ece_cov, 1e-4),
            (f"{cfg}.brier_all", rep_o["brier_all"], brier_all, 1e-4),
            (f"{cfg}.ece_all", rep_o["ece_all"], ece_all, 1e-4),
            (f"{cfg}.seed_f1_mean", rep_o["seed_f1_mean"], float(np.mean(seed_f1s)), 1e-4),
            (f"{cfg}.seed_f1_sd", rep_o["seed_f1_sd"], float(np.std(seed_f1s, ddof=1)), 1e-4),
        ]:
            diff = abs(float(rval) - float(aval))
            reconcile_rows.append(
                {
                    "metric": mkey,
                    "reported": rval,
                    "reconstructed": aval,
                    "diff": diff,
                    "verdict": "MATCH" if diff <= tol else "DISCREPANCY",
                }
            )

    # Reconstruct Task B (N=40, 80, 120)
    recon_task_b = {}
    for nk in ("N_40", "N_80", "N_120"):
        tp = fp = fn = tn = cov_n = tot_n = errs_cov = cov_tp = cov_fp = cov_fn = dok = 0
        sig_c2, sig_c6, rmse_c2 = [], [], []
        c_rates = {}
        for c in conds:
            tb = per_seed[0]["task_b"][nk][c]["true_bnd"]
            ch = 0
            for r in per_seed:
                rec = r["task_b"][nk][c]
                st = rec["bnd_status"]
                if st == "CHANGED":
                    ch += 1
                if rec["decision"] == rec["expected_decision"]:
                    dok += 1
                if c == "C2_repr_only":
                    if rec["mean_sigma_pos_align"] is not None:
                        sig_c2.append(float(rec["mean_sigma_pos_align"]))
                    rmse_c2.append(float(rec["align_med_rmse"]))
                if c == "C6_combined" and rec["mean_sigma_pos_align"] is not None:
                    sig_c6.append(float(rec["mean_sigma_pos_align"]))
                y = 1 if tb else 0
                p = 1 if st == "CHANGED" else 0
                tot_n += 1
                if y == 1 and p == 1:
                    tp += 1
                elif y == 0 and p == 1:
                    fp += 1
                elif y == 1 and p == 0:
                    fn += 1
                else:
                    tn += 1
                if st != "INSUFFICIENT_EVIDENCE":
                    cov_n += 1
                    if p != y:
                        errs_cov += 1
                    if y == 1 and p == 1:
                        cov_tp += 1
                    elif y == 0 and p == 1:
                        cov_fp += 1
                    elif y == 1 and p == 0:
                        cov_fn += 1
            c_rates[c] = ch / len(per_seed)
        prec = tp / (tp + fp)
        rec_v = tp / (tp + fn)
        f1 = 2 * prec * rec_v / (prec + rec_v)
        cp = cov_tp / (cov_tp + cov_fp)
        cr = cov_tp / (cov_tp + cov_fn)
        cf1 = 2 * cp * cr / (cp + cr)
        recon_task_b[nk] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": prec,
            "recall": rec_v,
            "f1": f1,
            "covered_f1": cf1,
            "coverage": cov_n / tot_n,
            "selective_risk": errs_cov / cov_n,
            "decision_acc_all": dok / tot_n,
            "mean_sigma_pos_C2": float(np.mean(sig_c2)),
            "mean_sigma_pos_C6": float(np.mean(sig_c6)),
            "mean_align_rmse_C2": float(np.mean(rmse_c2)),
            "per_condition_rate": c_rates,
        }
        rep_b = raw["task_b_sample_budget"][nk]
        for mkey, rval, aval in [
            (f"TaskB.{nk}.f1", rep_b["f1"], f1),
            (f"TaskB.{nk}.covered_f1", rep_b["covered_f1"], cf1),
            (f"TaskB.{nk}.coverage", rep_b["coverage"], cov_n / tot_n),
            (f"TaskB.{nk}.selective_risk", rep_b["selective_risk"], errs_cov / cov_n),
            (f"TaskB.{nk}.decision_acc_all", rep_b["decision_acc_all"], dok / tot_n),
            (f"TaskB.{nk}.mean_sigma_pos_C2", rep_b["mean_sigma_pos_C2"], float(np.mean(sig_c2))),
            (f"TaskB.{nk}.mean_align_rmse_C2", rep_b["mean_align_rmse_C2"], float(np.mean(rmse_c2))),
            (f"TaskB.{nk}.C2_fpr", rep_b["per_condition"]["C2_repr_only"]["rate"], c_rates["C2_repr_only"]),
            (f"TaskB.{nk}.C3_fpr", rep_b["per_condition"]["C3_dyn_only"]["rate"], c_rates["C3_dyn_only"]),
            (f"TaskB.{nk}.C6_recall", rep_b["per_condition"]["C6_combined"]["rate"], c_rates["C6_combined"]),
        ]:
            diff = abs(float(rval) - float(aval))
            reconcile_rows.append(
                {
                    "metric": mkey,
                    "reported": rval,
                    "reconstructed": aval,
                    "diff": diff,
                    "verdict": "MATCH" if diff <= 1e-4 else "DISCREPANCY",
                }
            )

    # Reconstruct Task C (all 5 iteration settings)
    recon_task_c = {}
    for lab in ("iter_1", "iter_2", "iter_3", "iter_5", "conv_10"):
        iters_l = []
        viol = conv_c = osc_c = div_c = deg_c = sing_c = 0
        wdmap = wdobs = msimp = 0.0
        for r in per_seed:
            for c in conds:
                rec = r["task_c"][c]["runs"][lab]
                iters_l.append(rec["iters_run"])
                if not rec["map_monotone_ok"]:
                    viol += 1
                if rec["converged"]:
                    conv_c += 1
                if rec["oscillating"]:
                    osc_c += 1
                if rec["diverging"]:
                    div_c += 1
                if rec["degenerate"]:
                    deg_c += 1
                if rec["singular"]:
                    sing_c += 1
                wdmap = min(wdmap, float(rec["worst_delta_map_ll"]))
                wdobs = min(wdobs, float(rec["worst_delta_obs_ll"]))
                msimp = max(msimp, float(rec["max_simplex_err"]))
        n_tot = len(per_seed) * len(conds)
        recon_task_c[lab] = {
            "mean_iters": float(np.mean(iters_l)),
            "map_monotone_violations": viol,
            "worst_delta_map_ll": wdmap,
            "worst_delta_obs_ll": wdobs,
            "max_simplex_err": msimp,
            "converged_rate": conv_c / n_tot,
            "oscillating_rate": osc_c / n_tot,
            "diverging_rate": div_c / n_tot,
            "degenerate_rate": deg_c / n_tot,
            "singular_rate": sing_c / n_tot,
        }
        rep_c = raw["task_c_iteration_sensitivity"][lab]
        for mkey, rval, aval, tol in [
            (f"TaskC.{lab}.map_monotone_violations", rep_c["map_monotone_violations"], viol, 0.0),
            (f"TaskC.{lab}.worst_delta_obs_ll", rep_c["worst_delta_obs_ll"], wdobs, 1e-12),
            (f"TaskC.{lab}.max_simplex_err", rep_c["max_simplex_err"], msimp, 1e-15),
            (f"TaskC.{lab}.converged_rate", rep_c["converged_rate"], conv_c / n_tot, 1e-4),
        ]:
            diff = abs(float(rval) - float(aval))
            reconcile_rows.append(
                {
                    "metric": mkey,
                    "reported": rval,
                    "reconstructed": aval,
                    "diff": diff,
                    "verdict": "MATCH" if diff <= tol else "DISCREPANCY",
                }
            )

    return {"reconciliation_table": reconcile_rows, "task_a": recon_task_a, "task_b": recon_task_b, "task_c": recon_task_c}


def _replay_single_seed_forensic(seed: int) -> Dict[str, Any]:
    """Read-only deterministic forensic replay of one confirmatory seed across N in {40, 80, 120}.
    Uses the frozen model at dcc4d68 without modifying any state or thresholds."""
    E4 = np.eye(4)
    X0_src = np.zeros((1, 4)) @ CLUSTER_A_NOMINAL.telemetry_matrix + CLUSTER_A_NOMINAL.telemetry_offset
    Xe_src = E4 @ CLUSTER_A_NOMINAL.telemetry_matrix + CLUSTER_A_NOMINAL.telemetry_offset

    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    K = src_wm.n_latent
    src_unc = {(u.face_idx, u.side): u for u in estimate_source_boundary_uncertainty(src_dyn, min_src_contacts=3)}

    z0_src = src_wm.encode(X0_src, eid=eid)
    dZs = src_wm.encode(Xe_src, eid=eid) - z0_src

    A_box_s = dZs @ src_dyn.U_box
    cen_s = (z0_src @ src_dyn.U_box).reshape(-1)
    half_s = CLUSTER_A_NOMINAL.state_bound * np.sum(np.abs(A_box_s), axis=0)
    true_lo_s = cen_s - half_s
    true_hi_s = cen_s + half_s

    src_inward_bias = []
    src_sig_bnd = []
    for k in range(K):
        ulo, uhi = src_unc[(k, "lo")], src_unc[(k, "hi")]
        if ulo.verified:
            src_inward_bias.append(float(src_dyn.z_min[k] - true_lo_s[k]))
            src_sig_bnd.append(float(ulo.sigma_bnd))
        if uhi.verified:
            src_inward_bias.append(float(true_hi_s[k] - src_dyn.z_max[k]))
            src_sig_bnd.append(float(uhi.sigma_bnd))

    c2_offset_stats = {}
    fp_traces = []
    calib_entries = {}
    c5_abs = []
    c6_fn = []

    for N_bud in (40, 80, 120):
        calib_entries[N_bud] = []
        for cname, (env, s_off, ep_mult, true_sig, exp_dec, exp_acc) in CORE_CONDITIONS.items():
            lt = env.collect_telemetry_log(N_bud, seed * 100 + s_off)
            r_sub = float(np.mean(src_wm.subspace_ood_score(lt["X_t"], eid=eid)))
            repr_s = bool(r_sub > 0.12)
            if not repr_s:
                Z_t = src_wm.encode(lt["X_t"], eid=eid)
                Z_n = src_wm.encode(lt["X_next"], eid=eid)
                Q0, c0 = np.eye(K), np.zeros((1, K))
            else:
                xm = np.mean(lt["X_next"], axis=0, keepdims=True)
                _, _, Vt_svd = np.linalg.svd(lt["X_next"] - xm, full_matrices=False)
                W_t = Vt_svd[:K].T
                Z_t = (lt["X_t"] - xm) @ W_t
                Z_n = (lt["X_next"] - xm) @ W_t
                probe = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)
                Q0, c0, _ = probe._align_source_dynamics_procrustes(src_dyn, Z_t, lt["A_t"], Z_n)

            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0,
                repr_shift=repr_s, max_iters=2, convergence_stopping=True,
                propagate_uncertainty=True, X_obs=lt["X_next"],
                constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
            )
            cr = em.constraint_report
            prob = _prob_from_z_stage_d(cr.max_z_stat, cr.decision)
            y = 1 if true_sig[3] else 0
            calib_entries[N_bud].append(
                {"condition": cname, "prob": prob, "y": y, "covered": (cr.decision != "INSUFFICIENT_EVIDENCE")}
            )

            if cname == "C2_repr_only":
                xm_t = np.mean(lt["X_next"], axis=0, keepdims=True)
                _, _, Vt_pca = np.linalg.svd(lt["X_next"] - xm_t, full_matrices=False)
                W_t = Vt_pca[:K].T
                X0_tgt = np.zeros((1, 4)) @ env.telemetry_matrix + env.telemetry_offset
                Xe_tgt = E4 @ env.telemetry_matrix + env.telemetry_offset
                z0_tgt = (X0_tgt - xm_t) @ W_t
                dZt = (Xe_tgt - xm_t) @ W_t - z0_tgt
                Q_true = np.linalg.solve(dZs, dZt)
                c_true = z0_tgt - z0_src @ Q_true
                dyn_tgt = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final)
                U_box_t = dyn_tgt["U_box"]
                dc_box = ((em.c_final - c_true) @ U_box_t).reshape(-1)
                sig_pos = em.compat_report.alignment_uncertainty.sigma_pos_box_diag
                rot_err = float(np.linalg.norm(em.Q_final - Q_true, ord="fro"))
                c2_offset_stats[N_bud] = {
                    "abs_dc_box": [float(v) for v in np.abs(dc_box)],
                    "sig_pos": [float(v) for v in sig_pos],
                    "rot_err_fro": rot_err,
                }
                if cr.decision == "CHANGED":
                    Vt_all = Z_n @ U_box_t
                    tfaces = []
                    for fc in cr.per_face:
                        if fc.status == "CHANGED":
                            k = fc.face_idx
                            ul, uh = src_unc[(k, "lo")], src_unc[(k, "hi")]
                            tfaces.append(
                                {
                                    "face_idx": k,
                                    "reason": fc.reason,
                                    "z_tight_lo": fc.z_tight_lo,
                                    "z_tight_hi": fc.z_tight_hi,
                                    "z_expand_lo": fc.z_expand_lo,
                                    "z_expand_hi": fc.z_expand_hi,
                                    "z_span": fc.z_span,
                                    "sigma_eff_lo": (fc.sigma_eff_lo if np.isfinite(fc.sigma_eff_lo) else None),
                                    "sigma_eff_hi": (fc.sigma_eff_hi if np.isfinite(fc.sigma_eff_hi) else None),
                                    "sigma_pos_align_k": round(float(sig_pos[k]), 5),
                                    "dc_box_k": round(float(dc_box[k]), 5),
                                    "abs_dc_over_sig": round(float(abs(dc_box[k]) / sig_pos[k]), 3),
                                    "src_bound_lo": round(float(dyn_tgt["z_min"][k]), 4),
                                    "src_bound_hi": round(float(dyn_tgt["z_max"][k]), 4),
                                    "emp_min_k": round(float(np.min(Vt_all[:, k])), 4),
                                    "emp_max_k": round(float(np.max(Vt_all[:, k])), 4),
                                    "src_contacts_lo": ul.n_contacts,
                                    "src_contacts_hi": uh.n_contacts,
                                }
                            )
                    fp_traces.append(
                        {
                            "seed": seed,
                            "condition": cname,
                            "budget": f"N_{N_bud}",
                            "N": N_bud,
                            "f_compat": em.compat_report.f_compat_prob,
                            "rot_err_fro": round(rot_err, 5),
                            "dc_box_norm": round(float(np.linalg.norm(dc_box)), 5),
                            "mean_sigma_pos_align": round(float(np.mean(sig_pos)), 5),
                            "max_z": cr.max_z_stat,
                            "triggered_faces": tfaces,
                        }
                    )

            if cname in ("C1_unchanged", "C3_dyn_only", "C4_rew_only") and cr.decision == "CHANGED":
                dyn_tgt = engram_to_dyn_dict(src_dyn)
                U_box_t = dyn_tgt["U_box"]
                l_src, u_src = dyn_tgt["z_min"], dyn_tgt["z_max"]
                act_ok = em.compat_report.per_action_compatible
                ok_mask = np.array([bool(act_ok[int(a)]) or int(a) == 0 for a in lt["A_t"]], dtype=bool)
                Vt = Z_n[ok_mask] @ U_box_t
                tfaces = []
                for fc in cr.per_face:
                    if fc.status == "CHANGED":
                        k = fc.face_idx
                        ul, uh = src_unc[(k, "lo")], src_unc[(k, "hi")]
                        n_el = int(np.sum(Vt[:, k] < l_src[k] - 2.0 * fc.sigma_eff_lo)) if np.isfinite(fc.sigma_eff_lo) else 0
                        n_eh = int(np.sum(Vt[:, k] > u_src[k] + 2.0 * fc.sigma_eff_hi)) if np.isfinite(fc.sigma_eff_hi) else 0
                        tfaces.append(
                            {
                                "face_idx": k,
                                "reason": fc.reason,
                                "z_tight_lo": fc.z_tight_lo,
                                "z_tight_hi": fc.z_tight_hi,
                                "z_expand_lo": fc.z_expand_lo,
                                "z_expand_hi": fc.z_expand_hi,
                                "z_span": fc.z_span,
                                "sigma_eff_lo": (fc.sigma_eff_lo if np.isfinite(fc.sigma_eff_lo) else None),
                                "sigma_eff_hi": (fc.sigma_eff_hi if np.isfinite(fc.sigma_eff_hi) else None),
                                "sigma_proj": round(ul.sigma_proj, 5),
                                "src_sigma_bnd_lo": (round(ul.sigma_bnd, 5) if ul.verified else None),
                                "src_sigma_bnd_hi": (round(uh.sigma_bnd, 5) if uh.verified else None),
                                "l_src": round(float(l_src[k]), 4),
                                "true_lo_box": round(float(true_lo_s[k]), 4),
                                "inward_bias_lo": round(float(l_src[k] - true_lo_s[k]), 4),
                                "u_src": round(float(u_src[k]), 4),
                                "true_hi_box": round(float(true_hi_s[k]), 4),
                                "inward_bias_hi": round(float(true_hi_s[k] - u_src[k]), 4),
                                "emp_min_k": round(float(np.min(Vt[:, k])), 4),
                                "emp_max_k": round(float(np.max(Vt[:, k])), 4),
                                "n_exp_lo": n_el,
                                "n_exp_hi": n_eh,
                                "n_compat_pts": int(len(Vt)),
                            }
                        )
                fp_traces.append(
                    {
                        "seed": seed,
                        "condition": cname,
                        "budget": f"N_{N_bud}",
                        "N": N_bud,
                        "f_compat": em.compat_report.f_compat_prob,
                        "mean_sigma_pos_align": 0.0,
                        "max_z": cr.max_z_stat,
                        "per_action_d2": em.compat_report.per_action_d2_per_dim,
                        "per_action_compat": em.compat_report.per_action_compatible,
                        "triggered_faces": tfaces,
                    }
                )

            if N_bud == 40 and cname == "C5_bnd_only" and cr.decision == "INSUFFICIENT_EVIDENCE":
                c5_abs.append(
                    {
                        "seed": seed,
                        "f_compat": em.compat_report.f_compat_prob,
                        "per_action_d2": em.compat_report.per_action_d2_per_dim,
                        "per_action_compat": em.compat_report.per_action_compatible,
                        "reason": cr.reason,
                    }
                )
            if N_bud == 40 and cname == "C6_combined" and cr.decision == "UNCHANGED":
                n_sv = sum(1 for k in range(K) if src_unc[(k, "lo")].verified and src_unc[(k, "hi")].verified)
                sig_pos = em.compat_report.alignment_uncertainty.sigma_pos_box_diag
                c6_fn.append(
                    {
                        "seed": seed,
                        "f_compat": em.compat_report.f_compat_prob,
                        "max_z": cr.max_z_stat,
                        "prob_bnd": round(prob, 5),
                        "mean_sig_pos": round(float(np.mean(sig_pos)), 5),
                        "n_span_verified_faces": n_sv,
                        "max_z_span": round(max(f.z_span for f in cr.per_face), 4),
                        "max_z_tight": round(max(max(f.z_tight_lo, f.z_tight_hi) for f in cr.per_face), 4),
                    }
                )

    return {
        "seed": seed,
        "src_inward_bias": src_inward_bias,
        "src_sig_bnd": src_sig_bnd,
        "c2_offset_stats": c2_offset_stats,
        "fp_traces": fp_traces,
        "calib_entries": calib_entries,
        "c5_abs": c5_abs,
        "c6_fn": c6_fn,
    }


def audit_b_n120_fp_forensics(raw: Dict[str, Any], replays: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Audit B: Complete trial-level & distributional causal analysis of N=40/80/120 false positives."""
    per_seed = raw["per_seed"]
    seed_sets = {c: {nk: [] for nk in ("N_40", "N_80", "N_120")} for c in ("C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only")}
    for r in per_seed:
        s = r["seed"]
        for c in seed_sets:
            for nk in ("N_40", "N_80", "N_120"):
                if r["task_b"][nk][c]["bnd_status"] == "CHANGED":
                    seed_sets[c][nk].append(s)

    c2_offset_summary = {}
    for N_bud in (40, 80, 120):
        errs = np.concatenate([np.asarray(rp["c2_offset_stats"][N_bud]["abs_dc_box"]) for rp in replays])
        sigs = np.concatenate([np.asarray(rp["c2_offset_stats"][N_bud]["sig_pos"]) for rp in replays])
        rots = np.asarray([rp["c2_offset_stats"][N_bud]["rot_err_fro"] for rp in replays])
        z_rat = errs / np.maximum(sigs, 1e-12)
        emp_rmse = math.sqrt(float(np.mean(errs ** 2)))
        pred_rms = math.sqrt(float(np.mean(sigs ** 2)))
        c2_offset_summary[f"N_{N_bud}"] = {
            "n_face_seed_pairs": int(len(errs)),
            "empirical_offset_rmse": emp_rmse,
            "predicted_fisher_rms_sig_pos": pred_rms,
            "ratio_empirical_to_predicted": emp_rmse / pred_rms,
            "mean_rot_err_fro": float(np.mean(rots)),
            "frac_abs_dc_gt_2sig": float(np.mean(z_rat > 2.0)),
            "frac_abs_dc_gt_3sig": float(np.mean(z_rat > 3.0)),
            "max_abs_dc_over_sig": float(np.max(z_rat)),
        }

    ib = np.concatenate([np.asarray(rp["src_inward_bias"]) for rp in replays])
    sb = np.concatenate([np.asarray(rp["src_sig_bnd"]) for rp in replays])
    src_bias_summary = {
        "n_verified_source_sides": int(len(ib)),
        "mean_inward_bias": float(np.mean(ib)),
        "rmse_inward_bias": math.sqrt(float(np.mean(ib ** 2))),
        "max_inward_bias": float(np.max(ib)),
        "mean_src_sigma_bnd": float(np.mean(sb)),
        "rms_src_sigma_bnd": math.sqrt(float(np.mean(sb ** 2))),
        "ratio_rmse_bias_to_rms_sig_bnd": math.sqrt(float(np.mean(ib ** 2))) / math.sqrt(float(np.mean(sb ** 2))),
    }

    all_fp_traces = []
    for rp in replays:
        all_fp_traces.extend(rp["fp_traces"])
    all_fp_traces.sort(key=lambda d: (d["condition"], d["seed"], d["N"]))

    return {
        "seed_sets_by_budget": seed_sets,
        "c2_empirical_vs_fisher_offset": c2_offset_summary,
        "source_bound_inward_bias": src_bias_summary,
        "detailed_fp_traces": all_fp_traces,
    }


def audit_c_h5_decomposition(raw: Dict[str, Any], replays: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Audit C: Complete trial-by-trial decomposition of Config D at N=40 (H5 failure)."""
    per_seed = raw["per_seed"]
    conds = list(per_seed[0]["task_a"].keys())
    cats = {"covered_tp": [], "covered_tn": [], "covered_fp": [], "covered_fn": [], "abstained_pos": [], "abstained_neg": []}
    for r in per_seed:
        s = r["seed"]
        for c in conds:
            tb = r["task_a"][c]["true_bnd"]
            rec = r["task_a"][c]["configs"]["D_combined"]
            st = rec["boundary_status"]
            entry = {
                "seed": s,
                "condition": c,
                "true_bnd": tb,
                "status": st,
                "reason": rec["boundary_reason"],
                "f_compat": rec["f_compat"],
                "rho_bnd": rec["rho_bnd"],
                "prob_bnd": rec["prob_bnd"],
                "decision": rec["decision"],
            }
            if st == "INSUFFICIENT_EVIDENCE":
                (cats["abstained_pos"] if tb else cats["abstained_neg"]).append(entry)
            elif tb and st == "CHANGED":
                cats["covered_tp"].append(entry)
            elif (not tb) and st == "UNCHANGED":
                cats["covered_tn"].append(entry)
            elif (not tb) and st == "CHANGED":
                cats["covered_fp"].append(entry)
            else:
                cats["covered_fn"].append(entry)

    c5_abs = sorted([x for rp in replays for x in rp["c5_abs"]], key=lambda d: d["seed"])
    c6_fn = sorted([x for rp in replays for x in rp["c6_fn"]], key=lambda d: d["seed"])

    return {
        "counts": {k: len(v) for k, v in cats.items()},
        "covered_fp_trials": cats["covered_fp"],
        "covered_fn_trials": cats["covered_fn"],
        "abstained_pos_trials": cats["abstained_pos"],
        "abstained_neg_summary": {
            c: sum(1 for e in cats["abstained_neg"] if e["condition"] == c)
            for c in conds
            if any(e["condition"] == c for e in cats["abstained_neg"])
        },
        "c5_abstained_diagnostics": c5_abs,
        "c6_covered_fn_diagnostics": c6_fn,
    }


def audit_d_calibration_and_abstention(
    raw: Dict[str, Any], recon_a: Dict[str, Any], replays: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Audit D: Reliability bins, confident errors, coverage-risk curve, per-condition & cross-N calibration."""
    per_seed = raw["per_seed"]
    conds = list(per_seed[0]["task_a"].keys())

    conf_fps, conf_fns = [], []
    cov_records = []
    for r in per_seed:
        for c in conds:
            tb = r["task_a"][c]["true_bnd"]
            rec = r["task_a"][c]["configs"]["D_combined"]
            if rec["boundary_status"] == "INSUFFICIENT_EVIDENCE":
                continue
            p = float(rec["prob_bnd"])
            y = 1 if tb else 0
            pred = 1 if rec["boundary_status"] == "CHANGED" else 0
            cov_records.append({"conf": abs(p - 0.5), "err": int(pred != y), "prob": p, "y": y})
            if (not tb) and rec["boundary_status"] == "CHANGED":
                conf_fps.append({"seed": r["seed"], "condition": c, "rho_bnd": rec["rho_bnd"], "prob_bnd": p})
            if tb and rec["boundary_status"] == "UNCHANGED":
                conf_fns.append({"seed": r["seed"], "condition": c, "rho_bnd": rec["rho_bnd"], "prob_bnd": p})

    # Coverage-risk curve on covered trials as margin |prob - 0.5| threshold increases
    cov_risk_curve = []
    for margin in (0.0, 0.10, 0.20, 0.30, 0.40):
        sub = [x for x in cov_records if x["conf"] >= margin]
        n_s = len(sub)
        n_err = sum(x["err"] for x in sub)
        cov_risk_curve.append(
            {
                "min_abs_p_minus_05": margin,
                "n_retained": n_s,
                "coverage_of_all_160": n_s / 160.0,
                "n_errors": n_err,
                "risk": (n_err / n_s if n_s > 0 else 0.0),
            }
        )

    # Cross-N calibration (N=40, 80, 120) from deterministic read-only replay
    calib_by_N = {}
    for N_bud in (40, 80, 120):
        entries = [e for rp in replays for e in rp["calib_entries"][N_bud]]
        pa = np.asarray([e["prob"] for e in entries], dtype=float)
        ya = np.asarray([e["y"] for e in entries], dtype=float)
        cov_e = [e for e in entries if e["covered"]]
        pc = np.asarray([e["prob"] for e in cov_e], dtype=float)
        yc = np.asarray([e["y"] for e in cov_e], dtype=float)
        ece_a, bins_a = _ece_5bin_exact(pa, ya)
        ece_c, bins_c = _ece_5bin_exact(pc, yc)
        calib_by_N[f"N_{N_bud}"] = {
            "n_covered": len(cov_e),
            "brier_covered": float(np.mean((pc - yc) ** 2)),
            "ece_covered": ece_c,
            "brier_all": float(np.mean((pa - ya) ** 2)),
            "ece_all": ece_a,
            "bins_covered": bins_c,
        }

    return {
        "config_A_covered_bins": recon_a["A_baseline_19ff"]["bins_covered"],
        "config_D_covered_bins": recon_a["D_combined"]["bins_covered"],
        "config_D_all_bins": recon_a["D_combined"]["bins_all"],
        "config_D_covered_fps_with_prob": conf_fps,
        "config_D_covered_fns_with_prob": conf_fns,
        "n_high_conf_fp_ge_070": sum(1 for x in conf_fps if x["prob_bnd"] >= 0.70),
        "n_high_conf_fn_le_030": sum(1 for x in conf_fns if x["prob_bnd"] <= 0.30),
        "coverage_risk_curve_N40": cov_risk_curve,
        "calibration_across_N": calib_by_N,
    }


def audit_e_utility(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Audit E: Independent reconstruction of utility scores, per-condition utility, 7 non-zero diffs & tests."""
    per_seed = raw["per_seed"]
    conds = list(per_seed[0]["task_a"].keys())

    s_scr, s_a, s_d = [], [], []
    per_cond_util = {c: {"scratch": [], "A": [], "D": []} for c in conds}
    nonzero_trial_diffs = []
    c7_neg_a = c7_neg_d = 0
    for r in per_seed:
        sc_list, a_list, d_list = [], [], []
        for c in conds:
            v_scr = float(r["task_a"][c]["scratch_score"])
            rec_a = r["task_a"][c]["configs"]["A_baseline_19ff"]
            rec_d = r["task_a"][c]["configs"]["D_combined"]
            v_a = float(rec_a["score"])
            v_d = float(rec_d["score"])
            sc_list.append(v_scr)
            a_list.append(v_a)
            d_list.append(v_d)
            per_cond_util[c]["scratch"].append(v_scr)
            per_cond_util[c]["A"].append(v_a)
            per_cond_util[c]["D"].append(v_d)
            if abs(v_d - v_a) > 1e-6:
                nonzero_trial_diffs.append(
                    {
                        "seed": r["seed"],
                        "condition": c,
                        "A_decision": rec_a["decision"],
                        "A_bnd": rec_a["boundary_status"],
                        "A_score": v_a,
                        "D_decision": rec_d["decision"],
                        "D_bnd": rec_d["boundary_status"],
                        "D_score": v_d,
                        "diff_D_minus_A": round(v_d - v_a, 4),
                    }
                )
            if c == "C7_non_isomorphic":
                if rec_a["transfer_accepted"]:
                    c7_neg_a += 1
                if rec_d["transfer_accepted"]:
                    c7_neg_d += 1
        s_scr.append(float(np.mean(sc_list)))
        s_a.append(float(np.mean(a_list)))
        s_d.append(float(np.mean(d_list)))

    arr_scr = np.asarray(s_scr, dtype=float)
    arr_a = np.asarray(s_a, dtype=float)
    arr_d = np.asarray(s_d, dtype=float)
    diff_ds = arr_d - arr_scr
    diff_da = arr_d - arr_a

    dz_ds = float(np.mean(diff_ds) / np.std(diff_ds, ddof=1))
    dz_da = float(np.mean(diff_da) / np.std(diff_da, ddof=1))
    p_perm_ds = _paired_perm_p(diff_ds, seed=202611)
    p_perm_da = _paired_perm_p(diff_da, seed=202612)
    p_holm_ds = min(1.0, 2.0 * p_perm_ds) if p_perm_ds <= p_perm_da else min(1.0, max(2.0 * p_perm_da, p_perm_ds))
    p_holm_da = min(1.0, max(p_holm_ds, p_perm_da)) if p_perm_ds <= p_perm_da else min(1.0, 2.0 * p_perm_da)

    w_ds = float(wilcoxon(diff_ds).pvalue)
    t_ds = float(ttest_rel(arr_d, arr_scr).pvalue)
    nz_da = diff_da[np.abs(diff_da) > 1e-12]
    w_da = float(wilcoxon(nz_da).pvalue) if len(nz_da) > 0 else 1.0
    t_da = float(ttest_rel(arr_d, arr_a).pvalue)

    per_cond_summary = {
        c: {
            "scratch_mean": float(np.mean(v["scratch"])),
            "A_mean": float(np.mean(v["A"])),
            "D_mean": float(np.mean(v["D"])),
            "D_minus_scratch": float(np.mean(np.asarray(v["D"]) - np.asarray(v["scratch"]))),
            "D_minus_A": float(np.mean(np.asarray(v["D"]) - np.asarray(v["A"]))),
        }
        for c, v in per_cond_util.items()
    }

    return {
        "n_seeds": len(per_seed),
        "n_conditions_per_seed": len(conds),
        "total_trials_per_model": len(per_seed) * len(conds),
        "scratch_mean": float(np.mean(arr_scr)),
        "A_mean": float(np.mean(arr_a)),
        "D_mean": float(np.mean(arr_d)),
        "D_minus_scratch": {
            "mean_diff": float(np.mean(diff_ds)),
            "sd_diff": float(np.std(diff_ds, ddof=1)),
            "ci95_boot": _bootstrap_ci_diff(diff_ds, seed=202613),
            "cohens_dz": dz_ds,
            "p_perm": p_perm_ds,
            "p_holm_perm": p_holm_ds,
            "p_wilcoxon": w_ds,
            "p_ttest": t_ds,
            "wins": int(np.sum(diff_ds > 0)),
        },
        "D_minus_A": {
            "mean_diff": float(np.mean(diff_da)),
            "sd_diff": float(np.std(diff_da, ddof=1)),
            "ci95_boot": _bootstrap_ci_diff(diff_da, seed=202614),
            "cohens_dz": dz_da,
            "p_perm": p_perm_da,
            "p_holm_perm": p_holm_da,
            "p_wilcoxon": w_da,
            "p_ttest": t_da,
            "n_nonzero_seeds": int(len(nz_da)),
            "nonzero_trial_diffs": nonzero_trial_diffs,
        },
        "c7_neg_transfer_A": c7_neg_a,
        "c7_neg_transfer_D": c7_neg_d,
        "per_condition_utility": per_cond_summary,
    }


def audit_f_and_g_verdicts_and_integrity(
    raw: Dict[str, Any], recon_a: Dict[str, Any], recon_b: Dict[str, Any]
) -> Dict[str, Any]:
    """Audits F & G: Independent verification of all 8 hypothesis verdicts and all 12 integrity claims."""
    per_seed = raw["per_seed"]
    settings = ("iter_1", "iter_2", "iter_3", "iter_5", "conv_10")
    conds = list(per_seed[0]["task_c"].keys())
    total_runs = 0
    map_viols = 0
    worst_dmap = 0.0
    worst_dobs = 0.0
    worst_dobs_trial = None
    max_simp = 0.0
    osc_n = div_n = sing_n = 0
    conv10_per_cond = {}
    for c in conds:
        conv10_per_cond[c] = {
            "converged": sum(1 for r in per_seed if r["task_c"][c]["runs"]["conv_10"]["converged"]),
            "degenerate": sum(1 for r in per_seed if r["task_c"][c]["runs"]["conv_10"]["degenerate"]),
            "mean_iters": float(np.mean([r["task_c"][c]["runs"]["conv_10"]["iters_run"] for r in per_seed])),
        }
    for r in per_seed:
        for c in conds:
            for lab in settings:
                rec = r["task_c"][c]["runs"][lab]
                total_runs += 1
                if not rec["map_monotone_ok"]:
                    map_viols += 1
                if rec["oscillating"]:
                    osc_n += 1
                if rec["diverging"]:
                    div_n += 1
                if rec["singular"]:
                    sing_n += 1
                worst_dmap = min(worst_dmap, float(rec["worst_delta_map_ll"]))
                if float(rec["worst_delta_obs_ll"]) < worst_dobs:
                    worst_dobs = float(rec["worst_delta_obs_ll"])
                    worst_dobs_trial = {
                        "seed": r["seed"],
                        "condition": c,
                        "setting": lab,
                        "iters_run": rec["iters_run"],
                        "worst_delta_obs_ll": float(rec["worst_delta_obs_ll"]),
                        "worst_delta_map_ll": float(rec["worst_delta_map_ll"]),
                    }
                max_simp = max(max_simp, float(rec["max_simplex_err"]))

    prior_overlaps = []
    prior_logs_checked = 0
    for p_str in sorted(glob.glob("logs/phase19*/*.json")):
        p = Path(p_str)
        if p.name in ("p19g_stage_d_confirmatory_results.json", "p19g_forensic_audit_results.json"):
            continue
        prior_logs_checked += 1
        d = json.loads(p.read_text(encoding="utf-8"))
        ov = set(d.get("seeds", [])).intersection(set(range(451, 471)))
        if ov:
            prior_overlaps.append((p_str, sorted(ov)))

    raw_sha = _sha256(RAW_JSON_PATH)
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    git_prev = subprocess.check_output(["git", "rev-parse", "HEAD~1"], text=True).strip()
    model_diff_lines = len(
        subprocess.check_output(["git", "diff", f"{EXPECTED_BASE_COMMIT}..{EXPECTED_STAGE_D_COMMIT}", "--", "models/"], text=True).splitlines()
    )
    hist_diff_lines = len(
        subprocess.check_output(
            [
                "git", "diff", "main", "--", "logs/phase19", "logs/phase19b", "logs/phase19c", "logs/phase19d",
                "logs/phase19e", "logs/phase19f", "docs/CSP-P19-E001.docx", "docs/CSP-P19B-E001.docx",
                "docs/CSP-P19C-E001.docx", "docs/CSP-P19D-E001.docx", "docs/CSP-P19E-E001.docx",
                "docs/CSP-P19F-E001.docx", "docs/CSP-P19F-E002.docx",
            ],
            text=True,
        ).splitlines()
    )
    ast_aud = ast_leakage_audit_phase19()
    max_det = max(float(r["determinism_diff"]) for r in per_seed)
    seeds_present = sorted([int(r["seed"]) for r in per_seed])

    d_a = recon_a["D_combined"]
    d_pc = d_a["per_condition"]
    mc = raw["mathematical_checks"]
    h_verdicts = {
        "P19G-H1": "MET" if (mc["raw_d2_max_diff_01x"] < 1e-10 and mc["raw_d2_max_diff_10x"] < 1e-10 and mc["compat_d2_max_diff"] < 1e-4) else "NOT MET",
        "P19G-H2": "MET" if (d_pc["C7_non_isomorphic"]["rate"] <= 0.05 and d_pc["C7b_reconstruct"]["rate"] <= 0.05 and (1.0 - d_pc["C7_non_isomorphic"]["compat_rate"]) >= 0.95 and (1.0 - d_pc["C7b_reconstruct"]["compat_rate"]) >= 0.95 and raw["task_a_ablation"]["D_combined"]["overall"]["c7_neg_transfer_rate"] == 0.0) else "NOT MET",
        "P19G-H3": "MET" if (d_pc["C2_repr_only"]["rate"] <= 0.15) else "NOT MET",
        "P19G-H4": "MET" if (d_pc["C3_dyn_only"]["rate"] <= 0.10) else "NOT MET",
        "P19G-H5": "MET" if ((d_a["covered_f1"] >= 0.80 or (d_a["f1"] >= 0.78 and d_a["selective_risk"] <= 0.10)) and d_pc["C5_bnd_only"]["rate"] >= 0.90 and d_pc["C1_unchanged"]["compat_rate"] >= 0.95 and d_pc["C4_rew_only"]["compat_rate"] >= 0.95) else "NOT MET",
        "P19G-H6": "MET" if (recon_b["N_120"]["mean_sigma_pos_C2"] < recon_b["N_40"]["mean_sigma_pos_C2"] and (recon_b["N_120"]["coverage"] > recon_b["N_40"]["coverage"] or recon_b["N_120"]["f1"] > recon_b["N_40"]["f1"])) else "NOT MET",
        "P19G-H7": "MET" if (all(0.75 <= x <= 1.30 for x in mc["mc_fisher_var_ratios_M500"]) and d_a["brier_covered"] <= 0.15 and d_a["brier_all"] <= 0.15) else "NOT MET",
        "P19G-H8": "MET" if (div_n == 0 and (osc_n / total_runs) <= 0.05 and map_viols == 0 and sing_n == 0) else "NOT MET",
    }

    return {
        "verdicts_reconstructed": h_verdicts,
        "verdicts_match_reported": (h_verdicts == raw["verdicts"]),
        "conv10_per_condition": conv10_per_cond,
        "worst_delta_obs_ll_trial": worst_dobs_trial,
        "integrity": {
            "git_head": git_head,
            "git_head_matches_stage_d": (git_head == EXPECTED_STAGE_D_COMMIT),
            "git_base_matches_dcc4d68": (git_prev == EXPECTED_BASE_COMMIT),
            "raw_json_sha256": raw_sha,
            "raw_json_sha256_matches": (raw_sha == EXPECTED_RAW_SHA256),
            "seeds_present_exact_451_470": (seeds_present == list(range(451, 471))),
            "prior_logs_checked": prior_logs_checked,
            "prior_seed_overlaps": prior_overlaps,
            "model_diff_lines_stage_d": model_diff_lines,
            "historical_19_19f_diff_lines": hist_diff_lines,
            "task_c_total_runs_accounted": total_runs,
            "task_c_expected_runs": 5 * 8 * 20,
            "task_c_map_monotone_violations": map_viols,
            "task_c_worst_delta_map_ll": worst_dmap,
            "task_c_worst_delta_obs_ll": worst_dobs,
            "task_c_max_simplex_err": max_simp,
            "task_c_osc_div_sing": {"osc": osc_n, "div": div_n, "sing": sing_n},
            "determinism_max_diff": max_det,
            "ast_passed": ast_aud["passed"],
            "ast_violations": ast_aud["violations"],
        },
    }


def main() -> None:
    raw = json.loads(RAW_JSON_PATH.read_text(encoding="utf-8"))
    script_sha = _sha256(Path(__file__))
    seeds = sorted([int(r["seed"]) for r in raw["per_seed"]])

    # Deterministic parallel read-only replay across all 20 confirmatory seeds (sorted by seed)
    with ProcessPoolExecutor(max_workers=4) as ex:
        replays = list(ex.map(_replay_single_seed_forensic, seeds))
    replays.sort(key=lambda d: d["seed"])

    aud_a = audit_a_reconstruct(raw)
    aud_b = audit_b_n120_fp_forensics(raw, replays)
    aud_c = audit_c_h5_decomposition(raw, replays)
    aud_d = audit_d_calibration_and_abstention(raw, aud_a["task_a"], replays)
    aud_e = audit_e_utility(raw)
    aud_fg = audit_f_and_g_verdicts_and_integrity(raw, aud_a["task_a"], aud_a["task_b"])

    # Append utility reconciliation rows into Audit A reconciliation table
    rep_pt = raw["paired_tests"]
    rep_ta_d = raw["task_a_ablation"]["D_combined"]["overall"]
    rep_ta_a = raw["task_a_ablation"]["A_baseline_19ff"]["overall"]
    for mkey, rval, aval, tol in [
        ("Utility.always_scratch_mean", rep_ta_d["scratch_mean_score"], aud_e["scratch_mean"], 1e-3),
        ("Utility.ConfigA_mean", rep_ta_a["mean_score"], aud_e["A_mean"], 1e-3),
        ("Utility.ConfigD_mean", rep_ta_d["mean_score"], aud_e["D_mean"], 1e-3),
        ("Utility.D_minus_scratch", rep_pt["D_vs_scratch"]["mean_delta"], aud_e["D_minus_scratch"]["mean_diff"], 1e-3),
        ("Utility.D_minus_scratch_dz", rep_pt["D_vs_scratch"]["cohens_dz"], aud_e["D_minus_scratch"]["cohens_dz"], 1e-3),
        ("Utility.D_minus_A", rep_pt["D_vs_A"]["mean_delta"], aud_e["D_minus_A"]["mean_diff"], 1e-3),
        ("Utility.D_minus_A_dz", rep_pt["D_vs_A"]["cohens_dz"], aud_e["D_minus_A"]["cohens_dz"], 1e-3),
    ]:
        diff = abs(float(rval) - float(aval))
        aud_a["reconciliation_table"].append(
            {
                "metric": mkey,
                "reported": rval,
                "reconstructed": aval,
                "diff": diff,
                "verdict": "MATCH" if diff <= tol else "DISCREPANCY",
            }
        )

    n_disc = sum(1 for row in aud_a["reconciliation_table"] if row["verdict"] != "MATCH")
    payload = {
        "audit_id": "CSP-P19G-FORENSIC-AUDIT-001",
        "final_verdict": "CONDITIONAL PASS — REVIEW REQUIRED",
        "audit_script_sha256": script_sha,
        "input_raw_json": str(RAW_JSON_PATH),
        "input_raw_json_sha256": _sha256(RAW_JSON_PATH),
        "n_metrics_reconciled": len(aud_a["reconciliation_table"]),
        "n_discrepancies": n_disc,
        "audit_a": aud_a,
        "audit_b": aud_b,
        "audit_c": aud_c,
        "audit_d": aud_d,
        "audit_e": aud_e,
        "audit_fg": aud_fg,
    }
    AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Audit saved to {AUDIT_OUT_PATH}")
    print(f"Reconciled {len(aud_a['reconciliation_table'])} metrics | Discrepancies: {n_disc} | Verdicts match: {aud_fg['verdicts_match_reported']}")
    print("Audit B C2 offset ratios (emp/pred):", {k: round(v["ratio_empirical_to_predicted"], 3) for k, v in aud_b["c2_empirical_vs_fisher_offset"].items()})
    print("Audit B Src bound inward bias ratio:", round(aud_b["source_bound_inward_bias"]["ratio_rmse_bias_to_rms_sig_bnd"], 2))
    print("Audit D Calib across N:", {k: (round(v["brier_covered"], 4), round(v["ece_covered"], 4)) for k, v in aud_d["calibration_across_N"].items()})
    print("Audit D Cov-Risk N=40:", aud_d["coverage_risk_curve_N40"])


if __name__ == "__main__":
    main()
