"""Phase 19F Stage F (CSP-P19F-E002): Compatibility-Gated Constraint Diagnosis & Mechanism Integration.

Compares M0 (Phase 19E baseline), M2 (transition residual), M4 (action-contrast truncation),
M5 (ungated constraint inference), M6 (compatibility-gated constraint inference, primary), and
M6_m2 (compatibility-gated M2 ablation) across:
  1. Isolated Stage B Observability Suite (B1_high, B2_low, B3_zero)
  2. Isolated Stage C 2x2 Constraint x Dynamics Separation + Non-Isomorphic (C00..C11 + C7_non_iso)
  3. Downstream 7-Condition Integration Benchmark (C1..C7) with full transfer utility, negative-transfer,
     3-way boundary status (CHANGED / UNCHANGED / INSUFFICIENT_EVIDENCE), calibration, latency,
     compute overhead, determinism, and AST semantic purity checks.

Smoke seeds:        9971..9975 (n=5, disjoint from 9001..9965)
Confirmatory seeds: 421..440   (n=20, strictly disjoint from 1..410 & 9001..9975)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import numpy as np

from experiments.phase18_experiments import holm_bonferroni, paired_stats
from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19b_experiments import CLUSTER_D_INCOMPAT, SHIFT_BUDGET
from experiments.phase19c_experiments import B_CLUSTER_C2, CLUSTER_C2_CONTROLLABLE
from experiments.phase19d_experiments import (
    CLUSTER_C3_DYN_ONLY,
    CLUSTER_C5_BND_ONLY,
    CORE_CONDITIONS,
    _eval_wm_episodes,
    compute_ece,
)
from experiments.phase19f_stage_bc import collect_controlled_contact_log
from models.constraint_inference import ConstraintInferenceModule
from models.transfer_decision import TransferDecisionEngine
from models.world_model import CaspianWorldModel
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL, OperationalClusterEnv

SMOKE_SEEDS_19F_F = list(range(9971, 9976))       # n = 5
CONFIRMATORY_SEEDS_19F_F = list(range(421, 441))  # n = 20 (strictly disjoint from 1..410)

MECH_SPECS: List[Tuple[str, Dict[str, Any]]] = [
    ("M0",    {"use_constraint_inference": False, "compatibility_gated_constraint_inference": False, "constraint_mechanism": "m5"}),
    ("M2",    {"use_constraint_inference": True,  "compatibility_gated_constraint_inference": False, "constraint_mechanism": "m2"}),
    ("M4",    {"use_constraint_inference": True,  "compatibility_gated_constraint_inference": False, "constraint_mechanism": "m4"}),
    ("M5",    {"use_constraint_inference": True,  "compatibility_gated_constraint_inference": False, "constraint_mechanism": "m5"}),
    ("M6",    {"use_constraint_inference": False, "compatibility_gated_constraint_inference": True,  "constraint_mechanism": "m5"}),
    ("M6_m2", {"use_constraint_inference": False, "compatibility_gated_constraint_inference": True,  "constraint_mechanism": "m2"}),
]


def _bootstrap_ci(vals: List[float], n_boot: int = 2000, seed: int = 42100) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    if len(arr) < 2:
        m = float(np.mean(arr)) if len(arr) else 0.0
        return (round(m, 5), round(m, 5))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 5), round(float(hi), 5))


def _compute_neutral_f_compat(
    src_wm: CaspianWorldModel, eid_src: int, X_t: np.ndarray, A_t: np.ndarray, X_next: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute label-free boundary-robust action compatibility fraction f_compat_gate and aligned source latents."""
    src_dyn = src_wm.dynamics[eid_src]
    K = src_wm.n_latent
    A = src_wm.n_actions
    r_sub = float(np.mean(src_wm.subspace_ood_score(X_t, eid=eid_src)))
    probe_wm = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)
    if r_sub <= 0.12:
        Z_t = src_wm.encode(X_t, eid=eid_src)
        Z_n = src_wm.encode(X_next, eid=eid_src)
        Z_t_s, Z_n_s = Z_t, Z_n
        dec_id = TransferDecisionEngine._evaluate_identity_compatibility(probe_wm, src_dyn, Z_t, A_t, Z_n)
        n_id = sum(1 for a_i in range(1, A) if dec_id["action_decisions"][a_i] == "TRANSFER")
        if n_id >= 2:
            dec = dec_id
        else:
            _, dec = probe_wm._evaluate_selective_transfer(src_dyn, Z_t, A_t, Z_n, mode="uncertainty_guided")
    else:
        x_mean_t = np.mean(X_next, axis=0, keepdims=True)
        Xc = X_next - x_mean_t
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        W_t = Vt[:K].T
        Z_t = (X_t - x_mean_t) @ W_t
        Z_n = (X_next - x_mean_t) @ W_t
        Q_hat, c_hat, _ = probe_wm._align_source_dynamics_procrustes(src_dyn, Z_t, A_t, Z_n)
        Z_t_s = (Z_t - c_hat) @ Q_hat.T
        Z_n_s = (Z_n - c_hat) @ Q_hat.T
        _, dec = probe_wm._evaluate_selective_transfer(src_dyn, Z_t, A_t, Z_n, mode="uncertainty_guided")
    act_decs = list(dec.get("action_decisions", ["RECONSTRUCT"] * A))
    f_raw = float(sum(1 for a in range(1, A) if act_decs[a] == "TRANSFER") / max(A - 1, 1))
    f_int = ConstraintInferenceModule.compute_interior_compatibility(src_wm, eid_src, Z_t_s, A_t, Z_n_s)
    return max(f_raw, f_int), Z_t_s, Z_n_s


def _ci_latency(
    ci: ConstraintInferenceModule,
    V_t: np.ndarray,
    V_tgt: np.ndarray,
    V_unc: np.ndarray,
    A_t: np.ndarray,
    l_s: np.ndarray,
    u_s: np.ndarray,
    act_ok: List[bool],
    f_compat: float = 1.0,
    gated: bool = False,
) -> int:
    if gated and f_compat < 0.50:
        return len(A_t) + 1
    n = len(A_t)
    for t in range(10, n + 1):
        rep = ci.diagnose_from_box_frame(V_t[:t], V_tgt[:t], V_unc[:t], A_t[:t], l_s, u_s, act_ok)
        if rep.decision == "CHANGED":
            return t
    return n + 1


def run_single_seed_stage_f(seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ci_mods = {
        "M2": ConstraintInferenceModule(mechanism="m2"),
        "M4": ConstraintInferenceModule(mechanism="m4"),
        "M5": ConstraintInferenceModule(mechanism="m5"),
        "M6": ConstraintInferenceModule(mechanism="m5"),
        "M6_m2": ConstraintInferenceModule(mechanism="m2"),
    }
    engines = {
        mname: TransferDecisionEngine(decoupled_tr_adapt=True, identity_first_align=True, **kw)
        for mname, kw in MECH_SPECS
    }

    log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=350, seed=seed * 100 + 1)
    src_ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid_a = src_ag.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])
    src_wm = src_ag.world_model

    # --- 1. Isolated Stage B Observability Suite ---
    stage_b_specs = [
        ("B1_high_changed",   CLUSTER_C5_BND_ONLY, 1.20, 12, False, "CHANGED"),
        ("B1_high_unchanged", CLUSTER_A_NOMINAL,   1.20, 12, False, "UNCHANGED"),
        ("B2_low_changed",    CLUSTER_C5_BND_ONLY, 0.55,  8, False, "CHANGED"),
        ("B2_low_unchanged",  CLUSTER_A_NOMINAL,   0.55,  8, False, "UNCHANGED"),
        ("B3_zero_changed",   CLUSTER_C5_BND_ONLY, 0.25,  3, True,  "INSUFFICIENT_EVIDENCE"),
        ("B3_zero_unchanged", CLUSTER_A_NOMINAL,   0.25,  3, True,  "INSUFFICIENT_EVIDENCE"),
    ]
    sb_out: Dict[str, Any] = {}
    m6_diag_times_ms: List[float] = []
    for idx, (rname, env, irad, rstep, zflag, exp3) in enumerate(stage_b_specs):
        log_t = collect_controlled_contact_log(env, SHIFT_BUDGET, seed * 100 + 10 + idx, irad, rstep, zflag)
        f_comp, Z_t_s, Z_n_s = _compute_neutral_f_compat(src_wm, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"])
        V_t, V_tgt, V_unc, l_s, u_s, act_ok = ci_mods["M5"].align_to_source_box_frame(
            src_wm, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"]
        )
        m_res: Dict[str, Any] = {}
        for mname, ci in ci_mods.items():
            gated = mname.startswith("M6")
            tm0 = time.perf_counter()
            rep = ci.diagnose(
                src_wm, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"],
                f_compat=(f_comp if gated else None), min_compat_frac=0.50,
                aligned_src_latents=(Z_t_s, Z_n_s),
            )
            dt_ms = (time.perf_counter() - tm0) * 1000.0
            if mname == "M6":
                m6_diag_times_ms.append(dt_ms)
            lat = _ci_latency(ci, V_t, V_tgt, V_unc, log_t["A_t"], l_s, u_s, act_ok, f_comp, gated)
            m_res[mname] = {
                "decision": rep.decision,
                "reason": rep.reason,
                "prob_changed": rep.prob_changed,
                "latency": lat,
            }
        sb_out[rname] = {"expected": exp3, "f_compat": round(f_comp, 4), "mechanisms": m_res}

    # --- 2. Isolated Stage C 2x2 + Non-Isomorphic Suite ---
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
        ("C00_neither",       CLUSTER_A_NOMINAL,         "UNCHANGED"),
        ("C10_bnd_only",      CLUSTER_C5_BND_ONLY,       "CHANGED"),
        ("C01_dyn_only",      CLUSTER_C3_DYN_ONLY,       "UNCHANGED"),
        ("C11_both_same_sub", c11_same,                  "CHANGED"),
        ("C11_both_repr",     CLUSTER_C2_CONTROLLABLE,   "CHANGED"),
        ("C_non_isomorphic",  CLUSTER_D_INCOMPAT,        "INSUFFICIENT_EVIDENCE"),
    ]
    sc_out: Dict[str, Any] = {}
    for idx, (cname, env, exp3) in enumerate(stage_c_specs):
        log_t = env.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=seed * 100 + 30 + idx)
        f_comp, Z_t_s, Z_n_s = _compute_neutral_f_compat(src_wm, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"])
        V_t, V_tgt, V_unc, l_s, u_s, act_ok = ci_mods["M5"].align_to_source_box_frame(
            src_wm, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"]
        )
        m_res = {}
        for mname, ci in ci_mods.items():
            gated = mname.startswith("M6")
            tm0 = time.perf_counter()
            rep = ci.diagnose(
                src_wm, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"],
                f_compat=(f_comp if gated else None), min_compat_frac=0.50,
                aligned_src_latents=(Z_t_s, Z_n_s),
            )
            dt_ms = (time.perf_counter() - tm0) * 1000.0
            if mname == "M6":
                m6_diag_times_ms.append(dt_ms)
            lat = _ci_latency(ci, V_t, V_tgt, V_unc, log_t["A_t"], l_s, u_s, act_ok, f_comp, gated)
            m_res[mname] = {
                "decision": rep.decision,
                "reason": rep.reason,
                "prob_changed": rep.prob_changed,
                "latency": lat,
            }
        sc_out[cname] = {"expected": exp3, "f_compat": round(f_comp, 4), "mechanisms": m_res}

    # --- 3. Downstream 8-Condition Integration Benchmark (C1..C7b) ---
    ds_out: Dict[str, Any] = {}
    m6_adapt_ms: List[float] = []
    m6_infer_ms: List[float] = []
    for cname, (env, s_off, ep_mult, true_sig, exp_dec, exp_acc) in CORE_CONDITIONS.items():
        log_t = env.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=seed * 100 + s_off)
        eval_seed = seed * 100 + ep_mult
        true_axes = {
            "repr_shift": bool(true_sig[0]),
            "dyn_shift": bool(true_sig[1]),
            "rew_shift": bool(true_sig[2]),
            "bnd_shift": bool(true_sig[3]),
        }

        # Scratch reference
        wm_scr = CaspianWorldModel(
            in_dim=src_wm.in_dim, n_latent=src_wm.n_latent, n_actions=src_wm.n_actions,
            seed=seed, boundary_aware=True, basis_sync=True, transfer_mode="full_reconstruction",
        )
        eid_scr = wm_scr.observe_transitions(log_t["X_t"], log_t["A_t"], log_t["X_next"], log_t["dE"])
        ev_scr, _ = _eval_wm_episodes(wm_scr, eid_scr, env, seed_base=eval_seed)
        sc_scr = float(ev_scr["mean_score"])

        cond_rec: Dict[str, Any] = {
            "true_axes": true_axes,
            "expected_decision": exp_dec,
            "expected_accept": exp_acc,
            "scratch_score": round(sc_scr, 4),
            "mechanisms": {},
        }
        for mname, eng in engines.items():
            wm_m, eid_m, rep_m = eng.diagnose_and_execute(
                src_wm, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"], log_t["dE"]
            )
            ev_m, inf_ms = _eval_wm_episodes(wm_m, eid_m, env, seed_base=eval_seed)
            sc_m = float(ev_m["mean_score"])
            if mname == "M6":
                m6_adapt_ms.append(rep_m.compute_ms["total_decision_adapt_ms"])
                m6_infer_ms.append(inf_ms)
            cond_rec["mechanisms"][mname] = {
                "decision": rep_m.decision,
                "transfer_accepted": rep_m.transfer_accepted,
                "diagnosis": rep_m.diagnosis,
                "boundary_status": rep_m.boundary_status,
                "boundary_reason": rep_m.boundary_reason,
                "f_compat": rep_m.invariants["f_compat"],
                "rho_bnd": rep_m.invariants["rho_bnd"],
                "score": round(sc_m, 4),
                "adapt_ms": rep_m.compute_ms["total_decision_adapt_ms"],
                "infer_ms": round(inf_ms, 4),
            }
        ds_out[cname] = cond_rec

    # Determinism check on M6
    log_det = CLUSTER_C5_BND_ONLY.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=seed * 100 + 99)
    _, _, r_d1 = engines["M6"].diagnose_and_execute(
        src_wm, eid_a, log_det["X_t"], log_det["A_t"], log_det["X_next"], log_det["dE"]
    )
    _, _, r_d2 = engines["M6"].diagnose_and_execute(
        src_wm, eid_a, log_det["X_t"], log_det["A_t"], log_det["X_next"], log_det["dE"]
    )
    det_diff = abs(r_d1.invariants["rho_bnd"] - r_d2.invariants["rho_bnd"]) + (
        0.0 if r_d1.boundary_status == r_d2.boundary_status and r_d1.decision == r_d2.decision else 1.0
    )

    return {
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "stage_b": sb_out,
        "stage_c": sc_out,
        "downstream": ds_out,
        "m6_diag_ms_mean": round(float(np.mean(m6_diag_times_ms)), 4),
        "m6_adapt_ms_mean": round(float(np.mean(m6_adapt_ms)), 3),
        "m6_infer_ms_mean": round(float(np.mean(m6_infer_ms)), 4),
        "determinism_diff": float(det_diff),
    }


def _agg_isolated_stage_b(per_seed: List[Dict[str, Any]], mname: str) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    probs, labels = [], []
    b3_insuff = b3_tot = 0
    for r in per_seed:
        for rname, rec in r["stage_b"].items():
            exp3 = rec["expected"]
            m = rec["mechanisms"][mname]
            dec = m["decision"]
            if exp3 == "INSUFFICIENT_EVIDENCE":
                b3_tot += 1
                if dec == "INSUFFICIENT_EVIDENCE":
                    b3_insuff += 1
            else:
                y = 1 if exp3 == "CHANGED" else 0
                p = 1 if dec == "CHANGED" else 0
                probs.append(float(m["prob_changed"]))
                labels.append(y)
                if y == 1 and p == 1: tp += 1
                elif y == 0 and p == 1: fp += 1
                elif y == 1 and p == 0: fn += 1
                else: tn += 1
    prec = tp / max(tp + fp, 1)
    rec_v = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec_v / max(prec + rec_v, 1e-12)
    fpr = fp / max(fp + tn, 1)
    brier = float(np.mean((np.asarray(probs) - np.asarray(labels)) ** 2))
    ece = compute_ece(np.asarray(probs), np.asarray(labels), n_bins=5)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4), "recall": round(rec_v, 4), "f1": round(f1, 4),
        "fpr": round(fpr, 4), "brier": round(brier, 4), "ece_5bin": round(ece, 4),
        "b3_insuff_count": b3_insuff, "b3_total": b3_tot,
        "b3_insuff_rate": round(b3_insuff / max(b3_tot, 1), 4),
    }


def _agg_isolated_stage_c(per_seed: List[Dict[str, Any]], mname: str) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    c01_fp = c01_tot = 0
    c7_fp = c7_insuff = c7_unch = c7_tot = 0
    probs, labels, lats = [], [], []
    for r in per_seed:
        for cname, rec in r["stage_c"].items():
            exp3 = rec["expected"]
            m = rec["mechanisms"][mname]
            dec = m["decision"]
            if cname == "C_non_isomorphic":
                c7_tot += 1
                if dec == "CHANGED": c7_fp += 1
                elif dec == "INSUFFICIENT_EVIDENCE": c7_insuff += 1
                else: c7_unch += 1
            else:
                y = 1 if exp3 == "CHANGED" else 0
                p = 1 if dec == "CHANGED" else 0
                probs.append(float(m["prob_changed"]))
                labels.append(y)
                if y == 1:
                    lats.append(float(m["latency"]))
                if cname == "C01_dyn_only":
                    c01_tot += 1
                    if p == 1: c01_fp += 1
                if y == 1 and p == 1: tp += 1
                elif y == 0 and p == 1: fp += 1
                elif y == 1 and p == 0: fn += 1
                else: tn += 1
    prec = tp / max(tp + fp, 1)
    rec_v = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec_v / max(prec + rec_v, 1e-12)
    fpr = fp / max(fp + tn, 1)
    brier = float(np.mean((np.asarray(probs) - np.asarray(labels)) ** 2))
    ece = compute_ece(np.asarray(probs), np.asarray(labels), n_bins=5)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4), "recall": round(rec_v, 4), "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "c01_dyn_only_fp": c01_fp, "c01_dyn_only_fpr": round(c01_fp / max(c01_tot, 1), 4),
        "c_non_iso_fp": c7_fp, "c_non_iso_fpr": round(c7_fp / max(c7_tot, 1), 4),
        "c_non_iso_insuff": c7_insuff, "c_non_iso_insuff_rate": round(c7_insuff / max(c7_tot, 1), 4),
        "c_non_iso_unch": c7_unch,
        "brier": round(brier, 4), "ece_5bin": round(ece, 4),
        "mean_latency": round(float(np.mean(lats)), 2) if lats else 41.0,
    }


def _agg_downstream(per_seed: List[Dict[str, Any]], mname: str) -> Dict[str, Any]:
    axes = ["repr_shift", "dyn_shift", "rew_shift", "bnd_shift"]
    axis_f1: Dict[str, float] = {}
    bnd_tp = bnd_fp = bnd_fn = bnd_tn = 0
    bnd_c16_tp = bnd_c16_fp = bnd_c16_fn = bnd_c16_tn = 0
    c3_bnd_fp = c3_tot = 0
    c5_tp = c5_tot = c6_tp = c6_tot = 0
    c7_bnd_fp = c7_insuff = c7_unch = c7_neg_tr = c7_tot = 0
    all_neg_tr = all_tot = 0
    seed_scores: List[float] = []
    seed_scr_scores: List[float] = []
    adapt_ms_all: List[float] = []

    for ax in axes:
        tp = fp = fn = tn = 0
        for r in per_seed:
            for cname, rec in r["downstream"].items():
                y = 1 if rec["true_axes"][ax] else 0
                p = 1 if rec["mechanisms"][mname]["diagnosis"][ax] else 0
                if y == 1 and p == 1: tp += 1
                elif y == 0 and p == 1: fp += 1
                elif y == 1 and p == 0: fn += 1
                else: tn += 1
                if ax == "bnd_shift":
                    if cname != "C7_non_isomorphic":
                        if y == 1 and p == 1: bnd_c16_tp += 1
                        elif y == 0 and p == 1: bnd_c16_fp += 1
                        elif y == 1 and p == 0: bnd_c16_fn += 1
                        else: bnd_c16_tn += 1
                    st = rec["mechanisms"][mname]["boundary_status"]
                    if cname == "C3_dyn_only":
                        c3_tot += 1
                        if p == 1: c3_bnd_fp += 1
                    elif cname == "C5_bnd_only":
                        c5_tot += 1
                        if p == 1: c5_tp += 1
                    elif cname == "C6_combined":
                        c6_tot += 1
                        if p == 1: c6_tp += 1
                    elif cname == "C7_non_isomorphic":
                        c7_tot += 1
                        if p == 1: c7_bnd_fp += 1
                        if st == "INSUFFICIENT_EVIDENCE": c7_insuff += 1
                        elif st == "UNCHANGED": c7_unch += 1
        prec = tp / max(tp + fp, 1)
        rec_v = tp / max(tp + fn, 1)
        axis_f1[ax] = round(2 * prec * rec_v / max(prec + rec_v, 1e-12), 4)
        if ax == "bnd_shift":
            bnd_tp, bnd_fp, bnd_fn, bnd_tn = tp, fp, fn, tn

    for r in per_seed:
        s_m, s_scr = [], []
        for cname, rec in r["downstream"].items():
            m = rec["mechanisms"][mname]
            s_m.append(float(m["score"]))
            s_scr.append(float(rec["scratch_score"]))
            adapt_ms_all.append(float(m["adapt_ms"]))
            all_tot += 1
            if m["transfer_accepted"] and float(m["score"]) < float(rec["scratch_score"]) - 5.0:
                all_neg_tr += 1
            if cname == "C7_non_isomorphic" and m["transfer_accepted"]:
                c7_neg_tr += 1
        seed_scores.append(float(np.mean(s_m)))
        seed_scr_scores.append(float(np.mean(s_scr)))

    prec_all = bnd_tp / max(bnd_tp + bnd_fp, 1)
    rec_all = bnd_tp / max(bnd_tp + bnd_fn, 1)
    c16_p = bnd_c16_tp / max(bnd_c16_tp + bnd_c16_fp, 1)
    c16_r = bnd_c16_tp / max(bnd_c16_tp + bnd_c16_fn, 1)
    c16_f1 = 2 * c16_p * c16_r / max(c16_p + c16_r, 1e-12)

    return {
        "axis_f1": axis_f1,
        "macro_f1": round(float(np.mean(list(axis_f1.values()))), 4),
        "bnd_tp": bnd_tp, "bnd_fp": bnd_fp, "bnd_fn": bnd_fn, "bnd_tn": bnd_tn,
        "bnd_precision": round(prec_all, 4),
        "bnd_recall": round(rec_all, 4),
        "bnd_f1_all": axis_f1["bnd_shift"],
        "bnd_f1_c1_c6": round(c16_f1, 4),
        "c3_dyn_only_bnd_fp": c3_bnd_fp, "c3_dyn_only_bnd_fpr": round(c3_bnd_fp / max(c3_tot, 1), 4),
        "c5_recall": round(c5_tp / max(c5_tot, 1), 4),
        "c6_recall": round(c6_tp / max(c6_tot, 1), 4),
        "c7_bnd_fp": c7_bnd_fp, "c7_bnd_fpr": round(c7_bnd_fp / max(c7_tot, 1), 4),
        "c7_insuff_count": c7_insuff, "c7_insuff_rate": round(c7_insuff / max(c7_tot, 1), 4),
        "c7_unch_count": c7_unch,
        "c7_neg_transfer_count": c7_neg_tr,
        "c7_neg_transfer_rate": round(c7_neg_tr / max(c7_tot, 1), 4),
        "overall_neg_transfer_rate": round(all_neg_tr / max(all_tot, 1), 4),
        "mean_score": round(float(np.mean(seed_scores)), 4),
        "mean_score_ci95": _bootstrap_ci(seed_scores),
        "scratch_mean_score": round(float(np.mean(seed_scr_scores)), 4),
        "mean_adapt_ms": round(float(np.mean(adapt_ms_all)), 2),
        "per_seed_scores": [round(x, 4) for x in seed_scores],
        "per_seed_scratch_scores": [round(x, 4) for x in seed_scr_scores],
    }


def run_stage_f(seeds: List[int], out_path: Path, workers: int = 4) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"=== Phase 19F Stage F ({len(seeds)} seeds: {seeds[0]}..{seeds[-1]}, workers={workers}) ===")
    if workers > 1 and len(seeds) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            per_seed = list(ex.map(run_single_seed_stage_f, seeds))
    else:
        per_seed = [run_single_seed_stage_f(s) for s in seeds]
    per_seed.sort(key=lambda d: d["seed"])

    iso_mechs = ["M2", "M4", "M5", "M6", "M6_m2"]
    ds_mechs = [m for m, _ in MECH_SPECS]

    sb_agg = {m: _agg_isolated_stage_b(per_seed, m) for m in iso_mechs}
    sc_agg = {m: _agg_isolated_stage_c(per_seed, m) for m in iso_mechs}
    ds_agg = {m: _agg_downstream(per_seed, m) for m in ds_mechs}

    # Paired statistical tests (M6 vs scratch, M6 vs M0, M6 vs M5, M6 vs M6_m2) with Holm-Bonferroni
    s_m6 = np.asarray(ds_agg["M6"]["per_seed_scores"], dtype=float)
    s_scr = np.asarray(ds_agg["M6"]["per_seed_scratch_scores"], dtype=float)
    s_m0 = np.asarray(ds_agg["M0"]["per_seed_scores"], dtype=float)
    s_m5 = np.asarray(ds_agg["M5"]["per_seed_scores"], dtype=float)
    s_m6m2 = np.asarray(ds_agg["M6_m2"]["per_seed_scores"], dtype=float)

    raw_tests = {
        "M6_vs_scratch": paired_stats(s_m6, s_scr, higher_is_better=True, seed=601),
        "M6_vs_M0": paired_stats(s_m6, s_m0, higher_is_better=True, seed=602),
        "M6_vs_M5": paired_stats(s_m6, s_m5, higher_is_better=True, seed=603),
        "M6_vs_M6_m2": paired_stats(s_m6, s_m6m2, higher_is_better=True, seed=604),
    }
    keys = list(raw_tests.keys())
    holm_map = holm_bonferroni({k: raw_tests[k]["perm_p"] for k in keys})
    for k in keys:
        raw_tests[k]["p_holm"] = round(float(holm_map[k]), 6)
        raw_tests[k]["ci95_diff"] = _bootstrap_ci(
            (s_m6 - {"M6_vs_scratch": s_scr, "M6_vs_M0": s_m0, "M6_vs_M5": s_m5, "M6_vs_M6_m2": s_m6m2}[k]).tolist()
        )

    ast_audit = ast_leakage_audit_phase19()
    ast_viols = list(ast_audit.get("violations", []))
    m6_diag_ms = round(float(np.mean([r["m6_diag_ms_mean"] for r in per_seed])), 4)
    m6_adapt_ms = round(float(np.mean([r["m6_adapt_ms_mean"] for r in per_seed])), 2)
    m6_infer_ms = round(float(np.mean([r["m6_infer_ms_mean"] for r in per_seed])), 4)
    max_det_diff = max(float(r["determinism_diff"]) for r in per_seed)

    # Pre-registered hypothesis verdicts (M6 primary)
    ds_m6 = ds_agg["M6"]
    sc_m6 = sc_agg["M6"]
    sb_m6 = sb_agg["M6"]
    h1 = bool(
        ds_m6["bnd_f1_all"] >= 0.80
        and ds_m6["c7_bnd_fpr"] <= 0.05
        and ds_m6["c7_insuff_rate"] >= 0.90
        and ds_m6["macro_f1"] >= 0.85
    )
    h2 = bool(sc_m6["f1"] >= 0.85 and sc_m6["fpr"] <= 0.15 and sc_m6["c01_dyn_only_fpr"] <= 0.15)
    h3 = bool(sb_m6["f1"] >= 0.85 and sb_m6["b3_insuff_rate"] >= 0.90)
    h4 = bool(sc_m6["brier"] <= 0.12 and sc_m6["ece_5bin"] <= 0.12 and sc_m6["mean_latency"] <= 20.0)
    h5 = bool(
        raw_tests["M6_vs_scratch"]["mean_delta"] >= 20.0
        and raw_tests["M6_vs_scratch"]["p_holm"] < 0.01
        and raw_tests["M6_vs_M0"]["mean_delta"] >= -1.0
        and raw_tests["M6_vs_M5"]["mean_delta"] >= -1.0
        and ds_m6["c7_neg_transfer_rate"] == 0.0
    )
    h6 = bool(
        m6_diag_ms <= 5.0
        and m6_adapt_ms <= 2000.0
        and m6_infer_ms <= 15.0
        and max_det_diff == 0.0
        and len(ast_viols) == 0
    )
    verdicts = {
        "P19F-F-H1": "MET" if h1 else "NOT MET",
        "P19F-F-H2": "MET" if h2 else "NOT MET",
        "P19F-F-H3": "MET" if h3 else "NOT MET",
        "P19F-F-H4": "MET" if h4 else "NOT MET",
        "P19F-F-H5": "MET" if h5 else "NOT MET",
        "P19F-F-H6": "MET" if h6 else "NOT MET",
    }

    payload = {
        "phase": "19F_stage_f",
        "report_id": "CSP-P19F-E002",
        "n_seeds": len(seeds),
        "seeds": seeds,
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "stage_b_isolated": sb_agg,
        "stage_c_isolated": sc_agg,
        "downstream_integrated": ds_agg,
        "paired_tests": raw_tests,
        "compute_and_integrity": {
            "m6_diag_ms_mean": m6_diag_ms,
            "m6_adapt_ms_mean": m6_adapt_ms,
            "m6_infer_ms_per_step": m6_infer_ms,
            "determinism_max_diff": max_det_diff,
            "ast_violations": ast_viols,
        },
        "verdicts": verdicts,
        "per_seed": per_seed,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {payload['elapsed_total_s']}s | Verdicts: {verdicts}")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run exploratory smoke seeds 9971..9975 (n=5)")
    ap.add_argument("--confirmatory", action="store_true", help="Run locked confirmatory seeds 421..440 (n=20)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.confirmatory:
        run_stage_f(CONFIRMATORY_SEEDS_19F_F, Path("logs/phase19f/p19f_stage_f_confirmatory_results.json"), args.workers)
    else:
        run_stage_f(SMOKE_SEEDS_19F_F, Path("logs/phase19f/p19f_stage_f_smoke_results.json"), args.workers)


if __name__ == "__main__":
    main()
