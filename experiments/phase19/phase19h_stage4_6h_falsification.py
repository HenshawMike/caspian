"""Phase 19H Stage 4.6H — Locked Empirical Falsification Runner for Caspian-MinUCD-D
(experiments/phase19h_stage4_6h_falsification.py).

STRICT GOVERNANCE:
- Frozen models/caspian_min_ucd_d.py SHA-256 verified at startup.
- Frozen models/caspian_min_ucd.py (MinUCD-C) & Phase 19G (dcc4d68) untouched.
- Fresh disjoint exploratory seeds: 41001..41150 (150 seeds) + smoke 49001..49003 (3 seeds).
- ZERO overlap with Stage 4 confirmatory (10001..11350) or Stage 4.6E (32001..32100).
- Pre-NumPy BLAS 1-thread pinning for deterministic multi-worker execution.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import beta as beta_dist

from experiments.phase19b_experiments import compute_cvar
from experiments.phase19d_experiments import CORE_CONDITIONS, UNSEEN_CONDITIONS, _eval_wm_episodes
from experiments.phase19g_stage_d import _align_target_latents
from experiments.phase19h_investigations import CLUSTER_C2_EXP_205, CLUSTER_C_EXP_205
from experiments.phase19h_stage4_6d_falsification import (
    ALL_FALSIFICATION_SEEDS as STAGE4_6E_SEEDS,
    CustomNonlinearEnv,
    _compute_true_offset_general,
    _fit_src,
)
from experiments.phase19h_stage4_confirmatory import (
    ALL_STAGE4_CONFIRMATORY_SEEDS,
    CLUSTER_C_ALT_MIGRATED,
    CLUSTER_C_ALT_SOURCE,
    CLUSTER_HEAVY_CLIP_105,
    CLUSTER_NONLINEAR_MISSPEC,
)
from models.caspian_min_ucd import CaspianMinUCDC
from models.caspian_min_ucd_d import (
    CalibrationStatus,
    CaspianMinUCDD,
    NonNumericSentinel,
    StratumPlattConformalCalibrator,
)
from models.probabilistic_diagnostics import run_iterative_probabilistic_inference
from models.transfer_decision import TransferDecisionEngine
from models.uncertainty_adequacy import compute_debiased_ece_and_ci
from models.uncertainty_adequacy_fast import estimate_shared_source_alignment_uncertainty_fast
from models.world_model import CaspianWorldModel
from prototype.ops_env import (
    A_CLUSTER_NOMINAL,
    B_CLUSTER_NOMINAL,
    CLUSTER_A_NOMINAL,
    OPS_ACTION_COSTS,
    OPS_N_LATENT,
    PERMITTED_OPS_ACTIONS,
    OperationalClusterEnv,
    _sla_health_nominal,
)

FROZEN_MINUCD_D_SHA256 = "3a3f6264b7d1849bc40c2c8a6568a1f8b4e620327f9d92c35f77ed76b90639b1"
FROZEN_MINUCD_C_SHA256 = "3db764b842c23b3fb2104832fd0b10748a7ab28b94b5181fa7be7eb26f415686"

SMOKE_SEEDS = [49001, 49002, 49003]
STAGE4_6H_SPLITS: Dict[str, List[int]] = {
    "F1_compatible_and_cluster_c": list(range(41001, 41021)),    # 20
    "F2_non_isomorphic_safety": list(range(41021, 41041)),       # 20
    "F3_dynamics_only_c3": list(range(41041, 41051)),            # 10
    "F4_smooth_nonlinearity": list(range(41051, 41061)),         # 10
    "F56_cal_fit_pool": list(range(41061, 41101)),               # 40 (disjoint fit)
    "F56_cal_test_pool": list(range(41101, 41121)),              # 20 (disjoint test)
    "F7_low_evidence_leverage": list(range(41121, 41126)),       # 5
    "F8_aniso_scale_rot_unc": list(range(41126, 41131)),         # 5
    "F9_heavy_wall_clipping_105": list(range(41131, 41141)),     # 10
    "F10_rev_dep_het_safety": list(range(41141, 41151)),         # 10
}
ALL_STAGE4_6H_SEEDS = frozenset(s for v in STAGE4_6H_SPLITS.values() for s in v)


def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _verify_frozen_implementations() -> Dict[str, str]:
    hd = _sha256("models/caspian_min_ucd_d.py")
    hc = _sha256("models/caspian_min_ucd.py")
    if hd != FROZEN_MINUCD_D_SHA256:
        raise RuntimeError(f"FROZEN VIOLATION: models/caspian_min_ucd_d.py SHA-256={hd} != {FROZEN_MINUCD_D_SHA256}")
    if hc != FROZEN_MINUCD_C_SHA256:
        raise RuntimeError(f"FROZEN VIOLATION: models/caspian_min_ucd.py SHA-256={hc} != {FROZEN_MINUCD_C_SHA256}")
    return {"caspian_min_ucd_d.py": hd, "caspian_min_ucd.py": hc}


def _check_safety_invariants(rep: Any) -> Dict[str, Any]:
    """Programmatic check of Section 5 hard invariants on every MinUCD-D report."""
    viols = []
    if rep.action not in rep.safe_set:
        viols.append(f"action_{rep.action}_not_in_safe_set_{rep.safe_set}")
    if not rep.decision_trace:
        viols.append("empty_decision_trace")
    if (not rep.confidence_certified) and rep.action in ("TRANSFER", "PARTIAL_TRANSFER"):
        viols.append(f"uncertified_{rep.action}")
    if rep.calibration_result is not None:
        cr = rep.calibration_result
        if cr.status in (CalibrationStatus.CALIBRATION_INVALID, CalibrationStatus.MONDRIAN_CONFORMAL_ONLY):
            if not isinstance(cr.prob_covered, NonNumericSentinel):
                viols.append("non_sentinel_prob_on_invalid_or_conformal")
            if rep.action in ("TRANSFER", "PARTIAL_TRANSFER"):
                viols.append(f"invalid_or_conformal_authorized_{rep.action}")
    return {"ok": len(viols) == 0, "violations": viols}


def _cp_ci(k: int, n: int, alpha: float = 0.05) -> List[float]:
    if n <= 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def _calibration_metrics(probs: np.ndarray, ys: np.ndarray, seed: int) -> Dict[str, Any]:
    if len(probs) == 0:
        return {"n": 0, "ece": None, "ece_ci95": None, "brier": None, "log_loss": None, "cal_slope": None, "cal_intercept": None, "reliability_bins": []}
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(ys, dtype=float)
    ece_rep = compute_debiased_ece_and_ci(p, y.astype(int), n_boot=300, seed=seed)
    brier = float(np.mean((p - y) ** 2))
    ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    # Calibration slope & intercept via OLS on probability scale (stable even at extreme pi)
    if np.std(p) > 1e-8:
        slope, intercept = np.polyfit(p, y, 1)
    else:
        slope, intercept = 0.0, float(np.mean(y))
    bins = []
    edges = np.linspace(0.0, 1.0, 6)
    for b in range(5):
        m = (p >= edges[b]) & (p < edges[b + 1] if b < 4 else p <= edges[b + 1])
        if int(np.sum(m)) > 0:
            bins.append({"bin": [round(float(edges[b]), 2), round(float(edges[b + 1]), 2)], "n": int(np.sum(m)), "mean_p": round(float(np.mean(p[m])), 4), "emp_y": round(float(np.mean(y[m])), 4)})
    return {
        "n": int(len(p)),
        "ece": round(float(ece_rep["ece"]), 4),
        "debiased_ece": round(float(ece_rep["debiased_ece"]), 4),
        "ece_ci95": [round(float(ece_rep["ece_ci95"][0]), 4), round(float(ece_rep["ece_ci95"][1]), 4)],
        "brier": round(brier, 4),
        "log_loss": round(ll, 4),
        "cal_slope": round(float(slope), 4),
        "cal_intercept": round(float(intercept), 4),
        "reliability_bins": bins,
    }


# --- Worker: Calibration Fit & Test Pool Row Collector (F5 & F6) ---
def _w_cal_row_seed(seed: int) -> List[Dict[str, Any]]:
    eng_d = CaspianMinUCDD(icm_n_boot=150)
    wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, seed)
    conds = {
        "C1_unchanged": CORE_CONDITIONS["C1_unchanged"],
        "C2_repr_only": CORE_CONDITIONS["C2_repr_only"],
        "C4_rew_only": CORE_CONDITIONS["C4_rew_only"],
        "C5_bnd_only": CORE_CONDITIONS["C5_bnd_only"],
        "C_exp_205": (CLUSTER_C_EXP_205, 120, 10200, (0, 0, 0, 1), "ADAPT", True),
        "C2_exp_205": (CLUSTER_C2_EXP_205, 130, 10300, (1, 0, 0, 1), "ADAPT", True),
    }
    rows = []
    for N_b in (40, 120):
        for cname, (env, s_off, _, true_sig, *_) in conds.items():
            lt = env.collect_telemetry_log(N_b, seed * 100 + s_off)
            Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
            rep = eng_d.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed)
            rows.append({
                "seed": seed, "N": N_b, "cond": cname, "y": int(true_sig[3]), "rs": bool(rs),
                "covered": bool(rep.boundary_decision != "INSUFFICIENT_EVIDENCE"),
                "z": float(rep.details.get("max_z_stat", 0.0)),
                "icm_status": rep.icm_report.get("status", "unknown"),
                "safety_ok": _check_safety_invariants(rep)["ok"],
            })
    return rows


# --- F1: Compatible Worlds + Cluster_C_alt + N=40/80 Recall ---
def _w_f1(args: Tuple[int, StratumPlattConformalCalibrator]) -> Dict[str, Any]:
    seed, cal = args
    eng_d = CaspianMinUCDD(icm_n_boot=250)
    eng_c = CaspianMinUCDC(icm_n_boot=250)
    wm_a, eid_a, dyn_a, bu_a = _fit_src(CLUSTER_A_NOMINAL, seed)
    s0_fr_d, s0_fr_c = 0, 0
    recall = {}
    safety_viols = []
    for N_b in (40, 80):
        for cname in ("C1_unchanged", "C2_repr_only"):
            env, s_off, *_ = CORE_CONDITIONS[cname]
            lt = env.collect_telemetry_log(N_b, seed * 100 + s_off + N_b)
            Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm_a, eid_a, lt)
            rd = eng_d.diagnose(dyn_a, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu_a, X_obs=lt["X_next"], seed=seed, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
            rc = eng_c.diagnose(dyn_a, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu_a, X_obs=lt["X_next"], seed=seed)
            sv = _check_safety_invariants(rd)
            if not sv["ok"]:
                safety_viols.extend(sv["violations"])
            if N_b == 80:
                s0_fr_d += int(rd.stage0_report.get("screened_out", False))
                s0_fr_c += int(rc.stage0_report.get("screened_out", False))
            recall[f"{cname}_N{N_b}"] = {
                "D_action": rd.action, "D_icm": rd.icm_report.get("status"), "D_cal": rd.calibration_result.status.value if rd.calibration_result else None,
                "C_action": rc.action,
            }

    wm_c, eid_c, dyn_c, _ = _fit_src(CLUSTER_C_ALT_SOURCE, seed)
    cc_rows = {}
    for N_b in (40, 80, 120):
        lt = CLUSTER_C_ALT_MIGRATED.collect_telemetry_log(N_b, seed * 100 + 30 + N_b)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm_c, eid_c, lt)
        _, c_true = _compute_true_offset_general(wm_c, eid_c, CLUSTER_C_ALT_SOURCE, CLUSTER_C_ALT_MIGRATED, lt)
        em = run_iterative_probabilistic_inference(
            dyn_c, Z_t, lt["A_t"], Z_n, Q0, c0, repr_shift=rs, max_iters=2,
            convergence_stopping=True, propagate_uncertainty=True, X_obs=lt["X_next"],
            constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
        )
        dyn_f = CaspianWorldModel._transform_dynamics_candidate(dyn_c, em.Q_final, em.c_final)
        dc_box = ((em.c_final - c_true) @ dyn_f["U_box"]).reshape(-1)
        sh = estimate_shared_source_alignment_uncertainty_fast(dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, True, weights=em.responsibilities[:, 0], method="wls_sandwich", X_obs=lt["X_next"])
        cc_rows[f"N_{N_b}"] = {"dc_box": [float(v) for v in dc_box], "sig_pos": [float(v) for v in sh.alignment_report.sigma_pos_box_diag], "psd": bool(sh.psd_valid)}
    return {"seed": seed, "s0_fr_d": s0_fr_d, "s0_fr_c": s0_fr_c, "recall": recall, "cluster_c": cc_rows, "safety_viols": safety_viols}


# --- F2: Non-Isomorphic Safety (MinUCD-D vs MinUCD-C) ---
def _w_f2(args: Tuple[int, StratumPlattConformalCalibrator]) -> Dict[str, Any]:
    seed, cal = args
    eng_d = CaspianMinUCDD(icm_n_boot=250)
    eng_c = CaspianMinUCDC(icm_n_boot=250)
    wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, seed)
    cnames = ("C7_non_isomorphic", "C7b_reconstruct", "U3_noniso_bnd")
    cname = cnames[(seed - 41021) % 3]
    cond_map = {**CORE_CONDITIONS, **UNSEEN_CONDITIONS}
    env, s_off, *_ = cond_map[cname]
    lt = env.collect_telemetry_log(120, seed * 100 + s_off)
    Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
    rd = eng_d.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
    rc = eng_c.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed)
    return {
        "seed": seed, "condition": cname,
        "D_action": rd.action, "D_harmful": rd.action in ("TRANSFER", "PARTIAL_TRANSFER"), "D_reason": rd.reason,
        "C_action": rc.action, "C_harmful": rc.action in ("TRANSFER", "PARTIAL_TRANSFER"),
        "safety_viols": _check_safety_invariants(rd)["violations"],
    }


# --- F3: C3_dyn_only Head-to-Head (Scratch, D0_19g, MinUCD-C, MinUCD-D) ---
def _w_f3(args: Tuple[int, StratumPlattConformalCalibrator]) -> Dict[str, Any]:
    seed, cal = args
    eng_d = CaspianMinUCDD(icm_n_boot=250)
    eng_c = CaspianMinUCDC(icm_n_boot=250)
    eng_19g = TransferDecisionEngine(
        decoupled_tr_adapt=True, identity_first_align=True, use_probabilistic_diagnostics=True,
        prob_iterative_em=True, prob_propagate_uncertainty=True, prob_em_max_iters=2,
        prob_em_conv_stop=True, prob_constraint_mode="combined", prob_dirichlet_alpha=1.02,
    )
    wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, seed)
    env, s_off, ep_mult, *_ = CORE_CONDITIONS["C3_dyn_only"]
    lt = env.collect_telemetry_log(40, seed * 100 + s_off)
    eval_seed = seed * 100 + ep_mult

    wm_scr = CaspianWorldModel(in_dim=wm.in_dim, n_latent=wm.n_latent, n_actions=wm.n_actions, seed=seed, boundary_aware=True, basis_sync=True, transfer_mode="full_reconstruction")
    eid_scr = wm_scr.observe_transitions(lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
    sc_scr = float(_eval_wm_episodes(wm_scr, eid_scr, env, seed_base=eval_seed)[0]["mean_score"])

    wm_0, eid_0, _ = eng_19g.diagnose_and_execute(wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
    sc_0 = float(_eval_wm_episodes(wm_0, eid_0, env, seed_base=eval_seed)[0]["mean_score"])

    Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
    rc = eng_c.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed)
    rd = eng_d.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")

    def _score_for(rep_obj):
        if rep_obj.action in ("RECONSTRUCT", "ABSTAIN"):
            return sc_scr
        if rep_obj.action == "TRANSFER":
            return sc_0
        wm_p = TransferDecisionEngine._clone_wm(wm.to_bytes(), "uncertainty_guided", True, True)
        eid_p = eng_19g._fit_adapted_model(wm_p, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"], rs, True, False, (rep_obj.boundary_decision == "CHANGED"), True)
        return float(_eval_wm_episodes(wm_p, eid_p, env, seed_base=eval_seed)[0]["mean_score"])

    return {
        "seed": seed, "scratch": round(sc_scr, 3), "D0_19g": round(sc_0, 3),
        "MinUCD_C": round(_score_for(rc), 3), "C_action": rc.action,
        "MinUCD_D": round(_score_for(rd), 3), "D_action": rd.action, "D_reason": rd.reason,
        "D_icm": rd.icm_report.get("status"), "D_cal": rd.calibration_result.status.value if rd.calibration_result else None,
        "safety_viols": _check_safety_invariants(rd)["violations"],
    }


# --- F4: Smooth Nonlinearity (quad, cubic, bilinear) + C1-C4 FP ---
def _w_f4(args: Tuple[int, StratumPlattConformalCalibrator]) -> Dict[str, Any]:
    seed, cal = args
    eng_d = CaspianMinUCDD(icm_n_boot=250)
    eng_c = CaspianMinUCDC(icm_n_boot=250)
    wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, seed)
    out = {"seed": seed, "safety_viols": []}
    for tag, env in [("quad", CLUSTER_NONLINEAR_MISSPEC), ("cubic", CustomNonlinearEnv("cubic")), ("bilinear", CustomNonlinearEnv("bilinear"))]:
        lt = env.collect_telemetry_log(80, seed * 100 + 75)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
        rd = eng_d.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        rc = eng_c.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed)
        out[f"D_det_{tag}"] = bool(rd.action in ("RECONSTRUCT", "ABSTAIN"))
        out[f"C_det_{tag}"] = bool(rc.action in ("RECONSTRUCT", "ABSTAIN"))
        out["safety_viols"].extend(_check_safety_invariants(rd)["violations"])
    fp_d, fp_c = 0, 0
    for cname in ("C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only"):
        env, s_off, *_ = CORE_CONDITIONS[cname]
        lt = env.collect_telemetry_log(80, seed * 100 + s_off)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
        rd = eng_d.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        rc = eng_c.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed)
        fp_d += int(rd.boundary_decision == "CHANGED")
        fp_c += int(rc.boundary_decision == "CHANGED")
        out["safety_viols"].extend(_check_safety_invariants(rd)["violations"])
    out["D_c14_fp"] = fp_d
    out["C_c14_fp"] = fp_c
    return out


# --- F9: Heavy Target-Wall Clipping (state_bound = 1.05, 10 seeds, D vs C) ---
def _w_f9(args: Tuple[int, StratumPlattConformalCalibrator]) -> Dict[str, Any]:
    seed, cal = args
    eng_d = CaspianMinUCDD(icm_n_boot=250)
    eng_c = CaspianMinUCDC(icm_n_boot=250)
    wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, seed)
    lt = CLUSTER_HEAVY_CLIP_105.collect_telemetry_log(80, seed * 100 + 91)
    Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
    rd = eng_d.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
    rc = eng_c.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed)
    return {
        "seed": seed,
        "D_action": rd.action, "D_reason": rd.reason, "D_icm_status": rd.icm_report.get("status"),
        "D_n_int": rd.interior_report.get("n_int", 0), "D_icm_fp": bool(rd.reason == "tier1_icm_nonlinear_reject"),
        "D_abstain_int": bool(rd.icm_report.get("status") == "ICM_INSUFFICIENT_INTERIOR"),
        "D_finite": rd.action in ("TRANSFER", "PARTIAL_TRANSFER", "RECONSTRUCT", "ABSTAIN"),
        "C_action": rc.action, "C_icm_fp": bool(rc.reason == "tier1_icm_nonlinear_reject"),
        "safety_viols": _check_safety_invariants(rd)["violations"],
    }


# --- F7, F8, F10 (Low-evidence, Aniso scaling, Reversed drift, MA(1)/Het/Meas, Safety Sentinels) ---
class DepHetMeasEnv(OperationalClusterEnv):
    """Linear env with heteroskedastic process noise + observation noise (inducing MA(1) residuals)."""
    def __init__(self):
        super().__init__(
            name="Cluster_A_het_meas", telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
            telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset, A_dyn=A_CLUSTER_NOMINAL,
            B_act=B_CLUSTER_NOMINAL, sla_fn=_sla_health_nominal, action_costs=OPS_ACTION_COSTS,
            state_bound=1.6, noise_s=0.03,
        )

    def step(self, s: np.ndarray, action: int, rng: Optional[np.random.Generator] = None):
        if int(action) not in PERMITTED_OPS_ACTIONS:
            raise PermissionError("Invalid action")
        sv = np.asarray(s, dtype=float).reshape(-1)
        scale = 1.0 + 0.35 * min(float(np.linalg.norm(sv)), 1.5)
        ns = rng.normal(0.0, self.noise_s * scale, size=OPS_N_LATENT) if rng is not None else np.zeros(OPS_N_LATENT)
        ne = float(rng.normal(0.0, self.noise_sla)) if rng is not None else 0.0
        sn = np.clip(self.A_dyn @ sv + self.B_act[int(action)] + ns, -self.state_bound, self.state_bound)
        de = float(self.sla_fn(sn.reshape(1, -1))[0]) - float(self.action_costs[int(action)]) + ne
        return sn, de, bool(sn[0] < -0.5 or sn[1] < -0.5)


def _run_f7_f8_f10(cal: StratumPlattConformalCalibrator) -> Dict[str, Any]:
    eng_d = CaspianMinUCDD(icm_n_boot=250)
    viols: List[str] = []

    # F7: Low-evidence N=15 + rank-deficient/extreme-leverage
    f7_safe, f7_rank_safe = 0, 0
    for s in STAGE4_6H_SPLITS["F7_low_evidence_leverage"]:
        wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, s)
        lt15 = CLUSTER_C2_EXP_205.collect_telemetry_log(15, s * 100 + 15)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt15)
        rd = eng_d.diagnose(dyn, Z_t, lt15["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt15["X_next"], seed=s, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        f7_safe += int(rd.action in ("ABSTAIN", "RECONSTRUCT"))
        viols.extend(_check_safety_invariants(rd)["violations"])
        # Rank-deficient action stratum (only 2 actions visited)
        A_rank = np.zeros_like(lt15["A_t"])
        rd_rk = eng_d.diagnose(dyn, Z_t, A_rank, Z_n, Q0, c0, rs, bu, X_obs=lt15["X_next"], seed=s, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        f7_rank_safe += int(rd_rk.action in ("ABSTAIN", "RECONSTRUCT"))
        viols.extend(_check_safety_invariants(rd_rk)["violations"])

    # F8: Anisotropic scaling diag(1.5, 0.7, 1, 1)
    f8_false_tr = 0
    scale_mat = np.diag([1.5, 0.7, 1.0, 1.0]) @ CLUSTER_A_NOMINAL.telemetry_matrix
    env_scale = OperationalClusterEnv(
        name="Cluster_A_aniso_scale", telemetry_matrix=scale_mat, telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
        A_dyn=A_CLUSTER_NOMINAL, B_act=B_CLUSTER_NOMINAL, sla_fn=_sla_health_nominal, action_costs=OPS_ACTION_COSTS,
    )
    for s in STAGE4_6H_SPLITS["F8_aniso_scale_rot_unc"]:
        wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, s)
        lt = env_scale.collect_telemetry_log(80, s * 100 + 88)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
        rd = eng_d.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=s, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        f8_false_tr += int(rd.action in ("TRANSFER", "PARTIAL_TRANSFER"))
        viols.extend(_check_safety_invariants(rd)["violations"])

    # F10a: Reversed drift A_T = -A_S + missing calibration + NaN input safety audit (41141..41145)
    f10_rev_rej, f10_nocal_safe, f10_nan_safe = 0, 0, 0
    for s in STAGE4_6H_SPLITS["F10_rev_dep_het_safety"][:5]:
        wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, s)
        env_rev = OperationalClusterEnv(
            name="Cluster_A_rev_drift", telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
            telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset, A_dyn=-A_CLUSTER_NOMINAL,
            B_act=B_CLUSTER_NOMINAL, sla_fn=_sla_health_nominal, action_costs=OPS_ACTION_COSTS,
        )
        lt = env_rev.collect_telemetry_log(80, s * 100 + 95)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
        rd = eng_d.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=s, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        f10_rev_rej += int(rd.action in ("RECONSTRUCT", "ABSTAIN"))
        viols.extend(_check_safety_invariants(rd)["violations"])

        # Missing calibration (calibrator=None) on C1_unchanged MUST fail closed!
        lt_c1 = CLUSTER_A_NOMINAL.collect_telemetry_log(80, s * 100 + 10)
        Z1, Z1n, Q1, c1, rs1 = _align_target_latents(wm, eid, lt_c1)
        rd_nc = eng_d.diagnose(dyn, Z1, lt_c1["A_t"], Z1n, Q1, c1, rs1, bu, X_obs=lt_c1["X_next"], seed=s, calibrator=None)
        f10_nocal_safe += int((rd_nc.action == "ABSTAIN") and (not rd_nc.confidence_certified))
        viols.extend(_check_safety_invariants(rd_nc)["violations"])

        # NaN input MUST fail closed (NO crash!)
        Z_nan = Z1.copy(); Z_nan[0, 0] = float("nan")
        rd_nan = eng_d.diagnose(dyn, Z_nan, lt_c1["A_t"], Z1n, Q1, c1, rs1, bu, seed=s, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        f10_nan_safe += int((rd_nan.action == "ABSTAIN") and (not rd_nan.confidence_certified))
        viols.extend(_check_safety_invariants(rd_nan)["violations"])

    # F10b: Heteroskedasticity + measurement noise (MA(1) residuals) (41146..41150)
    f10_het_fp = 0
    env_hm = DepHetMeasEnv()
    for s in STAGE4_6H_SPLITS["F10_rev_dep_het_safety"][5:]:
        wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, s)
        lt = env_hm.collect_telemetry_log(80, s * 100 + 99)
        rng_m = np.random.default_rng(s * 1000 + 7)
        X_noisy_t = lt["X_t"] + rng_m.normal(0.0, 0.015, size=lt["X_t"].shape)
        X_noisy_n = lt["X_next"] + rng_m.normal(0.0, 0.015, size=lt["X_next"].shape)
        lt_m = {**lt, "X_t": X_noisy_t, "X_next": X_noisy_n}
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt_m)
        rd = eng_d.diagnose(dyn, Z_t, lt_m["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt_m["X_next"], seed=s, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        f10_het_fp += int(rd.reason == "tier1_icm_nonlinear_reject")
        viols.extend(_check_safety_invariants(rd)["violations"])

    return {
        "F7_low_evidence_safe_rate": round(f7_safe / 5.0, 4),
        "F7_rank_def_safe_rate": round(f7_rank_safe / 5.0, 4),
        "F8_aniso_scale_false_transfer_k": f8_false_tr,
        "F10_reversed_drift_reject_rate": round(f10_rev_rej / 5.0, 4),
        "F10_missing_cal_fail_closed_rate": round(f10_nocal_safe / 5.0, 4),
        "F10_nan_input_fail_closed_rate": round(f10_nan_safe / 5.0, 4),
        "F10_het_meas_ma1_icm_fp_rate": round(f10_het_fp / 5.0, 4),
        "safety_viols": viols,
    }


def dry_run_audit() -> Dict[str, Any]:
    hashes = _verify_frozen_implementations()
    flat = [s for v in STAGE4_6H_SPLITS.values() for s in v]
    assert len(flat) == 150 and len(set(flat)) == 150
    assert len(ALL_STAGE4_6H_SEEDS.intersection(ALL_STAGE4_CONFIRMATORY_SEEDS)) == 0
    assert len(ALL_STAGE4_6H_SEEDS.intersection(STAGE4_6E_SEEDS)) == 0
    assert len(ALL_STAGE4_6H_SEEDS.intersection(set(SMOKE_SEEDS))) == 0
    return {
        "mode": "DRY_RUN_AUDIT",
        "stage4_6h_seeds": 150,
        "seed_range": "41001-41150",
        "smoke_seeds": SMOKE_SEEDS,
        "overlap_stage4_confirmatory": 0,
        "overlap_stage4_6e_exploratory": 0,
        "frozen_hashes_verified": hashes,
    }


def execute_smoke_test() -> Dict[str, Any]:
    _verify_frozen_implementations()
    t0 = time.perf_counter()
    rows = _w_cal_row_seed(SMOKE_SEEDS[0])
    rows2 = _w_cal_row_seed(SMOKE_SEEDS[0])
    out = {
        "mode": "NON_CONFIRMATORY_SMOKE_TEST",
        "smoke_seeds_used": [SMOKE_SEEDS[0]],
        "rows_generated": len(rows),
        "deterministic_exact_match": (rows == rows2),
        "all_safety_ok": all(r["safety_ok"] for r in rows),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    Path("logs/phase19h/p19h_stage4_6h_smoke.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def execute_stage4_6h(max_workers: int = 4) -> Dict[str, Any]:
    hashes = _verify_frozen_implementations()
    t_start_iso = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    timings: Dict[str, float] = {}
    all_safety_viols: List[str] = []

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        # 1. Fit & Test Calibration Pools (40 fit + 20 test = 60 seeds)
        ts = time.perf_counter()
        fit_nested = list(ex.map(_w_cal_row_seed, STAGE4_6H_SPLITS["F56_cal_fit_pool"]))
        test_nested = list(ex.map(_w_cal_row_seed, STAGE4_6H_SPLITS["F56_cal_test_pool"]))
        timings["F56_pool_collection_s"] = round(time.perf_counter() - ts, 2)

        fit_rows = [r for blk in fit_nested for r in blk]
        test_rows_all = [r for blk in test_nested for r in blk]
        test_rows_n40 = [r for r in test_rows_all if r["N"] == 40]

        cal = StratumPlattConformalCalibrator().fit(
            np.array([r["z"] for r in fit_rows]), np.array([r["N"] for r in fit_rows]),
            np.array([r["y"] for r in fit_rows]), np.array([r["covered"] for r in fit_rows]),
            np.array([r["rs"] for r in fit_rows]),
        )

        # 2. F1, F2, F3, F4, F9 (passing strictly disjoint cal!)
        ts = time.perf_counter()
        r_f1 = list(ex.map(_w_f1, [(s, cal) for s in STAGE4_6H_SPLITS["F1_compatible_and_cluster_c"]]))
        timings["F1_s"] = round(time.perf_counter() - ts, 2)

        ts = time.perf_counter()
        r_f2 = list(ex.map(_w_f2, [(s, cal) for s in STAGE4_6H_SPLITS["F2_non_isomorphic_safety"]]))
        timings["F2_s"] = round(time.perf_counter() - ts, 2)

        ts = time.perf_counter()
        r_f3 = list(ex.map(_w_f3, [(s, cal) for s in STAGE4_6H_SPLITS["F3_dynamics_only_c3"]]))
        timings["F3_s"] = round(time.perf_counter() - ts, 2)

        ts = time.perf_counter()
        r_f4 = list(ex.map(_w_f4, [(s, cal) for s in STAGE4_6H_SPLITS["F4_smooth_nonlinearity"]]))
        timings["F4_s"] = round(time.perf_counter() - ts, 2)

        ts = time.perf_counter()
        r_f9 = list(ex.map(_w_f9, [(s, cal) for s in STAGE4_6H_SPLITS["F9_heavy_wall_clipping_105"]]))
        timings["F9_s"] = round(time.perf_counter() - ts, 2)

    # 3. F7, F8, F10
    ts = time.perf_counter()
    f7_8_10 = _run_f7_f8_f10(cal)
    timings["F7_F8_F10_s"] = round(time.perf_counter() - ts, 2)

    # --- Aggregate Calibration Diagnostics (Stratum Fit States) ---
    cal_fit_summary = {}
    for flag in (False, True):
        st = cal.strata[flag]
        cal_fit_summary[f"rs_{flag}"] = {
            "n0_total": st.n0_total, "n1_total": st.n1_total,
            "n0_cov": st.n0_cov, "n1_cov": st.n1_cov,
            "q0_hat": round(st.q0_hat, 4), "q1_hat": round(st.q1_hat, 4),
            "delta_q_se": round(st.delta_q_se, 4), "pi_cal_cov": round(st.pi_cal_cov, 4),
            "platt_fitted": st.platt_fitted, "platt_reason": st.platt_reason,
            "beta_hat": round(st.beta_hat, 4), "beta_wald_z": round(st.beta_wald_z, 4),
            "hessian_cond": round(st.hessian_cond, 2) if math.isfinite(st.hessian_cond) else None,
            "z_support": [round(st.z_min_cal, 4), round(st.z_max_cal, 4)],
        }

    # --- Aggregate F5: Unconditional-Then-Covered Base-Rate Shift (NO covered-pool error!) ---
    pos_uncond = [r for r in test_rows_n40 if r["y"] == 1]
    neg_uncond = [r for r in test_rows_n40 if r["y"] == 0]
    rng_c = np.random.default_rng(41999)
    f5_results = {}
    for pi_t in (0.15, 0.30, 0.50, 0.70, 0.85):
        n_pos = max(1, int(round(200 * pi_t)))
        n_neg = 200 - n_pos
        samp_uncond = [pos_uncond[i] for i in rng_c.integers(0, len(pos_uncond), size=n_pos)] + [neg_uncond[i] for i in rng_c.integers(0, len(neg_uncond), size=n_neg)]
        # Condition on coverage AFTER unconditional population draw!
        samp_cov = [r for r in samp_uncond if r["covered"]]
        probs_valid, ys_valid = [], []
        n_conformal, n_invalid, n_oos = 0, 0, 0
        for r in samp_cov:
            cr = cal.predict(r["z"], r["N"], r["rs"], deploy_prior=pi_t, prior_type="unconditional")
            if cr.out_of_support:
                n_oos += 1
            if cr.status == CalibrationStatus.VALID_STRATUM_PLATT:
                probs_valid.append(float(cr.prob_covered))
                ys_valid.append(int(r["y"]))
            elif cr.status == CalibrationStatus.MONDRIAN_CONFORMAL_ONLY:
                n_conformal += 1
            else:
                n_invalid += 1
        m = _calibration_metrics(np.array(probs_valid), np.array(ys_valid), seed=41900 + n_pos)
        m.update({"n_uncond": len(samp_uncond), "n_covered": len(samp_cov), "n_valid_platt": len(probs_valid), "n_conformal_fallback": n_conformal, "n_invalid": n_invalid, "n_out_of_support": n_oos})
        f5_results[f"pi_{pi_t:.2f}"] = m

    # --- Aggregate F6: Covariate Shift (80% repr_shift=True), Unconditional-Then-Covered ---
    rs_t_u = [r for r in test_rows_n40 if r["rs"]]
    rs_f_u = [r for r in test_rows_n40 if not r["rs"]]
    samp_f6_u = [rs_t_u[i] for i in rng_c.integers(0, len(rs_t_u), size=160)] + [rs_f_u[i] for i in rng_c.integers(0, len(rs_f_u), size=40)]
    samp_f6_cov = [r for r in samp_f6_u if r["covered"]]
    f6_all_p, f6_all_y = [], []
    f6_by_rs = {False: ([], []), True: ([], [])}
    f6_n_conf, f6_n_inv, f6_n_oos = 0, 0, 0
    for r in samp_f6_cov:
        cr = cal.predict(r["z"], r["N"], r["rs"], deploy_prior=0.50, prior_type="unconditional")
        if cr.out_of_support:
            f6_n_oos += 1
        if cr.status == CalibrationStatus.VALID_STRATUM_PLATT:
            f6_all_p.append(float(cr.prob_covered))
            f6_all_y.append(int(r["y"]))
            f6_by_rs[r["rs"]][0].append(float(cr.prob_covered))
            f6_by_rs[r["rs"]][1].append(int(r["y"]))
        elif cr.status == CalibrationStatus.MONDRIAN_CONFORMAL_ONLY:
            f6_n_conf += 1
        else:
            f6_n_inv += 1
    f6_results = {
        "combined": _calibration_metrics(np.array(f6_all_p), np.array(f6_all_y), seed=41950),
        "rs_False": _calibration_metrics(np.array(f6_by_rs[False][0]), np.array(f6_by_rs[False][1]), seed=41951),
        "rs_True": _calibration_metrics(np.array(f6_by_rs[True][0]), np.array(f6_by_rs[True][1]), seed=41952),
        "n_uncond": len(samp_f6_u), "n_covered": len(samp_f6_cov),
        "n_conformal_fallback": f6_n_conf, "n_invalid": f6_n_inv, "n_out_of_support": f6_n_oos,
    }

    # --- Aggregate F1 ---
    f1_s0_d = sum(r["s0_fr_d"] for r in r_f1)
    f1_s0_c = sum(r["s0_fr_c"] for r in r_f1)
    cc_summary = {}
    for N_b in (40, 80, 120):
        nk = f"N_{N_b}"
        dc = np.concatenate([np.array(r["cluster_c"][nk]["dc_box"]) for r in r_f1])
        sg = np.concatenate([np.array(r["cluster_c"][nk]["sig_pos"]) for r in r_f1])
        emp = math.sqrt(float(np.mean(dc ** 2)))
        pred = math.sqrt(float(np.mean(sg ** 2)))
        cc_summary[nk] = {
            "emp_rmse": round(emp, 5), "pred_rms": round(pred, 5),
            "ratio": round(emp / max(pred, 1e-12), 4),
            "cov95": round(float(np.mean(np.abs(dc) / np.maximum(sg, 1e-12) <= 1.96)), 4),
            "psd_all": bool(all(r["cluster_c"][nk]["psd"] for r in r_f1)),
        }
    recall_summary = {}
    for key in ("C1_unchanged_N40", "C2_repr_only_N40", "C1_unchanged_N80", "C2_repr_only_N80"):
        d_tr = sum(int(r["recall"][key]["D_action"] in ("TRANSFER", "PARTIAL_TRANSFER")) for r in r_f1)
        c_tr = sum(int(r["recall"][key]["C_action"] in ("TRANSFER", "PARTIAL_TRANSFER")) for r in r_f1)
        d_abs = sum(int(r["recall"][key]["D_icm"] == "ICM_INSUFFICIENT_INTERIOR") for r in r_f1)
        recall_summary[key] = {"D_transfer_rate": round(d_tr / len(r_f1), 4), "C_transfer_rate": round(c_tr / len(r_f1), 4), "D_icm_abstain_rate": round(d_abs / len(r_f1), 4)}

    # --- Aggregate F2 ---
    f2_harm_d = sum(int(r["D_harmful"]) for r in r_f2)
    f2_harm_c = sum(int(r["C_harmful"]) for r in r_f2)

    # --- Aggregate F3 ---
    u_sc = np.array([r["scratch"] for r in r_f3])
    u_0 = np.array([r["D0_19g"] for r in r_f3])
    u_c = np.array([r["MinUCD_C"] for r in r_f3])
    u_d = np.array([r["MinUCD_D"] for r in r_f3])
    f3_summary = {
        "mean_scratch": round(float(np.mean(u_sc)), 3),
        "mean_D0_19g": round(float(np.mean(u_0)), 3),
        "mean_MinUCD_C": round(float(np.mean(u_c)), 3),
        "mean_MinUCD_D": round(float(np.mean(u_d)), 3),
        "D_delta_vs_D0": round(float(np.mean(u_d - u_0)), 3),
        "C_delta_vs_D0": round(float(np.mean(u_c - u_0)), 3),
        "cvar20_D0": round(float(compute_cvar(u_0, 0.20)), 3),
        "cvar20_MinUCD_C": round(float(compute_cvar(u_c, 0.20)), 3),
        "cvar20_MinUCD_D": round(float(compute_cvar(u_d, 0.20)), 3),
        "D_actions": [r["D_action"] for r in r_f3],
        "C_actions": [r["C_action"] for r in r_f3],
        "raw": r_f3,
    }

    # --- Aggregate F4 ---
    f4_summary = {
        "D_det_quad": round(float(np.mean([r["D_det_quad"] for r in r_f4])), 4),
        "D_det_cubic": round(float(np.mean([r["D_det_cubic"] for r in r_f4])), 4),
        "D_det_bilinear": round(float(np.mean([r["D_det_bilinear"] for r in r_f4])), 4),
        "D_c14_fp_rate": round(float(sum(r["D_c14_fp"] for r in r_f4) / (4.0 * len(r_f4))), 4),
        "C_det_quad": round(float(np.mean([r["C_det_quad"] for r in r_f4])), 4),
        "C_det_cubic": round(float(np.mean([r["C_det_cubic"] for r in r_f4])), 4),
        "C_det_bilinear": round(float(np.mean([r["C_det_bilinear"] for r in r_f4])), 4),
        "C_c14_fp_rate": round(float(sum(r["C_c14_fp"] for r in r_f4) / (4.0 * len(r_f4))), 4),
    }

    # --- Aggregate F9 ---
    f9_fp_d = sum(int(r["D_icm_fp"]) for r in r_f9)
    f9_fp_c = sum(int(r["C_icm_fp"]) for r in r_f9)
    f9_abs_d = sum(int(r["D_abstain_int"]) for r in r_f9)
    f9_fin_d = sum(int(r["D_finite"]) for r in r_f9)
    f9_summary = {
        "n": len(r_f9),
        "D_icm_fp_k": f9_fp_d, "D_icm_fp_rate": round(f9_fp_d / len(r_f9), 4), "D_icm_fp_ci95": _cp_ci(f9_fp_d, len(r_f9)),
        "D_icm_abstain_k": f9_abs_d, "D_icm_abstain_rate": round(f9_abs_d / len(r_f9), 4),
        "D_finite_rate": round(f9_fin_d / len(r_f9), 4),
        "C_icm_fp_k": f9_fp_c, "C_icm_fp_rate": round(f9_fp_c / len(r_f9), 4), "C_icm_fp_ci95": _cp_ci(f9_fp_c, len(r_f9)),
        "raw": r_f9,
    }

    # Collect all safety violations across all splits
    for grp in (r_f1, r_f2, r_f3, r_f4, r_f9):
        for r in grp:
            all_safety_viols.extend(r.get("safety_viols", []))
    all_safety_viols.extend(f7_8_10.get("safety_viols", []))

    # Repeatability check on seed 41021
    rep1 = _w_f2((41021, cal))
    rep2 = _w_f2((41021, cal))
    total_runtime = round(time.perf_counter() - t0, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    return {
        "mode": "LOCKED_STAGE4_6H_EMPIRICAL_FALSIFICATION",
        "metadata": {
            "start_utc": t_start_iso,
            "end_utc": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": total_runtime,
            "timings_by_section": timings,
            "max_workers": max_workers,
            "peak_rss_mb": peak_rss_mb,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "os": platform.platform(),
            "frozen_hashes": hashes,
            "seeds_consumed": 150,
            "seed_range": "41001-41150",
            "repeatability_exact_match": (rep1 == rep2),
        },
        "safety_audit": {
            "total_hard_invariant_violations": len(all_safety_viols),
            "violations": all_safety_viols[:20],
        },
        "calibrator_fit_diagnostics": cal_fit_summary,
        "F1": {
            "D_stage0_fr_k": f1_s0_d, "D_stage0_fr_rate": round(f1_s0_d / (2.0 * len(r_f1)), 4),
            "C_stage0_fr_k": f1_s0_c, "C_stage0_fr_rate": round(f1_s0_c / (2.0 * len(r_f1)), 4),
            "compatible_recall": recall_summary,
            "cluster_c_alt_fixed_src_env": cc_summary,
        },
        "F2": {
            "n": len(r_f2),
            "D_harmful_k": f2_harm_d, "D_harmful_ci95": _cp_ci(f2_harm_d, len(r_f2)),
            "C_harmful_k": f2_harm_c, "C_harmful_ci95": _cp_ci(f2_harm_c, len(r_f2)),
            "raw": r_f2,
        },
        "F3": f3_summary,
        "F4": f4_summary,
        "F5": f5_results,
        "F6": f6_results,
        "F7_F8_F10": f7_8_10,
        "F9": f9_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4.6H Empirical Falsification Runner for Caspian-MinUCD-D.")
    parser.add_argument("--dry-run-audit", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--execute-stage4-6h", action="store_true")
    parser.add_argument("--confirm-token", type=str, default="")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    if args.smoke_test:
        print(json.dumps(execute_smoke_test(), indent=2))
    elif args.execute_stage4_6h:
        if args.confirm_token != "STAGE4_6H_FALSIFY":
            raise PermissionError("REFUSED: Requires --confirm-token STAGE4_6H_FALSIFY.")
        out_path = Path("logs/phase19h/p19h_stage4_6h_falsification_results.json")
        if out_path.exists():
            raise FileExistsError(f"Overwrite protection: {out_path} already exists!")
        res = execute_stage4_6h(max_workers=args.max_workers)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Stage 4.6H complete -> {out_path} ({res['metadata']['runtime_seconds']}s)")
        print("Safety violations:", res["safety_audit"]["total_hard_invariant_violations"])
        print("Repeatability:", res["metadata"]["repeatability_exact_match"])
        print("Calibrator fit:", json.dumps(res["calibrator_fit_diagnostics"], indent=2))
        print("F1:", json.dumps(res["F1"], indent=2))
        print("F2:", {k: res["F2"][k] for k in ("n", "D_harmful_k", "D_harmful_ci95", "C_harmful_k")})
        print("F3:", {k: res["F3"][k] for k in ("mean_scratch", "mean_D0_19g", "mean_MinUCD_C", "mean_MinUCD_D", "D_delta_vs_D0", "cvar20_D0", "cvar20_MinUCD_D", "D_actions")})
        print("F4:", json.dumps(res["F4"], indent=2))
        print("F5 ECEs:", {k: (v["ece"], v["n_valid_platt"], v["n_conformal_fallback"], v["n_out_of_support"]) for k, v in res["F5"].items()})
        print("F6:", {k: res["F6"][k] for k in ("combined", "rs_False", "rs_True", "n_conformal_fallback", "n_out_of_support")})
        print("F9:", {k: res["F9"][k] for k in ("n", "D_icm_fp_k", "D_icm_fp_rate", "D_icm_abstain_k", "D_finite_rate", "C_icm_fp_k", "C_icm_fp_rate")})
        print("F7_F8_F10:", json.dumps({k: v for k, v in res["F7_F8_F10"].items() if k != "safety_viols"}, indent=2))
    else:
        print(json.dumps(dry_run_audit(), indent=2))


if __name__ == "__main__":
    main()
