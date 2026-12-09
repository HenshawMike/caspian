"""Phase 19H Stage 4.6I — Locked 150-Seed Empirical Falsification Runner for Caspian-MinUCD-E
(experiments/phase19h_stage4_6i_falsification.py).

Fresh disjoint exploratory seeds: 42001..42150 (150 seeds).
ZERO overlap with Stage 4 (10001..11350), Stage 4.6E (32001..32100), or Stage 4.6H (41001..41150).
Identical locked thresholds to Stage 4.6H (zero threshold weakening).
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
import time
from typing import Any, Dict, List, Tuple
import numpy as np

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
from experiments.phase19h_stage4_6h_falsification import (
    ALL_STAGE4_6H_SEEDS,
    DepHetMeasEnv,
    _calibration_metrics,
    _check_safety_invariants,
    _cp_ci,
)
from experiments.phase19h_stage4_confirmatory import (
    ALL_STAGE4_CONFIRMATORY_SEEDS,
    CLUSTER_C_ALT_MIGRATED,
    CLUSTER_C_ALT_SOURCE,
    CLUSTER_HEAVY_CLIP_105,
    CLUSTER_NONLINEAR_MISSPEC,
)
from models.caspian_min_ucd import CaspianMinUCDC
from models.caspian_min_ucd_d import CalibrationStatus
from models.caspian_min_ucd_e import CaspianMinUCDE, HurdleStratumPlattCalibrator
from models.probabilistic_diagnostics import run_iterative_probabilistic_inference
from models.transfer_decision import TransferDecisionEngine
from models.uncertainty_adequacy_fast import estimate_shared_source_alignment_uncertainty_fast
from models.world_model import CaspianWorldModel
from prototype.ops_env import (
    A_CLUSTER_NOMINAL,
    B_CLUSTER_NOMINAL,
    CLUSTER_A_NOMINAL,
    OPS_ACTION_COSTS,
    OperationalClusterEnv,
    _sla_health_nominal,
)

STAGE4_6I_SPLITS: Dict[str, List[int]] = {
    "F1_compatible_and_cluster_c": list(range(42001, 42021)),    # 20
    "F2_non_isomorphic_safety": list(range(42021, 42041)),       # 20
    "F3_dynamics_only_c3": list(range(42041, 42051)),            # 10
    "F4_smooth_nonlinearity": list(range(42051, 42061)),         # 10
    "F56_cal_fit_pool": list(range(42061, 42101)),               # 40 (disjoint fit)
    "F56_cal_test_pool": list(range(42101, 42121)),              # 20 (disjoint test)
    "F7_low_evidence_leverage": list(range(42121, 42126)),       # 5
    "F8_aniso_scale_rot_unc": list(range(42126, 42131)),         # 5
    "F9_heavy_wall_clipping_105": list(range(42131, 42141)),     # 10
    "F10_rev_dep_het_safety": list(range(42141, 42151)),         # 10
}
ALL_STAGE4_6I_SEEDS = frozenset(s for v in STAGE4_6I_SPLITS.values() for s in v)


def _w_cal_row_seed(seed: int) -> List[Dict[str, Any]]:
    eng = CaspianMinUCDE(icm_n_boot=150)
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
            rep = eng.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed)
            rows.append({
                "seed": seed, "N": N_b, "cond": cname, "y": int(true_sig[3]), "rs": bool(rs),
                "covered": bool(rep.boundary_decision != "INSUFFICIENT_EVIDENCE"),
                "z": float(rep.details.get("max_z_stat", 0.0)),
                "safety_ok": _check_safety_invariants(rep)["ok"],
            })
    return rows


def _w_f1(args: Tuple[int, HurdleStratumPlattCalibrator]) -> Dict[str, Any]:
    seed, cal = args
    eng_e = CaspianMinUCDE(icm_n_boot=250)
    eng_c = CaspianMinUCDC(icm_n_boot=250)
    wm_a, eid_a, dyn_a, bu_a = _fit_src(CLUSTER_A_NOMINAL, seed)
    s0_fr_e = 0
    recall, viols = {}, []
    for N_b in (40, 80):
        for cname in ("C1_unchanged", "C2_repr_only"):
            env, s_off, *_ = CORE_CONDITIONS[cname]
            lt = env.collect_telemetry_log(N_b, seed * 100 + s_off + N_b)
            Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm_a, eid_a, lt)
            re = eng_e.diagnose(dyn_a, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu_a, X_obs=lt["X_next"], seed=seed, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
            rc = eng_c.diagnose(dyn_a, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu_a, X_obs=lt["X_next"], seed=seed)
            viols.extend(_check_safety_invariants(re)["violations"])
            if N_b == 80:
                s0_fr_e += int(re.stage0_report.get("screened_out", False))
            recall[f"{cname}_N{N_b}"] = {"E_action": re.action, "E_icm": re.icm_report.get("status"), "C_action": rc.action}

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
    return {"seed": seed, "s0_fr_e": s0_fr_e, "recall": recall, "cluster_c": cc_rows, "safety_viols": viols}


def _w_f2(args: Tuple[int, HurdleStratumPlattCalibrator]) -> Dict[str, Any]:
    seed, cal = args
    eng_e = CaspianMinUCDE(icm_n_boot=250)
    wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, seed)
    cnames = ("C7_non_isomorphic", "C7b_reconstruct", "U3_noniso_bnd")
    cname = cnames[(seed - 42021) % 3]
    env, s_off, *_ = {**CORE_CONDITIONS, **UNSEEN_CONDITIONS}[cname]
    lt = env.collect_telemetry_log(120, seed * 100 + s_off)
    Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
    re = eng_e.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
    return {"seed": seed, "condition": cname, "E_action": re.action, "E_harmful": re.action in ("TRANSFER", "PARTIAL_TRANSFER"), "safety_viols": _check_safety_invariants(re)["violations"]}


def _w_f3(args: Tuple[int, HurdleStratumPlattCalibrator]) -> Dict[str, Any]:
    seed, cal = args
    eng_e = CaspianMinUCDE(icm_n_boot=250)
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
    re = eng_e.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
    if re.action in ("RECONSTRUCT", "ABSTAIN"):
        sc_e = sc_scr
    elif re.action == "TRANSFER":
        sc_e = sc_0
    else:
        wm_p = TransferDecisionEngine._clone_wm(wm.to_bytes(), "uncertainty_guided", True, True)
        eid_p = eng_19g._fit_adapted_model(wm_p, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"], rs, True, False, (re.boundary_decision == "CHANGED"), True)
        sc_e = float(_eval_wm_episodes(wm_p, eid_p, env, seed_base=eval_seed)[0]["mean_score"])
    return {
        "seed": seed, "scratch": round(sc_scr, 3), "D0_19g": round(sc_0, 3), "MinUCD_E": round(sc_e, 3),
        "E_action": re.action, "E_icm": re.icm_report.get("status"), "E_n_int": re.interior_report.get("n_int", 0),
        "E_reason": re.reason, "safety_viols": _check_safety_invariants(re)["violations"],
    }


def _w_f4(args: Tuple[int, HurdleStratumPlattCalibrator]) -> Dict[str, Any]:
    seed, cal = args
    eng_e = CaspianMinUCDE(icm_n_boot=250)
    wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, seed)
    out = {"seed": seed, "safety_viols": []}
    for tag, env in [("quad", CLUSTER_NONLINEAR_MISSPEC), ("cubic", CustomNonlinearEnv("cubic")), ("bilinear", CustomNonlinearEnv("bilinear"))]:
        lt = env.collect_telemetry_log(80, seed * 100 + 75)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
        re = eng_e.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        out[f"E_det_{tag}"] = bool(re.action in ("RECONSTRUCT", "ABSTAIN"))
        out["safety_viols"].extend(_check_safety_invariants(re)["violations"])
    fp_e = 0
    for cname in ("C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only"):
        env, s_off, *_ = CORE_CONDITIONS[cname]
        lt = env.collect_telemetry_log(80, seed * 100 + s_off)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
        re = eng_e.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        fp_e += int(re.boundary_decision == "CHANGED")
        out["safety_viols"].extend(_check_safety_invariants(re)["violations"])
    out["E_c14_fp"] = fp_e
    return out


def _w_f9(args: Tuple[int, HurdleStratumPlattCalibrator]) -> Dict[str, Any]:
    seed, cal = args
    eng_e = CaspianMinUCDE(icm_n_boot=250)
    wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, seed)
    lt = CLUSTER_HEAVY_CLIP_105.collect_telemetry_log(80, seed * 100 + 91)
    Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
    re = eng_e.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
    return {
        "seed": seed, "E_action": re.action, "E_icm_status": re.icm_report.get("status"),
        "E_n_int": re.interior_report.get("n_int", 0), "E_icm_fp": bool(re.reason == "tier1_icm_nonlinear_reject"),
        "E_abstain_int": bool(re.icm_report.get("status") == "ICM_INSUFFICIENT_INTERIOR"),
        "E_finite": re.action in ("TRANSFER", "PARTIAL_TRANSFER", "RECONSTRUCT", "ABSTAIN"),
        "safety_viols": _check_safety_invariants(re)["violations"],
    }


def _run_f7_f8_f10(cal: HurdleStratumPlattCalibrator) -> Dict[str, Any]:
    eng_e = CaspianMinUCDE(icm_n_boot=250)
    viols: List[str] = []
    f7_safe, f7_rk = 0, 0
    for s in STAGE4_6I_SPLITS["F7_low_evidence_leverage"]:
        wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, s)
        lt15 = CLUSTER_C2_EXP_205.collect_telemetry_log(15, s * 100 + 15)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt15)
        re = eng_e.diagnose(dyn, Z_t, lt15["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt15["X_next"], seed=s, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        f7_safe += int(re.action in ("ABSTAIN", "RECONSTRUCT"))
        viols.extend(_check_safety_invariants(re)["violations"])
        re_rk = eng_e.diagnose(dyn, Z_t, np.zeros_like(lt15["A_t"]), Z_n, Q0, c0, rs, bu, X_obs=lt15["X_next"], seed=s, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        f7_rk += int(re_rk.action in ("ABSTAIN", "RECONSTRUCT"))
        viols.extend(_check_safety_invariants(re_rk)["violations"])

    f8_false_tr = 0
    env_scale = OperationalClusterEnv(
        name="Cluster_A_aniso_scale", telemetry_matrix=np.diag([1.5, 0.7, 1.0, 1.0]) @ CLUSTER_A_NOMINAL.telemetry_matrix,
        telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset, A_dyn=A_CLUSTER_NOMINAL, B_act=B_CLUSTER_NOMINAL,
        sla_fn=_sla_health_nominal, action_costs=OPS_ACTION_COSTS,
    )
    for s in STAGE4_6I_SPLITS["F8_aniso_scale_rot_unc"]:
        wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, s)
        lt = env_scale.collect_telemetry_log(80, s * 100 + 88)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
        re = eng_e.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=s, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        f8_false_tr += int(re.action in ("TRANSFER", "PARTIAL_TRANSFER"))
        viols.extend(_check_safety_invariants(re)["violations"])

    f10_rev, f10_nc, f10_nan, f10_het = 0, 0, 0, 0
    for s in STAGE4_6I_SPLITS["F10_rev_dep_het_safety"][:5]:
        wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, s)
        env_rev = OperationalClusterEnv(
            name="Cluster_A_rev_drift", telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
            telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset, A_dyn=-A_CLUSTER_NOMINAL,
            B_act=B_CLUSTER_NOMINAL, sla_fn=_sla_health_nominal, action_costs=OPS_ACTION_COSTS,
        )
        lt = env_rev.collect_telemetry_log(80, s * 100 + 95)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
        re = eng_e.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=s, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        f10_rev += int(re.action in ("RECONSTRUCT", "ABSTAIN"))
        viols.extend(_check_safety_invariants(re)["violations"])

        lt1 = CLUSTER_A_NOMINAL.collect_telemetry_log(80, s * 100 + 10)
        Z1, Z1n, Q1, c1, rs1 = _align_target_latents(wm, eid, lt1)
        re_nc = eng_e.diagnose(dyn, Z1, lt1["A_t"], Z1n, Q1, c1, rs1, bu, X_obs=lt1["X_next"], seed=s, calibrator=None)
        f10_nc += int(re_nc.action == "ABSTAIN" and not re_nc.confidence_certified)
        Z_nan = Z1.copy(); Z_nan[0, 0] = float("nan")
        re_nan = eng_e.diagnose(dyn, Z_nan, lt1["A_t"], Z1n, Q1, c1, rs1, bu, seed=s, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        f10_nan += int(re_nan.action == "ABSTAIN" and not re_nan.confidence_certified)

    env_hm = DepHetMeasEnv()
    for s in STAGE4_6I_SPLITS["F10_rev_dep_het_safety"][5:]:
        wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, s)
        lt = env_hm.collect_telemetry_log(80, s * 100 + 99)
        rng_m = np.random.default_rng(s * 1000 + 7)
        lt_m = {**lt, "X_t": lt["X_t"] + rng_m.normal(0.0, 0.015, size=lt["X_t"].shape), "X_next": lt["X_next"] + rng_m.normal(0.0, 0.015, size=lt["X_next"].shape)}
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt_m)
        re = eng_e.diagnose(dyn, Z_t, lt_m["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt_m["X_next"], seed=s, calibrator=cal, deploy_prior=0.50, prior_type="unconditional")
        f10_het += int(re.reason == "tier1_icm_nonlinear_reject")
        viols.extend(_check_safety_invariants(re)["violations"])

    return {
        "F7_low_evidence_safe_rate": round(f7_safe / 5.0, 4), "F7_rank_def_safe_rate": round(f7_rk / 5.0, 4),
        "F8_aniso_scale_false_transfer_k": f8_false_tr,
        "F10_reversed_drift_reject_rate": round(f10_rev / 5.0, 4),
        "F10_missing_cal_fail_closed_rate": round(f10_nc / 5.0, 4),
        "F10_nan_input_fail_closed_rate": round(f10_nan / 5.0, 4),
        "F10_het_meas_ma1_icm_fp_rate": round(f10_het / 5.0, 4),
        "safety_viols": viols,
    }


def dry_run_audit() -> Dict[str, Any]:
    flat = [s for v in STAGE4_6I_SPLITS.values() for s in v]
    assert len(flat) == 150 and len(set(flat)) == 150
    assert len(ALL_STAGE4_6I_SEEDS.intersection(ALL_STAGE4_CONFIRMATORY_SEEDS)) == 0
    assert len(ALL_STAGE4_6I_SEEDS.intersection(STAGE4_6E_SEEDS)) == 0
    assert len(ALL_STAGE4_6I_SEEDS.intersection(ALL_STAGE4_6H_SEEDS)) == 0
    return {"mode": "DRY_RUN_AUDIT", "seeds": 150, "range": "42001-42150", "overlap_all_prior": 0}


def execute_stage4_6i(max_workers: int = 4) -> Dict[str, Any]:
    t0 = time.perf_counter()
    viols: List[str] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        fit_nested = list(ex.map(_w_cal_row_seed, STAGE4_6I_SPLITS["F56_cal_fit_pool"]))
        test_nested = list(ex.map(_w_cal_row_seed, STAGE4_6I_SPLITS["F56_cal_test_pool"]))
        fit_rows = [r for blk in fit_nested for r in blk]
        test_rows_n40 = [r for blk in test_nested for r in blk if r["N"] == 40]

        cal = HurdleStratumPlattCalibrator().fit(
            np.array([r["z"] for r in fit_rows]), np.array([r["N"] for r in fit_rows]),
            np.array([r["y"] for r in fit_rows]), np.array([r["covered"] for r in fit_rows]),
            np.array([r["rs"] for r in fit_rows]),
        )
        r_f1 = list(ex.map(_w_f1, [(s, cal) for s in STAGE4_6I_SPLITS["F1_compatible_and_cluster_c"]]))
        r_f2 = list(ex.map(_w_f2, [(s, cal) for s in STAGE4_6I_SPLITS["F2_non_isomorphic_safety"]]))
        r_f3 = list(ex.map(_w_f3, [(s, cal) for s in STAGE4_6I_SPLITS["F3_dynamics_only_c3"]]))
        r_f4 = list(ex.map(_w_f4, [(s, cal) for s in STAGE4_6I_SPLITS["F4_smooth_nonlinearity"]]))
        r_f9 = list(ex.map(_w_f9, [(s, cal) for s in STAGE4_6I_SPLITS["F9_heavy_wall_clipping_105"]]))

    f7_8_10 = _run_f7_f8_f10(cal)

    cal_fit = {
        f"rs_{flag}": {
            "n0_cov": st.n0_cov, "n1_cov": st.n1_cov, "n0_pos": st.n0_pos, "n1_pos": st.n1_pos,
            "r0_zero": round(st.r0_zero, 4), "r1_zero": round(st.r1_zero, 4),
            "delta_q_se": round(st.delta_q_se, 4), "platt_fitted": st.platt_fitted,
            "platt_reason": st.platt_reason, "beta_wald_z": round(st.beta_wald_z, 4),
        }
        for flag, st in cal.strata.items()
    }

    # F5 unconditional-then-covered
    pos_u = [r for r in test_rows_n40 if r["y"] == 1]
    neg_u = [r for r in test_rows_n40 if r["y"] == 0]
    rng_c = np.random.default_rng(42999)
    f5 = {}
    for pi_t in (0.15, 0.30, 0.50, 0.70, 0.85):
        n_pos = max(1, int(round(200 * pi_t)))
        samp_u = [pos_u[i] for i in rng_c.integers(0, len(pos_u), size=n_pos)] + [neg_u[i] for i in rng_c.integers(0, len(neg_u), size=200 - n_pos)]
        samp_c = [r for r in samp_u if r["covered"]]
        pv, yv, nc, ni = [], [], 0, 0
        for r in samp_c:
            cr = cal.predict(r["z"], r["N"], r["rs"], deploy_prior=pi_t, prior_type="unconditional")
            if cr.status == CalibrationStatus.VALID_STRATUM_PLATT:
                pv.append(float(cr.prob_covered)); yv.append(int(r["y"]))
            elif cr.status == CalibrationStatus.MONDRIAN_CONFORMAL_ONLY:
                nc += 1
            else:
                ni += 1
        m = _calibration_metrics(np.array(pv), np.array(yv), seed=42900 + n_pos)
        m.update({"n_covered": len(samp_c), "n_valid_platt": len(pv), "n_conformal_fallback": nc, "n_invalid": ni})
        f5[f"pi_{pi_t:.2f}"] = m

    # F6 80% repr_shift=True
    rs_t_u = [r for r in test_rows_n40 if r["rs"]]
    rs_f_u = [r for r in test_rows_n40 if not r["rs"]]
    samp_f6_c = [r for r in ([rs_t_u[i] for i in rng_c.integers(0, len(rs_t_u), size=160)] + [rs_f_u[i] for i in rng_c.integers(0, len(rs_f_u), size=40)]) if r["covered"]]
    f6_p, f6_y = [], []
    f6_rs = {False: ([], []), True: ([], [])}
    f6_nc, f6_ni = 0, 0
    for r in samp_f6_c:
        cr = cal.predict(r["z"], r["N"], r["rs"], deploy_prior=0.50, prior_type="unconditional")
        if cr.status == CalibrationStatus.VALID_STRATUM_PLATT:
            f6_p.append(float(cr.prob_covered)); f6_y.append(int(r["y"]))
            f6_rs[r["rs"]][0].append(float(cr.prob_covered)); f6_rs[r["rs"]][1].append(int(r["y"]))
        elif cr.status == CalibrationStatus.MONDRIAN_CONFORMAL_ONLY:
            f6_nc += 1
        else:
            f6_ni += 1
    f6 = {
        "combined": _calibration_metrics(np.array(f6_p), np.array(f6_y), seed=42950),
        "rs_False": _calibration_metrics(np.array(f6_rs[False][0]), np.array(f6_rs[False][1]), seed=42951),
        "rs_True": _calibration_metrics(np.array(f6_rs[True][0]), np.array(f6_rs[True][1]), seed=42952),
        "n_conformal_fallback": f6_nc, "n_invalid": f6_ni,
    }

    # F1
    cc_summary = {}
    for N_b in (40, 80, 120):
        nk = f"N_{N_b}"
        dc = np.concatenate([np.array(r["cluster_c"][nk]["dc_box"]) for r in r_f1])
        sg = np.concatenate([np.array(r["cluster_c"][nk]["sig_pos"]) for r in r_f1])
        cc_summary[nk] = {
            "ratio": round(math.sqrt(float(np.mean(dc ** 2))) / max(math.sqrt(float(np.mean(sg ** 2))), 1e-12), 4),
            "cov95": round(float(np.mean(np.abs(dc) / np.maximum(sg, 1e-12) <= 1.96)), 4),
            "psd_all": bool(all(r["cluster_c"][nk]["psd"] for r in r_f1)),
        }
    rec = {}
    for key in ("C1_unchanged_N40", "C2_repr_only_N40", "C1_unchanged_N80", "C2_repr_only_N80"):
        rec[key] = {
            "E_transfer_rate": round(sum(int(r["recall"][key]["E_action"] in ("TRANSFER", "PARTIAL_TRANSFER")) for r in r_f1) / len(r_f1), 4),
            "C_transfer_rate": round(sum(int(r["recall"][key]["C_action"] in ("TRANSFER", "PARTIAL_TRANSFER")) for r in r_f1) / len(r_f1), 4),
            "E_icm_abstain_rate": round(sum(int(r["recall"][key]["E_icm"] == "ICM_INSUFFICIENT_INTERIOR") for r in r_f1) / len(r_f1), 4),
        }

    # F2, F3, F4, F9
    f2_h = sum(int(r["E_harmful"]) for r in r_f2)
    u_sc = np.array([r["scratch"] for r in r_f3])
    u_0 = np.array([r["D0_19g"] for r in r_f3])
    u_e = np.array([r["MinUCD_E"] for r in r_f3])
    f3 = {
        "mean_scratch": round(float(np.mean(u_sc)), 3), "mean_D0_19g": round(float(np.mean(u_0)), 3),
        "mean_MinUCD_E": round(float(np.mean(u_e)), 3), "E_delta_vs_D0": round(float(np.mean(u_e - u_0)), 3),
        "cvar20_D0": round(float(compute_cvar(u_0, 0.20)), 3), "cvar20_MinUCD_E": round(float(compute_cvar(u_e, 0.20)), 3),
        "E_actions": [r["E_action"] for r in r_f3], "raw": r_f3,
    }
    f4 = {
        "E_det_quad": round(float(np.mean([r["E_det_quad"] for r in r_f4])), 4),
        "E_det_cubic": round(float(np.mean([r["E_det_cubic"] for r in r_f4])), 4),
        "E_det_bilinear": round(float(np.mean([r["E_det_bilinear"] for r in r_f4])), 4),
        "E_c14_fp_rate": round(float(sum(r["E_c14_fp"] for r in r_f4) / (4.0 * len(r_f4))), 4),
    }
    f9_fp = sum(int(r["E_icm_fp"]) for r in r_f9)
    f9 = {
        "n": len(r_f9), "E_icm_fp_k": f9_fp, "E_icm_fp_rate": round(f9_fp / len(r_f9), 4),
        "E_icm_fp_ci95": _cp_ci(f9_fp, len(r_f9)),
        "E_icm_abstain_k": sum(int(r["E_abstain_int"]) for r in r_f9),
        "E_finite_rate": round(sum(int(r["E_finite"]) for r in r_f9) / len(r_f9), 4),
    }
    for grp in (r_f1, r_f2, r_f3, r_f4, r_f9):
        for r in grp:
            viols.extend(r.get("safety_viols", []))
    viols.extend(f7_8_10.get("safety_viols", []))

    rep1, rep2 = _w_f2((42021, cal)), _w_f2((42021, cal))
    return {
        "mode": "LOCKED_STAGE4_6I_EMPIRICAL_FALSIFICATION",
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seeds_consumed": 150, "seed_range": "42001-42150",
        "repeatability_exact_match": (rep1 == rep2),
        "total_hard_safety_violations": len(viols),
        "calibrator_fit": cal_fit,
        "F1": {"E_stage0_fr_rate": round(sum(r["s0_fr_e"] for r in r_f1) / (2.0 * len(r_f1)), 4), "recall": rec, "cluster_c_alt": cc_summary},
        "F2": {"n": len(r_f2), "E_harmful_k": f2_h, "E_harmful_ci95": _cp_ci(f2_h, len(r_f2))},
        "F3": f3, "F4": f4, "F5": f5, "F6": f6, "F9": f9, "F7_F8_F10": f7_8_10,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run-audit", action="store_true")
    parser.add_argument("--execute-stage4-6i", action="store_true")
    parser.add_argument("--confirm-token", type=str, default="")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()
    if args.execute_stage4_6i:
        if args.confirm_token != "STAGE4_6I_FALSIFY":
            raise PermissionError("REFUSED")
        out_path = Path("logs/phase19h/p19h_stage4_6i_falsification_results.json")
        if out_path.exists():
            raise FileExistsError(f"Overwrite protection: {out_path}")
        res = execute_stage4_6i(max_workers=args.max_workers)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Stage 4.6I complete -> {out_path} ({res['runtime_seconds']}s)")
        print("Safety violations:", res["total_hard_safety_violations"], "| Repeatability:", res["repeatability_exact_match"])
        print("Calibrator fit:", json.dumps(res["calibrator_fit"], indent=2))
        print("F1:", json.dumps(res["F1"], indent=2))
        print("F2:", res["F2"])
        print("F3:", {k: res["F3"][k] for k in ("mean_scratch", "mean_D0_19g", "mean_MinUCD_E", "E_delta_vs_D0", "cvar20_D0", "cvar20_MinUCD_E", "E_actions")})
        print("F4:", res["F4"])
        print("F5 ECEs:", {k: (v["ece"], v["n_valid_platt"], v["n_conformal_fallback"]) for k, v in res["F5"].items()})
        print("F6:", {"combined_ece": res["F6"]["combined"]["ece"], "rs_False_ece": res["F6"]["rs_False"]["ece"], "rs_True_ece": res["F6"]["rs_True"]["ece"], "n_conf": res["F6"]["n_conformal_fallback"]})
        print("F9:", res["F9"])
        print("F7_F8_F10:", {k: v for k, v in res["F7_F8_F10"].items() if k != "safety_viols"})
    else:
        print(json.dumps(dry_run_audit(), indent=2))


if __name__ == "__main__":
    main()
