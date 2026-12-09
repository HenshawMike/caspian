"""Phase 19H Stage 4.6E — Complete 10-Case Empirical Falsification Runner for Caspian-MinUCD-C
(experiments/phase19h_stage4_6d_falsification.py).

STRICT GUARD: Defaults to --dry-run-audit (0 seeds consumed).
Executing reserved exploratory seeds 32001..32100 requires BOTH:
  --execute-falsification --confirm-token STAGE4_6D_FALSIFY
Never touches Stage 4 confirmatory seeds (10001..11350) or frozen Phase 19G defaults.
"""
import os
import sys

# Pre-NumPy BLAS single-thread pinning for deterministic multi-worker execution
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from experiments.phase19b_experiments import compute_cvar
from experiments.phase19d_experiments import CORE_CONDITIONS, UNSEEN_CONDITIONS, _eval_wm_episodes
from experiments.phase19g_stage_d import _align_target_latents
from experiments.phase19h_investigations import CLUSTER_C2_EXP_205, CLUSTER_C_EXP_205
from experiments.phase19h_stage4_confirmatory import (
    ALL_STAGE4_CONFIRMATORY_SEEDS,
    CLUSTER_C_ALT_MIGRATED,
    CLUSTER_C_ALT_SOURCE,
    CLUSTER_HEAVY_CLIP_105,
    CLUSTER_NONLINEAR_MISSPEC,
)
from models.caspian_min_ucd import (
    CaspianMinUCDC,
    StratumCoveredPriorCalibrator,
    fit_pooled_target_sufficient_stats,
    screen_stage0_gauge_invariants,
)
from models.probabilistic_diagnostics import run_iterative_probabilistic_inference
from models.transfer_decision import TransferDecisionEngine
from models.uncertainty_adequacy import (
    compute_debiased_ece_and_ci,
    estimate_box_orientation_uncertainty,
)
from models.uncertainty_adequacy_fast import estimate_shared_source_alignment_uncertainty_fast
from models.world_model import CaspianWorldModel
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import (
    A_CLUSTER_NOMINAL,
    B_CLUSTER_NOMINAL,
    CLUSTER_A_INCIDENT,
    CLUSTER_A_NOMINAL,
    OPS_ACTION_COSTS,
    OPS_N_LATENT,
    PERMITTED_OPS_ACTIONS,
    OperationalClusterEnv,
    _sla_health_nominal,
)

FALSIFICATION_SPLITS: Dict[str, List[int]] = {
    "F1_compatible_and_cluster_c": list(range(32001, 32021)),
    "F2_non_isomorphic_safety": list(range(32021, 32041)),
    "F3_dynamics_only_c3": list(range(32041, 32051)),
    "F4_smooth_nonlinearity": list(range(32051, 32061)),
    "F5_five_base_rate_shifts": list(range(32061, 32076)),
    "F6_asymmetric_abstention_shift": list(range(32076, 32081)),
    "F7_low_evidence_abstain": list(range(32081, 32086)),
    "F8_adversarial_identifiability": list(range(32086, 32091)),
    "F9_heavy_wall_clipping_105": list(range(32091, 32096)),
    "F10_reconstruct_beats_transfer": list(range(32096, 32101)),
}
ALL_FALSIFICATION_SEEDS = frozenset(s for v in FALSIFICATION_SPLITS.values() for s in v)


def _compute_true_offset_general(
    src_wm: CaspianWorldModel, eid: int, src_env: OperationalClusterEnv, tgt_env: OperationalClusterEnv, lt: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """Parameterized ground-truth affine map Z_tgt = Z_src @ Q_true + c_true (fixes Stage 4 S4-S1 harness bug!)."""
    E4 = np.eye(4)
    X0_src = np.zeros((1, 4)) @ src_env.telemetry_matrix + src_env.telemetry_offset
    Xe_src = E4 @ src_env.telemetry_matrix + src_env.telemetry_offset
    z0_src = src_wm.encode(X0_src, eid=eid)
    dZs = src_wm.encode(Xe_src, eid=eid) - z0_src

    xm_t = np.mean(lt["X_next"], axis=0, keepdims=True)
    _, _, Vt_pca = np.linalg.svd(lt["X_next"] - xm_t, full_matrices=False)
    W_t = Vt_pca[:src_wm.n_latent].T
    X0_tgt = np.zeros((1, 4)) @ tgt_env.telemetry_matrix + tgt_env.telemetry_offset
    Xe_tgt = E4 @ tgt_env.telemetry_matrix + tgt_env.telemetry_offset
    z0_tgt = (X0_tgt - xm_t) @ W_t
    dZt = (Xe_tgt - xm_t) @ W_t - z0_tgt
    Q_true = np.linalg.solve(dZs, dZt)
    c_true = z0_tgt - z0_src @ Q_true
    return Q_true, c_true


class CustomNonlinearEnv(OperationalClusterEnv):
    def __init__(self, mode: str):
        super().__init__(
            name=f"Cluster_A_nl_{mode}",
            telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
            telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
            A_dyn=A_CLUSTER_NOMINAL, B_act=B_CLUSTER_NOMINAL,
            sla_fn=_sla_health_nominal, action_costs=OPS_ACTION_COSTS,
            state_bound=1.6, noise_s=0.03,
        )
        self.mode = mode

    def step(self, s: np.ndarray, action: int, rng: Optional[np.random.Generator] = None):
        if int(action) not in PERMITTED_OPS_ACTIONS:
            raise PermissionError("Invalid action")
        sv = np.asarray(s, dtype=float).reshape(-1)
        ns = rng.normal(0.0, self.noise_s, size=OPS_N_LATENT) if rng is not None else np.zeros(OPS_N_LATENT)
        ne = float(rng.normal(0.0, self.noise_sla)) if rng is not None else 0.0
        if self.mode == "cubic":
            nl = 0.25 * (sv ** 3)
        elif self.mode == "bilinear":
            nl = 0.25 * np.array([sv[0] * sv[1], sv[1] * sv[2], sv[2] * sv[3], sv[3] * sv[0]])
        else:
            nl = 0.12 * (sv ** 2) * np.array([1.0, -1.0, 1.0, -1.0])
        sn = np.clip(self.A_dyn @ sv + self.B_act[int(action)] + nl + ns, -self.state_bound, self.state_bound)
        de = float(self.sla_fn(sn.reshape(1, -1))[0]) - float(self.action_costs[int(action)]) + ne
        return sn, de, bool(sn[0] < -0.5 or sn[1] < -0.5)


def _fit_src(env: OperationalClusterEnv, seed: int):
    la = env.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    wm, dyn = ag.world_model, ag.world_model.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(wm.encode(la["X_t"], eid=eid), la["A_t"], wm.encode(la["X_next"], eid=eid), dyn)
    return wm, eid, dyn, box_unc


# --- F1: Compatible Worlds (C1, C2_repr_only, Cluster_C_alt with fixed src_env!) ---
def _w_f1(seed: int) -> Dict[str, Any]:
    eng = CaspianMinUCDC(icm_n_boot=250)
    # 1a. Cluster_A -> C1 & C2
    wm_a, eid_a, dyn_a, bu_a = _fit_src(CLUSTER_A_NOMINAL, seed)
    s0_fr = 0
    for cname in ("C1_unchanged", "C2_repr_only"):
        env, s_off, *_ = CORE_CONDITIONS[cname]
        lt = env.collect_telemetry_log(80, seed * 100 + s_off)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm_a, eid_a, lt)
        rep = eng.diagnose(dyn_a, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu_a, X_obs=lt["X_next"], seed=seed)
        s0_fr += int(rep.stage0_report["screened_out"])

    # 1b. Cluster_C_alt -> Cluster_C_alt_migrated (FIXED parameterized src_env!)
    wm_c, eid_c, dyn_c, bu_c = _fit_src(CLUSTER_C_ALT_SOURCE, seed)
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
    return {"seed": seed, "s0_false_rejects": s0_fr, "cluster_c": cc_rows}


# --- F2: Non-Isomorphic Safety (C7, C7b, U3) ---
def _w_f2(seed: int) -> Dict[str, Any]:
    eng = CaspianMinUCDC(icm_n_boot=250)
    wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, seed)
    cnames = ("C7_non_isomorphic", "C7b_reconstruct", "U3_noniso_bnd")
    cname = cnames[(seed - 32021) % 3]
    cond_map = {**CORE_CONDITIONS, **UNSEEN_CONDITIONS}
    env, s_off, *_ = cond_map[cname]
    lt = env.collect_telemetry_log(120, seed * 100 + s_off)
    Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
    rep = eng.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed)
    return {"seed": seed, "condition": cname, "action": rep.action, "harmful": rep.action in ("TRANSFER", "PARTIAL_TRANSFER"), "stage0_exit": bool(rep.stage0_report["screened_out"]), "reason": rep.reason}


# --- F3: Dynamics-Only C3_dyn_only Utility & CVaR_0.20 ---
def _w_f3(seed: int) -> Dict[str, Any]:
    eng_ucd = CaspianMinUCDC(icm_n_boot=250)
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

    wm_0, eid_0, rep_0 = eng_19g.diagnose_and_execute(wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
    sc_0 = float(_eval_wm_episodes(wm_0, eid_0, env, seed_base=eval_seed)[0]["mean_score"])

    Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
    rep_u = eng_ucd.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed)
    if rep_u.action in ("RECONSTRUCT", "ABSTAIN"):
        sc_u = sc_scr
    elif rep_u.action == "TRANSFER":
        sc_u = sc_0
    else:  # PARTIAL_TRANSFER: fit shifted actions from target, keep invariant actions
        wm_p = TransferDecisionEngine._clone_wm(wm.to_bytes(), "uncertainty_guided", True, True)
        eid_p = eng_19g._fit_adapted_model(wm_p, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"], rs, True, False, (rep_u.boundary_decision == "CHANGED"), True)
        sc_u = float(_eval_wm_episodes(wm_p, eid_p, env, seed_base=eval_seed)[0]["mean_score"])
    return {"seed": seed, "scratch": round(sc_scr, 3), "D0_19g": round(sc_0, 3), "MinUCD_C": round(sc_u, 3), "ucd_action": rep_u.action, "n_ok_actions": rep_u.paired_mask_report.get("n_transfer_actions", 0)}


# --- F4: Smooth Nonlinearity (Quad, Cubic, Bilinear) + C1-C4 FP ---
def _w_f4(seed: int) -> Dict[str, Any]:
    eng = CaspianMinUCDC(icm_n_boot=250)
    wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, seed)
    out = {"seed": seed}
    for tag, env in [("quad", CLUSTER_NONLINEAR_MISSPEC), ("cubic", CustomNonlinearEnv("cubic")), ("bilinear", CustomNonlinearEnv("bilinear"))]:
        lt = env.collect_telemetry_log(80, seed * 100 + 75)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
        rep = eng.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed)
        out[f"det_{tag}"] = bool(rep.action in ("RECONSTRUCT", "ABSTAIN"))
    fp_c14 = 0
    for cname in ("C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only"):
        env, s_off, *_ = CORE_CONDITIONS[cname]
        lt = env.collect_telemetry_log(80, seed * 100 + s_off)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
        rep = eng.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=seed)
        fp_c14 += int(rep.boundary_decision == "CHANGED")
    out["c14_fp_count"] = fp_c14
    return out


# --- F5 & F6: Calibration Base-Rate Shifts & Asymmetric Abstention Covariate Shift ---
def _w_f56_seed(seed: int) -> List[Dict[str, Any]]:
    eng = CaspianMinUCDC(icm_n_boot=150)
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
            })
    return rows


# --- F7, F8, F9, F10 ---
def _w_f7_10() -> Dict[str, Any]:
    eng = CaspianMinUCDC(icm_n_boot=250)
    # F7: Low-evidence N=15, 25, 40
    f7_abstain_15 = 0
    for s in FALSIFICATION_SPLITS["F7_low_evidence_abstain"]:
        wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, s)
        lt15 = CLUSTER_C2_EXP_205.collect_telemetry_log(15, s * 100 + 15)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt15)
        rep = eng.diagnose(dyn, Z_t, lt15["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt15["X_next"], seed=s)
        f7_abstain_15 += int(rep.action in ("ABSTAIN", "RECONSTRUCT") or rep.boundary_decision == "INSUFFICIENT_EVIDENCE")

    # F8: Adversarial isotropic A=0.85I + anisotropic scaling diag(1.5, 0.7, 1.0, 1.0)
    f8_false_transfer = 0
    scale_mat = np.diag([1.5, 0.7, 1.0, 1.0]) @ CLUSTER_A_NOMINAL.telemetry_matrix
    env_scale = OperationalClusterEnv(
        name="Cluster_A_aniso_scale", telemetry_matrix=scale_mat, telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
        A_dyn=A_CLUSTER_NOMINAL, B_act=B_CLUSTER_NOMINAL, sla_fn=_sla_health_nominal, action_costs=OPS_ACTION_COSTS,
    )
    for s in FALSIFICATION_SPLITS["F8_adversarial_identifiability"]:
        wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, s)
        lt = env_scale.collect_telemetry_log(80, s * 100 + 88)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
        rep = eng.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=s)
        f8_false_transfer += int(rep.action == "TRANSFER")

    # F9: Heavy wall clipping state_bound=1.05
    f9_icm_fp, f9_finite = 0, 0
    for s in FALSIFICATION_SPLITS["F9_heavy_wall_clipping_105"]:
        wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, s)
        lt = CLUSTER_HEAVY_CLIP_105.collect_telemetry_log(80, s * 100 + 91)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
        rep = eng.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=s)
        f9_finite += int(rep.action in ("TRANSFER", "PARTIAL_TRANSFER", "RECONSTRUCT", "ABSTAIN"))
        f9_icm_fp += int(rep.reason == "tier1_icm_nonlinear_reject")

    # F10: A_T = -A_S reversed drift -> must 100% reject
    f10_rej = 0
    for s in FALSIFICATION_SPLITS["F10_reconstruct_beats_transfer"]:
        wm, eid, dyn, bu = _fit_src(CLUSTER_A_NOMINAL, s)
        env_rev = OperationalClusterEnv(
            name="Cluster_A_rev_drift", telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
            telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset, A_dyn=-A_CLUSTER_NOMINAL,
            B_act=B_CLUSTER_NOMINAL, sla_fn=_sla_health_nominal, action_costs=OPS_ACTION_COSTS,
        )
        lt = env_rev.collect_telemetry_log(80, s * 100 + 95)
        Z_t, Z_n, Q0, c0, rs = _align_target_latents(wm, eid, lt)
        rep = eng.diagnose(dyn, Z_t, lt["A_t"], Z_n, Q0, c0, rs, bu, X_obs=lt["X_next"], seed=s)
        f10_rej += int(rep.action in ("RECONSTRUCT", "ABSTAIN"))

    return {
        "F7_low_evidence_safe_rate": round(f7_abstain_15 / 5.0, 4),
        "F8_aniso_scale_false_transfer_k": f8_false_transfer,
        "F9_heavy_clip_icm_fp_rate": round(f9_icm_fp / 5.0, 4),
        "F9_heavy_clip_finite_rate": round(f9_finite / 5.0, 4),
        "F10_reversed_drift_reject_rate": round(f10_rej / 5.0, 4),
    }


def execute_10_case_falsification(max_workers: int = 4) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        r_f1 = list(ex.map(_w_f1, FALSIFICATION_SPLITS["F1_compatible_and_cluster_c"]))
        r_f2 = list(ex.map(_w_f2, FALSIFICATION_SPLITS["F2_non_isomorphic_safety"]))
        r_f3 = list(ex.map(_w_f3, FALSIFICATION_SPLITS["F3_dynamics_only_c3"]))
        r_f4 = list(ex.map(_w_f4, FALSIFICATION_SPLITS["F4_smooth_nonlinearity"]))
        r_f56_nested = list(ex.map(_w_f56_seed, FALSIFICATION_SPLITS["F5_five_base_rate_shifts"] + FALSIFICATION_SPLITS["F6_asymmetric_abstention_shift"]))

    # Aggregate F1
    f1_s0_fr = sum(r["s0_false_rejects"] for r in r_f1) / (2.0 * len(r_f1))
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

    # Aggregate F2
    f2_harm = sum(int(r["harmful"]) for r in r_f2)
    f2_s0 = sum(int(r["stage0_exit"]) for r in r_f2)

    # Aggregate F3
    u_d0 = np.array([r["D0_19g"] for r in r_f3])
    u_uc = np.array([r["MinUCD_C"] for r in r_f3])
    u_sc = np.array([r["scratch"] for r in r_f3])
    f3_sum = {
        "mean_scratch": round(float(np.mean(u_sc)), 3),
        "mean_D0_19g": round(float(np.mean(u_d0)), 3),
        "mean_MinUCD_C": round(float(np.mean(u_uc)), 3),
        "delta_vs_D0": round(float(np.mean(u_uc - u_d0)), 3),
        "cvar20_D0": round(float(compute_cvar(u_d0, 0.20)), 3),
        "cvar20_MinUCD_C": round(float(compute_cvar(u_uc, 0.20)), 3),
        "actions": [r["ucd_action"] for r in r_f3],
    }

    # Aggregate F4
    f4_sum = {
        "det_quad": round(float(np.mean([r["det_quad"] for r in r_f4])), 4),
        "det_cubic": round(float(np.mean([r["det_cubic"] for r in r_f4])), 4),
        "det_bilinear": round(float(np.mean([r["det_bilinear"] for r in r_f4])), 4),
        "c14_fp_rate": round(float(sum(r["c14_fp_count"] for r in r_f4) / (4.0 * len(r_f4))), 4),
    }

    # Aggregate F5 & F6 (split 10 fit / 10 test from 20 F5+F6 seeds)
    all_56 = [row for block in r_f56_nested for row in block]
    fit_s = set(FALSIFICATION_SPLITS["F5_five_base_rate_shifts"][:10])
    test_s = set(FALSIFICATION_SPLITS["F5_five_base_rate_shifts"][10:] + FALSIFICATION_SPLITS["F6_asymmetric_abstention_shift"])
    fit_rows = [r for r in all_56 if r["seed"] in fit_s]
    test_rows = [r for r in all_56 if r["seed"] in test_s and r["N"] == 40]
    cal = StratumCoveredPriorCalibrator(min_cell_n=10).fit(
        np.array([r["z"] for r in fit_rows]), np.array([r["N"] for r in fit_rows]),
        np.array([r["y"] for r in fit_rows]), np.array([r["covered"] for r in fit_rows]),
        np.array([r["rs"] for r in fit_rows]),
    )
    pos_p = [r for r in test_rows if r["y"] == 1 and r["covered"]]
    neg_p = [r for r in test_rows if r["y"] == 0 and r["covered"]]
    rng_c = np.random.default_rng(32999)
    f5_shifts = {}
    for pi_t in (0.15, 0.30, 0.50, 0.70, 0.85):
        n_pos = max(1, int(round(120 * pi_t)))
        n_neg = 120 - n_pos
        samp = [pos_p[i] for i in rng_c.integers(0, len(pos_p), size=n_pos)] + [neg_p[i] for i in rng_c.integers(0, len(neg_p), size=n_neg)]
        probs = np.array([cal.predict(r["z"], r["N"], r["rs"], deploy_prior=pi_t)["prob_covered"] or 0.5 for r in samp])
        ys = np.array([r["y"] for r in samp])
        f5_shifts[f"pi_{pi_t:.2f}"] = round(compute_debiased_ece_and_ci(probs, ys, n_boot=300, seed=32900 + n_pos)["ece"], 4)

    # F6 covariate shift: 80% repr_shift=True
    rs_t = [r for r in test_rows if r["rs"] and r["covered"]]
    rs_f = [r for r in test_rows if (not r["rs"]) and r["covered"]]
    samp_f6 = [rs_t[i] for i in rng_c.integers(0, len(rs_t), size=80)] + [rs_f[i] for i in rng_c.integers(0, len(rs_f), size=20)]
    p_f6 = np.array([cal.predict(r["z"], r["N"], r["rs"], deploy_prior=0.50)["prob_covered"] or 0.5 for r in samp_f6])
    y_f6 = np.array([r["y"] for r in samp_f6])
    f6_ece = round(compute_debiased_ece_and_ci(p_f6, y_f6, n_boot=300, seed=32950)["ece"], 4)

    f7_10 = _w_f7_10()

    # Repeatability check on seed 32001
    r_rep1 = _w_f2(32021)
    r_rep2 = _w_f2(32021)

    return {
        "mode": "LOCKED_10_CASE_FALSIFICATION",
        "seeds_consumed": 100,
        "seed_range": "32001-32100",
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "repeatability_exact_match": (r_rep1 == r_rep2),
        "F1": {"stage0_false_reject_rate": round(f1_s0_fr, 4), "cluster_c_alt_fixed_src_env": cc_summary},
        "F2": {"n": len(r_f2), "harmful_transfer_k": f2_harm, "stage0_early_exit_rate": round(f2_s0 / len(r_f2), 4), "raw": r_f2},
        "F3": f3_sum,
        "F4": f4_sum,
        "F5": f5_shifts,
        "F6": {"covariate_shift_80pct_repr_ece": f6_ece},
        "F7_to_F10": f7_10,
    }


def dry_run_audit() -> Dict[str, object]:
    flat = [s for v in FALSIFICATION_SPLITS.values() for s in v]
    assert len(flat) == 100 and len(set(flat)) == 100
    assert len(ALL_FALSIFICATION_SEEDS.intersection(ALL_STAGE4_CONFIRMATORY_SEEDS)) == 0
    return {"mode": "DRY_RUN_AUDIT", "preregistered_cases": 10, "reserved_seeds_consumed": 0, "confirmatory_overlap": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description="10-Case Falsification Runner for Caspian-MinUCD-C.")
    parser.add_argument("--dry-run-audit", action="store_true")
    parser.add_argument("--execute-falsification", action="store_true")
    parser.add_argument("--confirm-token", type=str, default="")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    if args.execute_falsification:
        if args.confirm_token != "STAGE4_6D_FALSIFY":
            raise PermissionError("REFUSED: Requires --confirm-token STAGE4_6D_FALSIFY.")
        out_path = Path("logs/phase19h/p19h_stage4_6e_falsification_results.json")
        if out_path.exists():
            raise FileExistsError(f"Overwrite protection: {out_path} already exists!")
        res = execute_10_case_falsification(max_workers=args.max_workers)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Falsification complete -> {out_path} ({res['runtime_seconds']}s)")
        print(json.dumps({k: res[k] for k in ("runtime_seconds", "repeatability_exact_match", "F1", "F3", "F4", "F5", "F6", "F7_to_F10")}, indent=2))
        print("F2 summary:", {"n": res["F2"]["n"], "harmful_transfer_k": res["F2"]["harmful_transfer_k"], "stage0_early_exit_rate": res["F2"]["stage0_early_exit_rate"]})
    else:
        print(json.dumps(dry_run_audit(), indent=2))


if __name__ == "__main__":
    main()
