"""Phase 19H Stage 2 — Exploratory Investigations A through E (experiments/phase19h_investigations.py).

STRICTLY EXPLORATORY. Uses ONLY authorized Stage 2 seed allocations:
  - synth_unit:  7101..7150
  - exp_src:     7201..7220
  - exp_tgt:     7301..7310
  - calib_fit:   7401..7430

Hard runtime guard forbids any access to confirmatory seeds (501..530, 1101..1150,
1201..1260, 1401..1950) or spent Phase 19G seeds (451..470).
Never modifies frozen Phase 19G code or historical logs.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.linalg import expm

from experiments.phase19_experiments import ast_leakage_audit_phase19
from experiments.phase19b_experiments import compute_cvar
from experiments.phase19d_experiments import (
    CLUSTER_C5_BND_ONLY,
    CORE_CONDITIONS,
    UNSEEN_CONDITIONS,
    _eval_wm_episodes,
)
from experiments.phase19g_stage_d import _align_target_latents, _prob_from_z
from models.probabilistic_diagnostics import (
    engram_to_dyn_dict,
    estimate_source_boundary_uncertainty,
    evaluate_probabilistic_compatibility,
    run_iterative_probabilistic_inference,
)
from models.transfer_decision import TransferDecisionEngine
from models.uncertainty_adequacy import (
    BetaCalibrator,
    MondrianConformalBoundaryDetector,
    PriorOddsPlattCalibrator,
    SplitConformalBoundaryDetector,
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
from prototype.ops_env import CLUSTER_A_NOMINAL, CLUSTER_B_MIGRATED, OperationalClusterEnv

ALLOWED_STAGE2_SEEDS = (
    set(range(7101, 7151))
    | set(range(7201, 7221))
    | set(range(7301, 7311))
    | set(range(7401, 7431))
)

FORBIDDEN_CONFIRMATORY_SEEDS = (
    set(range(451, 471))
    | set(range(501, 531))
    | set(range(1101, 1151))
    | set(range(1201, 1261))
    | set(range(1401, 1951))
)

CLUSTER_C_EXP_205 = OperationalClusterEnv(
    name="C_exp_205",
    telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
    telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
    A_dyn=CLUSTER_A_NOMINAL.A_dyn,
    B_act=CLUSTER_A_NOMINAL.B_act,
    sla_fn=CLUSTER_A_NOMINAL.sla_fn,
    action_costs=CLUSTER_A_NOMINAL.action_costs,
    state_bound=2.05,
)

CLUSTER_C2_EXP_205 = OperationalClusterEnv(
    name="C2_exp_205",
    telemetry_matrix=CLUSTER_B_MIGRATED.telemetry_matrix,
    telemetry_offset=CLUSTER_B_MIGRATED.telemetry_offset,
    A_dyn=CLUSTER_B_MIGRATED.A_dyn,
    B_act=CLUSTER_B_MIGRATED.B_act,
    sla_fn=CLUSTER_B_MIGRATED.sla_fn,
    action_costs=CLUSTER_B_MIGRATED.action_costs,
    state_bound=2.05,
)


def assert_exploratory_only_seeds(seeds: List[int]) -> None:
    for s in seeds:
        if s in FORBIDDEN_CONFIRMATORY_SEEDS or s not in ALLOWED_STAGE2_SEEDS:
            raise PermissionError(f"Seed {s} is outside authorized Stage 2 exploratory allocations!")


def _compute_true_c2_offset(src_wm: CaspianWorldModel, eid: int, env: OperationalClusterEnv, lt: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Exact noiseless affine map Z_tgt = Z_src @ Q_true + c_true for C2_repr_only."""
    E4 = np.eye(4)
    X0_src = np.zeros((1, 4)) @ CLUSTER_A_NOMINAL.telemetry_matrix + CLUSTER_A_NOMINAL.telemetry_offset
    Xe_src = E4 @ CLUSTER_A_NOMINAL.telemetry_matrix + CLUSTER_A_NOMINAL.telemetry_offset
    z0_src = src_wm.encode(X0_src, eid=eid)
    dZs = src_wm.encode(Xe_src, eid=eid) - z0_src

    xm_t = np.mean(lt["X_next"], axis=0, keepdims=True)
    _, _, Vt_pca = np.linalg.svd(lt["X_next"] - xm_t, full_matrices=False)
    W_t = Vt_pca[:src_wm.n_latent].T
    X0_tgt = np.zeros((1, 4)) @ env.telemetry_matrix + env.telemetry_offset
    Xe_tgt = E4 @ env.telemetry_matrix + env.telemetry_offset
    z0_tgt = (X0_tgt - xm_t) @ W_t
    dZt = (Xe_tgt - xm_t) @ W_t - z0_tgt
    Q_true = np.linalg.solve(dZs, dZt)
    c_true = z0_tgt - z0_src @ Q_true
    return Q_true, c_true


# ---------------------------------------------------------------------------
# Investigation A: Shared Source-Parameter Uncertainty (Nested Exploratory)
# ---------------------------------------------------------------------------

def _worker_exp_a_source(args: Tuple[int, List[int], int]) -> Dict[str, Any]:
    s_src, tgt_seeds, n_src = args
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(n_src, s_src * 100 + 1)
    ag = CaspianOpsAgent(seed=s_src, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]

    env_c2 = CORE_CONDITIONS["C2_repr_only"][0]
    env_c7 = CORE_CONDITIONS["C7_non_isomorphic"][0]
    budgets = (40, 80, 120) if n_src == 350 else (120,)
    out_rows = []

    for N_bud in budgets:
        for s_tgt in tgt_seeds:
            lt = env_c2.collect_telemetry_log(N_bud, s_tgt * 100 + 20)
            Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
            Q_true, c_true = _compute_true_c2_offset(src_wm, eid, env_c2, lt)

            iter_modes = [("iter_2", 2, True), ("conv_10", 10, True)] if (n_src == 350 and N_bud == 120) else [("iter_2", 2, True)]
            for it_lab, max_it, conv_st in iter_modes:
                em = run_iterative_probabilistic_inference(
                    src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0,
                    repr_shift=repr_s, max_iters=max_it, convergence_stopping=conv_st,
                    propagate_uncertainty=True, X_obs=lt["X_next"],
                    constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
                )
                dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final)
                dc_box = ((em.c_final - c_true) @ dyn_f["U_box"]).reshape(-1)
                w_int = em.responsibilities[:, 0]

                m_stats = {}
                for meth in ("19g_iid", "wls_sandwich", "chol_woodbury_marg"):
                    sh_w = estimate_shared_source_alignment_uncertainty(
                        dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, True, weights=w_int, method=meth, X_obs=lt["X_next"]
                    )
                    m_stats[meth] = {
                        "sig_pos": [float(v) for v in sh_w.alignment_report.sigma_pos_box_diag],
                        "psd_valid": sh_w.psd_valid,
                    }
                    if meth == "wls_sandwich" and it_lab == "iter_2":
                        sh_unw = estimate_shared_source_alignment_uncertainty(
                            dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, True, weights=None, method=meth, X_obs=lt["X_next"]
                        )
                        m_stats["wls_sandwich_unweighted"] = {
                            "sig_pos": [float(v) for v in sh_unw.alignment_report.sigma_pos_box_diag],
                            "psd_valid": sh_unw.psd_valid,
                        }
                out_rows.append({
                    "s_src": s_src, "s_tgt": s_tgt, "n_src": n_src, "N": N_bud, "it_lab": it_lab,
                    "converged": em.converged, "dc_box": [float(v) for v in dc_box],
                    "methods": m_stats,
                })

    # Safeguard C check on C7_non_isomorphic (N=40)
    c7_rej = 0
    if n_src == 350:
        lt7 = env_c7.collect_telemetry_log(40, s_src * 100 + 70)
        Z7t, Z7n, Q70, c70, rs7 = _align_target_latents(src_wm, eid, lt7)
        em7 = run_iterative_probabilistic_inference(
            src_dyn, Z7t, lt7["A_t"], Z7n, Q70, c70, repr_shift=rs7, max_iters=2,
            propagate_uncertainty=True, X_obs=lt7["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
        )
        dyn7 = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em7.Q_final, em7.c_final)
        sh7 = estimate_shared_source_alignment_uncertainty(dyn7, Z7t, lt7["A_t"], em7.Q_final, em7.c_final, rs7, weights=em7.responsibilities[:, 0], method="wls_sandwich", X_obs=lt7["X_next"])
        c7_rep, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z7t, lt7["A_t"], Z7n, em7.Q_final, em7.c_final, rs7, em7.responsibilities[:, 0], sh7)
        c7_rej = int(not c7_rep.compatible)

    return {"s_src": s_src, "n_src": n_src, "rows": out_rows, "c7_rejected": c7_rej}


def run_investigation_a() -> Dict[str, Any]:
    src_seeds = list(range(7201, 7211))  # 10 exploratory sources
    tgt_seeds = list(range(7301, 7307))  # 6 independent exploratory targets -> 60 pairs
    assert_exploratory_only_seeds(src_seeds + tgt_seeds)

    jobs = [(s, tgt_seeds, 350) for s in src_seeds] + [(s, tgt_seeds[:3], 150) for s in src_seeds[:6]] + [(s, tgt_seeds[:3], 1000) for s in src_seeds[:6]]
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker_exp_a_source, jobs))

    all_rows = [row for r in results for row in r["rows"]]
    c7_rej_cnt = sum(r["c7_rejected"] for r in results if r["n_src"] == 350)

    def _summarize(rows: List[Dict[str, Any]], meth: str) -> Dict[str, Any]:
        dc = np.concatenate([np.asarray(r["dc_box"]) for r in rows])
        sg = np.concatenate([np.asarray(r["methods"][meth]["sig_pos"]) for r in rows])
        valid = np.isfinite(sg) & (sg > 0)
        dc_v, sg_v = dc[valid], sg[valid]
        emp_rmse = math.sqrt(float(np.mean(dc_v ** 2)))
        pred_rms = math.sqrt(float(np.mean(sg_v ** 2)))
        z = np.abs(dc_v) / sg_v
        # One-way ANOVA between-source vs within-source variance (mean over 4 faces)
        by_src: Dict[int, List[np.ndarray]] = {}
        for r in rows:
            by_src.setdefault(r["s_src"], []).append(np.asarray(r["dc_box"]))
        src_means = np.array([np.mean(v, axis=0) for v in by_src.values()])
        within_vars = [np.var(v, axis=0, ddof=1) for v in by_src.values() if len(v) > 1]
        sigma2_within = float(np.mean(within_vars)) if within_vars else 0.0
        n_rep = float(np.mean([len(v) for v in by_src.values()]))
        ms_between = float(np.mean(np.var(src_means, axis=0, ddof=1))) if len(src_means) > 1 else 0.0
        tau2_src = max(ms_between - sigma2_within / max(n_rep, 1.0), 0.0)
        return {
            "n_pairs": len(rows),
            "emp_rmse": round(emp_rmse, 5),
            "pred_rms": round(pred_rms, 5),
            "ratio_emp_to_pred": round(emp_rmse / max(pred_rms, 1e-12), 4),
            "cov_68": round(float(np.mean(z <= 1.0)), 4),
            "cov_95": round(float(np.mean(z <= 1.96)), 4),
            "cov_997": round(float(np.mean(z <= 3.0)), 4),
            "psd_all_valid": bool(all(r["methods"][meth]["psd_valid"] for r in rows)),
            "tau_src_sd": round(math.sqrt(tau2_src), 5),
            "sigma_tgt_sd": round(math.sqrt(sigma2_within), 5),
            "mean_abs_source_bias": round(float(np.mean(np.abs(np.mean(src_means, axis=0)))), 5),
        }

    by_N = {}
    for N_bud in (40, 80, 120):
        sub = [r for r in all_rows if r["n_src"] == 350 and r["N"] == N_bud and r["it_lab"] == "iter_2"]
        by_N[f"N_{N_bud}"] = {
            m: _summarize(sub, m) for m in ("19g_iid", "wls_sandwich", "chol_woodbury_marg", "wls_sandwich_unweighted")
        }

    by_Nsrc = {}
    for n_src in (150, 350, 1000):
        sub = [r for r in all_rows if r["n_src"] == n_src and r["N"] == 120 and r["it_lab"] == "iter_2"]
        by_Nsrc[f"Nsrc_{n_src}"] = {m: _summarize(sub, m) for m in ("19g_iid", "wls_sandwich", "chol_woodbury_marg")}

    sub_conv = [r for r in all_rows if r["n_src"] == 350 and r["N"] == 120 and r["it_lab"] == "conv_10"]
    iter_sens = {
        "iter_2_N120": by_N["N_120"]["wls_sandwich"],
        "conv_10_N120": _summarize(sub_conv, "wls_sandwich"),
        "conv_10_converged_frac": round(float(np.mean([r["converged"] for r in sub_conv])), 4),
    }

    return {
        "by_target_N_Nsrc350": by_N,
        "by_source_Nsrc_N120": by_Nsrc,
        "iter_sensitivity": iter_sens,
        "safeguard_c_c7_rejected": f"{c7_rej_cnt}/{len(src_seeds)}",
    }


# ---------------------------------------------------------------------------
# Investigation B: Geometric Uncertainty & Boundary Bias (Synthetic + Cluster_A)
# ---------------------------------------------------------------------------

def run_investigation_b_synthetic() -> Dict[str, Any]:
    """Controlled synthetic ground-truth geometry across tilt, dimension K, and observation noise."""
    seeds = list(range(7121, 7136))  # 15 synthetic unit seeds
    assert_exploratory_only_seeds(seeds)
    tilt_rows = []
    for K in (2, 4, 8):
        for deg in (0, 2, 5, 10):
            phi = math.radians(deg)
            u = np.array([math.cos(phi)] + [math.sin(phi) / math.sqrt(K - 1)] * (K - 1))
            true_support = 1.6 * float(np.sum(np.abs(u)))
            true_facet = 1.6 * math.cos(phi)
            # Simulate passive vs corner-exploring source samples in [-1.6, 1.6]^K
            passive_maxes, corner_maxes = [], []
            for s in seeds:
                rng = np.random.default_rng(s * 10 + K * 100 + deg)
                S_pass = rng.uniform(-1.35, 1.35, (350, K))
                # Push 20% of steps toward walls (mimicking clipped dynamics)
                m_w = rng.random((350, K)) < 0.15
                S_pass = np.where(m_w, np.sign(S_pass) * 1.6, S_pass)
                passive_maxes.append(float(np.max(S_pass @ u)))
                S_corn = rng.choice([-1.6, 1.6], size=(350, K))
                corner_maxes.append(float(np.max(S_corn @ u)))
            tilt_rows.append({
                "K": K, "tilt_deg": deg,
                "true_support_h": round(true_support, 4),
                "true_facet_f": round(true_facet, 4),
                "passive_mean_max": round(float(np.mean(passive_maxes)), 4),
                "inward_bias_vs_support": round(true_support - float(np.mean(passive_maxes)), 4),
                "corner_mean_max": round(float(np.mean(corner_maxes)), 4),
            })

    # Additive observation noise test (K=4, tilt=0): false exceedance rate at N=120
    obs_noise_rows = []
    for sig_obs in (0.0, 0.03, 0.08):
        fp_rates = []
        for s in seeds:
            rng = np.random.default_rng(s * 100 + int(sig_obs * 1000))
            S_tgt = np.clip(rng.normal(0.0, 1.0, (120, 4)), -1.6, 1.6)
            X_obs = S_tgt + rng.normal(0.0, sig_obs, (120, 4))
            # Count faces with >=3 points exceeding 1.6 + 2*0.015 (fixed sig_eff=0.015)
            any_fp = any(int(np.sum(X_obs[:, k] > 1.6 + 0.03)) >= 3 for k in range(4))
            fp_rates.append(int(any_fp))
        obs_noise_rows.append({"sigma_obs": sig_obs, "fp_rate_N120": round(float(np.mean(fp_rates)), 4)})

    return {"synthetic_tilt_dimensional_grid": tilt_rows, "observation_noise_sensitivity": obs_noise_rows}


# ---------------------------------------------------------------------------
# Joint Worker for Exploratory Investigations B2, C, and D (exp_src & calib_fit)
# ---------------------------------------------------------------------------

def _worker_seed_bcd(args: Tuple[int, bool, bool]) -> Dict[str, Any]:
    """Run one exploratory seed across C1..C7b + U1..U3 + C_exp_205 + C2_exp_205.
    If run_utility=True, also evaluates downstream MPC utility at N=40 for Inv D."""
    seed, run_utility, include_unseen = args
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm = ag.world_model
    src_dyn = src_wm.dynamics[eid]
    Z_src_t = src_wm.encode(la["X_t"], eid=eid)
    Z_src_n = src_wm.encode(la["X_next"], eid=eid)
    box_unc = estimate_box_orientation_uncertainty(Z_src_t, la["A_t"], Z_src_n, src_dyn)

    # Measure true source inward bias on verified faces for B2 diagnostics
    E4 = np.eye(4)
    X0_s = np.zeros((1, 4)) @ CLUSTER_A_NOMINAL.telemetry_matrix + CLUSTER_A_NOMINAL.telemetry_offset
    Xe_s = E4 @ CLUSTER_A_NOMINAL.telemetry_matrix + CLUSTER_A_NOMINAL.telemetry_offset
    z0_s = src_wm.encode(X0_s, eid=eid)
    dZs = src_wm.encode(Xe_s, eid=eid) - z0_s
    A_box_s = dZs @ src_dyn.U_box
    cen_s = (z0_s @ src_dyn.U_box).reshape(-1)
    half_s = CLUSTER_A_NOMINAL.state_bound * np.sum(np.abs(A_box_s), axis=0)
    true_lo_s, true_hi_s = cen_s - half_s, cen_s + half_s
    src_unc = {(u.face_idx, u.side): u for u in estimate_source_boundary_uncertainty(src_dyn)}
    inward_biases = []
    for k in range(4):
        if src_unc[(k, "lo")].verified:
            inward_biases.append(float(src_dyn.z_min[k] - true_lo_s[k]))
        if src_unc[(k, "hi")].verified:
            inward_biases.append(float(true_hi_s[k] - src_dyn.z_max[k]))

    conds: Dict[str, Any] = dict(CORE_CONDITIONS)
    if include_unseen:
        conds.update(UNSEEN_CONDITIONS)
        conds["C_exp_205"] = (CLUSTER_C_EXP_205, 120, 10200, (0, 0, 0, 1), "ADAPT", True)
        conds["C2_exp_205"] = (CLUSTER_C2_EXP_205, 130, 10300, (1, 0, 0, 1), "ADAPT", True)

    eng_19g = TransferDecisionEngine(
        decoupled_tr_adapt=True, identity_first_align=True,
        use_probabilistic_diagnostics=True, prob_iterative_em=True,
        prob_propagate_uncertainty=True, prob_em_max_iters=2,
        prob_em_conv_stop=True, prob_constraint_mode="combined", prob_dirichlet_alpha=1.02,
    )

    records = []
    utility_rows = {}
    c5_restart_ablation = None

    for N_bud in (40, 80, 120):
        for cname, (env, s_off, ep_mult, true_sig, exp_dec, exp_acc) in conds.items():
            lt = env.collect_telemetry_log(N_bud, seed * 100 + s_off)
            Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0,
                repr_shift=repr_s, max_iters=2, convergence_stopping=True,
                propagate_uncertainty=True, X_obs=lt["X_next"],
                constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
            )
            dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final) if repr_s else engram_to_dyn_dict(src_dyn)
            sh_sand = estimate_shared_source_alignment_uncertainty(
                dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s,
                weights=em.responsibilities[:, 0], method="wls_sandwich", X_obs=lt["X_next"],
            )
            c_clip, gof_d2, susp_ms = evaluate_clip_aware_compatibility(
                src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], sh_sand
            )
            b_19g = em.constraint_report
            b_geo = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_clip, box_unc, expansion_mode="geo_hessian")
            b_bin = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_clip, box_unc, expansion_mode="null_calibrated_binom")
            five_cat = classify_five_categories(c_clip, b_geo, box_unc, gof_d2, susp_ms)

            records.append({
                "seed": seed, "N": N_bud, "condition": cname, "true_bnd": bool(true_sig[3]),
                "repr_shift": repr_s, "is_unseen": (cname in UNSEEN_CONDITIONS),
                "is_expansion_ctrl": (cname in ("C_exp_205", "C2_exp_205")),
                "19g_status": b_19g.decision, "19g_z": b_19g.max_z_stat, "19g_compat": em.compat_report.compatible,
                "geo_status": b_geo.decision, "geo_z": b_geo.max_z_stat, "clip_compat": c_clip.compatible,
                "bin_status": b_bin.decision, "bin_z": b_bin.max_z_stat,
                "primary_category": five_cat.primary_category,
                "suspected_misspec": five_cat.suspected_misspecification,
                "interior_gof_d2": (five_cat.interior_gof_d2 if np.isfinite(five_cat.interior_gof_d2) else None),
            })

            # Downstream utility at N=40 on CORE_CONDITIONS (for Investigation D)
            if run_utility and N_bud == 40 and cname in CORE_CONDITIONS:
                eval_seed = seed * 100 + ep_mult
                # 1. always_scratch
                wm_scr = CaspianWorldModel(
                    in_dim=src_wm.in_dim, n_latent=src_wm.n_latent, n_actions=src_wm.n_actions,
                    seed=seed, boundary_aware=True, basis_sync=True, transfer_mode="full_reconstruction",
                )
                eid_scr = wm_scr.observe_transitions(lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
                sc_scr = float(_eval_wm_episodes(wm_scr, eid_scr, env, seed_base=eval_seed)[0]["mean_score"])
                # 2. D0_19g_frozen
                wm_0, eid_0, rep_0 = eng_19g.diagnose_and_execute(src_wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
                sc_0 = float(_eval_wm_episodes(wm_0, eid_0, env, seed_base=eval_seed)[0]["mean_score"])
                # 3. D1_clip_aware_adequacy: if clip-aware compat flips a C5/C6 RECONSTRUCT -> ADAPT, execute ADAPT;
                # if C7/C7b incompatible, keep REJECT/RECONSTRUCT (always_scratch).
                if rep_0.decision == "RECONSTRUCT" and c_clip.compatible and not repr_s:
                    wm_1 = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)
                    eid_1 = eng_19g._fit_adapted_model(
                        wm_1, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"],
                        repr_s, rep_0.diagnosis["dyn_shift"], rep_0.diagnosis["rew_shift"], (b_geo.decision == "CHANGED"), True
                    )
                    sc_1 = float(_eval_wm_episodes(wm_1, eid_1, env, seed_base=eval_seed)[0]["mean_score"])
                    dec_1, acc_1 = "ADAPT", True
                else:
                    sc_1, dec_1, acc_1 = sc_0, rep_0.decision, rep_0.transfer_accepted
                utility_rows[cname] = {
                    "scratch": round(sc_scr, 4), "D0_19g": round(sc_0, 4), "D1_adequacy": round(sc_1, 4),
                    "D0_dec": rep_0.decision, "D1_dec": dec_1,
                    "D0_accept": rep_0.transfer_accepted, "D1_accept": acc_1,
                }

    # C5 restart-isolation ablation at N=40: in-box restarts [-1.15, 1.15]^4 vs standard [-1.2, 1.2]^4
    if run_utility:
        rng_r = np.random.default_rng(seed * 100 + 50)
        N_c5 = 40
        Xt_in = np.zeros((N_c5, 8)); Xn_in = np.zeros((N_c5, 8)); At_in = np.zeros(N_c5, dtype=int); dE_in = np.zeros(N_c5)
        s = rng_r.uniform(-1.15, 1.15, size=4)
        for i in range(N_c5):
            if i % 12 == 0:
                s = rng_r.uniform(-1.15, 1.15, size=4)
            a = int(rng_r.integers(0, 5))
            sn, de, _ = CLUSTER_C5_BND_ONLY.step(s, a, rng=rng_r)
            Xt_in[i] = CLUSTER_C5_BND_ONLY.observe_telemetry(s)
            Xn_in[i] = CLUSTER_C5_BND_ONLY.observe_telemetry(sn)
            At_in[i] = a; dE_in[i] = de; s = sn
        Z_t_in = src_wm.encode(Xt_in, eid=eid); Z_n_in = src_wm.encode(Xn_in, eid=eid)
        em_in = run_iterative_probabilistic_inference(
            src_dyn, Z_t_in, At_in, Z_n_in, np.eye(4), np.zeros((1, 4)),
            repr_shift=False, max_iters=2, propagate_uncertainty=True, X_obs=Xn_in,
            constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
        )
        sh_in = estimate_shared_source_alignment_uncertainty(engram_to_dyn_dict(src_dyn), Z_t_in, At_in, np.eye(4), np.zeros((1, 4)), False)
        c_in, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z_t_in, At_in, Z_n_in, np.eye(4), np.zeros((1, 4)), False, em_in.responsibilities[:, 0], sh_in)
        c5_restart_ablation = {
            "seed": seed,
            "inbox_19g_compat": em_in.compat_report.compatible,
            "inbox_19g_status": em_in.constraint_report.decision,
            "inbox_clip_compat": c_in.compatible,
        }

    return {
        "seed": seed,
        "box_sigma_geo_mean": round(float(np.mean(box_unc.sigma_geo_face)), 5) if box_unc.valid else None,
        "inward_bias_mean": round(float(np.mean(inward_biases)), 5) if inward_biases else None,
        "records": records,
        "utility_rows": utility_rows,
        "c5_restart_ablation": c5_restart_ablation,
    }


def run_investigations_bcd() -> Dict[str, Any]:
    exp_seeds = list(range(7201, 7221))     # 20 exploratory evaluation seeds
    calib_seeds = list(range(7401, 7421))   # 20 dedicated calibration-fit seeds (strictly disjoint!)
    assert_exploratory_only_seeds(exp_seeds + calib_seeds)

    with ProcessPoolExecutor(max_workers=4) as ex:
        exp_res = list(ex.map(_worker_seed_bcd, [(s, True, True) for s in exp_seeds]))
        cal_res = list(ex.map(_worker_seed_bcd, [(s, False, False) for s in calib_seeds]))

    exp_recs = [rec for r in exp_res for rec in r["records"]]
    cal_recs = [rec for r in cal_res for rec in r["records"]]

    # --- Investigation B2 Summary ---
    b2_summary = {}
    for N_bud in (40, 80, 120):
        b2_summary[f"N_{N_bud}"] = {}
        for mode_k, st_col in [("19g_z_expand", "19g_status"), ("geo_hessian", "geo_status"), ("null_calibrated_binom", "bin_status")]:
            cond_rates = {}
            for c in ("C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only", "C5_bnd_only", "C6_combined", "C7_non_isomorphic", "C7b_reconstruct", "C_exp_205", "C2_exp_205"):
                sub = [r for r in exp_recs if r["N"] == N_bud and r["condition"] == c]
                cond_rates[c] = round(float(np.mean([r[st_col] == "CHANGED" for r in sub])), 4)
            b2_summary[f"N_{N_bud}"][mode_k] = cond_rates

    # --- Investigation C Summary (Calibrators fit STRICTLY on calib_fit 7401..7420, evaluated on exp_src 7201..7220!) ---
    cal_cov_19g = [r for r in cal_recs if not r["is_unseen"] and not r["is_expansion_ctrl"] and r["19g_status"] != "INSUFFICIENT_EVIDENCE"]
    cal_cov_geo = [r for r in cal_recs if not r["is_unseen"] and not r["is_expansion_ctrl"] and r["geo_status"] != "INSUFFICIENT_EVIDENCE"]

    platt = PriorOddsPlattCalibrator().fit(
        np.array([r["geo_z"] for r in cal_cov_geo]),
        np.array([r["N"] for r in cal_cov_geo]),
        np.array([int(r["true_bnd"]) for r in cal_cov_geo]),
    )
    beta_cal = BetaCalibrator().fit(
        np.array([_prob_from_z(r["geo_z"], r["geo_status"]) for r in cal_cov_geo]),
        np.array([int(r["true_bnd"]) for r in cal_cov_geo]),
    )
    cal_neg = [r for r in cal_cov_geo if not r["true_bnd"]]
    sc_det = SplitConformalBoundaryDetector().fit(np.array([r["geo_z"] for r in cal_neg]))
    mc_det = MondrianConformalBoundaryDetector().fit(
        np.array([r["geo_z"] for r in cal_neg]),
        np.array([r["repr_shift"] for r in cal_neg]),
    )

    def _eval_calib_set(recs: List[Dict[str, Any]], deploy_prior: float | None = None) -> Dict[str, Any]:
        tot = len(recs)
        cov_19g = [r for r in recs if r["19g_status"] != "INSUFFICIENT_EVIDENCE"]
        cov_geo = [r for r in recs if r["geo_status"] != "INSUFFICIENT_EVIDENCE"]

        def _metrics(probs: np.ndarray, y: np.ndarray, cov_rate: float) -> Dict[str, Any]:
            if len(y) == 0:
                return {"n_cov": 0}
            m = brier_murphy_decomposition(probs, y)
            ec = compute_debiased_ece_and_ci(probs, y, n_boot=1000, seed=7140)
            pred = (probs >= 0.5).astype(int)
            return {
                "n_cov": int(len(y)),
                "coverage": round(cov_rate, 4),
                "selective_risk": round(float(np.mean(pred != y)), 4),
                "brier": round(m["brier"], 4),
                "reliability": round(m["reliability"], 4),
                "resolution": round(m["resolution"], 4),
                "log_loss": round(compute_log_loss(probs, y), 4),
                "ece": round(ec["ece"], 4),
                "debiased_ece": round(ec["debiased_ece"], 4),
                "ece_ci95": [round(x, 4) for x in ec["ece_ci95"]],
                "high_conf_fp_ge_070": int(np.sum((y == 0) & (probs >= 0.70))),
                "high_conf_fn_le_030": int(np.sum((y == 1) & (probs <= 0.30))),
            }

        y_19g = np.array([int(r["true_bnd"]) for r in cov_19g])
        p_19g = np.array([_prob_from_z(r["19g_z"], r["19g_status"]) for r in cov_19g])
        y_geo = np.array([int(r["true_bnd"]) for r in cov_geo])
        z_geo = np.array([r["geo_z"] for r in cov_geo])
        n_geo = np.array([r["N"] for r in cov_geo])
        p_raw_geo = np.array([_prob_from_z(r["geo_z"], r["geo_status"]) for r in cov_geo])
        p_platt = platt.predict_proba(z_geo, n_geo, deploy_prior=deploy_prior)
        p_beta = beta_cal.predict_proba(p_raw_geo, deploy_prior=deploy_prior)

        # Conformal empirical coverage on negatives (fraction with p_val > 0.05 -> nominal 95%)
        neg_geo = [r for r in cov_geo if not r["true_bnd"]]
        sc_cov = float(np.mean([sc_det.p_value(r["geo_z"]) > 0.05 for r in neg_geo])) if neg_geo else 1.0
        mc_cov = float(np.mean([mc_det.p_value(r["geo_z"], r["repr_shift"]) > 0.05 for r in neg_geo])) if neg_geo else 1.0

        return {
            "C0_19g_logistic": _metrics(p_19g, y_19g, len(cov_19g) / max(tot, 1)),
            "C1_geo_logistic": _metrics(p_raw_geo, y_geo, len(cov_geo) / max(tot, 1)),
            "C2a_platt_prior": _metrics(p_platt, y_geo, len(cov_geo) / max(tot, 1)),
            "C2b_beta_cal": _metrics(p_beta, y_geo, len(cov_geo) / max(tot, 1)),
            "C3_split_conformal_neg_cov95": round(sc_cov, 4),
            "C4_mondrian_conformal_neg_cov95": round(mc_cov, 4),
        }

    inv_c = {}
    for N_bud in (40, 80, 120):
        sub_core = [r for r in exp_recs if r["N"] == N_bud and not r["is_unseen"] and not r["is_expansion_ctrl"]]
        inv_c[f"core_N_{N_bud}"] = _eval_calib_set(sub_core, deploy_prior=None)
    sub_unseen_40 = [r for r in exp_recs if r["N"] == 40 and r["is_unseen"]]
    inv_c["unseen_U1_U3_N40_unadjusted"] = _eval_calib_set(sub_unseen_40, deploy_prior=None)
    inv_c["unseen_U1_U3_N40_prior_adjusted_050"] = _eval_calib_set(sub_unseen_40, deploy_prior=0.50)

    # --- Investigation D Summary (Utility, Per-Condition, CVaR, 5-Category, C5 Restart Ablation) ---
    cond_names = list(CORE_CONDITIONS.keys())
    per_cond_u = {}
    s_scr_l, s_d0_l, s_d1_l = [], [], []
    c7_neg_d0 = c7_neg_d1 = 0
    for c in cond_names:
        vs = [r["utility_rows"][c]["scratch"] for r in exp_res]
        v0 = [r["utility_rows"][c]["D0_19g"] for r in exp_res]
        v1 = [r["utility_rows"][c]["D1_adequacy"] for r in exp_res]
        per_cond_u[c] = {
            "scratch": round(float(np.mean(vs)), 3),
            "D0_19g": round(float(np.mean(v0)), 3),
            "D1_adequacy": round(float(np.mean(v1)), 3),
            "D1_minus_D0": round(float(np.mean(np.asarray(v1) - np.asarray(v0))), 3),
        }
        if c == "C7_non_isomorphic":
            c7_neg_d0 = sum(int(r["utility_rows"][c]["D0_accept"]) for r in exp_res)
            c7_neg_d1 = sum(int(r["utility_rows"][c]["D1_accept"]) for r in exp_res)
    for r in exp_res:
        s_scr_l.append(float(np.mean([r["utility_rows"][c]["scratch"] for c in cond_names])))
        s_d0_l.append(float(np.mean([r["utility_rows"][c]["D0_19g"] for c in cond_names])))
        s_d1_l.append(float(np.mean([r["utility_rows"][c]["D1_adequacy"] for c in cond_names])))

    # 5-category counts at N=40 on CORE_CONDITIONS
    cat_counts: Dict[str, int] = {}
    for r in exp_recs:
        if r["N"] == 40 and not r["is_unseen"] and not r["is_expansion_ctrl"]:
            cat_counts[r["primary_category"]] = cat_counts.get(r["primary_category"], 0) + 1

    c5_std_19g = sum(1 for r in exp_recs if r["N"] == 40 and r["condition"] == "C5_bnd_only" and r["19g_compat"])
    c5_std_clip = sum(1 for r in exp_recs if r["N"] == 40 and r["condition"] == "C5_bnd_only" and r["clip_compat"])
    c5_in_19g = sum(1 for r in exp_res if r["c5_restart_ablation"]["inbox_19g_compat"])
    c5_in_clip = sum(1 for r in exp_res if r["c5_restart_ablation"]["inbox_clip_compat"])

    inv_d = {
        "overall_utility": {
            "scratch_mean": round(float(np.mean(s_scr_l)), 3),
            "D0_19g_mean": round(float(np.mean(s_d0_l)), 3),
            "D1_adequacy_mean": round(float(np.mean(s_d1_l)), 3),
            "D1_minus_D0": round(float(np.mean(np.asarray(s_d1_l) - np.asarray(s_d0_l))), 3),
            "D1_minus_scratch": round(float(np.mean(np.asarray(s_d1_l) - np.asarray(s_scr_l))), 3),
            "cvar20_D0": round(compute_cvar(np.asarray(s_d0_l), 0.20), 3),
            "cvar20_D1": round(compute_cvar(np.asarray(s_d1_l), 0.20), 3),
            "c7_harmful_transfer_D0": c7_neg_d0,
            "c7_harmful_transfer_D1": c7_neg_d1,
        },
        "per_condition_utility": per_cond_u,
        "five_category_counts_N40": cat_counts,
        "c5_restart_isolation_ablation_n20": {
            "standard_restarts_19g_compat": c5_std_19g,
            "standard_restarts_clip_aware_compat": c5_std_clip,
            "inbox_restarts_19g_compat": c5_in_19g,
            "inbox_restarts_clip_aware_compat": c5_in_clip,
        },
    }

    return {
        "exp_b2_real_cluster": {
            "mean_box_sigma_geo": round(float(np.mean([r["box_sigma_geo_mean"] for r in exp_res if r["box_sigma_geo_mean"] is not None])), 5),
            "mean_inward_bias_verified": round(float(np.mean([r["inward_bias_mean"] for r in exp_res if r["inward_bias_mean"] is not None])), 5),
            "rates_by_budget": b2_summary,
        },
        "exp_c_calibration": inv_c,
        "exp_d_abstention_utility": inv_d,
    }


# ---------------------------------------------------------------------------
# Investigation E: 6-Step H7 Stress Ladder (M=1000 Exploratory MC at N=120)
# ---------------------------------------------------------------------------

def run_investigation_e_stress_ladder(inv_a_res: Dict[str, Any]) -> Dict[str, Any]:
    """Stepwise H7 stress ladder from idealized (Step 0) to realistic Cluster_A (Step 5) at N=120."""
    rng = np.random.default_rng(7149)
    K, P, A, N, M = 4, 5, 5, 120, 1000
    D_true = np.array([[-0.14, 0, 0.08, 0], [0.18, -0.16, 0, 0], [0.14, 0, -0.18, -0.08], [0, -0.10, 0, -0.12]], dtype=float)
    sig_cov = np.diag([0.0009, 0.0016, 0.0012, 0.0020])
    L_eps = np.linalg.cholesky(sig_cov)

    def _run_synthetic_step(shared_cov: float, bias_mag: float, add_clip_noise: bool) -> Dict[str, Any]:
        th = np.zeros((A, P, K)); th[:, 1:, :] = D_true
        cov_t = np.zeros((A, K, P, P))
        if shared_cov > 0.0:
            for a in range(A):
                for k in range(K):
                    cov_t[a, k] = shared_cov * np.eye(P)
        dyn = {
            "theta_trans": th, "cov_trans": cov_t, "sigma_cov_trans": np.tile(sig_cov, (A, 1, 1)),
            "sigma2_trans": np.tile(np.diag(sig_cov), (A, 1)), "Q_epi": np.eye(K), "U_box": np.eye(K),
            "z_min": -1.6 * np.ones(K), "z_max": 1.6 * np.ones(K),
        }
        Z = rng.uniform(-1.0, 1.0, (N, K))
        Act = rng.integers(0, A, N)
        Psi = np.hstack([np.ones((N, 1)), Z])
        r_19g = estimate_shared_source_alignment_uncertainty(dyn, Z, Act, np.eye(K), np.zeros((1, K)), True, method="19g_iid")
        r_snd = estimate_shared_source_alignment_uncertainty(dyn, Z, Act, np.eye(K), np.zeros((1, K)), True, method="wls_sandwich")

        # Vectorized WLS MC errors (translation block)
        Sig_inv = np.linalg.inv(sig_cov)
        H_c = N * (D_true @ Sig_inv @ D_true.T)
        H_c_inv = np.linalg.inv(H_c)
        errs = np.zeros((M, K))
        for m in range(M):
            eps = rng.standard_normal((N, K)) @ L_eps.T
            if add_clip_noise:
                eps += rng.normal(0.0, 0.02, (N, K))
            r_tot = eps.copy()
            if shared_cov > 0.0:
                for a in range(A):
                    ia = np.where(Act == a)[0]
                    if len(ia) > 0:
                        dth = rng.normal(0.0, math.sqrt(shared_cov), (P, K))
                        r_tot[ia] -= Psi[ia] @ dth
            if bias_mag > 0.0:
                r_tot += bias_mag * np.array([0.6, -0.5, 0.4, -0.3])
            rhs = D_true @ Sig_inv @ np.sum(r_tot, axis=0)
            errs[m] = H_c_inv @ rhs
        emp_var = np.mean(errs ** 2, axis=0)
        pred_19g = np.diag(r_19g.alignment_report.sigma_c_fisher)
        pred_snd = np.diag(r_snd.alignment_report.sigma_c_fisher)
        return {
            "ratio_emp_over_19g_sd": round(math.sqrt(float(np.mean(emp_var / pred_19g))), 4),
            "ratio_emp_over_sand_sd": round(math.sqrt(float(np.mean(emp_var / pred_snd))), 4),
            "cov95_19g": round(float(np.mean(np.abs(errs) <= 1.96 * np.sqrt(pred_19g))), 4),
            "cov95_sand": round(float(np.mean(np.abs(errs) <= 1.96 * np.sqrt(pred_snd))), 4),
        }

    return {
        "Step0_idealized_cov0": _run_synthetic_step(0.0, 0.0, False),
        "Step1_shared_cov_N120": _run_synthetic_step(0.0025, 0.0, False),
        "Step2_shared_cov_plus_bias": _run_synthetic_step(0.0025, 0.025, False),
        "Step4_shared_cov_bias_obsnoise": _run_synthetic_step(0.0025, 0.025, True),
        "Step5_full_ClusterA_N120_from_InvA": {
            "19g_iid": inv_a_res["by_target_N_Nsrc350"]["N_120"]["19g_iid"],
            "wls_sandwich": inv_a_res["by_target_N_Nsrc350"]["N_120"]["wls_sandwich"],
            "chol_woodbury_marg": inv_a_res["by_target_N_Nsrc350"]["N_120"]["chol_woodbury_marg"],
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Phase 19H Stage 2 Exploratory Investigations (Authorized Exploratory Seeds ONLY) ===")
    inv_a = run_investigation_a()
    print("Done Investigation A:", {k: (v["19g_iid"]["ratio_emp_to_pred"], v["wls_sandwich"]["ratio_emp_to_pred"]) for k, v in inv_a["by_target_N_Nsrc350"].items()})
    inv_b1 = run_investigation_b_synthetic()
    print("Done Investigation B1 (synthetic geometry & obs noise)")
    bcd = run_investigations_bcd()
    print("Done Investigations B2, C, D")
    inv_e = run_investigation_e_stress_ladder(inv_a)
    print("Done Investigation E (H7 stress ladder)")
    ast_aud = ast_leakage_audit_phase19()

    payload = {
        "phase": "19H_stage2_exploratory",
        "status": "EXPLORATORY_ONLY_NOT_CONFIRMATORY",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "candidate_module_sha256": hashlib.sha256(Path("models/uncertainty_adequacy.py").read_bytes()).hexdigest(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "seeds_used": {
            "synth_unit": "7121..7135, 7149",
            "exp_src": "7201..7220",
            "exp_tgt": "7301..7306",
            "calib_fit": "7401..7420",
            "confirmatory_seeds_touched": 0,
        },
        "ast_semantic_firewall": ast_aud,
        "investigation_a": inv_a,
        "investigation_b1_synthetic": inv_b1,
        "investigation_b2_real": bcd["exp_b2_real_cluster"],
        "investigation_c_calibration": bcd["exp_c_calibration"],
        "investigation_d_abstention_utility": bcd["exp_d_abstention_utility"],
        "investigation_e_stress_ladder": inv_e,
    }
    out_p = Path("logs/phase19h/p19h_stage2_exploratory_results.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_p} in {payload['elapsed_s']}s | AST passed: {ast_aud['passed']}")


if __name__ == "__main__":
    main()
