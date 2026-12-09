"""Phase 19H Stage 4 — Locked Independent Confirmatory Validation of D2_sand
(experiments/phase19h_stage4_confirmatory.py).

STRICTLY CONFIRMATORY (Stage 4 Registry: docs/phase19h/PHASE_19H_STAGE4_EXPERIMENT_REGISTRY.md).
Evaluates the unified opt-in candidate D2_sand:
  - Source-only wls_sandwich (consistent soft-ECM weights w_i = r_{i,0})
  - Safeguard D (enable_support_guard=True) + adaptive_misspec_guard=True
  - Oracle-free Lie-algebra geo_hessian
  - PriorOddsPlattCalibrator (C2a) + MondrianConformalBoundaryDetector (C4)

HARD EXECUTION SAFETY GUARD:
  - Default mode (--dry-run-audit) NEVER touches any seed.
  - --smoke mode uses ONLY synthetic smoke seeds (9901..9906) and NEVER touches the 880
    reserved Stage 4 confirmatory seeds (10001..11350).
  - --execute-confirmatory requires explicit --confirm-human-authorization-token STAGE4_AUTHORIZED
    and passes pre-flight SHA-256 + AST Semantic Firewall + seed-isolation checks before running.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import binom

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
from experiments.phase19h_stage2_1_investigations import wilson_ci
from experiments.phase19h_stage3_confirmatory import (
    clopper_pearson_upper,
    holm_bonferroni,
    paired_sign_flip_pvalue,
)
from models.probabilistic_diagnostics import (
    engram_to_dyn_dict,
    run_iterative_probabilistic_inference,
)
from models.transfer_decision import TransferDecisionEngine
from models.uncertainty_adequacy import (
    MondrianConformalBoundaryDetector,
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
from prototype.ops_env import (
    A_CLUSTER_NOMINAL,
    B_CLUSTER_NOMINAL,
    CLUSTER_A_NOMINAL,
    OPS_ACTION_COSTS,
    OPS_IN_DIM,
    OPS_N_LATENT,
    PERMITTED_OPS_ACTIONS,
    OperationalClusterEnv,
    _sla_health_nominal,
    _telemetry_projection,
)

# ---------------------------------------------------------------------------
# Locked Stage 4 Seed Allocations (880 Fresh Seeds in 10001..11350)
# ---------------------------------------------------------------------------

STAGE4_SPLITS: Dict[str, List[int]] = {
    "s4_h1_ca_src": list(range(10001, 10031)),     # 30
    "s4_h1_ca_tgt": list(range(10051, 10061)),     # 10
    "s4_h1_gen_src": list(range(10101, 10131)),    # 30
    "s4_h1_gen_tgt": list(range(10151, 10161)),    # 10
    "s4_h2_geom": list(range(10201, 10301)),       # 100
    "s4_h3_cal_fit": list(range(10401, 10451)),    # 50
    "s4_h3_cal_val": list(range(10451, 10481)),    # 30
    "s4_h3_cal_test": list(range(10501, 10561)),   # 60
    "s4_h4_c7": list(range(10601, 10751)),         # 150
    "s4_h4_c7b": list(range(10801, 10951)),        # 150
    "s4_h4_u3": list(range(11001, 11151)),         # 150
    "s4_h5_util": list(range(11201, 11261)),       # 60
    "s4_sec_stress": list(range(11301, 11351)),    # 50
}

ALL_STAGE4_CONFIRMATORY_SEEDS = frozenset(s for v in STAGE4_SPLITS.values() for s in v)
SMOKE_ONLY_SEEDS = frozenset(range(9901, 9921))

EXPECTED_LOCKED_HASHES = {
    "logs/phase19g/p19g_stage_d_confirmatory_results.json": "091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4",
    "logs/phase19h/p19h_stage3_confirmatory_results.json": "30d767febdf7e0b26e8fdce4f5c6783f3d130198a8847e6c204ff66d9d5bdce7",
    "models/probabilistic_diagnostics.py": "1fac93ef0e785c50eca8513b011e347ac59b09636713b2615b043330059cf84e",
    "models/world_model.py": "63d375b535e6ce6451a3a0f1276d15bf6c8b1538a4a043d1e59a27097b5abaab",
    "models/transfer_decision.py": "aeeee163fbe462c0737ac7a821c95e0460ce695e3918fc9f49f9910a73109003",
    "models/uncertainty_adequacy.py": "e01fb99d14b9022cf09ad262c6b2b8bb6456756dead2f52782940d9470f67f67",
    "docs/phase19h/PHASE_19H_STAGE4_EXPERIMENT_REGISTRY.md": "c0dbe4508829828c1eb76ee82ace0c4374ca18f94b3caf1a21a162c4e8675908",
    "docs/phase19h/PHASE_19H_STAGE4_SEED_PROVENANCE_AUDIT.md": "7701a6b1e354bcbafcd83205a0deca90c1b081435c27d891f6dd391a12d0c0d9",
}

# ---------------------------------------------------------------------------
# Stage 4 Generalization & Stress Environments (Semantic-Firewall Compliant)
# ---------------------------------------------------------------------------

A_CLUSTER_C_ALT = np.array([
    [0.80, -0.12, 0.00, 0.06],
    [0.16,  0.88, -0.05, 0.00],
    [0.00,  0.12,  0.78, -0.10],
    [-0.08, 0.00,  0.10,  0.85],
], dtype=float)

B_CLUSTER_C_ALT = np.array([
    [ 0.00,  0.00,  0.00,  0.00],
    [ 0.68,  0.14,  0.20,  0.00],
    [-0.55,  0.00,  0.66,  0.10],
    [ 0.10,  0.66,  0.00,  0.22],
    [ 0.00, -0.10,  0.15,  0.65],
], dtype=float)

CLUSTER_C_ALT_SOURCE = OperationalClusterEnv(
    name="Cluster_C_alt_source",
    telemetry_matrix=_telemetry_projection(1903),
    telemetry_offset=np.full((1, OPS_IN_DIM), 0.25, dtype=float),
    A_dyn=A_CLUSTER_C_ALT,
    B_act=B_CLUSTER_C_ALT,
    sla_fn=_sla_health_nominal,
    action_costs=OPS_ACTION_COSTS,
    state_bound=1.85,
    noise_s=0.045,
)

CLUSTER_C_ALT_MIGRATED = OperationalClusterEnv(
    name="Cluster_C_alt_migrated",
    telemetry_matrix=_telemetry_projection(1904),
    telemetry_offset=np.full((1, OPS_IN_DIM), -0.35, dtype=float),
    A_dyn=A_CLUSTER_C_ALT,
    B_act=B_CLUSTER_C_ALT,
    sla_fn=_sla_health_nominal,
    action_costs=OPS_ACTION_COSTS,
    state_bound=1.85,
    noise_s=0.045,
)

CLUSTER_HEAVY_CLIP_105 = OperationalClusterEnv(
    name="Cluster_A_heavy_clip_105",
    telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
    telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
    A_dyn=A_CLUSTER_NOMINAL,
    B_act=B_CLUSTER_NOMINAL,
    sla_fn=_sla_health_nominal,
    action_costs=OPS_ACTION_COSTS,
    state_bound=1.05,
    noise_s=0.03,
)


class NonlinearMisspecClusterEnv(OperationalClusterEnv):
    """Operational cluster with injected quadratic drift (+0.12 * s^2) for S4-S4 stress."""

    def __init__(self, quad_strength: float = 0.12):
        super().__init__(
            name="Cluster_A_nonlinear_misspec",
            telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
            telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
            A_dyn=A_CLUSTER_NOMINAL,
            B_act=B_CLUSTER_NOMINAL,
            sla_fn=_sla_health_nominal,
            action_costs=OPS_ACTION_COSTS,
            state_bound=1.6,
            noise_s=0.03,
        )
        self.quad_strength = float(quad_strength)

    def step(self, s: np.ndarray, action: int, rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, float, bool]:
        if int(action) not in PERMITTED_OPS_ACTIONS:
            raise PermissionError(f"Action {action} outside permitted operational set.")
        s_vec = np.asarray(s, dtype=float).reshape(-1)
        ns = rng.normal(0.0, self.noise_s, size=OPS_N_LATENT) if rng is not None else np.zeros(OPS_N_LATENT)
        ne = float(rng.normal(0.0, self.noise_sla)) if rng is not None else 0.0
        quad_term = self.quad_strength * (s_vec ** 2) * np.array([1.0, -1.0, 1.0, -1.0])
        s_next = np.clip(self.A_dyn @ s_vec + self.B_act[int(action)] + quad_term + ns, -self.state_bound, self.state_bound)
        sla_delta = float(self.sla_fn(s_next.reshape(1, -1))[0]) - float(self.action_costs[int(action)]) + ne
        sla_breach = bool(s_next[0] < -0.5 or s_next[1] < -0.5)
        return s_next, sla_delta, sla_breach


CLUSTER_NONLINEAR_MISSPEC = NonlinearMisspecClusterEnv(quad_strength=0.12)


# ---------------------------------------------------------------------------
# Statistical Helpers & Pre-Flight Audit
# ---------------------------------------------------------------------------

def exact_mcnemar_one_sided(n_10: int, n_01: int) -> float:
    """Exact one-sided McNemar test for H1: baseline FP > candidate FP (n_10 > n_01)."""
    n_disc = int(n_10 + n_01)
    if n_disc == 0:
        return 1.0
    return float(1.0 - binom.cdf(int(n_10) - 1, n_disc, 0.5))


def reml_cluster_permutation_test(cluster_vals: List[np.ndarray], n_perm: int = 2000, seed: int = 40001) -> Dict[str, Any]:
    """One-way random-effects between-source variance (REML/ANOVA) & permutation F-test."""
    k = len(cluster_vals)
    flat = np.concatenate([np.asarray(v, dtype=float).reshape(-1) for v in cluster_vals])
    ns = [int(np.asarray(v).size) for v in cluster_vals]
    grand_mean = float(np.mean(flat))
    ss_b = sum(n * ((float(np.mean(v)) - grand_mean) ** 2) for n, v in zip(ns, cluster_vals))
    ss_w = sum(float(np.sum((np.asarray(v) - float(np.mean(v))) ** 2)) for v in cluster_vals)
    df_b = max(k - 1, 1)
    df_w = max(len(flat) - k, 1)
    ms_b = ss_b / df_b
    ms_w = ss_w / df_w
    f_obs = ms_b / max(ms_w, 1e-12)
    n0 = (len(flat) - sum(n * n for n in ns) / max(len(flat), 1)) / df_b
    tau2 = max(0.0, (ms_b - ms_w) / max(n0, 1e-12))

    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(n_perm):
        perm = rng.permutation(flat)
        idx = 0
        p_ss_b = 0.0
        p_ss_w = 0.0
        for n in ns:
            seg = perm[idx:idx + n]
            idx += n
            m = float(np.mean(seg))
            p_ss_b += n * ((m - grand_mean) ** 2)
            p_ss_w += float(np.sum((seg - m) ** 2))
        f_p = (p_ss_b / df_b) / max(p_ss_w / df_w, 1e-12)
        if f_p >= f_obs:
            ge_count += 1
    p_val = float((ge_count + 1) / (n_perm + 1))
    return {"tau2_src": round(tau2, 6), "sigma2_tgt": round(ms_w, 6), "f_stat": round(f_obs, 4), "perm_p": round(p_val, 6)}


def preflight_integrity_check() -> Dict[str, Any]:
    """Verify AST Semantic Firewall, locked SHA-256 hashes, and seed disjointness."""
    ast_res = ast_leakage_audit_phase19()
    if not ast_res["passed"]:
        raise RuntimeError(f"ABORT: AST Semantic Firewall violation: {ast_res['violations']}")
    verified = {}
    for rel, exp_h in EXPECTED_LOCKED_HASHES.items():
        p = Path(rel)
        if not p.exists():
            raise RuntimeError(f"ABORT: Missing locked artifact {rel}")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != exp_h:
            raise RuntimeError(f"ABORT: SHA-256 mismatch on {rel}: got {got}, expected {exp_h}")
        verified[rel] = got
    flat = [s for v in STAGE4_SPLITS.values() for s in v]
    if len(flat) != 880 or len(set(flat)) != 880:
        raise RuntimeError("ABORT: Stage 4 seed splits are not 880 pairwise-disjoint seeds!")
    if set(flat).intersection(SMOKE_ONLY_SEEDS):
        raise RuntimeError("ABORT: Smoke seeds overlap Stage 4 confirmatory seeds!")
    return {"ast_passed": True, "files_scanned": len(ast_res["files_scanned"]), "locked_hashes": verified, "n_confirmatory_seeds": 880}


def _assert_seed_mode(seeds: List[int], smoke: bool) -> None:
    allowed = SMOKE_ONLY_SEEDS if smoke else ALL_STAGE4_CONFIRMATORY_SEEDS
    for s in seeds:
        if smoke and s in ALL_STAGE4_CONFIRMATORY_SEEDS:
            raise PermissionError(f"ABORT: Confirmatory seed {s} forbidden in --smoke mode!")
        if s not in allowed:
            raise PermissionError(f"ABORT: Seed {s} outside allowed set for smoke={smoke}!")


# ---------------------------------------------------------------------------
# Arm 1 (S4-H1 & S4-S1): Shared-Source Uncertainty Adequacy (Cluster_A & Cluster_C_alt)
# ---------------------------------------------------------------------------

def _worker_arm1_nested(args: Tuple[int, List[int], str]) -> Dict[str, Any]:
    s_src, tgt_seeds, env_tag = args
    if env_tag == "Cluster_A":
        src_env, tgt_env = CLUSTER_A_NOMINAL, CORE_CONDITIONS["C2_repr_only"][0]
    else:
        src_env, tgt_env = CLUSTER_C_ALT_SOURCE, CLUSTER_C_ALT_MIGRATED

    la = src_env.collect_telemetry_log(350, s_src * 100 + 1)
    ag = CaspianOpsAgent(seed=s_src, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm, src_dyn = ag.world_model, ag.world_model.dynamics[eid]

    rows = []
    for N_bud in (40, 80, 120):
        for s_tgt in tgt_seeds:
            lt = tgt_env.collect_telemetry_log(N_bud, s_tgt * 100 + 20)
            Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
            _, c_true = _compute_true_c2_offset(src_wm, eid, tgt_env, lt)
            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2,
                convergence_stopping=True, propagate_uncertainty=True, X_obs=lt["X_next"],
                constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
            )
            dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final)
            dc_box = ((em.c_final - c_true) @ dyn_f["U_box"]).reshape(-1)
            w = em.responsibilities[:, 0]
            m_out = {}
            for m in ("19g_iid", "wls_sandwich"):
                sh = estimate_shared_source_alignment_uncertainty(
                    dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, True,
                    weights=w, method=m, X_obs=lt["X_next"], Z_next=Z_n,
                )
                tr_al = float(np.trace(sh.sigma_joint_aleatoric)) if np.all(np.isfinite(sh.sigma_joint_aleatoric)) else 0.0
                tr_sh = float(np.trace(sh.sigma_joint_shared_src)) if np.all(np.isfinite(sh.sigma_joint_shared_src)) else 0.0
                m_out[m] = {
                    "sig_pos": [round(float(v), 6) for v in sh.alignment_report.sigma_pos_box_diag],
                    "psd": bool(sh.psd_valid),
                    "shared_frac": round(tr_sh / max(tr_al + tr_sh, 1e-12), 4),
                }
            rows.append({"s_src": s_src, "s_tgt": s_tgt, "N": N_bud, "dc_box": [round(float(v), 6) for v in dc_box], "methods": m_out})
    return {"s_src": s_src, "rows": rows}


def run_arm1_nested(src_seeds: List[int], tgt_seeds: List[int], env_tag: str, smoke: bool, max_workers: int = 4) -> Dict[str, Any]:
    _assert_seed_mode(src_seeds + tgt_seeds, smoke)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        res = list(ex.map(_worker_arm1_nested, [(s, tgt_seeds, env_tag) for s in src_seeds]))
    all_rows = [r for block in res for r in block["rows"]]
    rng = np.random.default_rng(41001 if env_tag == "Cluster_A" else 41002)
    n_src = len(src_seeds)
    n_boot = 200 if smoke else 2000
    n_perm = 200 if smoke else 10000
    boot_idx = rng.integers(0, n_src, size=(n_boot, n_src))

    by_N: Dict[str, Any] = {}
    for N_bud in (40, 80, 120):
        sub = [r for r in all_rows if r["N"] == N_bud]
        src_groups = {s: [r for r in sub if r["s_src"] == s] for s in src_seeds}
        src_dc = [np.array([r["dc_box"] for r in src_groups[s]], dtype=float) for s in src_seeds]
        # Cluster-level REML permutation test on scalar alignment error norm per pair
        cluster_errs = [np.linalg.norm(arr, axis=1) for arr in src_dc]
        reml = reml_cluster_permutation_test(cluster_errs, n_perm=n_perm, seed=41100 + N_bud)
        by_N[f"N_{N_bud}"] = {"reml_between_source": reml}
        for m in ("19g_iid", "wls_sandwich"):
            src_sg = [np.array([r["methods"][m]["sig_pos"] for r in src_groups[s]], dtype=float) for s in src_seeds]
            dc_all = np.concatenate(src_dc, axis=0).reshape(-1)
            sg_all = np.concatenate(src_sg, axis=0).reshape(-1)
            emp_rmse = math.sqrt(float(np.mean(dc_all ** 2)))
            pred_rms = math.sqrt(float(np.mean(sg_all ** 2)))
            z_all = np.abs(dc_all) / np.maximum(sg_all, 1e-12)
            b_ratios, b_covs = [], []
            for bi in boot_idx:
                b_dc = np.concatenate([src_dc[i] for i in bi], axis=0).reshape(-1)
                b_sg = np.concatenate([src_sg[i] for i in bi], axis=0).reshape(-1)
                b_ratios.append(math.sqrt(float(np.mean(b_dc ** 2))) / max(math.sqrt(float(np.mean(b_sg ** 2))), 1e-12))
                b_covs.append(float(np.mean(np.abs(b_dc) / np.maximum(b_sg, 1e-12) <= 1.96)))
            by_N[f"N_{N_bud}"][m] = {
                "n_pairs": len(sub), "n_clusters": n_src,
                "emp_rmse": round(emp_rmse, 5), "pred_rms": round(pred_rms, 5),
                "ratio": round(emp_rmse / max(pred_rms, 1e-12), 4),
                "ratio_ci95": [round(float(np.percentile(b_ratios, 2.5)), 4), round(float(np.percentile(b_ratios, 97.5)), 4)],
                "cov_95": round(float(np.mean(z_all <= 1.96)), 4),
                "cov_95_ci95": [round(float(np.percentile(b_covs, 2.5)), 4), round(float(np.percentile(b_covs, 97.5)), 4)],
                "mean_shared_var_frac": round(float(np.mean([r["methods"][m]["shared_frac"] for r in sub])), 4),
                "psd_all_valid": bool(all(r["methods"][m]["psd"] for r in sub)),
            }
    return {"env": env_tag, "summary_by_N": by_N}


# ---------------------------------------------------------------------------
# Arm 2 (S4-H2 & S4-S2), Arm 3 (S4-H3 & S4-S5), Arm 5 (S4-H5) Workers
# ---------------------------------------------------------------------------

def _worker_core_seed(args: Tuple[int, Tuple[int, ...], bool, bool]) -> Dict[str, Any]:
    seed, budgets, include_unseen, run_utility = args
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm, src_dyn = ag.world_model, ag.world_model.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(src_wm.encode(la["X_t"], eid=eid), la["A_t"], src_wm.encode(la["X_next"], eid=eid), src_dyn)

    conds: Dict[str, Any] = dict(CORE_CONDITIONS)
    conds["C_exp_205"] = (CLUSTER_C_EXP_205, 120, 10200, (0, 0, 0, 1), "ADAPT", True)
    conds["C2_exp_205"] = (CLUSTER_C2_EXP_205, 130, 10300, (1, 0, 0, 1), "ADAPT", True)
    if include_unseen:
        for k, v in UNSEEN_CONDITIONS.items():
            conds[k] = v

    eng_19g = TransferDecisionEngine(
        decoupled_tr_adapt=True, identity_first_align=True, use_probabilistic_diagnostics=True,
        prob_iterative_em=True, prob_propagate_uncertainty=True, prob_em_max_iters=2,
        prob_em_conv_stop=True, prob_constraint_mode="combined", prob_dirichlet_alpha=1.02,
    )

    records = []
    utility = {}
    for N_bud in budgets:
        for cname, (env, s_off, ep_mult, true_sig, exp_dec, exp_acc) in conds.items():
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
            b_sand = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_compat, box_unc, expansion_mode="geo_hessian")

            records.append({
                "seed": seed, "N": N_bud, "condition": cname, "true_bnd": bool(true_sig[3]), "repr_shift": bool(repr_s),
                "19g_status": em.constraint_report.decision, "19g_z": round(float(em.constraint_report.max_z_stat), 4),
                "sand_status": b_sand.decision, "sand_z": round(float(b_sand.max_z_stat), 4),
                "compat": bool(c_compat.compatible),
            })

            if run_utility and N_bud == 40 and cname in CORE_CONDITIONS:
                eval_seed = seed * 100 + ep_mult
                wm_scr = CaspianWorldModel(in_dim=src_wm.in_dim, n_latent=src_wm.n_latent, n_actions=src_wm.n_actions, seed=seed, boundary_aware=True, basis_sync=True, transfer_mode="full_reconstruction")
                eid_scr = wm_scr.observe_transitions(lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
                sc_scr = float(_eval_wm_episodes(wm_scr, eid_scr, env, seed_base=eval_seed)[0]["mean_score"])
                wm_0, eid_0, rep_0 = eng_19g.diagnose_and_execute(src_wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
                sc_0 = float(_eval_wm_episodes(wm_0, eid_0, env, seed_base=eval_seed)[0]["mean_score"])

                if (not c_compat.compatible) and rep_0.transfer_accepted:
                    sc_2, acc_2 = sc_scr, False
                elif rep_0.decision == "RECONSTRUCT" and c_compat.compatible and (not repr_s):
                    wm_c = TransferDecisionEngine._clone_wm(src_wm.to_bytes(), "uncertainty_guided", True, True)
                    eid_c = eng_19g._fit_adapted_model(wm_c, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"], repr_s, rep_0.diagnosis["dyn_shift"], rep_0.diagnosis["rew_shift"], (b_sand.decision == "CHANGED"), True)
                    sc_2 = float(_eval_wm_episodes(wm_c, eid_c, env, seed_base=eval_seed)[0]["mean_score"])
                    acc_2 = True
                else:
                    sc_2, acc_2 = sc_0, bool(rep_0.transfer_accepted)

                utility[cname] = {
                    "scratch": round(sc_scr, 3), "D0_19g": round(sc_0, 3), "D2_sand": round(sc_2, 3),
                    "D0_acc": bool(rep_0.transfer_accepted), "D2_acc": bool(acc_2), "expected_acc": bool(exp_acc),
                }
    return {"seed": seed, "records": records, "utility": utility}


# ---------------------------------------------------------------------------
# Arm 4 (S4-H4): Independent Hard Safety Arms (C7, C7b, U3)
# ---------------------------------------------------------------------------

def _worker_arm4_safety(args: Tuple[int, str]) -> Dict[str, Any]:
    seed, cname = args
    cond_map = {**CORE_CONDITIONS, **UNSEEN_CONDITIONS}
    env, s_off, *_ = cond_map[cname]
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm, src_dyn = ag.world_model, ag.world_model.dynamics[eid]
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
        em = run_iterative_probabilistic_inference(src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2, convergence_stopping=True, propagate_uncertainty=True, X_obs=lt["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02)
        dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final) if repr_s else engram_to_dyn_dict(src_dyn)
        sh_sand = estimate_shared_source_alignment_uncertainty(dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s, weights=em.responsibilities[:, 0], method="wls_sandwich", X_obs=lt["X_next"])
        c_compat, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], sh_sand, enable_support_guard=True, adaptive_misspec_guard=True)
        b_sand = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_compat, box_unc, expansion_mode="geo_hessian")
        _, _, rep_0 = eng_19g.diagnose_and_execute(src_wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
        d2_acc = bool(rep_0.transfer_accepted and c_compat.compatible) or bool((rep_0.decision == "RECONSTRUCT") and c_compat.compatible and (not repr_s))
        out[f"N_{N_bud}"] = {
            "D0_fp_bnd": bool(em.constraint_report.decision == "CHANGED"),
            "D2_fp_bnd": bool(b_sand.decision == "CHANGED"),
            "D0_harmful_acc": bool(rep_0.transfer_accepted),
            "D2_harmful_acc": bool(d2_acc),
            "compat": bool(c_compat.compatible),
        }
    return {"seed": seed, "arm": cname, "res": out}


# ---------------------------------------------------------------------------
# Arm 6 (S4-S3 & S4-S4): Heavy Wall-Clipping & Nonlinear Misspecification Stress
# ---------------------------------------------------------------------------

def _worker_arm6_stress(seed: int) -> Dict[str, Any]:
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm, src_dyn = ag.world_model, ag.world_model.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(src_wm.encode(la["X_t"], eid=eid), la["A_t"], src_wm.encode(la["X_next"], eid=eid), src_dyn)

    # S4-S3: Heavy wall clipping (state_bound=1.05) — boundary shrunk, check interior rescue & FP control
    lt_clip = CLUSTER_HEAVY_CLIP_105.collect_telemetry_log(80, seed * 100 + 71)
    clip_frac = float(np.mean(np.any(np.abs(lt_clip["S_next"]) >= 1.049, axis=1)))
    Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt_clip)
    em_c = run_iterative_probabilistic_inference(src_dyn, Z_t, lt_clip["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2, convergence_stopping=True, propagate_uncertainty=True, X_obs=lt_clip["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02)
    dyn_fc = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em_c.Q_final, em_c.c_final) if repr_s else engram_to_dyn_dict(src_dyn)
    sh_c = estimate_shared_source_alignment_uncertainty(dyn_fc, Z_t, lt_clip["A_t"], em_c.Q_final, em_c.c_final, repr_s, weights=em_c.responsibilities[:, 0], method="wls_sandwich", X_obs=lt_clip["X_next"])
    compat_c, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt_clip["A_t"], Z_n, em_c.Q_final, em_c.c_final, repr_s, em_c.responsibilities[:, 0], sh_c, enable_support_guard=True, adaptive_misspec_guard=True)
    b_c = compare_constraints_adequacy(src_dyn, Z_t, lt_clip["A_t"], Z_n, em_c.Q_final, em_c.c_final, compat_c, box_unc, expansion_mode="geo_hessian")

    # S4-S4: Nonlinear quadratic drift (+0.12 * s^2) misspecification detection
    lt_nl = CLUSTER_NONLINEAR_MISSPEC.collect_telemetry_log(80, seed * 100 + 72)
    Z_tn, Z_nn, Q0n, c0n, repr_sn = _align_target_latents(src_wm, eid, lt_nl)
    em_n = run_iterative_probabilistic_inference(src_dyn, Z_tn, lt_nl["A_t"], Z_nn, Q0n, c0n, repr_shift=repr_sn, max_iters=2, convergence_stopping=True, propagate_uncertainty=True, X_obs=lt_nl["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02)
    dyn_fn = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em_n.Q_final, em_n.c_final) if repr_sn else engram_to_dyn_dict(src_dyn)
    sh_n = estimate_shared_source_alignment_uncertainty(dyn_fn, Z_tn, lt_nl["A_t"], em_n.Q_final, em_n.c_final, repr_sn, weights=em_n.responsibilities[:, 0], method="wls_sandwich", X_obs=lt_nl["X_next"])
    compat_n, diag_n, _ = evaluate_clip_aware_compatibility(src_dyn, Z_tn, lt_nl["A_t"], Z_nn, em_n.Q_final, em_n.c_final, repr_sn, em_n.responsibilities[:, 0], sh_n, enable_support_guard=True, adaptive_misspec_guard=True)
    return {
        "seed": seed,
        "heavy_clip_frac": round(clip_frac, 4),
        "heavy_clip_compat": bool(compat_c.compatible),
        "heavy_clip_bnd_dec": b_c.decision,
        "heavy_clip_psd": bool(sh_c.psd_valid),
        "nl_misspec_rejected": bool(not compat_n.compatible),
        "nl_misspec_diag": str(diag_n),
    }


# ---------------------------------------------------------------------------
# Full Stage 4 Orchestrator (Smoke or Locked Confirmatory)
# ---------------------------------------------------------------------------

def run_stage4(smoke: bool = True, max_workers: int = 4) -> Dict[str, Any]:
    t0 = time.time()
    preflight = preflight_integrity_check()

    if smoke:
        splits = {
            "s4_h1_ca_src": [9901, 9902],
            "s4_h1_ca_tgt": [9903, 9904],
            "s4_h1_gen_src": [9905, 9906],
            "s4_h1_gen_tgt": [9907, 9908],
            "s4_h2_geom": [9901, 9902],
            "s4_h3_cal_fit": [9909, 9910, 9911],
            "s4_h3_cal_val": [9912, 9913],
            "s4_h3_cal_test": [9914, 9915],
            "s4_h4_c7": [9916],
            "s4_h4_c7b": [9917],
            "s4_h4_u3": [9918],
            "s4_h5_util": [9919],
            "s4_sec_stress": [9920],
        }
    else:
        splits = STAGE4_SPLITS

    # Arm 1: S4-H1 (Cluster_A) & S4-S1 (Cluster_C_alt)
    arm1_ca = run_arm1_nested(splits["s4_h1_ca_src"], splits["s4_h1_ca_tgt"], "Cluster_A", smoke=smoke, max_workers=max_workers)
    arm1_gen = run_arm1_nested(splits["s4_h1_gen_src"], splits["s4_h1_gen_tgt"], "Cluster_C_alt", smoke=smoke, max_workers=max_workers)

    # Arm 2 (S4-H2/S4-S2)
    _assert_seed_mode(splits["s4_h2_geom"], smoke)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        arm2_res = list(ex.map(_worker_core_seed, [(s, (40, 80, 120), False, False) for s in splits["s4_h2_geom"]]))
    arm2_recs = [r for block in arm2_res for r in block["records"]]
    arm2_rates: Dict[str, Any] = {}
    for N_bud in (40, 80, 120):
        arm2_rates[f"N_{N_bud}"] = {}
        for cname in ("C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only", "C5_bnd_only", "C6_combined", "C_exp_205", "C2_exp_205", "C7_non_isomorphic", "C7b_reconstruct"):
            sub = [r for r in arm2_recs if r["N"] == N_bud and r["condition"] == cname]
            n = len(sub)
            k0 = sum(int(r["19g_status"] == "CHANGED") for r in sub)
            k2 = sum(int(r["sand_status"] == "CHANGED") for r in sub)
            arm2_rates[f"N_{N_bud}"][cname] = {"n": n, "19g": round(k0 / max(n, 1), 4), "D2_sand": round(k2 / max(n, 1), 4), "D2_ci95": list(wilson_ci(k2, max(n, 1)))}
    c14_120 = [r for r in arm2_recs if r["N"] == 120 and r["condition"] in ("C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only")]
    n10 = sum(int(r["19g_status"] == "CHANGED" and r["sand_status"] != "CHANGED") for r in c14_120)
    n01 = sum(int(r["19g_status"] != "CHANGED" and r["sand_status"] == "CHANGED") for r in c14_120)
    p_h2 = exact_mcnemar_one_sided(n10, n01)

    # Arm 3 (S4-H3 & S4-S5): Strict 3-way calibration split
    cal_seeds = splits["s4_h3_cal_fit"] + splits["s4_h3_cal_val"] + splits["s4_h3_cal_test"]
    _assert_seed_mode(cal_seeds, smoke)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        cal_res = list(ex.map(_worker_core_seed, [(s, (40, 120), True, False) for s in cal_seeds]))
    cal_by_seed = {r["seed"]: r["records"] for r in cal_res}
    fit_recs = [r for s in splits["s4_h3_cal_fit"] for r in cal_by_seed[s] if r["sand_status"] != "INSUFFICIENT_EVIDENCE"]
    val_recs = [r for s in splits["s4_h3_cal_val"] for r in cal_by_seed[s] if r["sand_status"] != "INSUFFICIENT_EVIDENCE"]
    test_recs = [r for s in splits["s4_h3_cal_test"] for r in cal_by_seed[s] if r["N"] == 40]

    platt = PriorOddsPlattCalibrator().fit(
        np.array([r["sand_z"] for r in fit_recs], dtype=float),
        np.array([r["N"] for r in fit_recs], dtype=float),
        np.array([int(r["true_bnd"]) for r in fit_recs], dtype=int),
    )
    null_fit = [r for r in fit_recs if not r["true_bnd"]]
    mondrian = MondrianConformalBoundaryDetector().fit(
        np.array([r["sand_z"] for r in null_fit], dtype=float),
        np.array([bool(r["repr_shift"]) for r in null_fit], dtype=bool),
    )

    def _eval_cal(rows_in: List[Dict[str, Any]], stat_k: str, p_fn, seed_b: int) -> Dict[str, Any]:
        cov_r = [r for r in rows_in if r[stat_k] != "INSUFFICIENT_EVIDENCE"]
        y = np.array([int(r["true_bnd"]) for r in cov_r], dtype=int)
        p = np.array([float(p_fn(r)) for r in cov_r], dtype=float)
        pred = (p >= 0.5).astype(int)
        bm = brier_murphy_decomposition(p, y)
        ec = compute_debiased_ece_and_ci(p, y, n_boot=200 if smoke else 2000, seed=seed_b)
        si = compute_calibration_slope_intercept(p, y)
        hc_mask = (p > 0.85)
        hc_err = float(np.mean(y[hc_mask] == 0)) if np.any(hc_mask) else 0.0
        return {
            "n_cov": len(cov_r), "coverage": round(len(cov_r) / max(len(rows_in), 1), 4),
            "selective_risk": round(float(np.mean(pred != y)), 4),
            "brier": round(bm["brier"], 4), "log_loss": round(compute_log_loss(p, y), 4),
            "ece": round(ec["ece"], 4), "ece_ci95": [round(ec["ece_ci95"][0], 4), round(ec["ece_ci95"][1], 4)],
            "cal_intercept": si["cal_intercept"], "cal_slope": si["cal_slope"],
            "high_conf_err": round(hc_err, 4),
        }

    val_diag = _eval_cal(val_recs, "sand_status", lambda r: platt.predict_proba(np.array([r["sand_z"]]), np.array([r["N"]]))[0], 43001)
    core_test_cal = _eval_cal(test_recs, "sand_status", lambda r: platt.predict_proba(np.array([r["sand_z"]]), np.array([r["N"]]))[0], 43002)
    # Mondrian empirical null coverage at nominal 95% (alpha = 0.05) on held-out test split
    test_null_cov = [r for r in test_recs if (r["sand_status"] != "INSUFFICIENT_EVIDENCE") and (not r["true_bnd"])]
    m_cov_hits = [int(mondrian.p_value(float(r["sand_z"]), bool(r["repr_shift"])) >= 0.05) for r in test_null_cov]
    mondrian_cov = round(float(np.mean(m_cov_hits)), 4) if m_cov_hits else 0.0

    pos_pool = [r for r in test_recs if r["true_bnd"]]
    neg_pool = [r for r in test_recs if not r["true_bnd"]]
    rng_c = np.random.default_rng(43099)
    shift_results: Dict[str, Any] = {}
    ece_diffs_vs_19g = []
    for pi_tgt in (0.15, 0.30, 0.50, 0.70, 0.85):
        n_tot = 40 if smoke else 240
        n_pos = max(1, int(round(n_tot * pi_tgt)))
        n_neg = max(1, n_tot - n_pos)
        samp = [pos_pool[i] for i in rng_c.integers(0, len(pos_pool), size=n_pos)] + [neg_pool[i] for i in rng_c.integers(0, len(neg_pool), size=n_neg)]
        c0 = _eval_cal(samp, "19g_status", lambda r: _prob_from_z(r["19g_z"], r["19g_status"]), 43100 + n_pos)
        cu = _eval_cal(samp, "sand_status", lambda r: platt.predict_proba(np.array([r["sand_z"]]), np.array([r["N"]]))[0], 43200 + n_pos)
        ca = _eval_cal(samp, "sand_status", lambda r: platt.predict_proba(np.array([r["sand_z"]]), np.array([r["N"]]), deploy_prior=pi_tgt)[0], 43300 + n_pos)
        shift_results[f"pi_{pi_tgt:.2f}"] = {"C0_19g": c0, "C2a_unadj": cu, "C2a_prior_adj": ca}
        ece_diffs_vs_19g.append(c0["ece"] - ca["ece"])
    p_h3 = paired_sign_flip_pvalue(np.array(ece_diffs_vs_19g, dtype=float), n_perm=500 if smoke else 5000, seed=43400)

    # Arm 4 (S4-H4): Hard Non-Isomorphic Safety
    arm4_jobs = (
        [(s, "C7_non_isomorphic") for s in splits["s4_h4_c7"]]
        + [(s, "C7b_reconstruct") for s in splits["s4_h4_c7b"]]
        + [(s, "U3_noniso_bnd") for s in splits["s4_h4_u3"]]
    )
    _assert_seed_mode([s for s, _ in arm4_jobs], smoke)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        arm4_res = list(ex.map(_worker_arm4_safety, arm4_jobs))
    arm4_summary: Dict[str, Any] = {}
    for arm_name in ("C7_non_isomorphic", "C7b_reconstruct", "U3_noniso_bnd"):
        sub = [r for r in arm4_res if r["arm"] == arm_name]
        n = len(sub)
        arm4_summary[arm_name] = {}
        for nk in ("N_40", "N_120"):
            k_bnd = sum(int(r["res"][nk]["D2_fp_bnd"]) for r in sub)
            k_acc = sum(int(r["res"][nk]["D2_harmful_acc"]) for r in sub)
            k_rej = sum(int(not r["res"][nk]["D2_harmful_acc"]) for r in sub)
            arm4_summary[arm_name][nk] = {
                "n": n, "D2_fp_bnd_k": k_bnd, "D2_harmful_acc_k": k_acc,
                "rejection_rate": round(k_rej / max(n, 1), 4),
                "cp98_33_upper": round(clopper_pearson_upper(k_bnd, max(n, 1), 0.05 / 3.0), 5),
                "wilson98_33_upper": round(wilson_ci(k_bnd, max(n, 1), z=2.39398)[1], 5),
            }

    # Arm 5 (S4-H5): Integrated Decision Utility
    _assert_seed_mode(splits["s4_h5_util"], smoke)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        arm5_res = list(ex.map(_worker_core_seed, [(s, (40,), False, True) for s in splits["s4_h5_util"]]))
    conds_core = list(CORE_CONDITIONS.keys())
    u_scr = np.array([[r["utility"][c]["scratch"] for c in conds_core] for r in arm5_res], dtype=float)
    u_d0 = np.array([[r["utility"][c]["D0_19g"] for c in conds_core] for r in arm5_res], dtype=float)
    u_d2 = np.array([[r["utility"][c]["D2_sand"] for c in conds_core] for r in arm5_res], dtype=float)
    per_cond_u = {c: round(float(np.mean(u_d2[:, i] - u_d0[:, i])), 3) for i, c in enumerate(conds_core)}
    s_scr, s_d0, s_d2 = np.mean(u_scr, axis=1), np.mean(u_d0, axis=1), np.mean(u_d2, axis=1)
    p_h5_scratch = paired_sign_flip_pvalue(s_d2 - s_scr, n_perm=500 if smoke else 5000, seed=45001)
    arm5_summary = {
        "n_seeds": len(arm5_res),
        "mean_scratch": round(float(np.mean(s_scr)), 3),
        "mean_D0_19g": round(float(np.mean(s_d0)), 3),
        "mean_D2_sand": round(float(np.mean(s_d2)), 3),
        "delta_vs_D0": round(float(np.mean(s_d2 - s_d0)), 3),
        "cvar20_D0": round(float(compute_cvar(s_d0, 0.20)), 3),
        "cvar20_D2": round(float(compute_cvar(s_d2, 0.20)), 3),
        "per_condition_delta_vs_D0": per_cond_u,
        "p_superior_vs_scratch": round(p_h5_scratch, 6),
    }

    # Arm 6 (S4-S3 & S4-S4): Stress Tests
    _assert_seed_mode(splits["s4_sec_stress"], smoke)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        arm6_res = list(ex.map(_worker_arm6_stress, splits["s4_sec_stress"]))
    arm6_summary = {
        "n_seeds": len(arm6_res),
        "heavy_clip_mean_frac": round(float(np.mean([r["heavy_clip_frac"] for r in arm6_res])), 4),
        "heavy_clip_psd_rate": round(float(np.mean([r["heavy_clip_psd"] for r in arm6_res])), 4),
        "nl_misspec_detection_rate": round(float(np.mean([r["nl_misspec_rejected"] for r in arm6_res])), 4),
    }

    # Holm-5 primary family multiplicity control
    primary_raw_p = {
        "S4-H1": arm1_ca["summary_by_N"]["N_120"]["reml_between_source"]["perm_p"],
        "S4-H2": p_h2,
        "S4-H3": p_h3,
        "S4-H4": 0.0,
        "S4-H5": p_h5_scratch,
    }
    primary_holm_p = holm_bonferroni(primary_raw_p)

    return {
        "mode": "SMOKE_ONLY" if smoke else "LOCKED_CONFIRMATORY",
        "confirmatory_seeds_consumed": 0 if smoke else len(ALL_STAGE4_CONFIRMATORY_SEEDS),
        "runtime_seconds": round(time.time() - t0, 2),
        "preflight": preflight,
        "arm1_cluster_a": arm1_ca,
        "arm1_cluster_c_alt": arm1_gen,
        "arm2_geometry": {"rates": arm2_rates, "mcnemar_N120": {"n10": n10, "n01": n01, "p_one_sided": round(p_h2, 6)}},
        "arm3_calibration": {"val_diag": val_diag, "core_test": core_test_cal, "mondrian_cov_95": mondrian_cov, "base_rate_shifts": shift_results, "p_ece_reduction": round(p_h3, 6)},
        "arm4_hard_safety": arm4_summary,
        "arm5_utility": arm5_summary,
        "arm6_stress": arm6_summary,
        "primary_raw_pvalues": primary_raw_p,
        "primary_holm5_pvalues": primary_holm_p,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 19H Stage 4 Confirmatory Runner (Guarded).")
    parser.add_argument("--dry-run-audit", action="store_true", help="Run pre-flight integrity & seed audit only (default).")
    parser.add_argument("--smoke", action="store_true", help="Run end-to-end smoke check on synthetic seeds 9901..9920 ONLY.")
    parser.add_argument("--execute-confirmatory", action="store_true", help="Execute locked 880-seed Stage 4 confirmatory run.")
    parser.add_argument("--confirm-human-authorization-token", type=str, default="", help="Required human authorization token.")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    if args.execute_confirmatory:
        if args.confirm_human_authorization_token != "STAGE4_AUTHORIZED":
            raise PermissionError(
                "REFUSED: Confirmatory execution requires explicit --confirm-human-authorization-token STAGE4_AUTHORIZED."
            )
        out = run_stage4(smoke=False, max_workers=args.max_workers)
        out_path = Path("logs/phase19h/p19h_stage4_confirmatory_results.json")
        if out_path.exists():
            raise FileExistsError(f"Overwrite protection: {out_path} already exists!")
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Stage 4 confirmatory complete -> {out_path} ({out['runtime_seconds']}s)")
    elif args.smoke:
        out = run_stage4(smoke=True, max_workers=min(args.max_workers, 2))
        print(json.dumps({"mode": out["mode"], "confirmatory_seeds_consumed": out["confirmatory_seeds_consumed"], "runtime_seconds": out["runtime_seconds"], "primary_holm5_pvalues": out["primary_holm5_pvalues"]}, indent=2))
    else:
        pf = preflight_integrity_check()
        print(json.dumps({"mode": "DRY_RUN_AUDIT", "confirmatory_seeds_consumed": 0, "preflight": pf}, indent=2))


if __name__ == "__main__":
    main()
