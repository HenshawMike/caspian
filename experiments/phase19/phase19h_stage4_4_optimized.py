"""Phase 19H Stage 4.4 — Integrated Optimized Execution Path, Full-Scale Numerical Equivalence
& End-to-End 7-Arm Runtime Validation (experiments/phase19h_stage4_4_optimized.py).

STRICTLY AN ENGINEERING VALIDATION STAGE (NOT a new confirmatory experiment).
- Uses ONLY fresh synthetic benchmark seeds (31001..31060; 0 repo overlaps).
- Hard runtime guard FORBIDS any access to the 880 locked Stage 4 confirmatory seeds (10001..11350).
- Integrates all 4 validated Stage 4.3 optimizations strictly opt-in:
    A. Batched 3D Cholesky E-step (compute_mixture_responsibilities_fast)
    B. Batched WLS sandwich (estimate_shared_source_alignment_uncertainty_fast)
    C. Vectorized REML cluster permutation test (reml_cluster_permutation_test_fast)
    D. Pre-NumPy BLAS single-thread pinning with live OS/OpenBLAS thread-count verification
- Zero modifications to frozen Phase 19G, models/uncertainty_adequacy.py, or phase19h_stage4_confirmatory.py.
"""
import os
import sys

# CRITICAL: Configure BLAS/OpenMP single-thread pinning BEFORE importing numpy/scipy
# when running in optimized worker mode.
if os.environ.get("CASPIAN_STAGE4_4_PIN_BLAS", "0") == "1" or "--mode=optimized" in sys.argv:
    for _var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[_var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import ctypes
import json
import math
from pathlib import Path
import resource
import subprocess
import time
from typing import Any, Dict, List, Tuple
import numpy as np

import models.probabilistic_diagnostics as _pd_mod
from experiments.phase19b_experiments import compute_cvar
from experiments.phase19d_experiments import CORE_CONDITIONS, UNSEEN_CONDITIONS, _eval_wm_episodes
from experiments.phase19g_stage_d import _align_target_latents, _prob_from_z
from experiments.phase19h_investigations import (
    CLUSTER_C2_EXP_205,
    CLUSTER_C_EXP_205,
    _compute_true_c2_offset,
)
from experiments.phase19h_stage2_1_investigations import wilson_ci
from experiments.phase19h_stage3_confirmatory import clopper_pearson_upper, holm_bonferroni, paired_sign_flip_pvalue
from experiments.phase19h_stage4_confirmatory import (
    ALL_STAGE4_CONFIRMATORY_SEEDS,
    CLUSTER_C_ALT_MIGRATED,
    CLUSTER_C_ALT_SOURCE,
    CLUSTER_HEAVY_CLIP_105,
    CLUSTER_NONLINEAR_MISSPEC,
    exact_mcnemar_one_sided,
    reml_cluster_permutation_test,
)
from models.probabilistic_diagnostics import (
    compute_mixture_responsibilities,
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
from models.uncertainty_adequacy_fast import (
    compute_mixture_responsibilities_fast,
    estimate_shared_source_alignment_uncertainty_fast,
    reml_cluster_permutation_test_fast,
)
from models.world_model import CaspianWorldModel
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL

# ---------------------------------------------------------------------------
# Strictly Disjoint Stage 4.4 Synthetic Benchmark Seeds (31001..31060)
# ---------------------------------------------------------------------------

STAGE4_4_SPLITS: Dict[str, List[int]] = {
    "s44_arm1_src": list(range(31001, 31005)),     # 4 sources x 4 targets = 16 pairs/N
    "s44_arm1_tgt": list(range(31011, 31015)),     # 4 targets
    "s44_arm2_geom": list(range(31021, 31029)),    # 8 seeds x 10 conds x 3 budgets = 240 alignments
    "s44_arm3_fit": list(range(31031, 31035)),     # 4 fit
    "s44_arm3_val": list(range(31035, 31037)),     # 2 val
    "s44_arm3_test": list(range(31037, 31041)),    # 4 test
    "s44_arm4_c7": list(range(31041, 31045)),      # 4 C7
    "s44_arm4_c7b": list(range(31045, 31049)),     # 4 C7b
    "s44_arm4_u3": list(range(31049, 31053)),      # 4 U3
    "s44_arm5_util": list(range(31053, 31057)),    # 4 seeds x 8 conds = 32 utility evals
    "s44_arm6_stress": list(range(31057, 31061)),  # 4 stress seeds
}
ALLOWED_STAGE4_4_SEEDS = frozenset(s for v in STAGE4_4_SPLITS.values() for s in v)


def assert_stage4_4_seeds(seeds: List[int]) -> None:
    for s in seeds:
        if s in ALL_STAGE4_CONFIRMATORY_SEEDS:
            raise PermissionError(f"ABORT: Confirmatory Stage 4 seed {s} is strictly forbidden in Stage 4.4!")
        if s not in ALLOWED_STAGE4_4_SEEDS:
            raise PermissionError(f"ABORT: Seed {s} outside authorized Stage 4.4 synthetic block 31001..31060!")


def verify_runtime_threads() -> Dict[str, Any]:
    """Verify actual live OS thread count and OpenBLAS thread pool size (never assumes env vars worked)."""
    # Force a small BLAS operation so OpenBLAS initializes its thread pool before inspection
    _a = np.eye(32, dtype=float)
    _ = _a @ _a

    os_threads = -1
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("Threads:"):
                os_threads = int(line.split()[1])
                break
    except Exception:
        pass

    openblas_threads = []
    try:
        seen = set()
        for line in Path("/proc/self/maps").read_text(encoding="utf-8").splitlines():
            if "openblas" in line.lower() and ".so" in line:
                so_path = line.split()[-1]
                if so_path not in seen:
                    seen.add(so_path)
                    try:
                        lib = ctypes.CDLL(so_path)
                        for sym in ("openblas_get_num_threads", "scipy_openblas_get_num_threads", "scipy_openblas_get_num_threads64_"):
                            if hasattr(lib, sym):
                                fn = getattr(lib, sym)
                                fn.restype = ctypes.c_int
                                openblas_threads.append({"lib": Path(so_path).name, "symbol": sym, "threads": int(fn())})
                    except Exception:
                        pass
    except Exception:
        pass

    return {
        "env_OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "<unset>"),
        "env_OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "<unset>"),
        "env_MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "<unset>"),
        "env_BLIS_NUM_THREADS": os.environ.get("BLIS_NUM_THREADS", "<unset>"),
        "os_proc_threads": os_threads,
        "openblas_runtime_pools": openblas_threads,
    }


@contextmanager
def _opt_in_fast_kernels(enabled: bool):
    """Opt-in runtime binding for compute_mixture_responsibilities_fast without editing frozen files."""
    if not enabled:
        yield
        return
    orig_fn = _pd_mod.compute_mixture_responsibilities
    _pd_mod.compute_mixture_responsibilities = compute_mixture_responsibilities_fast
    try:
        yield
    finally:
        _pd_mod.compute_mixture_responsibilities = orig_fn


def _est_shared_unc(dyn_f, Z_t, A_t, Q_f, c_f, repr_s, w, method, X_obs, Z_n, use_fast: bool):
    if use_fast and method in ("wls_sandwich", "19g_iid"):
        return estimate_shared_source_alignment_uncertainty_fast(
            dyn_f, Z_t, A_t, Q_f, c_f, repr_s, weights=w, method=method, X_obs=X_obs, Z_next=Z_n
        )
    return estimate_shared_source_alignment_uncertainty(
        dyn_f, Z_t, A_t, Q_f, c_f, repr_s, weights=w, method=method, X_obs=X_obs, Z_next=Z_n
    )


# ---------------------------------------------------------------------------
# Workers (Identical Math & Outputs to Stage 4 Confirmatory, Opt-In Fast Flag)
# ---------------------------------------------------------------------------

def _w_arm1(args: Tuple[int, List[int], str, bool]) -> Dict[str, Any]:
    s_src, tgt_seeds, env_tag, use_fast = args
    t_cpu0 = time.process_time()
    src_env, tgt_env = (CLUSTER_A_NOMINAL, CORE_CONDITIONS["C2_repr_only"][0]) if env_tag == "Cluster_A" else (CLUSTER_C_ALT_SOURCE, CLUSTER_C_ALT_MIGRATED)
    with _opt_in_fast_kernels(use_fast):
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
                sh_wls = _est_shared_unc(dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, True, w, "wls_sandwich", lt["X_next"], Z_n, use_fast)
                rows.append({
                    "s_src": s_src, "s_tgt": s_tgt, "N": N_bud,
                    "ll": float(em.trace[-1].obs_loglik) if em.trace else 0.0,
                    "resp_mean": [float(v) for v in np.mean(em.responsibilities, axis=0)],
                    "dc_box": [float(v) for v in dc_box],
                    "sig_pos": [float(v) for v in sh_wls.alignment_report.sigma_pos_box_diag],
                    "sig_joint_diag": [float(v) for v in np.diag(sh_wls.alignment_report.sigma_joint)],
                    "psd": bool(sh_wls.psd_valid),
                })
    return {"s_src": s_src, "cpu_s": time.process_time() - t_cpu0, "threads": verify_runtime_threads(), "rows": rows}


def _w_core(args: Tuple[int, Tuple[int, ...], bool, bool, bool]) -> Dict[str, Any]:
    seed, budgets, include_unseen, run_utility, use_fast = args
    t_cpu0 = time.process_time()
    with _opt_in_fast_kernels(use_fast):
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
        records, utility = [], {}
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
                sh_sand = _est_shared_unc(dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], "wls_sandwich", lt["X_next"], None, use_fast)
                c_compat, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], sh_sand, enable_support_guard=True, adaptive_misspec_guard=True)
                b_sand = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_compat, box_unc, expansion_mode="geo_hessian")
                records.append({
                    "seed": seed, "N": N_bud, "condition": cname, "true_bnd": bool(true_sig[3]), "repr_shift": bool(repr_s),
                    "19g_status": em.constraint_report.decision, "19g_z": float(em.constraint_report.max_z_stat),
                    "sand_status": b_sand.decision, "sand_z": float(b_sand.max_z_stat),
                    "compat": bool(c_compat.compatible), "psd": bool(sh_sand.psd_valid),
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
                        sc_2, acc_2 = float(_eval_wm_episodes(wm_c, eid_c, env, seed_base=eval_seed)[0]["mean_score"]), True
                    else:
                        sc_2, acc_2 = sc_0, bool(rep_0.transfer_accepted)
                    utility[cname] = {"scratch": sc_scr, "D0_19g": sc_0, "D2_sand": sc_2, "D0_acc": bool(rep_0.transfer_accepted), "D2_acc": bool(acc_2)}
    return {"seed": seed, "cpu_s": time.process_time() - t_cpu0, "records": records, "utility": utility}


def _w_arm4(args: Tuple[int, str, bool]) -> Dict[str, Any]:
    seed, cname, use_fast = args
    t_cpu0 = time.process_time()
    cond_map = {**CORE_CONDITIONS, **UNSEEN_CONDITIONS}
    env, s_off, *_ = cond_map[cname]
    with _opt_in_fast_kernels(use_fast):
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
            sh_sand = _est_shared_unc(dyn_f, Z_t, lt["A_t"], em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], "wls_sandwich", lt["X_next"], None, use_fast)
            c_compat, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, repr_s, em.responsibilities[:, 0], sh_sand, enable_support_guard=True, adaptive_misspec_guard=True)
            b_sand = compare_constraints_adequacy(src_dyn, Z_t, lt["A_t"], Z_n, em.Q_final, em.c_final, c_compat, box_unc, expansion_mode="geo_hessian")
            _, _, rep_0 = eng_19g.diagnose_and_execute(src_wm, eid, lt["X_t"], lt["A_t"], lt["X_next"], lt["dE"])
            d2_acc = bool(rep_0.transfer_accepted and c_compat.compatible) or bool((rep_0.decision == "RECONSTRUCT") and c_compat.compatible and (not repr_s))
            out[f"N_{N_bud}"] = {"D2_fp_bnd": bool(b_sand.decision == "CHANGED"), "D2_harmful_acc": bool(d2_acc), "compat": bool(c_compat.compatible), "psd": bool(sh_sand.psd_valid)}
    return {"seed": seed, "arm": cname, "cpu_s": time.process_time() - t_cpu0, "res": out}


def _w_arm6(args: Tuple[int, bool]) -> Dict[str, Any]:
    seed, use_fast = args
    t_cpu0 = time.process_time()
    with _opt_in_fast_kernels(use_fast):
        la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, seed * 100 + 1)
        ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
        eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
        src_wm, src_dyn = ag.world_model, ag.world_model.dynamics[eid]
        box_unc = estimate_box_orientation_uncertainty(src_wm.encode(la["X_t"], eid=eid), la["A_t"], src_wm.encode(la["X_next"], eid=eid), src_dyn)
        lt_c = CLUSTER_HEAVY_CLIP_105.collect_telemetry_log(80, seed * 100 + 71)
        Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt_c)
        em_c = run_iterative_probabilistic_inference(src_dyn, Z_t, lt_c["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2, convergence_stopping=True, propagate_uncertainty=True, X_obs=lt_c["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02)
        dyn_fc = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em_c.Q_final, em_c.c_final) if repr_s else engram_to_dyn_dict(src_dyn)
        sh_c = _est_shared_unc(dyn_fc, Z_t, lt_c["A_t"], em_c.Q_final, em_c.c_final, repr_s, em_c.responsibilities[:, 0], "wls_sandwich", lt_c["X_next"], None, use_fast)
        compat_c, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z_t, lt_c["A_t"], Z_n, em_c.Q_final, em_c.c_final, repr_s, em_c.responsibilities[:, 0], sh_c, enable_support_guard=True, adaptive_misspec_guard=True)
        b_c = compare_constraints_adequacy(src_dyn, Z_t, lt_c["A_t"], Z_n, em_c.Q_final, em_c.c_final, compat_c, box_unc, expansion_mode="geo_hessian")
        lt_n = CLUSTER_NONLINEAR_MISSPEC.collect_telemetry_log(80, seed * 100 + 72)
        Z_tn, Z_nn, Q0n, c0n, repr_sn = _align_target_latents(src_wm, eid, lt_n)
        em_n = run_iterative_probabilistic_inference(src_dyn, Z_tn, lt_n["A_t"], Z_nn, Q0n, c0n, repr_shift=repr_sn, max_iters=2, convergence_stopping=True, propagate_uncertainty=True, X_obs=lt_n["X_next"], constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02)
        dyn_fn = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em_n.Q_final, em_n.c_final) if repr_sn else engram_to_dyn_dict(src_dyn)
        sh_n = _est_shared_unc(dyn_fn, Z_tn, lt_n["A_t"], em_n.Q_final, em_n.c_final, repr_sn, em_n.responsibilities[:, 0], "wls_sandwich", lt_n["X_next"], None, use_fast)
        compat_n, _, _ = evaluate_clip_aware_compatibility(src_dyn, Z_tn, lt_n["A_t"], Z_nn, em_n.Q_final, em_n.c_final, repr_sn, em_n.responsibilities[:, 0], sh_n, enable_support_guard=True, adaptive_misspec_guard=True)
    return {"seed": seed, "cpu_s": time.process_time() - t_cpu0, "clip_compat": bool(compat_c.compatible), "clip_dec": b_c.decision, "clip_psd": bool(sh_c.psd_valid), "nl_rej": bool(not compat_n.compatible)}


def run_all_7_arms(use_fast: bool, max_workers: int = 4) -> Dict[str, Any]:
    assert_stage4_4_seeds(list(ALLOWED_STAGE4_4_SEEDS))
    t_all = time.perf_counter()
    parent_threads = verify_runtime_threads()
    reml_fn = reml_cluster_permutation_test_fast if use_fast else reml_cluster_permutation_test
    arms_perf: Dict[str, Any] = {}

    # Arm 1a: Cluster_A
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        r1a = list(ex.map(_w_arm1, [(s, STAGE4_4_SPLITS["s44_arm1_tgt"], "Cluster_A", use_fast) for s in STAGE4_4_SPLITS["s44_arm1_src"]]))
    rows_1a = [r for b in r1a for r in b["rows"]]
    c_errs_1a = [np.array([math.sqrt(sum(x * x for x in r["dc_box"])) for r in rows_1a if r["N"] == 120 and r["s_src"] == s]) for s in STAGE4_4_SPLITS["s44_arm1_src"]]
    reml_1a = reml_fn(c_errs_1a, n_perm=5000, seed=44001)
    arms_perf["arm1_cluster_a"] = {"wall_s": round(time.perf_counter() - t0, 4), "worker_cpu_s": round(sum(b["cpu_s"] for b in r1a), 4)}
    worker_threads = r1a[0]["threads"]

    # Arm 1b: Cluster_C_alt
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        r1b = list(ex.map(_w_arm1, [(s, STAGE4_4_SPLITS["s44_arm1_tgt"], "Cluster_C_alt", use_fast) for s in STAGE4_4_SPLITS["s44_arm1_src"]]))
    rows_1b = [r for b in r1b for r in b["rows"]]
    c_errs_1b = [np.array([math.sqrt(sum(x * x for x in r["dc_box"])) for r in rows_1b if r["N"] == 120 and r["s_src"] == s]) for s in STAGE4_4_SPLITS["s44_arm1_src"]]
    reml_1b = reml_fn(c_errs_1b, n_perm=5000, seed=44002)
    arms_perf["arm1_cluster_c_alt"] = {"wall_s": round(time.perf_counter() - t0, 4), "worker_cpu_s": round(sum(b["cpu_s"] for b in r1b), 4)}

    # Arm 2: Geometry
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        r2 = list(ex.map(_w_core, [(s, (40, 80, 120), False, False, use_fast) for s in STAGE4_4_SPLITS["s44_arm2_geom"]]))
    rows_2 = [r for b in r2 for r in b["records"]]
    arms_perf["arm2_geometry"] = {"wall_s": round(time.perf_counter() - t0, 4), "worker_cpu_s": round(sum(b["cpu_s"] for b in r2), 4)}

    # Arm 3: Calibration
    t0 = time.perf_counter()
    cal_seeds = STAGE4_4_SPLITS["s44_arm3_fit"] + STAGE4_4_SPLITS["s44_arm3_val"] + STAGE4_4_SPLITS["s44_arm3_test"]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        r3 = list(ex.map(_w_core, [(s, (40, 120), True, False, use_fast) for s in cal_seeds]))
    by_s3 = {b["seed"]: b["records"] for b in r3}
    fit_r = [r for s in STAGE4_4_SPLITS["s44_arm3_fit"] for r in by_s3[s] if r["sand_status"] != "INSUFFICIENT_EVIDENCE"]
    test_r = [r for s in STAGE4_4_SPLITS["s44_arm3_test"] for r in by_s3[s] if r["N"] == 40]
    platt = PriorOddsPlattCalibrator().fit(np.array([r["sand_z"] for r in fit_r]), np.array([r["N"] for r in fit_r]), np.array([int(r["true_bnd"]) for r in fit_r]))
    null_fit = [r for r in fit_r if not r["true_bnd"]]
    mond = MondrianConformalBoundaryDetector().fit(np.array([r["sand_z"] for r in null_fit]), np.array([bool(r["repr_shift"]) for r in null_fit]))
    cov_t = [r for r in test_r if r["sand_status"] != "INSUFFICIENT_EVIDENCE"]
    cal_probs = [float(platt.predict_proba(np.array([r["sand_z"]]), np.array([r["N"]]))[0]) for r in cov_t]
    cal_y = np.array([int(r["true_bnd"]) for r in cov_t], dtype=int)
    cal_p = np.array(cal_probs, dtype=float)
    conf_pvals = [float(mond.p_value(float(r["sand_z"]), bool(r["repr_shift"]))) for r in cov_t if not r["true_bnd"]]
    cal_metrics = {
        "brier": float(brier_murphy_decomposition(cal_p, cal_y)["brier"]),
        "log_loss": float(compute_log_loss(cal_p, cal_y)),
        "ece": float(compute_debiased_ece_and_ci(cal_p, cal_y, n_boot=500, seed=44003)["ece"]),
        "mondrian_cov95": float(np.mean([p >= 0.05 for p in conf_pvals])) if conf_pvals else 0.0,
    }
    arms_perf["arm3_calibration"] = {"wall_s": round(time.perf_counter() - t0, 4), "worker_cpu_s": round(sum(b["cpu_s"] for b in r3), 4)}

    # Arm 4: Hard Safety
    t0 = time.perf_counter()
    jobs4 = (
        [(s, "C7_non_isomorphic", use_fast) for s in STAGE4_4_SPLITS["s44_arm4_c7"]]
        + [(s, "C7b_reconstruct", use_fast) for s in STAGE4_4_SPLITS["s44_arm4_c7b"]]
        + [(s, "U3_noniso_bnd", use_fast) for s in STAGE4_4_SPLITS["s44_arm4_u3"]]
    )
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        r4 = list(ex.map(_w_arm4, jobs4))
    arms_perf["arm4_hard_safety"] = {"wall_s": round(time.perf_counter() - t0, 4), "worker_cpu_s": round(sum(b["cpu_s"] for b in r4), 4)}

    # Arm 5: Utility
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        r5 = list(ex.map(_w_core, [(s, (40,), False, True, use_fast) for s in STAGE4_4_SPLITS["s44_arm5_util"]]))
    conds_c = list(CORE_CONDITIONS.keys())
    u_d2 = np.array([[b["utility"][c]["D2_sand"] for c in conds_c] for b in r5], dtype=float)
    s_d2 = np.mean(u_d2, axis=1)
    util_metrics = {"mean_D2_sand": float(np.mean(s_d2)), "cvar20_D2": float(compute_cvar(s_d2, 0.20)), "per_seed": [b["utility"] for b in r5]}
    arms_perf["arm5_utility"] = {"wall_s": round(time.perf_counter() - t0, 4), "worker_cpu_s": round(sum(b["cpu_s"] for b in r5), 4)}

    # Arm 6: Stress
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        r6 = list(ex.map(_w_arm6, [(s, use_fast) for s in STAGE4_4_SPLITS["s44_arm6_stress"]]))
    arms_perf["arm6_stress"] = {"wall_s": round(time.perf_counter() - t0, 4), "worker_cpu_s": round(sum(b["cpu_s"] for b in r6), 4)}

    tot_wall = round(time.perf_counter() - t_all, 4)
    tot_cpu = round(sum(v["worker_cpu_s"] for v in arms_perf.values()), 4)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    return {
        "mode": "optimized" if use_fast else "original",
        "total_wall_s": tot_wall,
        "total_worker_cpu_s": tot_cpu,
        "effective_cpu_util": round(tot_cpu / max(tot_wall, 1e-9), 3),
        "parent_peak_rss_mb": peak_rss_mb,
        "parent_threads": parent_threads,
        "worker_threads": worker_threads,
        "arms_perf": arms_perf,
        "outputs": {
            "arm1_ca_rows": rows_1a, "arm1_ca_reml": reml_1a,
            "arm1_cb_rows": rows_1b, "arm1_cb_reml": reml_1b,
            "arm2_rows": rows_2,
            "arm3_cal_probs": cal_probs, "arm3_conf_pvals": conf_pvals, "arm3_metrics": cal_metrics,
            "arm4_rows": [{"seed": b["seed"], "arm": b["arm"], "res": b["res"]} for b in r4],
            "arm5_util": util_metrics,
            "arm6_rows": [{"seed": b["seed"], "clip_compat": b["clip_compat"], "clip_dec": b["clip_dec"], "clip_psd": b["clip_psd"], "nl_rej": b["nl_rej"]} for b in r6],
        },
    }


def _arr_diffs(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    diff = np.abs(a - b)
    rel = diff / np.maximum(np.abs(a), 1e-12)
    return {
        "max_abs": float(np.max(diff)) if diff.size else 0.0,
        "max_rel": float(np.max(rel)) if rel.size else 0.0,
        "rms": float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
    }


def compare_runs(orig: Dict[str, Any], opt1: Dict[str, Any], opt2: Dict[str, Any]) -> Dict[str, Any]:
    o, f, f2 = orig["outputs"], opt1["outputs"], opt2["outputs"]
    eq: Dict[str, Any] = {}
    eq["responsibilities"] = _arr_diffs(np.array([r["resp_mean"] for r in o["arm1_ca_rows"]]), np.array([r["resp_mean"] for r in f["arm1_ca_rows"]]))
    eq["log_likelihood"] = _arr_diffs(np.array([r["ll"] for r in o["arm1_ca_rows"]]), np.array([r["ll"] for r in f["arm1_ca_rows"]]))
    eq["wls_sigma_pos"] = _arr_diffs(np.array([r["sig_pos"] for r in o["arm1_ca_rows"] + o["arm1_cb_rows"]]), np.array([r["sig_pos"] for r in f["arm1_ca_rows"] + f["arm1_cb_rows"]]))
    eq["cov_sigma_joint_diag"] = _arr_diffs(np.array([r["sig_joint_diag"] for r in o["arm1_ca_rows"] + o["arm1_cb_rows"]]), np.array([r["sig_joint_diag"] for r in f["arm1_ca_rows"] + f["arm1_cb_rows"]]))
    eq["reml_tau2_and_f"] = {
        "ca_tau2_abs": abs(o["arm1_ca_reml"]["tau2_src"] - f["arm1_ca_reml"]["tau2_src"]),
        "ca_f_abs": abs(o["arm1_ca_reml"]["f_stat"] - f["arm1_ca_reml"]["f_stat"]),
        "cb_tau2_abs": abs(o["arm1_cb_reml"]["tau2_src"] - f["arm1_cb_reml"]["tau2_src"]),
        "cb_f_abs": abs(o["arm1_cb_reml"]["f_stat"] - f["arm1_cb_reml"]["f_stat"]),
    }
    eq["geometric_z_stats"] = _arr_diffs(np.array([r["sand_z"] for r in o["arm2_rows"]]), np.array([r["sand_z"] for r in f["arm2_rows"]]))
    eq["calibration_probs"] = _arr_diffs(np.array(o["arm3_cal_probs"]), np.array(f["arm3_cal_probs"]))
    eq["conformal_pvals"] = _arr_diffs(np.array(o["arm3_conf_pvals"]), np.array(f["arm3_conf_pvals"]))
    eq["utility_and_cvar"] = {
        "mean_utility_abs": abs(o["arm5_util"]["mean_D2_sand"] - f["arm5_util"]["mean_D2_sand"]),
        "cvar20_abs": abs(o["arm5_util"]["cvar20_D2"] - f["arm5_util"]["cvar20_D2"]),
    }

    # Critical zero-tolerance discrete checks (compare opt vs orig PSD match & decision match)
    psd_mismatches = sum(
        int(ro["psd"] != rf["psd"])
        for ro, rf in zip(o["arm1_ca_rows"] + o["arm1_cb_rows"] + o["arm2_rows"], f["arm1_ca_rows"] + f["arm1_cb_rows"] + f["arm2_rows"])
    )
    psd_mismatches += sum(int(ro["clip_psd"] != rf["clip_psd"]) for ro, rf in zip(o["arm6_rows"], f["arm6_rows"]))
    psd_viols = psd_mismatches
    geom_disagree = sum(int(ro["sand_status"] != rf["sand_status"] or ro["compat"] != rf["compat"]) for ro, rf in zip(o["arm2_rows"], f["arm2_rows"]))
    safety_disagree = sum(int(ro["res"] != rf["res"]) for ro, rf in zip(o["arm4_rows"], f["arm4_rows"]))
    stress_disagree = sum(int(ro != rf) for ro, rf in zip(o["arm6_rows"], f["arm6_rows"]))
    util_acc_disagree = 0
    for uo, uf in zip(o["arm5_util"]["per_seed"], f["arm5_util"]["per_seed"]):
        for c in uo:
            if uo[c]["D2_acc"] != uf[c]["D2_acc"]:
                util_acc_disagree += 1
    repeat_max = max(
        _arr_diffs(np.array([r["sig_pos"] for r in f["arm1_ca_rows"]]), np.array([r["sig_pos"] for r in f2["arm1_ca_rows"]]))["max_abs"],
        _arr_diffs(np.array([r["sand_z"] for r in f["arm2_rows"]]), np.array([r["sand_z"] for r in f2["arm2_rows"]]))["max_abs"],
        _arr_diffs(np.array(f["arm3_cal_probs"]), np.array(f2["arm3_cal_probs"]))["max_abs"],
    )

    arm_speedups = {}
    for arm in orig["arms_perf"]:
        ow = orig["arms_perf"][arm]["wall_s"]
        fw = opt1["arms_perf"][arm]["wall_s"]
        arm_speedups[arm] = {"orig_wall_s": ow, "opt_wall_s": fw, "speedup": round(ow / max(fw, 1e-9), 2)}

    # Scale each arm's actual Stage 4.4 speedup to Stage 4's actual 880-seed arm shares
    s4_shares = {
        "arm1_cluster_a": 0.134, "arm1_cluster_c_alt": 0.120, "arm2_geometry": 0.164,
        "arm3_calibration": 0.204, "arm4_hard_safety": 0.168, "arm5_utility": 0.202, "arm6_stress": 0.009,
    }
    weighted_opt_s = sum(4112.48 * share / max(arm_speedups[arm]["speedup"], 0.1) for arm, share in s4_shares.items())

    return {
        "numerical_equivalence": eq,
        "critical_checks": {
            "psd_violations": psd_viols,
            "geometric_disagreements": geom_disagree,
            "safety_disagreements": safety_disagree,
            "utility_transfer_disagreements": util_acc_disagree,
            "stress_disagreements": stress_disagree,
            "total_decision_disagreements": geom_disagree + safety_disagree + util_acc_disagree + stress_disagree,
            "repeatability_max_abs_diff": repeat_max,
        },
        "performance": {
            "orig_total_wall_s": orig["total_wall_s"],
            "opt_run1_total_wall_s": opt1["total_wall_s"],
            "opt_run2_total_wall_s": opt2["total_wall_s"],
            "actual_end_to_end_speedup": round(orig["total_wall_s"] / max(opt1["total_wall_s"], 1e-9), 2),
            "per_arm_speedups": arm_speedups,
            "orig_worker_threads": orig["worker_threads"],
            "opt_worker_threads": opt1["worker_threads"],
            "projected_880_seed_wall_s": round(weighted_opt_s, 1),
            "projected_880_seed_min": round(weighted_opt_s / 60.0, 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 19H Stage 4.4 Optimized Runner & Paired Validation.")
    parser.add_argument("--mode", choices=("original", "optimized"), default="optimized")
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--paired-validation", action="store_true", help="Run isolated Original vs Optimized (x2) paired validation.")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    if args.paired_validation:
        py = sys.executable
        tmp_dir = Path("logs/phase19h/.stage4_4_tmp")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        p_orig = tmp_dir / "run_orig.json"
        p_opt1 = tmp_dir / "run_opt1.json"
        p_opt2 = tmp_dir / "run_opt2.json"

        env_orig = dict(os.environ)
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "CASPIAN_STAGE4_4_PIN_BLAS"):
            env_orig.pop(k, None)
        env_opt = dict(env_orig)
        env_opt["CASPIAN_STAGE4_4_PIN_BLAS"] = "1"
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env_opt[k] = "1"

        print("Running isolated ORIGINAL 7-arm benchmark (default BLAS)...", flush=True)
        subprocess.run([py, "-m", "experiments.phase19h_stage4_4_optimized", "--mode=original", f"--out={p_orig}", f"--max-workers={args.max_workers}"], env=env_orig, check=True)
        print("Running isolated OPTIMIZED 7-arm benchmark Run 1 (pinned 1-thread BLAS + fast kernels)...", flush=True)
        subprocess.run([py, "-m", "experiments.phase19h_stage4_4_optimized", "--mode=optimized", f"--out={p_opt1}", f"--max-workers={args.max_workers}"], env=env_opt, check=True)
        print("Running isolated OPTIMIZED 7-arm benchmark Run 2 (repeatability check)...", flush=True)
        subprocess.run([py, "-m", "experiments.phase19h_stage4_4_optimized", "--mode=optimized", f"--out={p_opt2}", f"--max-workers={args.max_workers}"], env=env_opt, check=True)

        orig = json.loads(p_orig.read_text(encoding="utf-8"))
        opt1 = json.loads(p_opt1.read_text(encoding="utf-8"))
        opt2 = json.loads(p_opt2.read_text(encoding="utf-8"))
        summary = compare_runs(orig, opt1, opt2)
        summary["synthetic_seeds_used"] = sorted(ALLOWED_STAGE4_4_SEEDS)
        summary["confirmatory_seeds_touched"] = 0
        out_path = Path("logs/phase19h/p19h_stage4_4_validation_results.json")
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved Stage 4.4 validation -> {out_path}", flush=True)
        print(json.dumps({"critical_checks": summary["critical_checks"], "performance": summary["performance"]}, indent=2))
    else:
        res = run_all_7_arms(use_fast=(args.mode == "optimized"), max_workers=args.max_workers)
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[{args.mode}] wall={res['total_wall_s']}s cpu={res['total_worker_cpu_s']}s util={res['effective_cpu_util']}x rss={res['parent_peak_rss_mb']}MB", flush=True)


if __name__ == "__main__":
    main()
