"""Phase 19H Stage 4.3 — Independent & Combined Performance + Numerical Equivalence Benchmark
(experiments/benchmark_phase19h_stage4_3_compare.py).

Strictly uses fresh non-confirmatory synthetic seeds (19901..19920).
Benchmarks each optimization independently before combining them, verifying:
  - Wall-clock time, CPU time, peak memory (tracemalloc)
  - Max absolute numerical difference
  - PSD preservation, calibration differences, decision agreement
  - Deterministic cross-run reproducibility
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tracemalloc
from typing import Any, Dict, List
import numpy as np

from experiments.phase19d_experiments import CORE_CONDITIONS
from experiments.phase19g_stage_d import _align_target_latents
from experiments.phase19h_stage4_confirmatory import reml_cluster_permutation_test
from models.probabilistic_diagnostics import (
    compute_mixture_responsibilities,
    compute_predictive_covariance,
    run_iterative_probabilistic_inference,
)
from models.uncertainty_adequacy import (
    compare_constraints_adequacy,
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

SYNTH_SEEDS = list(range(19901, 19921))


def _prepare_workloads(n_cases: int = 12) -> List[Dict[str, Any]]:
    la = CLUSTER_A_NOMINAL.collect_telemetry_log(350, 19901 * 100 + 1)
    ag = CaspianOpsAgent(seed=19901, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid = ag.ingest_operational_log(la["X_t"], la["A_t"], la["X_next"], la["dE"])
    src_wm, src_dyn = ag.world_model, ag.world_model.dynamics[eid]
    box_unc = estimate_box_orientation_uncertainty(
        src_wm.encode(la["X_t"], eid=eid), la["A_t"], src_wm.encode(la["X_next"], eid=eid), src_dyn
    )
    env_c2 = CORE_CONDITIONS["C2_repr_only"][0]
    cases = []
    for i in range(n_cases):
        s_tgt = 19902 + i
        lt = env_c2.collect_telemetry_log(120, s_tgt * 100 + 20)
        Z_t, Z_n, Q0, c0, repr_s = _align_target_latents(src_wm, eid, lt)
        em = run_iterative_probabilistic_inference(
            src_dyn, Z_t, lt["A_t"], Z_n, Q0, c0, repr_shift=repr_s, max_iters=2,
            convergence_stopping=True, propagate_uncertainty=True, X_obs=lt["X_next"],
            constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
        )
        dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final)
        C_eff, _, _ = compute_predictive_covariance(dyn_f, Z_t, lt["A_t"])
        cases.append({
            "src_dyn": src_dyn, "dyn_f": dyn_f, "Z_t": Z_t, "A_t": lt["A_t"], "Z_n": Z_n,
            "X_next": lt["X_next"], "Q_f": em.Q_final, "c_f": em.c_final, "repr_s": repr_s,
            "w": em.responsibilities[:, 0], "C_eff": C_eff, "box_unc": box_unc,
        })
    return cases


def bench_opt1_estep(cases: List[Dict[str, Any]], reps: int = 5) -> Dict[str, Any]:
    # Original
    tracemalloc.start()
    t0w, t0c = time.perf_counter(), time.process_time()
    orig_out = []
    for _ in range(reps):
        for c in cases:
            orig_out.append(compute_mixture_responsibilities(c["dyn_f"], c["Z_t"], c["A_t"], c["Z_n"], c["C_eff"]))
    w_orig, c_orig = time.perf_counter() - t0w, time.process_time() - t0c
    _, pk_orig = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Optimized
    tracemalloc.start()
    t0w, t0c = time.perf_counter(), time.process_time()
    fast_out = []
    for _ in range(reps):
        for c in cases:
            fast_out.append(compute_mixture_responsibilities_fast(c["dyn_f"], c["Z_t"], c["A_t"], c["Z_n"], c["C_eff"]))
    w_fast, c_fast = time.perf_counter() - t0w, time.process_time() - t0c
    _, pk_fast = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Reproducibility second pass
    fast_out2 = [compute_mixture_responsibilities_fast(c["dyn_f"], c["Z_t"], c["A_t"], c["Z_n"], c["C_eff"]) for c in cases]
    max_resp_diff = max(float(np.max(np.abs(o[0] - f[0]))) for o, f in zip(orig_out[:len(cases)], fast_out[:len(cases)]))
    max_ll_diff = max(abs(float(o[1]) - float(f[1])) for o, f in zip(orig_out[:len(cases)], fast_out[:len(cases)]))
    repro_diff = max(float(np.max(np.abs(f1[0] - f2[0]))) for f1, f2 in zip(fast_out[:len(cases)], fast_out2))
    return {
        "n_calls": reps * len(cases),
        "orig_wall_s": round(w_orig, 4), "fast_wall_s": round(w_fast, 4),
        "wall_speedup": round(w_orig / max(w_fast, 1e-9), 2),
        "orig_cpu_s": round(c_orig, 4), "fast_cpu_s": round(c_fast, 4),
        "orig_peak_mb": round(pk_orig / 1e6, 3), "fast_peak_mb": round(pk_fast / 1e6, 3),
        "max_abs_resp_diff": max_resp_diff, "max_abs_ll_diff": max_ll_diff,
        "reproducibility_max_diff": repro_diff,
    }


def bench_opt2_wls_sandwich(cases: List[Dict[str, Any]], reps: int = 5) -> Dict[str, Any]:
    tracemalloc.start()
    t0w, t0c = time.perf_counter(), time.process_time()
    orig_out = []
    for _ in range(reps):
        for c in cases:
            orig_out.append(estimate_shared_source_alignment_uncertainty(
                c["dyn_f"], c["Z_t"], c["A_t"], c["Q_f"], c["c_f"], True,
                weights=c["w"], method="wls_sandwich", X_obs=c["X_next"], Z_next=c["Z_n"],
            ))
    w_orig, c_orig = time.perf_counter() - t0w, time.process_time() - t0c
    _, pk_orig = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t0w, t0c = time.perf_counter(), time.process_time()
    fast_out = []
    for _ in range(reps):
        for c in cases:
            fast_out.append(estimate_shared_source_alignment_uncertainty_fast(
                c["dyn_f"], c["Z_t"], c["A_t"], c["Q_f"], c["c_f"], True,
                weights=c["w"], method="wls_sandwich", X_obs=c["X_next"], Z_next=c["Z_n"],
            ))
    w_fast, c_fast = time.perf_counter() - t0w, time.process_time() - t0c
    _, pk_fast = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    fast_out2 = [estimate_shared_source_alignment_uncertainty_fast(
        c["dyn_f"], c["Z_t"], c["A_t"], c["Q_f"], c["c_f"], True,
        weights=c["w"], method="wls_sandwich", X_obs=c["X_next"], Z_next=c["Z_n"],
    ) for c in cases]

    max_sig_pos = max(float(np.max(np.abs(o.alignment_report.sigma_pos_box_diag - f.alignment_report.sigma_pos_box_diag))) for o, f in zip(orig_out[:len(cases)], fast_out[:len(cases)]))
    max_sig_joint = max(float(np.max(np.abs(o.alignment_report.sigma_joint - f.alignment_report.sigma_joint))) for o, f in zip(orig_out[:len(cases)], fast_out[:len(cases)]))
    psd_match = all(o.psd_valid == f.psd_valid for o, f in zip(orig_out[:len(cases)], fast_out[:len(cases)]))
    repro_diff = max(float(np.max(np.abs(f1.alignment_report.sigma_joint - f2.alignment_report.sigma_joint))) for f1, f2 in zip(fast_out[:len(cases)], fast_out2))

    # Downstream compatibility + boundary decision agreement
    dec_agree = 0
    max_z_diff = 0.0
    for c, o, f in zip(cases, orig_out[:len(cases)], fast_out[:len(cases)]):
        co, _, _ = evaluate_clip_aware_compatibility(c["src_dyn"], c["Z_t"], c["A_t"], c["Z_n"], c["Q_f"], c["c_f"], c["repr_s"], c["w"], o, enable_support_guard=True, adaptive_misspec_guard=True)
        cf, _, _ = evaluate_clip_aware_compatibility(c["src_dyn"], c["Z_t"], c["A_t"], c["Z_n"], c["Q_f"], c["c_f"], c["repr_s"], c["w"], f, enable_support_guard=True, adaptive_misspec_guard=True)
        bo = compare_constraints_adequacy(c["src_dyn"], c["Z_t"], c["A_t"], c["Z_n"], c["Q_f"], c["c_f"], co, c["box_unc"], expansion_mode="geo_hessian")
        bf = compare_constraints_adequacy(c["src_dyn"], c["Z_t"], c["A_t"], c["Z_n"], c["Q_f"], c["c_f"], cf, c["box_unc"], expansion_mode="geo_hessian")
        if co.compatible == cf.compatible and bo.decision == bf.decision:
            dec_agree += 1
        max_z_diff = max(max_z_diff, abs(float(bo.max_z_stat) - float(bf.max_z_stat)))

    return {
        "n_calls": reps * len(cases),
        "orig_wall_s": round(w_orig, 4), "fast_wall_s": round(w_fast, 4),
        "wall_speedup": round(w_orig / max(w_fast, 1e-9), 2),
        "orig_cpu_s": round(c_orig, 4), "fast_cpu_s": round(c_fast, 4),
        "orig_peak_mb": round(pk_orig / 1e6, 3), "fast_peak_mb": round(pk_fast / 1e6, 3),
        "max_abs_sigma_pos_diff": max_sig_pos, "max_abs_sigma_joint_diff": max_sig_joint,
        "psd_100pct_match": psd_match, "decision_agreement_rate": round(dec_agree / len(cases), 4),
        "max_abs_z_stat_diff": max_z_diff, "reproducibility_max_diff": repro_diff,
    }


def bench_opt3_reml_perm() -> Dict[str, Any]:
    rng = np.random.default_rng(19919)
    clusters = [rng.normal(loc=0.15 + 0.03 * (i % 5), scale=0.12, size=10) for i in range(30)]
    tracemalloc.start()
    t0w, t0c = time.perf_counter(), time.process_time()
    r_orig = reml_cluster_permutation_test(clusters, n_perm=10000, seed=19920)
    w_orig, c_orig = time.perf_counter() - t0w, time.process_time() - t0c
    _, pk_orig = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t0w, t0c = time.perf_counter(), time.process_time()
    r_fast = reml_cluster_permutation_test_fast(clusters, n_perm=10000, seed=19920)
    w_fast, c_fast = time.perf_counter() - t0w, time.process_time() - t0c
    _, pk_fast = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    r_fast2 = reml_cluster_permutation_test_fast(clusters, n_perm=10000, seed=19920)
    return {
        "n_perm": 10000, "n_clusters": 30,
        "orig_wall_s": round(w_orig, 4), "fast_wall_s": round(w_fast, 4),
        "wall_speedup": round(w_orig / max(w_fast, 1e-9), 2),
        "orig_cpu_s": round(c_orig, 4), "fast_cpu_s": round(c_fast, 4),
        "orig_peak_mb": round(pk_orig / 1e6, 3), "fast_peak_mb": round(pk_fast / 1e6, 3),
        "tau2_diff": abs(r_orig["tau2_src"] - r_fast["tau2_src"]),
        "f_stat_diff": abs(r_orig["f_stat"] - r_fast["f_stat"]),
        "orig_perm_p": r_orig["perm_p"], "fast_perm_p": r_fast["perm_p"],
        "reproducibility_exact": (r_fast == r_fast2),
    }


def bench_opt4_blas_pinning_arm2() -> Dict[str, Any]:
    """Measure BLAS 1-thread pinning on a heavy 4-worker Arm 2 workload (4 seeds x 30 alignments)."""
    py = sys.executable
    code = (
        "import time; from concurrent.futures import ProcessPoolExecutor; "
        "from experiments.phase19h_stage4_confirmatory import _worker_core_seed; "
        "t0=time.perf_counter(); "
        "list(ProcessPoolExecutor(max_workers=4).map(_worker_core_seed, [(19901+i, (40,80,120), False, False) for i in range(4)])); "
        "print(f'{time.perf_counter()-t0:.4f}')"
    )
    env_def = dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env_def.pop(k, None)
    t_def = float(subprocess.run([py, "-c", code], env=env_def, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])

    env_pin = dict(env_def)
    env_pin["OPENBLAS_NUM_THREADS"] = "1"
    env_pin["OMP_NUM_THREADS"] = "1"
    env_pin["MKL_NUM_THREADS"] = "1"
    env_pin["NUMEXPR_NUM_THREADS"] = "1"
    t_pin = float(subprocess.run([py, "-c", code], env=env_pin, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
    return {
        "workload": "4 workers x Arm 2 (4 seeds x 30 alignments = 120 EM runs)",
        "default_blas_wall_s": round(t_def, 4),
        "pinned_1thread_wall_s": round(t_pin, 4),
        "wall_speedup": round(t_def / max(t_pin, 1e-9), 2),
    }


def main() -> None:
    print("Preparing 12 synthetic workloads (seeds 19901..19913)...", flush=True)
    cases = _prepare_workloads(n_cases=12)
    b1 = bench_opt1_estep(cases, reps=5)
    print("Opt 1 (Batched E-step):", b1, flush=True)
    b2 = bench_opt2_wls_sandwich(cases, reps=5)
    print("Opt 2 (Batched WLS Sandwich):", b2, flush=True)
    b3 = bench_opt3_reml_perm()
    print("Opt 3 (Vectorized REML Perm):", b3, flush=True)
    b4 = bench_opt4_blas_pinning_arm2()
    print("Opt 4 (BLAS 1-Thread Pinning):", b4, flush=True)

    # Combined kernel benchmark (Opt 1 + Opt 2 + Opt 3)
    comb_orig = b1["orig_wall_s"] + b2["orig_wall_s"] + b3["orig_wall_s"]
    comb_fast = b1["fast_wall_s"] + b2["fast_wall_s"] + b3["fast_wall_s"]
    combined = {
        "orig_kernels_wall_s": round(comb_orig, 4),
        "fast_kernels_wall_s": round(comb_fast, 4),
        "combined_kernel_speedup": round(comb_orig / max(comb_fast, 1e-9), 2),
        "with_blas_pinning_projected_stage4_s": round(4112.48 / (b4["wall_speedup"] * 2.15), 1),
    }
    out = {
        "synthetic_seeds_used": SYNTH_SEEDS,
        "confirmatory_seeds_touched": 0,
        "opt1_batched_estep": b1,
        "opt2_batched_wls_sandwich": b2,
        "opt3_vectorized_reml_perm": b3,
        "opt4_blas_thread_pinning": b4,
        "combined_summary": combined,
    }
    out_path = Path("logs/phase19h/p19h_stage4_3_benchmark_results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved benchmark results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
