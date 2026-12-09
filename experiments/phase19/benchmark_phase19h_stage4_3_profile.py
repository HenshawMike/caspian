"""Phase 19H Stage 4.3 — Runtime Forensic Profiler (cProfile, pstats, tracemalloc).

Strictly uses fresh non-confirmatory synthetic seeds (19901..19920).
Never modifies or re-executes the 880 locked Stage 4 confirmatory seeds (10001..11350).
"""
import cProfile
from concurrent.futures import ProcessPoolExecutor
import io
import json
import os
from pathlib import Path
import pstats
import subprocess
import sys
import time
import tracemalloc
from typing import Any, Dict, List

from experiments.phase19h_stage4_confirmatory import (
    _worker_arm1_nested,
    _worker_arm4_safety,
    _worker_arm6_stress,
    _worker_core_seed,
)

SYNTH_SEEDS = list(range(19901, 19921))


def profile_callable(fn, arg, label: str, do_tracemalloc: bool = False) -> Dict[str, Any]:
    # 1. Clean uninstrumented wall-clock & CPU measurement (zero profiler distortion)
    t0_wall = time.perf_counter()
    t0_cpu = time.process_time()
    _ = fn(arg)
    wall = time.perf_counter() - t0_wall
    cpu = time.process_time() - t0_cpu

    # 2. Separate cProfile pass (no tracemalloc interference)
    pr = cProfile.Profile()
    pr.enable()
    _ = fn(arg)
    pr.disable()

    peak_mb = None
    if do_tracemalloc:
        tracemalloc.start()
        _ = fn(arg)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = round(peak / (1024 * 1024), 3)

    ps = pstats.Stats(pr)
    tot_prof = max(sum(v[2] for v in ps.stats.values()), 1e-9)
    top_cum = []
    for (fname, lineno, func), (cc, nc, tt, ct, _) in sorted(ps.stats.items(), key=lambda kv: kv[1][3], reverse=True)[:15]:
        top_cum.append({
            "func": f"{Path(fname).name}:{lineno}:{func}",
            "ncalls": nc, "tottime": round(tt, 4), "cumtime": round(ct, 4),
            "pct_prof": round(100.0 * ct / tot_prof, 1),
        })
    top_self = []
    for (fname, lineno, func), (cc, nc, tt, ct, _) in sorted(ps.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:15]:
        top_self.append({
            "func": f"{Path(fname).name}:{lineno}:{func}",
            "ncalls": nc, "tottime": round(tt, 4), "cumtime": round(ct, 4),
            "pct_prof": round(100.0 * tt / tot_prof, 1),
        })
    print(f"  [{label}] wall={wall:.2f}s cpu={cpu:.2f}s util={cpu/max(wall,1e-9):.2f} peak_mb={peak_mb}", flush=True)
    return {
        "wall_s": round(wall, 4),
        "cpu_s": round(cpu, 4),
        "cpu_util_ratio": round(cpu / max(wall, 1e-9), 3),
        "peak_mem_mb": peak_mb,
        "top_cumtime": top_cum,
        "top_selftime": top_self,
    }


def _parallel_micro_bench(n_jobs: int = 8, workers: int = 4) -> float:
    jobs = [(19901 + i, "C7_non_isomorphic") for i in range(n_jobs)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_worker_arm4_safety, jobs))
    return time.perf_counter() - t0


def measure_blas_thread_effect() -> Dict[str, Any]:
    """Compare default BLAS threads vs pinned OPENBLAS/OMP=1 under 4-worker ProcessPool."""
    py = sys.executable
    code = (
        "import time; from concurrent.futures import ProcessPoolExecutor; "
        "from experiments.phase19h_stage4_confirmatory import _worker_arm4_safety; "
        "t0=time.perf_counter(); "
        "exec_res=list(ProcessPoolExecutor(max_workers=4).map(_worker_arm4_safety, [(19901+i,'C7_non_isomorphic') for i in range(4)])); "
        "print(f'{time.perf_counter()-t0:.4f}')"
    )
    env_def = dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env_def.pop(k, None)
    r_def = subprocess.run([py, "-c", code], env=env_def, capture_output=True, text=True, check=True)
    t_def = float(r_def.stdout.strip().splitlines()[-1])

    env_pin = dict(env_def)
    env_pin["OPENBLAS_NUM_THREADS"] = "1"
    env_pin["OMP_NUM_THREADS"] = "1"
    env_pin["MKL_NUM_THREADS"] = "1"
    env_pin["NUMEXPR_NUM_THREADS"] = "1"
    r_pin = subprocess.run([py, "-c", code], env=env_pin, capture_output=True, text=True, check=True)
    t_pin = float(r_pin.stdout.strip().splitlines()[-1])
    return {
        "default_blas_4workers_wall_s": round(t_def, 4),
        "pinned_1thread_4workers_wall_s": round(t_pin, 4),
        "speedup_ratio": round(t_def / max(t_pin, 1e-9), 3),
    }


def main() -> None:
    print("Profiling each Stage 4 arm on fresh synthetic seeds 19901..19920...")
    p_arm1_ca = profile_callable(_worker_arm1_nested, (19901, list(range(19902, 19912)), "Cluster_A"), "arm1_cluster_a", do_tracemalloc=True)
    p_arm1_gen = profile_callable(_worker_arm1_nested, (19901, list(range(19902, 19912)), "Cluster_C_alt"), "arm1_cluster_c_alt")
    p_arm2 = profile_callable(_worker_core_seed, (19901, (40, 80, 120), False, False), "arm2_geometry", do_tracemalloc=True)
    p_arm3 = profile_callable(_worker_core_seed, (19901, (40, 120), True, False), "arm3_calibration")
    p_arm4 = profile_callable(_worker_arm4_safety, (19901, "C7_non_isomorphic"), "arm4_hard_safety", do_tracemalloc=True)
    p_arm5 = profile_callable(_worker_core_seed, (19901, (40,), False, True), "arm5_utility", do_tracemalloc=True)
    p_arm6 = profile_callable(_worker_arm6_stress, 19901, "arm6_stress")

    # Project 880-seed full Stage 4 workload at 4 workers (single-seed wall * n_jobs / 4)
    job_counts = {
        "arm1_cluster_a": (30, p_arm1_ca["wall_s"]),
        "arm1_cluster_c_alt": (30, p_arm1_gen["wall_s"]),
        "arm2_geometry": (100, p_arm2["wall_s"]),
        "arm3_calibration": (140, p_arm3["wall_s"]),
        "arm4_hard_safety": (450, p_arm4["wall_s"]),
        "arm5_utility": (60, p_arm5["wall_s"]),
        "arm6_stress": (50, p_arm6["wall_s"]),
    }
    proj = {}
    tot_1w = 0.0
    for k, (n_j, w_s) in job_counts.items():
        seq_s = n_j * w_s
        tot_1w += seq_s
        proj[k] = {"n_jobs": n_j, "per_job_wall_s": round(w_s, 3), "projected_1w_s": round(seq_s, 1), "projected_4w_ideal_s": round(seq_s / 4.0, 1)}

    blas_cmp = measure_blas_thread_effect()

    out = {
        "synthetic_seeds_used": SYNTH_SEEDS,
        "confirmatory_seeds_touched": 0,
        "cpu_count": os.cpu_count(),
        "observed_stage4_total_wall_s": 4112.48,
        "projected_total_1w_s": round(tot_1w, 1),
        "projected_total_4w_ideal_s": round(tot_1w / 4.0, 1),
        "arm_projections": proj,
        "blas_thread_contention_test": blas_cmp,
        "profiles": {
            "arm1_cluster_a": p_arm1_ca,
            "arm1_cluster_c_alt": p_arm1_gen,
            "arm2_geometry": p_arm2,
            "arm3_calibration": p_arm3,
            "arm4_hard_safety": p_arm4,
            "arm5_utility": p_arm5,
            "arm6_stress": p_arm6,
        },
    }
    out_path = Path("logs/phase19h/p19h_stage4_3_profile_results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved profile -> {out_path}")
    print(json.dumps({"arm_projections": proj, "projected_4w_ideal_s": out["projected_total_4w_ideal_s"], "blas_thread_contention_test": blas_cmp}, indent=2))


if __name__ == "__main__":
    main()
