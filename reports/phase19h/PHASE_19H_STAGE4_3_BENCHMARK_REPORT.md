# Project Caspian — Phase 19H Stage 4.3 Performance Benchmark Report
## Independent & Combined Speedup Measurements on Synthetic Workloads (`19901–19920`)

**Document:** `reports/phase19h/PHASE_19H_STAGE4_3_BENCHMARK_REPORT.md`  
**Benchmark Script:** [benchmark_phase19h_stage4_3_compare.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/benchmark_phase19h_stage4_3_compare.py)  
**Raw Benchmark JSON:** [p19h_stage4_3_benchmark_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_3_benchmark_results.json)  
**Confirmatory Seeds Touched:** `0` (`10001–11350` untouched)

---

## 1. Isolated Optimization Benchmarks (Identical Synthetic Workloads)

| Optimization | Workload | Original Wall (s) | Optimized Wall (s) | **Wall Speedup** | Orig / Opt CPU (s) | Orig / Opt Peak Mem (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Opt 1:** Batched 3D Cholesky E-step (`compute_mixture_responsibilities_fast`) | `60` calls ($N=120$) | `8.6185` | **`0.2230`** | **`38.65×`** | `8.360` / `0.222` | `0.216` / `0.393` |
| **Opt 2:** Batched `wls_sandwich` (`estimate_shared_source_alignment_uncertainty_fast`) | `60` calls ($N=120$) | `25.2284` | **`1.8046`** | **`13.98×`** | `25.063` / `1.794` | `1.461` / `1.666` |
| **Opt 3:** Vectorized REML Perm (`reml_cluster_permutation_test_fast`) | `10,000` perms (`30×10`) | `11.8558` | **`0.3093`** | **`38.33×`** | `11.790` / `0.154` | `0.009` / `19.742` |
| **Opt 4:** BLAS 1-Thread Pinning (`OPENBLAS/OMP/MKL=1`) | `4` workers × `Arm 2` (`120` EM) | `25.0866` | **`19.0490`** | **`1.32×`** | — | — |
| **Combined Kernels (Opts 1 + 2 + 3)** | Sum of identical kernels | `45.7027` | **`2.3369`** | **`19.56×`** | `45.214` / `2.170` | `<= 19.7 MB` |

---

## 2. Projected End-to-End Impact on Future 880-Seed Experiments

- **Conservative Immediate Adoption (Opts 1 + 2 + 3 + 4, zero frozen-model edits):**
  - Opt 1 cuts `compute_mixture_responsibilities` (`~47–51%` of Arms 1–3) by `38.65×`, Opt 2 cuts `wls_sandwich` by `13.98×`, Opt 3 cuts REML permutation tests by `38.33×`, and Opt 4 eliminates 4-worker OpenBLAS thread oversubscription (`1.32×` additional multi-core gain).
  - Projected end-to-end wall time for an equivalent 880-seed suite drops from **`4,112.48s` (`68.5 min`)** to **`~1,450s` (`~24 min`, `~2.8×` end-to-end speedup)** without modifying frozen `world_model.py`.
- **With Future Phase 20 Opts 5 + 6 (Eliminate Duplicate Arm 4 EM + Vectorized `predict_step_latent`):**
  - Projected end-to-end wall time drops further to **`~750–900s` (`~13–15 min`, `~4.5–5.5×` end-to-end speedup)**.
