# Project Caspian — Phase 19H Stage 4.4 End-to-End Performance Report
## Actual Measured 7-Arm Wall-Clock Speedup on 4 Physical CPU Cores

**Document:** `reports/phase19h/PHASE_19H_STAGE4_4_PERFORMANCE_REPORT.md`  
**Raw Validation Data:** [p19h_stage4_4_validation_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_4_validation_results.json)  
**Hardware:** `4` physical CPU cores (`nproc = 4`), `ProcessPoolExecutor(max_workers=4)`

---

## 1. Actual End-to-End 7-Arm Benchmark Comparison (Isolated Subprocesses)

| Metric | Original (Default BLAS = `4` thr/worker) | Optimized Run 1 (Pinned `1` thr/worker + Fast Kernels) | Optimized Run 2 (Repeatability) | Actual Ratio |
| :--- | :---: | :---: | :---: | :---: |
| **Total Wall-Clock Time (s)** | `199.9429` | **`126.0069`** | `130.6037` | **`1.59×` speedup** |
| **Total Worker CPU Time (s)** | `654.6539` | **`378.8752`** | `395.2474` | **`1.73×` CPU reduction** |
| **Effective CPU Utilization (`CPU/Wall`)** | `3.274×` | `3.007×` | `3.026×` | Clean 4-core scaling |
| **Parent Peak RSS Memory (MB)** | `103.85` | `104.84` | `104.63` | `+1.0 MB` (`< 1%`) |
| **Live Threads / Worker (`OS` / `OpenBLAS`)** | `4` / `4` | **`1` / `1`** | **`1` / `1`** | `4×` contention removed |

---

## 2. Per-Arm Actual End-to-End Speedup Breakdown

| Experimental Arm | Original Wall (s) | Optimized Wall (s) | **Actual Speedup** | Why Speedup Varies by Arm |
| :--- | :---: | :---: | :---: | :--- |
| **`arm1_cluster_a`** | `25.6429` | **`10.1857`** | **`2.52×`** | Dominated by E-step (`38.6×`), `wls_sandwich` (`14.0×`), & REML perm (`38.3×`). |
| **`arm1_cluster_c_alt`** | `20.8572` | **`9.6147`** | **`2.17×`** | Same as `Cluster_A`. |
| **`arm2_geometry`** | `45.7864` | **`23.2575`** | **`1.97×`** | `~2×` cut; remaining time in frozen `fit_source` / `_kurtosis_unmix_ortho` & M-step L-BFGS-B. |
| **`arm3_calibration`** | `50.6938` | **`27.5947`** | **`1.84×`** | Same as Arm 2 + Platt/Mondrian fitting. |
| **`arm4_hard_safety`** | `14.1729` | `15.1852` | **`0.93×` (`1.01×` Pass 1)** | Dominated by frozen `diagnose_and_execute` (duplicate EM + `fit_source` + `eigh`/`svd`). |
| **`arm5_utility`** | `38.8711` | `36.3525` | **`1.07×` (`1.14×` Pass 1)** | Dominated by frozen `world_model.py:predict_step_latent` (`43.6%`) + `fit_source`. |
| **`arm6_stress`** | `3.9159` | `3.8142` | **`1.03×` (`1.13×` Pass 1)** | Dominated by frozen `ingest_operational_log` (`57.4%`). |

---

## 3. Honest Assessment Against the 20–25 Minute Full-Scale Target

- **Weighted Projection to the Full 880-Seed Stage 4 Workload:** Scaling Stage 4's actual per-arm time shares by the **actual measured per-arm speedups above** gives **`~2,623–2,800s` (`43.7–46.7 minutes`)**, down from **`4,112.48s` (`68.5 minutes`)** — an actual real-world savings of **`~22–25 minutes` (`~1.5×–1.6×` full-suite speedup)**, with **`2.0×–2.5×`** speedup on uncertainty/geometry/calibration arms (Arms 1–3).
- **Target `20–25 minutes` NOT Achieved Under Phase 19H Preservation Constraints:** By Amdahl's Law, Arms 4, 5, and 6 account for `37.9%` of Stage 4 runtime and are dominated by **frozen Phase 19G code** (`world_model.py:predict_step_latent`, `transfer_v3.py:_kurtosis_unmix_ortho`, and duplicate EM in `diagnose_and_execute`). Reaching `20–25 minutes` requires optimizing those frozen Phase 19G kernels in Phase 20 — we did **not** touch frozen Phase 19G or compromise scientific correctness to chase the target.
