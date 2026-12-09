# Project Caspian — Phase 19H Stage 4.3 Runtime Forensic Audit
## Accounting for the 4,112.48-Second Stage 4 Confirmatory Runtime

**Document:** `reports/phase19h/PHASE_19H_STAGE4_3_RUNTIME_AUDIT.md`  
**Branch:** `engineering/phase-19h-stage4-3-optimization` *(branched from completed Stage 4 state; zero Stage 4 files modified)*  
**Preservation Check:** All `22/22` Stage 4 manifest SHA-256 hashes verified intact; `0` confirmatory seeds re-executed.  
**Hardware:** `4` physical CPU cores (`nproc = 4`), Linux x86_64, pure-NumPy/SciPy (OpenBLAS).

---

## 1. Per-Arm Runtime Reconciliation (`5,887.7s` 1-Worker Work → `4,112.48s` Observed Wall)

Measured uninstrumented single-job wall-clock and CPU times on fresh synthetic seeds (`19901–19920`) from [p19h_stage4_3_profile_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_3_profile_results.json):

| Experimental Arm | Jobs ($n$) | Wall / Job (s) | CPU / Job (s) | CPU Util Ratio | Peak Mem (MB) | Projected 1-Worker (s) | Share of Work | Ideal 4-Worker (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`arm1_cluster_a`** | `30` | `26.274` | `56.793` | **`2.16×`** | `5.028` | `788.2` | `13.4%` | `197.1` |
| **`arm1_cluster_c_alt`** | `30` | `23.474` | `53.064` | **`2.26×`** | `5.028` | `704.2` | `12.0%` | `176.1` |
| **`arm2_geometry`** | `100` | `9.639` | `16.850` | **`1.75×`** | `5.028` | `963.9` | `16.4%` | `241.0` |
| **`arm3_calibration`** | `140` | `8.559` | `14.990` | **`1.75×`** | `5.028` | **`1,198.2`** | **`20.4%`** | `299.6` |
| **`arm4_hard_safety`** | `450` | `2.202` | `2.190` | `0.99×` | `5.029` | `990.8` | `16.8%` | `247.7` |
| **`arm5_utility`** | `60` | `19.848` | `23.273` | `1.17×` | `5.028` | **`1,190.9`** | **`20.2%`** | `297.7` |
| **`arm6_stress`** | `50` | `1.030` | `1.024` | `0.99×` | `5.028` | `51.5` | `0.9%` | `12.9` |
| **TOTAL** | **`860` jobs** | — | — | — | **`~5.0 MB/worker`** | **`5,887.7s`** | **`100.0%`** | **`1,471.9s`** |

---

## 2. Why Observed Wall Time Was `4,112.48s` Instead of `1,471.9s` (`2.79×` Scaling Loss)

1. **Multi-Threaded BLAS Oversubscription (`CPU/Wall = 1.75×–2.26×` inside a single Python worker!):**
   - On a 4-core CPU, each `ProcessPoolExecutor` worker spawned its own multi-threaded OpenBLAS thread pool on tiny `4×4` and `10×10` LAPACK calls (`eigvalsh`, `cho_factor`, `svd`), yielding up to `4 workers × 4 BLAS threads = 16` competing threads on `4` cores.
   - As a result, effective 4-worker parallel speedup collapsed from `4.0×` ideal to **`1.43×`** (`5,887.7s / 4,112.48s`).
2. **Scalar Per-Transition Python Loops (`~20 Million` Scalar `4×4` LAPACK Calls):**
   - `compute_mixture_responsibilities` (`models/probabilistic_diagnostics.py:1081`) and `estimate_shared_source_alignment_uncertainty` (`models/uncertainty_adequacy.py:171`) loop `for i in range(N):` in Python, invoking `validate_and_symmetrize_cov` (`eigvalsh` + `cho_factor`) and `cho_solve` individually on `4×4` matrices **`136,098` times per single source seed** in Arm 1 (`59,945` times/seed in Arm 2).
3. **Redundant Work Across Arms & Episode Rollouts:**
   - **Arm 4 (`990.8s` 1-worker):** `_worker_arm4_safety` calls `run_iterative_probabilistic_inference` directly and then calls `eng_19g.diagnose_and_execute`, which runs `run_iterative_probabilistic_inference` a **second time** on identical `(X_t, A_t, X_next)` data (`~31%` redundant EM work).
   - **Arm 5 (`1,190.9s` 1-worker):** `_eval_wm_episodes` runs `16 × 6 = 96` episodes × `20` steps = `1,920` `plan_action` calls → `5,820` `predict_step_latent` calls → `190,285` `np.einsum` calls per seed (`43.6%` of Arm 5).
   - **Memory Is NOT a Bottleneck:** Peak traced memory is only **`~5.03 MB` per worker** (`~20 MB` total across 4 workers).
