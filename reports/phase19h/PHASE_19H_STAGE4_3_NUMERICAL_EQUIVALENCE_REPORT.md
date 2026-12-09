# Project Caspian — Phase 19H Stage 4.3 Numerical Equivalence & Reproducibility Report
## Machine-Precision Verification & Adoption Recommendation

**Document:** `reports/phase19h/PHASE_19H_STAGE4_3_NUMERICAL_EQUIVALENCE_REPORT.md`  
**Equivalence Test Suite:** [test_phase19h_stage4_3_opt.py](file:///home/henshawmike/Projects/Project_Caspian/tests/test_phase19h_stage4_3_opt.py) (`3/3` passed; `15/15` with `test_phase19h.py` in `9.65s`)  
**Raw Verification Data:** [p19h_stage4_3_benchmark_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_3_benchmark_results.json)

---

## 1. Quantitative Equivalence & Determinism Table

| Optimization | Pre-Registered Tolerance | Observed Max Abs Diff | PSD Preservation | Decision Agreement | Cross-Run Repeat Diff | Safe to Adopt? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Opt 1 (`compute_mixture_responsibilities_fast`)** | `< 1e-12` (`resp`), `< 1e-11` (`ll`) | `resp`: **`1.50e-14`**<br>`ll`: **`4.55e-13`** | `100%` match | `100.0%` | **`0.0`** (bitwise) | **YES — SAFE** |
| **Opt 2 (`estimate_shared_source_alignment_uncertainty_fast`)** | `< 1e-12` (`sigma_pos`, `sigma_joint`, `z_stat`) | `sigma_pos`: **`3.52e-15`**<br>`sigma_joint`: **`1.33e-15`**<br>`z_stat`: **`0.0`** | **`100%` match** | **`100.0%`** (`12/12`) | **`0.0`** (bitwise) | **YES — SAFE** |
| **Opt 3 (`reml_cluster_permutation_test_fast`)** | `0.0` (`tau2`, `f_stat`), MC-equivalent `perm_p` | `tau2`: **`0.0`**<br>`f_stat`: **`0.0`**<br>`perm_p`: `0.0298` vs `0.0326` (within `1.6 SE`) | N/A | Exact same null dist. | **`0.0`** (exact) | **YES — SAFE** |
| **Opt 4 (BLAS 1-Thread Pinning)** | Exact algorithm invariance | `0.0` (eliminates thread race order) | `100%` | `100.0%` | **`0.0`** | **YES — SAFE (IMMEDIATE)** |

---

## 2. Scientific Equivalence & Adoption Recommendation

1. **Adopt Immediately for All Future Phase 19H / Phase 20 Research Runners (Strictly Opt-In):**
   - **Opt 4 (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`):** Zero code risk, immediate `1.32×` wall-clock gain under 4-worker multiprocessing, improved floating-point determinism.
   - **Opt 1 (`compute_mixture_responsibilities_fast` — `38.65×`):** Machine-precision (`1.50e-14`) identical to `compute_mixture_responsibilities`.
   - **Opt 2 (`estimate_shared_source_alignment_uncertainty_fast` — `13.98×`):** Machine-precision (`1.33e-15`) identical to `estimate_shared_source_alignment_uncertainty` with `100%` PSD and `100%` downstream decision agreement (`0.0` z-stat diff).
   - **Opt 3 (`reml_cluster_permutation_test_fast` — `38.33×`):** Exact `0.0` difference on `tau2_src` and `f_stat`, deterministic for fixed seed, `< 20 MB` peak RAM.
2. **Defer to Phase 20 (Preserving Frozen 19G):**
   - **Opt 5** (eliminating duplicate EM in safety runners) and **Opt 6** (batching `world_model.py:1151:predict_step_latent` for `rollout_latent`) should only be introduced in Phase 20 so frozen Phase 19G (`dcc4d68`) and the locked Stage 4 runner (`phase19h_stage4_confirmatory.py`) remain permanently untouched.
