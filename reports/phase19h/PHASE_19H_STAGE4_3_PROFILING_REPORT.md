# Project Caspian — Phase 19H Stage 4.3 `cProfile` & `tracemalloc` Profiling Report
## Measured Function-Level Hotspots & Repeated Call Counts

**Document:** `reports/phase19h/PHASE_19H_STAGE4_3_PROFILING_REPORT.md`  
**Profiling Script:** [benchmark_phase19h_stage4_3_profile.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/benchmark_phase19h_stage4_3_profile.py)  
**Raw Profile Data:** [p19h_stage4_3_profile_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_3_profile_results.json)

---

## 1. Arms 1, 2 & 3 (`62.2%` of Total Stage 4 Work) — Exact `cProfile` Hotspots

Profiled on a single synthetic source seed (`19901`, `30` alignments in `arm1_cluster_a`, `30` alignments in `arm2_geometry`):

| Function (`file:line`) | Calls / Seed (`Arm 1`) | Calls / Seed (`Arm 2`) | Cumtime Share (`Arm 1`) | Root Bottleneck Mechanism |
| :--- | :---: | :---: | :---: | :--- |
| `probabilistic_diagnostics.py:1255:run_iterative_probabilistic_inference` | `30` | `30` | **`85.0%`** | Top-level EM loop (`82.1%` in Arm 2). |
| `probabilistic_diagnostics.py:1034:compute_mixture_responsibilities` | `269` | `105` | **`51.4%`** | Python `for i in range(N):` calling scalar `eigvalsh` + `cho_factor` + `cho_solve` `2×` per sample. |
| `probabilistic_diagnostics.py:122:validate_and_symmetrize_cov` | **`136,098`** | **`59,945`** | **`46.9%`** | Invoked inside every inner transition loop on `4×4` matrices (`136,458` `eigvalsh` calls!). |
| `probabilistic_diagnostics.py:1152:weighted_alignment_m_step` | `60` | `~60` | **`43.2%`** | Calls `compute_mixture_responsibilities` inside SciPy line-search evaluations. |
| `_decomp_cholesky.py:125:cho_factor` | **`136,098`** | **`59,945`** | **`19.6%`** | Scalar SciPy `cho_factor` wrapper overhead (`112,946` `_util.py:wrapper` calls). |
| `probabilistic_diagnostics.py:1022:_log_mvn_pdf_cho` | `66,120` | `~28,000` | **`18.3%`** | Scalar MVN log-density called `3×` per sample (interior, boundary, mutated). |
| `probabilistic_diagnostics.py:367:estimate_alignment_uncertainty` | `120` | `~90` | **`13.1%`** | Per-sample Python loop computing `J_full`, `C_i^{-1} J_i`, and `S_ai`. |

---

## 2. Arm 4 (`16.8%` of Work) & Arm 5 Utility (`20.2%` of Work) — Exact `cProfile` Hotspots

- **Arm 4 (`arm4_hard_safety`, `2.20s` wall/seed, `peak_mem = 5.029 MB`):**
  - `TransferDecisionEngine.diagnose_and_execute`: **`51.1%`** (re-runs `run_iterative_probabilistic_inference` a second time on already-aligned data!).
  - `CaspianOpsAgent.ingest_operational_log` (`fit_source` / `_kurtosis_unmix_ortho` / `eigh`): **`26.9%`**.
  - Direct `run_iterative_probabilistic_inference`: **`30.7%`** (total `4` calls per seed across `N=40, 120` when only `2` are mathematically distinct!).
- **Arm 5 (`arm5_utility`, `19.85s` wall/seed, `peak_mem = 5.028 MB`):**
  - `_eval_wm_episodes` → `plan_action` (`1,920` calls) → `rollout_latent` (`1,920` calls) → `world_model.py:1151:predict_step_latent` (`5,820` calls, **`190,285` `np.einsum` calls**): **`43.6%`**.
  - `transfer_v3.py:267:_align_canonical` (`4` calls) + `_kurtosis_unmix_ortho` (`40` calls, `55,102` `svd` calls): **`~30%`**.

---

## 3. Peak Memory (`tracemalloc`) & CPU Utilization Summary

- **Peak Memory:** `5.028–5.029 MB` per worker across all arms — memory footprint is tiny, giving abundant headroom (`< 25 MB` total) for batched 3D NumPy arrays (`(N, 4, 4)` uses only `15 KB` at `N = 120`!).
- **CPU Utilization Anomaly:** Single-worker `cpu_s / wall_s` was `2.16×–2.26×` in Arm 1 and `1.75×` in Arms 2–3, confirming severe OpenBLAS multi-threading overhead on tiny `4×4` matrices.
