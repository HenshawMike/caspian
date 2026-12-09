# Project Caspian — Phase 19H Stage 4.4 Research & Engineering Validation Plan
## Optimization Integration, Full-Scale Numerical Equivalence & End-to-End Runtime Validation

**Document:** `reports/phase19h/PHASE_19H_STAGE4_4_RESEARCH_PLAN.md`  
**Branch:** `engineering/phase-19h-stage4-3-optimization`  
**Preservation Verified:** Stage 3.1 (`14/14`), Stage 4 (`22/22`), Stage 4.3 (`13/13`) SHA-256 manifests all matched bit-for-bit; frozen Phase 19G (`dcc4d68`) and original Stage 4 raw results (`4006c5ba...`) untouched.  
**Nature of Stage:** Strictly an **engineering validation stage** — NOT a new scientific confirmatory experiment. Zero Stage 4 confirmatory seeds (`10001–11350`) are touched.

---

## 1. Objectives & Strict Preservation Boundaries

Stage 4.4 integrates the four experimentally validated Stage 4.3 optimizations into a dedicated, opt-in execution path (`experiments/phase19h_stage4_4_optimized.py`):
1. **Opt A:** Batched 3D Cholesky E-step (`models/uncertainty_adequacy_fast.py:compute_mixture_responsibilities_fast`).
2. **Opt B:** Batched `wls_sandwich` alignment uncertainty (`models/uncertainty_adequacy_fast.py:estimate_shared_source_alignment_uncertainty_fast`).
3. **Opt C:** Vectorized REML cluster permutation test (`models/uncertainty_adequacy_fast.py:reml_cluster_permutation_test_fast`).
4. **Opt D:** Pre-NumPy BLAS single-thread pinning (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `BLIS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`) with explicit runtime thread-count verification (`threadpoolctl` / `/proc/self/status`).

**Never Modified:** Frozen Phase 19G (`models/probabilistic_diagnostics.py`, `models/world_model.py`, `models/transfer_decision.py`), locked `models/uncertainty_adequacy.py`, original `experiments/phase19h_stage4_confirmatory.py`, Stage 4 raw results, historical verdicts, or experiment registries.

---

## 2. Fresh Synthetic Benchmark Seed Allocation (`31001–31060`)

Verified **`0` collisions** against all `373+` repository JSON logs, Stage 3 (`501–1950`), Stage 3.1 (`8001–8460`), Stage 4 confirmatory (`10001–11350`), smoke (`9901–9920`), and Stage 4.3 profiling (`19901–19920`):
- **Arm 1 (`Cluster_A` & `Cluster_C_alt`):** `4` sources (`31001–31004`) × `4` targets (`31011–31014`) = `16` nested pairs × `3` budgets (`N ∈ {40, 80, 120}`) per environment (`96` total nested alignments).
- **Arm 2 (Geometry):** `8` seeds (`31021–31028`) × `10` conditions × `3` budgets = `240` alignments.
- **Arm 3 (Calibration):** Fit `4` (`31031–31034`) / Val `2` (`31035–31036`) / Test `4` (`31037–31040`) across `5` base-rate shifts + Mondrian conformal.
- **Arm 4 (Hard Safety):** `12` independent seeds (`4` each for `C7: 31041–31044`, `C7b: 31045–31048`, `U3: 31049–31052`) at `N ∈ {40, 120}`.
- **Arm 5 (Decision Utility):** `4` seeds (`31053–31056`) × `8` core conditions = `32` full episode-rollout utility evaluations at `N = 40`.
- **Arm 6 (Stress):** `4` seeds (`31057–31060`) for heavy wall-clipping (`state_bound=1.05`) + nonlinear misspecification (`+0.12*s^2`).

---

## 3. Paired Equivalence & End-to-End Performance Criteria

- **Numerical Equivalence:** Run **both** Original (`unpinned default BLAS + original kernels`) and Optimized (`verified 1-thread BLAS + fast kernels`) in clean isolated subprocesses on the identical `31001–31060` 7-arm workload, plus a second independent Optimized run for cross-run repeatability.
- **Critical Failure Stop Conditions:** Any PSD violation, any classification/safety/transfer decision disagreement (`> 0`), any numerical error exceeding `< 1e-10` on deterministic linear-algebra quantities, any seed collision, any AST Semantic Firewall violation, or any hash change on frozen artifacts triggers an immediate **STOP**.
