# Project Caspian — Phase 19H Stage 4.6A: Red-Team Audit of Single-Pass Computational Architecture
## Auditing DAG Validity, Unmeasured Projections & Numerical Boundary Consistency

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6A_COMPUTATIONAL_AUDIT.md`  
**Audit Classification:** **`VERIFIED UNDER EXPLICIT ASSUMPTIONS`** (Stage 4.4 batched kernels + BLAS pinning) / **`EXPERIMENTALLY UNVERIFIED`** (Stage 4.6's projected `16–22 min` runtime & Stage 0 early-exit savings).

---

## 1. Line-by-Line Audit of the Proposed Single-Pass Computational DAG

| Claimed Architectural Property | Audit Finding | Classification |
| :--- | :--- | :---: |
| **1. EM runs truly once per trial** | Valid **only** if `TransferDecisionEngine` (`19G`) is no longer called alongside `Caspian-UCD` — i.e., `Caspian-UCD` must absorb reward (`rho_rew`) and per-action (`act_decs`) checks natively. Otherwise duplicate EM persists. | **VERIFIED UNDER EXPLICIT ASSUMPTIONS** |
| **2. Retained estimators preserve exact math** | Verified in Stage 4.4 for `compute_mixture_responsibilities_fast` (`6.38e-16`), `estimate_shared_source_alignment_uncertainty_fast` (`1.27e-14`), and `reml_cluster_permutation_test_fast` (`0.0` `tau2`/`F`). | **VERIFIED MATHEMATICALLY** |
| **3. Batching preserves statistical behavior** | Valid on well-posed worlds (`0` decision disagreements across `300+` trials, `0.0` repeatability). On flat non-convex `C7` (`seed 31041 N=40`), `6.4e-16` ULP change flipped auxiliary `psd` bool inside L-BFGS-B. | **VERIFIED UNDER EXPLICIT ASSUMPTIONS** |
| **4. Stage 0 pre-EM screen saves compute safely** | Unverified: computing OLS-adjusted intercepts $\hat\delta_a$ + $\sigma(\hat A_0)$ costs $O(NK^2 + AK^3)$ (`<0.2 ms`), which is cheap, **but** its actual early-exit rate vs. false-rejection rate on `C2_repr_only` at $N=40$ has **never been measured**. | **EXPERIMENTALLY UNVERIFIED** |
| **5. BLAS 1-thread pinning + 4-worker pool** | Verified live in Stage 4.4 (`/proc/self/status` `Threads: 4 → 1`, `scipy_openblas_get_num_threads: 4 → 1`). Requires setting env vars strictly before `import numpy` in every spawned subprocess. | **VERIFIED MATHEMATICALLY** |
| **6. Projected `16–22 min` full 880-seed runtime** | **Unmeasured extrapolation!** Actual Stage 4.4 measured speedup is `1.59×` (`43.7–46.7 min` projected). Reaching `16–22 min` requires unimplemented Phase 20 `predict_step_latent` batching + single-pass Arm 4 + Stage 0 early exit. | **EXPERIMENTALLY UNVERIFIED** |
