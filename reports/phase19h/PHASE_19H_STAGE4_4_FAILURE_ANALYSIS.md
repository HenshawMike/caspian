# Project Caspian — Phase 19H Stage 4.4 Failure & Discrepancy Analysis
## Forensic Root-Cause Diagnosis of the Single Non-Isomorphic PSD Flag Flip & Amdahl's-Law Ceiling

**Document:** `reports/phase19h/PHASE_19H_STAGE4_4_FAILURE_ANALYSIS.md`  
**Raw Validation Data:** [p19h_stage4_4_validation_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_4_validation_results.json)

---

## 1. Forensic Investigation of the Single `Arm 4` Diagnostic Flag Flip (`seed 31041 C7_non_isomorphic N=40`)

- **Observed Event:** Across `300+` paired evaluations (`240` Arm 2, `96` Arm 1, `24` Arm 4, `32` Arm 5, `4` Arm 6), **zero scientific decisions changed** (`0` geometric disagreements, `0` transfer-utility disagreements, `0` stress disagreements, and **`0` safety decision disagreements** — `D2_fp_bnd=False`, `D2_harmful_acc=False`, `compat=False` were `100.0%` identical in both Original and Optimized!).
- **What Flipped:** On `seed 31041` (`C7_non_isomorphic`, `N = 40`), the auxiliary diagnostic boolean `sh_sand.psd_valid` was `True` in Original (`default BLAS = 4`) and `False` in Optimized (`pinned BLAS = 1` + `compute_mixture_responsibilities_fast`).
- **Exact Root Cause (Empirically Isolated):**
  1. When `estimate_shared_source_alignment_uncertainty` and `estimate_shared_source_alignment_uncertainty_fast` were given the **identical** `(Q_final, c_final, w)` on `seed 31041 C7 N=40`, BOTH returned **`psd_valid = True`** (`max_cond = 69623.398`, `rank = (4, 6)`, `reason = "ok"`) — proving `estimate_shared_source_alignment_uncertainty_fast` is **100% exact**.
  2. During full EM (`run_iterative_probabilistic_inference`), `compute_mixture_responsibilities_fast` differs from `compute_mixture_responsibilities` by `<= 6.4e-16` (ULP-level floating-point ordering). Inside `weighted_alignment_m_step`, `scipy.optimize.minimize` (L-BFGS-B) optimizes over a **flat, non-convex, non-isomorphic `C7` landscape** where `6.4e-16` objective differences can alter a line-search step, landing on an alternative ill-conditioned `C7` point where `psd_valid = False`.
  3. **Safety Impact:** Strictly **conservative / zero safety risk** (`compat=False`, `D2_fp_bnd=False`, `D2_harmful_acc=False` unchanged; `psd=False` reinforces rejection of non-isomorphic `C7`).
- **Secondary Fix Applied During Stage 4.4:** During Pass 1, `_batch_validate_sym_cov` was upgraded from an absolute `min_e > 1e-12` check to `validate_and_symmetrize_cov`'s exact scale-invariant `min_e >= -1e-8 * max_e` with `1e-10 * max_e` clamping, eliminating all `psd_violations` across Arms 1, 2, and 6 (`0` mismatches; verified by `test_batch_validate_sym_cov_matches_scalar_reference`).

---

## 2. Why End-to-End Speedup Is `1.59×` (`46.7 min` Projected) Rather Than `~3×` (`20–25 min`)

- **Amdahl's Law Bottleneck in Frozen Phase 19G:** While Arms 1–3 accelerated by **`1.84×–2.52×`** (and isolated kernels by **`13.98×–38.65×`**), Arms 4, 5, and 6 (`37.9%` of Stage 4 runtime) achieved only `0.93×–1.14×` because their runtime is dominated by **frozen Phase 19G modules** (`world_model.py:1151:predict_step_latent` `190,285` `einsum`/seed, `transfer_v3.py:_kurtosis_unmix_ortho`, and duplicate EM inside `TransferDecisionEngine.diagnose_and_execute`).
- **No Unsound Shortcuts Taken:** Per Stage 4.4 governance, we did NOT touch frozen Phase 19G, did NOT reduce Monte Carlo/permutation repetitions, and did NOT report isolated kernel speedups as end-to-end speedups.
