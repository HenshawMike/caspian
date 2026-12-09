# Project Caspian — Phase 19H Stage 4.3 Optimization Plan
## Safe, Mathematically Equivalent Engineering Improvements

**Document:** `reports/phase19h/PHASE_19H_STAGE4_3_OPTIMIZATION_PLAN.md`  
**Isolated Opt-In Module:** [uncertainty_adequacy_fast.py](file:///home/henshawmike/Projects/Project_Caspian/models/uncertainty_adequacy_fast.py)  
**Preservation Invariant:** Zero edits to frozen Phase 19G (`probabilistic_diagnostics.py`, `world_model.py`, `transfer_decision.py`), locked Phase 19H (`uncertainty_adequacy.py`), or locked Stage 4 runner (`phase19h_stage4_confirmatory.py`).

---

## 1. Implemented & Benchmarked Optimizations (Opts 1–4)

### Opt 1 — Batched 3D Cholesky & Closed-Form Mutated Class in Bayes E-Step (`compute_mixture_responsibilities_fast`)
- **Original:** `models/probabilistic_diagnostics.py:1081–1135` loops `for i in range(N):`, calling scalar `validate_and_symmetrize_cov` (`eigvalsh` + `cho_factor`) and `_log_mvn_pdf_cho` individually for interior, boundary, and mutated classes (`136,098` calls/seed in Arm 1).
- **Proposed:** Single batched `(N, K, K)` `np.linalg.eigvalsh`, `np.linalg.cholesky`, and `np.linalg.solve` for interior & boundary classes, plus the exact algebraic identity for mutated class ($\Sigma_{\text{mut}} = \kappa_{\text{mut}} \Sigma_{\text{eff}} \implies \log|\Sigma_{\text{mut}}| = K\log\kappa_{\text{mut}} + \log|\Sigma_{\text{eff}}|$ and $d_{\text{mut}}^2 = d_{\text{int}}^2 / \kappa_{\text{mut}}$).
- **Equivalence & Reproducibility:** Bitwise deterministic (`0.0` repeat diff); `< 1e-12` max responsibility diff vs. original (`1.50e-14` observed).

### Opt 2 — Batched 3D Cholesky & `np.einsum` in `wls_sandwich` (`estimate_shared_source_alignment_uncertainty_fast`)
- **Original:** `models/uncertainty_adequacy.py:171–210` & `325–337` loop `for i in range(N):` calling scalar `validate_and_symmetrize_cov`, `cho_solve`, and unused Woodbury accumulators (`JRJ`, `U_a`, `V_a`) even when `method == "wls_sandwich"`.
- **Proposed:** Batched `(N, K, dim_th)` `J_full_all`, batched `(Nv, K, K)` `np.linalg.cholesky` + `np.linalg.solve`, batched `np.einsum` for `H_w`, `M_eps_w`, `B_a`, `sigma_align_dyn`, and `rot_pos_vars`, skipping unused Woodbury blocks for `wls_sandwich`/`19g_iid`.
- **Equivalence & Reproducibility:** Bitwise deterministic (`0.0` repeat diff); `< 1e-12` max covariance diff (`1.33e-15` observed); `100%` PSD & `100%` downstream decision agreement (`0.0` z-stat diff).

### Opt 3 — Vectorized Balanced-Cluster REML Permutation F-Test (`reml_cluster_permutation_test_fast`)
- **Original:** `experiments/phase19h_stage4_confirmatory.py:242–255` runs a `10,000`-iteration Python loop over `k = 30` clusters (`11.86s` per test).
- **Proposed:** Chunked (`bs = 2000`, `< 20 MB` peak RAM) vectorized 2D permutation array (`np.argsort(rng.random((bs, n_tot)), axis=1)`) using `SS_w = SS_tot - SS_b`.
- **Equivalence & Reproducibility:** Exact `0.0` difference on `tau2_src`, `sigma2_tgt`, and `f_stat`; exact same null permutation distribution (`0.0` repeat diff for fixed seed).

### Opt 4 — BLAS Single-Thread Pinning Under Multi-Process Pools (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`)
- **Original:** Unpinned OpenBLAS spawns multi-threaded worker pools inside each `ProcessPoolExecutor` process, creating `16` threads on `4` cores (`1.43×` observed scaling vs `4.0×` ideal).
- **Proposed:** Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1` before spawning worker pools in future runners.
- **Equivalence & Reproducibility:** Zero algorithmic change; eliminates thread-pool nondeterminism and yields `1.32×` immediate wall-clock speedup on 4-worker Arm 2.

---

## 2. Recommended Future-Phase Architectural Optimizations (Not Modified in Stage 4.3)
- **Opt 5 (Eliminate Duplicate EM in Arm 4 / Safety Runners):** Pass the already-computed `em` result into `diagnose_and_execute` (or reuse its `rep_0`), eliminating `~31%` redundant EM calls in `450`-seed safety sweeps.
- **Opt 6 (Batched `predict_step_latent` for `rollout_latent` in Phase 20):** Vectorizing action-sequence rollout inside `world_model.py:1151` eliminates `190,285` scalar `np.einsum` calls per utility seed (`43.6%` of Arm 5). *(Deferred to Phase 20 so frozen Phase 19G `world_model.py` remains 100% untouched.)*
