# Project Caspian — Phase 19H Stage 4.5 Computational Complexity Review
## Theoretical Complexity, Amdahl's-Law Ceiling & Algorithmic Cost Elimination

**Document:** `reports/phase19h/PHASE_19H_STAGE4_5_COMPUTATIONAL_COMPLEXITY_REVIEW.md`  
**Empirical Basis:** [p19h_stage4_3_profile_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_3_profile_results.json) & [p19h_stage4_4_validation_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_4_validation_results.json)

---

## 1. Theoretical Algorithmic Complexity & Actual Cost Breakdown per Arm

Let $K = 4$ (latent dim), $A = 5$ (actions), $d = K(K-1)/2 = 6$, $N_{\text{src}} = 350$, $N \in \{40, 80, 120\}$, $H = 3$ (planning horizon, $A^H = 125$ sequences), $T_{\text{ep}} = 20$ steps × $6$ episodes = $120$ planning calls per utility eval:

| Arm | Dominant Computation | Theoretical Complexity / Job | Stage 4 Share (`4112s`) | Stage 4.4 Actual Speedup | Remaining Bottleneck |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Arm 1 (`A` & `C_alt`)** | `30` alignments × EM + `wls_sandwich` + REML | $O(30 \cdot I_{\text{EM}} \cdot N K^3 + P_{\text{perm}} S m)$ | `25.4%` | **`2.52×` / `2.17×`** | L-BFGS-B M-step line-search iterations (`~10s/src`) |
| **Arm 2 (Geometry)** | `30` alignments × EM + `geo_hessian` | $O(30 \cdot I_{\text{EM}} \cdot N K^3 + N_{\text{src}} K^3)$ | `16.4%` | **`1.97×`** | Frozen `fit_source` (`_kurtosis_unmix_ortho`) + L-BFGS-B |
| **Arm 3 (Calibration)** | `26` alignments × EM + Platt/Mondrian | $O(26 \cdot I_{\text{EM}} \cdot N K^3)$ | `20.4%` | **`1.84×`** | Same as Arm 2 |
| **Arm 4 (Hard Safety)** | **Duplicate EM** (`direct` + `diagnose_and_execute`) + `fit_source` | $O(4 \cdot I_{\text{EM}} N K^3 + N_{\text{src}} D^2)$ | `16.8%` | **`0.93–1.01×`** | **Frozen duplicate EM (`51.1%`) + `fit_source` (`26.9%`)** |
| **Arm 5 (Utility)** | `16` × `120` × `125` horizon-3 rollouts (`predict_step_latent`) | $O(16 \cdot T_{\text{ep}} \cdot H \cdot A^H \cdot A K^3)$ | `20.2%` | **`1.07–1.14×`** | **Frozen `predict_step_latent` (`43.6%`, `190k` `einsum`/seed)** |
| **Arm 6 (Stress)** | `ingest_operational_log` + `2` alignments | $O(N_{\text{src}} D^2 + 2 I_{\text{EM}} N K^3)$ | `0.9%` | **`1.03–1.13×`** | Frozen `ingest_operational_log` (`57.4%`) |

---

## 2. Exact Amdahl's-Law Ceiling Analysis

By Amdahl's Law, if fraction $f$ of runtime is accelerated by factor $S$, maximum speedup is $\frac{1}{(1-f) + f/S}$:
- **Under Phase 19H Preservation Constraints (19G Frozen):** Only $f \approx 0.62$ (Arms 1–3) was optimizable without modifying frozen Phase 19G, giving a hard ceiling of $\approx 1.6\times$–$1.8\times$ (`~43–47 min` on 4 cores), matching our **actual measured `1.59×` (`46.7 min` projected)**!
- **Algorithmic Cost Elimination (Beyond Micro-Optimization — Unlocking `< 20 min` in Phase 20):**
  1. **Eliminate Duplicate EM in Arm 4 (`-50%` of Arm 4, saving `~5 min`):** Unify `TransferDecisionEngine` and `D2_sand` so EM runs **once** per `(seed, N)`, not twice.
  2. **Pre-EM Non-Isomorphic Screen (`-70%` of `C7/C7b/U3` EM, saving `~3–4 min`):** Reject incompatible `C7` worlds via $O(K^3)$ spectral/support screening *before* launching L-BFGS-B EM.
  3. **Batched `predict_step_latent` in `world_model.py:1188` (`-80%` of Arm 5 rollouts, saving `~8–10 min`):** Replace `for k in range(K): einsum(...)` with a single `np.einsum("ni,kij,nj->nk", Psi_a, cov_trans[a], Psi_a)` + batched `125`-sequence tensor rollout.
  4. **Eliminate Unnecessary Source Re-Ingestion (`-30%` across shared-seed arms, saving `~3–4 min`):** Reuse the immutable source engram bytes across conditions/budgets sharing the same source seed.
  - **Combined Defensible Trajectory (Phase 20, 4 Physical Cores):** `4,112s (68.5 min)` $\to$ **`~1,000–1,350s` (`~17–22 min`, `~3.0–4.0×` end-to-end)** with zero loss of statistical rigor or sample size.

---

## 3. Continuous Numerical Equivalence & Threshold Sensitivity

Stage 4.4 proved that matching final decisions is **not sufficient** to claim numerical equivalence:
- On smooth, well-posed regimes (`Cluster_A`, `C1–C6`, calibration, utility), batched Cholesky/einsum matched to `6.4e-16`–`1.3e-14` (`0.0` on discrete outputs and `0.0` cross-run repeatability).
- On ill-posed non-isomorphic `C7` (`seed 31041 N=40`), `6.4e-16` ULP differences altered L-BFGS-B's line search, flipping the auxiliary `psd` boolean (`True → False`) without altering any safety decision (`compat=False`, `D2_fp_bnd=False`, `D2_harmful_acc=False`).
- **Lesson:** Pre-EM structural screening eliminates flat-landscape L-BFGS-B sensitivity at its source rather than masking it.
