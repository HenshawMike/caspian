# Project Caspian — Phase 19H Stage 4.5 Architecture Comparison
## Rigorous Evaluation of Three Architectural Alternatives (A, B, and C)

**Document:** `reports/phase19h/PHASE_19H_STAGE4_5_ARCHITECTURE_COMPARISON.md`

---

## 1. Definition of the Three Alternatives

- **Alternative A — Conservative Refinement of Current `D2_sand` Wrapper:**
  Keep `TransferDecisionEngine` (`19G`) and `D2_sand` (`19H`) as separate layered modules. Apply localized fixes: (1) remove `C3_dyn_only` `RECONSTRUCT → ADAPT` override (`S4-H5`), (2) covered-subpopulation prior transport (`S4-H3`), (3) fix `_compute_true_c2_offset(src_env)` (`S4-S1`). Retain Stage 4.4 opt-in fast kernels + BLAS pinning. Do not add $F_{\text{nl}}$ or unify EM.
- **Alternative B — Selective Mathematical & Algorithmic Restructuring (`TransferDecisionEngineV2`, Opt-In) [RECOMMENDED]:**
  Retain all proven Phase 19H statistical cores (`wls_sandwich`, `geo_hessian`, `Safeguard D`, `MondrianConformal`), but **eliminate the 19G/19H wrapper split** in a clean new opt-in class `TransferDecisionEngineV2` (leaving frozen 19G untouched):
  1. Single-pass EM (eliminates duplicate Arm 4 EM).
  2. Pre-EM structural/spectral non-isomorphic screen (fixes `C7` L-BFGS-B ULP sensitivity + cuts `C7` compute).
  3. Lexicographic 2-tier safety-constrained decision rule honoring per-action `dyn_shift` (fixes `S4-H5`).
  4. Covered-population `(q_0, q_1)` Bayes prior transport in `PriorOddsPlattCalibrator` (fixes `S4-H3`).
  5. Whitened-residual quadratic predictability test $F_{\text{nl}}$ (fixes `S4-S4`).
  6. Parameterized `src_env` ground-truth generalization harness (fixes `S4-S1`).
  7. Batched `predict_step_latent` opt-in fast rollout path in Phase 20 (`< 20 min` full-suite runs).
- **Alternative C — Full Unified Monolithic Constrained-Optimization / Hierarchical Bayesian Redesign:**
  Replace linear Bayesian engrams, 3-class ECM, Platt calibration, and Mondrian conformal with a single end-to-end nonlinear variational/MCMC hierarchical state-space world model optimizing expected CVaR utility subject to posterior safety constraints.

---

## 2. 9-Dimension Comparative Evaluation Matrix

| Evaluation Dimension | Alt A: Conservative `D2_sand` Patches | **Alt B: Selective Restructuring (`V2`) [RECOMMENDED]** | Alt C: Full Monolithic Redesign |
| :--- | :--- | :--- | :--- |
| **Mathematical Soundness** | High for `S4-H1/H2/H4`; leaves `S4-S4` unsolved and wrapper split intact. | **Highest** — preserves exact analytical derivations (`wls_sandwich`, `geo_hessian`, Mondrian) while fixing selection bias, $F_{\text{nl}}$, and decision consistency. | Low-Medium — variational/MCMC approximations break exact finite-sample conformal & analytical covariance guarantees. |
| **Scientific Validity** | Fixes `S4-H3`, `S4-H5`, `S4-S1`; misses smooth nonlinearity (`S4-S4`). | **Fixes all 4 Stage 4 gaps (`S4-H3, H5, S1, S4`)** with clean falsifiable hypotheses. | High risk of confounding variables; invalidates all Phase 19G/19H confirmatory history. |
| **Hard Safety (`S4-H4`)** | Preserved (`0/450` harmful). | **Strengthened** (pre-EM structural screen + lexicographic Tier-1 hard gate + $F_{\text{nl}}$). | Unproven; continuous penalties risk trading safety against average utility. |
| **Generalization (`S4-S1`)** | Unblocks `Cluster_C_alt` test. | **Strongest** (clean `src_env` harness + nonlinear drift guard). | Theoretically broad, practically unverified and fragile at $N = 40$. |
| **Computational Complexity** | `~44–47 min` (retains duplicate EM & unbatched rollout). | **`~17–22 min` (`3–4×` speedup)** via single-pass EM + pre-EM screen + batched rollout. | `> 120–300 min` (MCMC/variational optimization per seed). |
| **Engineering Complexity** | Very Low (`~50` LOC). | **Moderate & Clean** (`~350` LOC opt-in `V2`, zero edits to frozen 19G). | Very High (`> 2,500` LOC rewrite, high bug surface). |
| **Reproducibility** | High (retains `seed 31041` C7 L-BFGS-B sensitivity). | **Highest** (pre-EM screen + pinned BLAS + batched kernels = bitwise deterministic). | Low (stochastic VI/MCMC convergence sensitivity). |
| **Maintainability** | Medium (preserves 19G/19H wrapper debt). | **High** (clean single-pass interfaces, modular contracts). | Low (monolithic coupling). |
| **Experimental Cost to Validate** | `1` focused confirmatory run (`~45 min`). | **`1` targeted exploratory screen (`~5 min`) + `1` clean confirmatory lock (`~20 min`)**. | Full multi-stage re-validation from Phase 19A onward (`> 10` hours). |

**Clear Winner:** **Alternative B** — solves every root cause identified in Stage 4 and Stage 4.4 with the **simplest mathematically sound restructuring**, preserves every validated Phase 19H component, keeps frozen Phase 19G intact, and cuts runtime to `~17–22 min`.
