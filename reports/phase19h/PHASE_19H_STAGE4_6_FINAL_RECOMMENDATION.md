# Project Caspian — Phase 19H Stage 4.6: Final Recommendation
## Independently Defensible Architectural Blueprint & Governance Next Steps

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6_FINAL_RECOMMENDATION.md`  
**Branch:** `research/phase-19h-stage4-6-first-principles`  
**Governance Verdict:** **`STOPPED AT RESEARCH & GOVERNANCE REVIEW GATE — Awaiting Human Authorization`**

---

## 1. Recommended Blueprint: `Caspian-UCD` (Unified Constrained-Decision Transfer)

Reconstructing Phase 19H from first principles showed that neither conservative patching of `D2_sand` (Alternative A) nor the Stage 4.5 `TransferDecisionEngineV2` proposal with a quadratic-only $F$-test (Alternative C) is mathematically optimal. The cleanest, most defensible architecture is **`Caspian-UCD` (Architecture D)** — a compact (`~400` LOC, strictly opt-in) 5-stage single-DAG engine:

1. **Stage 0 (Pre-EM Gauge-Invariant Screen):** Action-contrast Gram invariant $T_{\text{inv}}$ + support excursion (`< 0.2 ms`) for high-specificity early exit on non-isomorphic worlds (`C7/C7b/U3`), eliminating flat-landscape L-BFGS-B ULP instability and `~70%` of `C7` EM compute.
2. **Stage 1 (Single-Pass Batched Soft-ECM + `wls_sandwich` + `geo_hessian`):** Retains the confirmatively validated Phase 19H statistical core (`S4-H1`, `S4-H2`) using Stage 4.4's verified opt-in fast kernels (`14–38×` kernel speedup) and pre-NumPy BLAS 1-thread pinning, running EM **once** per trial.
3. **Stage 2 (Omnibus Tier-1 Hard Structural Safety):** `Safeguard D` + `adaptive_misspec_guard` + **High-Confidence-Interior Wild-Bootstrap Bierens ICM ($T_{\text{ICM}}$)** — preserving `0/450` non-isomorphic safety while gaining omnibus nonparametric power against *any* smooth nonlinearity ($z^2$, $z^3$, $z_0 z_1$, $\sin z$).
4. **Stage 3 (Stratum-Conditional Covered-Prior Platt + Prior-Free Mondrian Conformal):** Fixes `S4-H3` selection bias via Laplace-smoothed stratum-conditional $(q_0, q_1)$ transport while retaining prior-free Mondrian `C4` (`0.9628` coverage) for single-shot deployment.
5. **Stage 4 (Unified 4-Action CVaR-Constrained Decision):** Selects among `{TRANSFER, PARTIAL_TRANSFER(M), RECONSTRUCT, ABSTAIN}` strictly inside the Tier-1 safe set $\mathcal{F}_{\text{safe}}$, eliminating the `C3_dyn_only` `-3.521` & `CVaR_0.20` `-1.974` regressions (`S4-H5`) without any ad-hoc override.

---

## 2. Strict Governance Next Steps (No Execution Without Human Authorization)

1. **Step 1 (Authorize Falsification Suite — `~8–12 min` on Fresh Seeds `32001–32100`):** Run the `10` targeted falsification experiments in [PHASE_19H_STAGE4_6_FALSIFICATION_PLAN.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/PHASE_19H_STAGE4_6_FALSIFICATION_PLAN.md) (including `Cluster_C_alt` with fixed `src_env`, cubic/bilinear/quadratic ICM tests, heavy wall-clipping FP control, asymmetric abstention + covariate shift, and adversarial rotation-ambiguity counterexamples).
2. **Step 2 (Human Review Gate):** If any falsification case disproves a component of `Caspian-UCD`, revise *before* locking a confirmatory protocol.
3. **Step 3 (Locked Confirmatory Validation):** Only after all 10 falsification tests pass, lock a fresh confirmatory protocol (`5/5` primary + `S4-S1`, zero weakening) before promoting to default or opening Phase 20.

**STOPPED:** Zero code executed, zero seeds consumed, zero frozen artifacts modified, zero branches merged, and Phase 20 not started.
