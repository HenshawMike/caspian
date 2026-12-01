# Project Caspian — Phase 19H Stage 1 Independent Scientific Review

**Review Date:** 2026-12-01  
**Review Type:** Read-Only Independent Design & Mathematical Verification (Prerequisite to Stage 2 Authorization)  
**Target Branch:** `feature/phase-19h-uncertainty-adequacy`  
**Reviewed Documents:**
- [PHASE_19H_RESEARCH_PLAN.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_RESEARCH_PLAN.md)
- [PHASE_19H_MATHEMATICAL_ANALYSIS.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_MATHEMATICAL_ANALYSIS.md)
- [PHASE_19H_EXPERIMENT_REGISTRY.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_EXPERIMENT_REGISTRY.md)  
**Companion Review Deliverables:**
- [PHASE_19H_MATHEMATICAL_REVIEW.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/PHASE_19H_MATHEMATICAL_REVIEW.md)
- [PHASE_19H_HYPOTHESIS_REVIEW.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/PHASE_19H_HYPOTHESIS_REVIEW.md)
- [p19h_stage1_review_verdict.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage1_review_verdict.json)

---

## Final Decision

> ### **CONDITIONAL PASS**
>
> **Specific corrections and clarifications are required before Stage 2 may begin.**
>
> The core mathematical diagnosis of Phase 19G's five limitations is sound and independently verified (shared-source covariance omission, WLS sandwich floor & scale invariance, hypercube tilt support inflation, `z_expand` asymptotic inconsistency, `0.50` abstention imputation distortion, and `C5` 35th-percentile clipping failure). However, this review identified **1 mathematical error** (`P19H-H7` threshold contradiction), **7 methodological errors** (cross-repo `seed 555` collision, `P19H-H3` unit-seed reuse in confirmatory acceptance, missing Log Loss and coverage floor in `P19H-H5`, aggregate utility masking in `P19H-H6`, `P19H-H2` underpowered `S=15` cluster count, ECM M-step vs `weights=None` inconsistency, and missing cross-hypothesis multiplicity plan), and **7 targeted clarifications** that must be resolved in a Stage 1.1 document revision before authorizing Stage 2 implementation.

---

## 1. Immutable Preservation Audit

| Check | Expected | Observed | Classification |
| :--- | :--- | :--- | :---: |
| Active branch | `feature/phase-19h-uncertainty-adequacy` | `feature/phase-19h-uncertainty-adequacy` | `VERIFIED` |
| Phase 19G Stage D branch/commit | `2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee` | `2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee` | `VERIFIED` |
| Frozen model base (`HEAD~1`) | `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` | `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` | `VERIFIED` |
| Stage D raw JSON SHA-256 | `091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4` | Exact match | `VERIFIED` |
| Tracked files / historical artifacts | `0` lines modified | `git diff --stat` empty; `models/` untouched | `VERIFIED` |

---

## 2. Executive Summary of Reviews A–E, Hypotheses, and Seed Governance

Full derivations and per-hypothesis tables are in [PHASE_19H_MATHEMATICAL_REVIEW.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/PHASE_19H_MATHEMATICAL_REVIEW.md) and [PHASE_19H_HYPOTHESIS_REVIEW.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/PHASE_19H_HYPOTHESIS_REVIEW.md).

### Review A — Shared Source-Parameter Uncertainty
- **`VERIFIED`:** Block-structured covariance $\mathbf{V} = \mathbf{R} + \mathbf{G} \Sigma_\Theta \mathbf{G}^\top$, exact $O(1/N)$ collapse of $\Sigma_\theta^{\text{19G}}$, PSD ordering $\Sigma_{\text{19G}} \prec \mathcal{I}_{\text{marg}}^{-1} \prec \Sigma_{\text{sand}}$ (verified via $M = 20{,}000$ toy MC at $N = 40, 120, 400$), exact $\alpha$-scale invariance, and Safeguard C immunity.
- **`METHODOLOGICAL_ERROR`:** Proposition A3 assumes converged WLS with $w_i \in \{0, 1\}$, whereas actual code runs 2-iteration ECM (`0%` converged) with soft responsibilities $w_i = r_{i,0} \in [0, 1]$ and then calls `estimate_alignment_uncertainty(..., weights=None)` (`w_i \equiv 1` on all transitions, including mutated actions!).
- **`REQUIRES_CLARIFICATION`:** Exact Jacobian convention $\mathbf{G}_i = Q_{\text{epi}}^\top (I_K \otimes \psi_i^\top)$; Cholesky-factored Woodbury form of $\mathcal{I}_{\text{marg}}$ to prevent singularity at $\Sigma_\Theta = 0$.
- **`UNTESTED_ASSUMPTION`:** Unbiased source posterior ($b_i = 0$) and first-order linearization around $\theta^\star$.

### Review B — Source Geometry & Boundary Bias
- **`VERIFIED`:** `src_sigma_bnd` lacks bias/orientation terms (Prop. B1); hypercube support inflation $b\|Ru_k\|_1$ (Prop. B2); asymptotic inconsistency of `z_expand` (Prop. B3, FPR → 1 under inward bias $> 2\sigma_{\text{eff}}^\infty$).
- **`REQUIRES_CLARIFICATION`:** Dimensionality scaling $\|Ru_k\|_1 = \cos\phi + \sqrt{K-1}\sin\phi$ ($O(\sqrt{K})$ inflation up to `1.606` at $K=50, \phi=5^\circ$) and sensor observation noise ($\sigma_{\text{obs}} > 0$) are omitted from Part B.
- **`UNTESTED_ASSUMPTION`:** Candidate (a) (`sigma_geo`) has no oracle-free mathematical estimator specified yet; Candidates (a)/(b) do not generalize beyond orthogonal hypercubes.

### Review C — Probability Calibration
- **`VERIFIED`:** Score taxonomy, moving null of $\max_k z_k$ with $N$, and `0.50` abstention imputation distortion (`10/50 = 0.200 → 2/42 = 0.048` in Stage D raw JSON).
- **`METHODOLOGICAL_ERROR`:** Omits **Log Loss (NLL)** alongside Brier score; omits minimum coverage floor on covered ECE; unadjusted discriminative calibrators (`Platt/Beta/isotonic`) will fail under base-rate shift (`27–32%` on `C1–C7b` vs `50%` on `U1/U2`) and 2D isotonic risks overfitting on `20` exploratory sources; split-conformal (`C4_conformal_p`) lacks an explicit calibration split and Mondrian conditioning.

### Review D — Abstention & Decision Theory
- **`VERIFIED`:** `C5` 35th-percentile wall-clipping failure ($p_a > 0.65$) and `5/8` downstream utility masking in `models/transfer_decision.py`.
- **`METHODOLOGICAL_ERROR`:** Fails to separate (5) *model misspecification* from (1)–(4) (and conflates *insufficient evidence* with *genuine incompatibility* under one `INSUFFICIENT_EVIDENCE` label); `P19H-H6` checks aggregate utility without a per-condition non-regression or worst-seed CVaR/tail guard.
- **`REQUIRES_CLARIFICATION`:** Must isolate the `ops_env.py` `C5` restart artifact (`s ~ U[-1.2, 1.2]^4` vs `b = 1.15`, `15.7%` out-of-box restarts).

### Review E — External Validity & Hypothesis / Seed Governance
- **`VERIFIED`:** Exact Wilson/Clopper-Pearson bounds for `0/n` (`0/75` Wilson `0.04872`, CP `0.04800`) and critique of Stage D's 5 synthetic H7 idealizations.
- **`MATHEMATICAL_ERROR` (`P19H-H7`):** Claims "`0/75` (or `<= 1/75`) with 95% Wilson upper bound `< 0.05`," which is mathematically false for `1/75` (`Wilson = 0.07173 > 0.05`).
- **`METHODOLOGICAL_ERROR` (`P19H-H7` Power & Independence):** `0/75` has only `47.1%` power at `1%` true FPR (`22.0%` at `2%`; `80%+` power at `1%` requires `n = 150, k <= 2`). Moreover, `C7` and `C7b` share the same 75 source engrams without multiplicity correction.
- **`METHODOLOGICAL_ERROR` (Seed Governance):** Full-repository scan (`40` JSON logs across `logs/**/*.json`) found **`seed 555`** inside `conf_h2` (`551–625`) was already used in Phase 7–8 logs (`logs/phase7_e004_results.json`, `phase8_e002_results.json`). Additionally, `P19H-H3` reuses unit/exploratory seeds `7101–7150` as a confirmatory criterion, and `P19H-H2` uses only `S = 15` confirmatory sources (`23.1%` single-axis false-failure rate even at true ratio `1.00`).

---

## 3. Epistemic Boundary Summary

| Category | Status in Phase 19H Stage 1 |
| :--- | :--- |
| **Mathematical Facts** | `VERIFIED` for Propositions A1–A4 (with Jacobian/weight/Woodbury clarifications), B1–B3, C1–C3, D1, and exact Wilson/CP `0/n` bounds. `MATHEMATICAL_ERROR` caught in `P19H-H7` (`1/75` vs `< 0.05`). |
| **Empirical Evidence** | Properly segregated: prior Stage D and Audit B–E numbers are cited only as diagnostic replay (`451–470`), never as Phase 19H confirmation. Zero new benchmarks were run in Stage 1. |
| **Proposed Hypotheses & Corrections** | Sound scientific direction, but require the 9 targeted corrections below before locking Stage 1.1 and authorizing Stage 2. |

---

## 4. Exact Required Corrections Before Stage 2 Authorization

1. **Fix `P19H-H7` Math & Power (`PHASE_19H_EXPERIMENT_REGISTRY.md`):** Remove the contradictory "`or <= 1/75`" clause (either require `0/75` with explicit caveat that power is `>= 80%` only for true $p \le 0.003$, OR increase to **`n = 150`** allowing `<= 2/150` for `80.9%` power at $p = 0.01$ and Wilson upper `0.0472 < 0.05`), and account for multiplicity across `C7`/`C7b`/`U3`.
2. **Eliminate `seed 555` Collision & Separate `P19H-H3` Confirmatory Seeds:** Shift `conf_h2` away from `555` (e.g., `1551–1625` or `1551–1700` if `n = 150`, verified against **all** `logs/**/*.json`) and allocate a dedicated disjoint confirmatory synthetic range for `P19H-H3` (never reuse `7101–7150`).
3. **Increase `P19H-H2` Nested Source Count (`S = 15 → 25–30`):** Expand `conf_nested_src` from `15` to `25–30` independent sources so a perfectly calibrated estimator does not face a `23.1%` single-axis sampling-noise rejection risk on `[0.80, 1.25]`.
4. **Resolve Part A Weighting, Jacobian & Woodbury Spec (`PHASE_19H_MATHEMATICAL_ANALYSIS.md`):** Lock $\mathbf{G}_i = Q_{\text{epi}}^\top (I_K \otimes \psi_i^\top)$, require Cholesky-factored Woodbury for $\mathcal{I}_{\text{marg}}$, and specify evaluating `A1_wls_sandwich` with actual ECM interior weights $w_i = r_{i,0}$ vs `weights=None` and `conv_10` convergence.
5. **Specify Part B Oracle-Free `sigma_geo`, Dimensionality & Noise Scope:** Provide an explicit oracle-free estimator for `U_box` orientation uncertainty if Candidate (a) is pursued; document $O(\sqrt{K})$ tilt scaling, noiseless-observation scope, and hypercube generalization limits.
6. **Upgrade Exp-C & `P19H-H5` Calibration Protocol:** Add **Log Loss (NLL)** alongside Brier/ECE, add a **minimum coverage floor** (e.g., `>= 0.60`), restrict to low-DOF parametric/prior-odds-separated calibrators (drop 2D isotonic on `n = 20` sources), and specify the exact calibration split + Mondrian conditioning for `C4_conformal_p`.
7. **Complete `P19H-H4` & `P19H-H6` Guardrails:** Add `C4_rew_only` and a formal spec for `state_bound = 2.05` to `P19H-H4`; add a **per-condition non-regression guard** and **CVaR/worst-seed tail check** to `P19H-H6` (plus quantify the `ops_env.py` `C5` restart artifact).
8. **Clarify `P19H-H8` Stress-Ladder Parameters:** Lock Monte Carlo replicate count $M \ge 2000$ and explicit target budget $N = 120$ for Step 1 (`A0_19g_frozen` failure check).
9. **Add Cross-Hypothesis Multiplicity & 5-Way Uncertainty Governance:** Separate primary vs secondary hypotheses in the registry with explicit multiplicity handling, and clarify that Stage 2 will explicitly distinguish *insufficient evidence* from *genuine incompatibility* and report *unmodeled misspecification* limitations honestly.

*(Per Section 11 Stop Conditions, this review stops here for human approval. No code, registry, or seed files were modified.)*
