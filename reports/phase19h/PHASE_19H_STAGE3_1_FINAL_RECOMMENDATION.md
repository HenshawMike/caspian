# Project Caspian — Phase 19H Stage 3.1 Final Recommendation
## Candidate Estimator Selection, Governance Verdict & Next-Step Options

**Document:** `reports/phase19h/PHASE_19H_STAGE3_1_FINAL_RECOMMENDATION.md`  
**Branch / Base Commit:** `feature/phase-19h-uncertainty-adequacy` (`HEAD: b4d485e1b564b1ffe28f3cff7530b2e89b898528`)  
**Stage 3.1 Exploratory Verdict:** **`PASS`** *(Targeted Exploratory Resolution Complete; Ready for Human Review)*  
**Stage 3 Confirmatory Verdict Status:** **UNCHANGED (`CONDITIONAL PASS — PARTIAL VALIDATION`, `3/7 MET`, `4/7 NOT MET`)**

---

## 1. Stage 3.1 Verdict: `PASS`

Stage 3.1 achieved all four targeted scientific objectives without touching any confirmatory seed, modifying any frozen Phase 19G default, or overwriting any Stage 3 artifact:

1. **Investigation A (`[VERIFIED-MATH]` + `[EXP-SUPPORTED]`):** Mathematically proved and empirically confirmed on `90` fresh nested pairs (`8001–8015 × 8051–8056`) why `wls_hc1` failed Stage 3 `H2` (`ratio = 0.7075 / 0.7269 / 0.7918`, `HC1 = 1.4048×` at $N=40$ applied to unshrunk 2-iteration ECM residuals) and proved that **source-only `wls_sandwich`** is the unique uncertainty-adequate estimator across all three budgets (`ratio = 0.8537 / 0.8257 / 0.8719`, `cov95 = 0.9500 / 0.9528 / 0.9389`, `100%` PSD).
2. **Investigation B (`[VERIFIED-MATH]` + `[EXP-SUPPORTED]`):** Proved Stage 3's `H3` miss was a `2.15%` Holm-power artifact (`n=30` at $p_0 = 0.025$), computed the exact power table (`n = 100` for `85.8%` Holm power), and verified **`0/600` (`0.00%`) `C1–C4` false positives** across `50` fresh seeds (`8101–8150`) alongside `+8%` recall gains on `C2_exp_205` ($N=40, 80$) and `+6–10%` on `C6_combined`.
3. **Investigation C (`[EXP-SUPPORTED]`):** Verified on a strict 3-way fresh split (`8201–8240` fit / `8251–8275` val / `8301–8340` test) across `5` unseen base-rate shifts $\pi \in \{0.15, 0.30, 0.50, 0.70, 0.85\}$ that **`PriorOddsPlattCalibrator`** keeps `ECE <= 0.0504` everywhere, cuts `ECE` by `5.3×` at $\pi=0.70$ and `10.8×` at $\pi=0.85$, and reduces Brier/LogLoss by up to `47%/51%`.
4. **Investigation D (`[EXP-SUPPORTED]`):** Confirmed **`D2_sand`** improves integrated downstream utility (`+0.871` vs `D0_19g`, `+38.577` vs `scratch`), improves tail risk (`CVaR_0.20`: `+1.392`), reduces FN transfer rate by `19%` (`0.1083 → 0.0875`), incurs `0` per-condition regressions, and achieves **`0/60` (`0.00%`)** false positives at both $N=40$ and $N=120$ on independent `C7`/`C7b` safety stress seeds (`8401–8460`).

---

## 2. Recommended Unified Candidate Architecture: `D2_sand`

For any subsequent Stage 4 confirmatory lock or Phase 20 integration (subject to human authorization), we recommend locking **`D2_sand`** as the unified Phase 19H candidate:

| Subsystem | Recommended Component (`D2_sand`) | Replaces (Stage 3 `D1_hc1`) | Mathematical Justification |
| :--- | :--- | :--- | :--- |
| **Dynamics Compatibility Gate** | Source-only `wls_sandwich` + Safeguard D (`enable_support_guard=True`, `adaptive_misspec_guard=True`) | Identical | Preserves `0/300` Stage 3 & `0/120` Stage 3.1 `C7/C7b` hard safety (`[VERIFIED-MATH]`). |
| **Post-Compatibility Alignment & Boundary Uncertainty** | **Source-only `wls_sandwich`** (consistent $w_i = r_{i,0}$, zero target-residual HC scaling) + oracle-free Lie-algebra **`geo_hessian`** | `wls_hc1` (retired) | Eliminates `1.4048×` finite-sample HC1 over-correction at $N=40$, achieving `[0.80, 1.25]` ratio & `[0.90, 0.99]` coverage across all $N$ while boosting `C2_exp_205` & `C6` recall. |
| **Out-of-Sample Calibration & Conformal Control** | **`PriorOddsPlattCalibrator` (`C2a`)** + **`MondrianConformalBoundaryDetector` (`C4`)** | Identical | Maintains `ECE <= 0.0504` across $\pi \in [0.15, 0.85]$ with near-unit calibration slope (`0.84–1.09`). |

**Retired / Discarded Estimators:** `wls_hc1`, `wls_hc2`, `wls_hc3`, `wls_hc0`, and `wls_cluster` are formally retired from candidate consideration (see [PHASE_19H_STAGE3_1_FAILURE_ANALYSIS.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/PHASE_19H_STAGE3_1_FAILURE_ANALYSIS.md)).

---

## 3. Proposed New Exploratory Hypotheses for Any Future Confirmatory Protocol (`[HYPOTHESIS]`)

The following hypotheses are **newly formulated exploratory proposals (`[HYPOTHESIS]`)** and do **not** alter Stage 3's locked `H1–H7` definitions or verdicts:

- **`P19H-S4-H1` (`[HYPOTHESIS]`):** Under $S \ge 30$ nested source clusters, source-only `wls_sandwich` (`D2_sand`) achieves `emp_RMSE / pred_RMS ∈ [0.80, 1.25]` and `cov95 ∈ [0.90, 0.99]` at all $N \in \{40, 80, 120\}$, while the shared-source variance fraction increases monotonically with $N$ ($\hat\tau_{\text{src}}^2 > 0$, permutation $p < 0.01$).
- **`P19H-S4-H2` (`[HYPOTHESIS]`):** On a power-sized confirmatory split of **`n = 100` fresh seeds** (`400` `C1–C4` trials per budget, giving `85.8%` Holm power at $p_0 = 0.025$), `D2_sand` reduces aggregate `C1–C4` false positives relative to frozen `19g` (Holm-Bonferroni $p < 0.05$) while preserving `C5 >= 0.95` and `C2_exp_205 >= 0.85` at $N=120$.
- **`P19H-S4-H3` (`[HYPOTHESIS]`):** Fit on a disjoint calibration split (`n >= 40`) and evaluated across held-out base-rate shifts $\pi \in \{0.15, 0.30, 0.50, 0.70, 0.85\}$, `PriorOddsPlattCalibrator` achieves `ECE <= 0.06` at all five shifts and reduces `ECE` relative to `C0_19g` and unadjusted Platt (paired bootstrap $p < 0.01$).
- **`P19H-S4-H4` (`[HYPOTHESIS]`):** Hard safety gate remains invariant: `k <= 1/150` false boundary positives and `0/150` harmful transfers on independent `C7`, `C7b`, and `U3` splits.

---

## 4. Governance Options for Human Decision (STOP Condition Active)

Per Stage 3.1 governance rules, execution **STOPS here** pending independent human review. Recommended paths forward:

1. **Option A — Commit Stage 3.1 Artifacts & Run Focused Stage 4 Confirmatory Lock of `D2_sand`:** Lock `P19H-S4-H1` through `H4` on fresh disjoint seeds (e.g., `8501+`) to obtain formal confirmatory proof of `D2_sand` before merging Phase 19H to `main`.
2. **Option B — Commit Stage 3.1 Artifacts & Accept Conditional Phase 19H Completion:** Freeze `D2_sand` as the documented opt-in Phase 19H uncertainty stack, keep Stage 3's `CONDITIONAL PASS` on record with Stage 3.1's exploratory resolution, and request separate human authorization before merging to `main` or opening Phase 20.
