# Project Caspian — Phase 19H Stage 3.1 Failure & Limitation Analysis
## Honest Dissection of Dominated Estimators, Edge Cases & Remaining Statistical Limits

**Document:** `reports/phase19h/PHASE_19H_STAGE3_1_FAILURE_ANALYSIS.md`  
**Branch / Base Commit:** `feature/phase-19h-uncertainty-adequacy` (`HEAD: b4d485e1b564b1ffe28f3cff7530b2e89b898528`)  
**Source Data:** `logs/phase19h/p19h_stage3_1_exploratory_results.json` (`SHA-256: b35abb8f8908ae20cf60c78335c659cdca57680ee956fe91986afc1cd97d07fb`)

---

## 1. Non-Retroactivity of Stage 3 Confirmatory Failures (`H1, H2, H3, H5`)

Stage 3.1 explains *why* `H1`, `H2`, `H3`, and `H5` failed to meet their locked Stage 3 criteria, but **does not retroactively convert any of those four Stage 3 verdicts to `MET`**:
- **`H1` (Stage 3 `NOT MET`):** Failed because the frozen `19g_iid` baseline ratio at $N=120$ was `1.129` (well below the pre-registered `> 1.50` threshold) — confirmed again in Stage 3.1 (`1.0394` on fresh seeds `8001–8015`). The shared-source variance floor is genuine (`37.3%` of total variance at $N=120$, `[EXP-SUPPORTED]`), but `19g_iid`'s error ratio at $N=120$ is ~`1.04–1.13×`, not `> 1.50×`.
- **`H2` (Stage 3 `NOT MET`):** Failed because the locked Stage 3 candidate (`wls_hc1`) over-corrected finite-sample variance at $N=40$ (`0.7349 < 0.80`). Stage 3.1 reproduces this exact failure (`0.7075 < 0.80`) and identifies the exact mathematical mechanism (`[VERIFIED-MATH]`).
- **`H3` (Stage 3 `NOT MET`):** Failed due to severe underpowering (`2.15%` Holm power at $n=30$ for $p_0 = 0.025 \to 0.000$), not a lack of effect.
- **`H5` (Stage 3 `NOT MET`):** Failed due to small-sample power on fixed-regime `U1–U3` shifts; Stage 3.1 demonstrates large gains (`5.3×–10.8×` ECE reduction) across wider base-rate shifts $\pi \in \{0.15, \dots, 0.85\}$, which remain exploratory until newly confirmed.

---

## 2. Dominated & Failed Estimators in Investigation A (`[VERIFIED-MATH]` & `[EXP-SUPPORTED]`)

Every alternative empirical-residual sandwich estimator tested in Investigation A failed at least one pre-registered adequacy bound (`emp_RMSE / pred_RMS ∈ [0.80, 1.25]` AND `cov95 ∈ [0.90, 0.99]`):

| Failed Estimator | Failing Budget(s) | Observed Failure | Root Mathematical Cause (`[VERIFIED-MATH]`) |
| :--- | :--- | :--- | :--- |
| **`wls_hc1`** (Stage 3 locked) | **$N = 40, 80, 120$** | Ratio = `0.7075 / 0.7269 / 0.7918` (all `< 0.80`); `cov95 = 0.986` at $N=40$ | Soft-ECM (2 iterations) does not project residuals onto an orthogonal OLS subspace; applying $\frac{\sum w_i}{\sum w_i - p} = 1.4048\times$ at $N=40$ double-counts finite-sample DOF loss on already unshrunk residuals. |
| **`wls_hc3`** | $N = 40, 80$ | Ratio = `0.7670 / 0.7513` (`< 0.80`) | $(1 - h_{ii})^{-2}$ leverage inflation compounds unshrunk ECM residuals, over-estimating SD by `~24–30%`. |
| **`wls_hc2`** | $N = 40, 80$ | Ratio = `0.7901 / 0.7615` (`< 0.80`) | $(1 - h_{ii})^{-1}$ leverage inflation still over-corrects non-OLS ECM residuals. |
| **`wls_hc0`** | $N = 80$ | Ratio = `0.7716` (`< 0.80`) | Even without DOF scaling, squared empirical ECM residuals $e_i e_i^\top$ include alignment estimation bias (`mean |bias| = 0.0107–0.0116`) and wall-clipping nonlinearity, inflating the meat matrix above true transition covariance. |
| **`wls_cluster`** | $N = 40$ | **`cov95 = 0.897`** (`< 0.90` under-coverage) | Small-cluster block aggregation ($G$ trajectory segments at $N=40$) suffers downward rank-deficiency bias in the clustered meat matrix, producing anti-conservative intervals. |
| **`19g_iid`** (frozen baseline) | $N = 120$ (structural) | `cov95 = 0.903` (borderline) and **0% shared-source accounting** | Structurally omits the $O(1/N_{\text{src}})$ shared-source epistemic variance (`37.3%` of total variance at $N=120$); degrades monotonically as $N \to \infty$. |

---

## 3. Remaining Operational & Statistical Limitations of Candidate `D2_sand`

Even with the winning candidate `D2_sand` (source-only `wls_sandwich` + Safeguard D + `geo_hessian` + `PriorOddsPlattCalibrator` + `MondrianConformal`), four honest limitations remain documented and unresolved:

1. **Low-$N$ Rotated-Expansion Recall (`C2_exp_205` at $N = 40$):**
   - `D2_sand` improves `C2_exp_205` recall at $N = 40$ from `0.18` (`D1_hc1`) to **`0.26`**, and reaches `0.74` at $N = 80$ and **`0.94`** at $N = 120$.
   - However, `0.26` at $N = 40$ remains fundamentally constrained by the identifiability coupling between simultaneous 4D rotation estimation ($\hat{R}$) and boundary expansion ($\Delta c$) at only `40` target transitions (`[EXP-SUPPORTED]`). This is an information-theoretic signal-to-noise floor, not a bug.
2. **Combined-Shift Recall (`C6_combined`):**
   - `D2_sand` achieves `0.10` ($N=40$), `0.40` ($N=80$), and `0.52` ($N=120$) on `C6_combined` (vs. `19g`'s `0.24 / 0.48 / 0.72`). The conservative gap is the direct price of eliminating `19g`'s `8.0%` `C1–C4` false positives and `6.0%` `C7` safety failures at $N=120$.
3. **Slight Low-Prevalence Brier Tradeoff at $\pi = 0.15$:**
   - At $\pi = 0.15$, `C2a_prior_adj` cuts `ECE` by `2.5×` (`0.0635 → 0.0257`) and improves Log Loss (`0.217 → 0.214`), but its Brier score is marginally higher than `C0_19g` (`0.0524` vs. `0.0502`, `+0.0022`) due to finite-sample variance in the `40`-seed Platt slope fit.
4. **Source-Cluster Bootstrap CI Width & Residual Non-Zero Bias:**
   - With `S = 15` exploratory source clusters, the 95% cluster-bootstrap CI on `wls_sandwich`'s ratio at $N=120$ is `[0.715, 1.070]`, reflecting irreducible cluster-level variance at small $S$. Furthermore, `mean |bias(Delta_c)| = 0.0092–0.0116` remains non-zero due to finite-sample box support underestimation.
   - **Actionable implication (`[HYPOTHESIS]`):** Any future confirmatory validation of `D2_sand` should use $S \ge 30$ nested source clusters for `H2` and $n \ge 100$ seeds for `H3` (`85.8%` Holm power at $p_0 = 0.025$).
