# Phase 19H Stage 2.1 — Failure Analysis

**Status:** `EXPLORATORY ONLY — NOT CONFIRMATORY EVIDENCE`

This report documents every failed hypothesis, residual trade-off, and unresolved limitation observed in Phase 19H Stage 2.1 without concealment.

---

## 1. Failed Hypotheses & Rejected Variants

1. **Unweighted Empirical Huber-White Sandwich (`wls_hc1_unweighted`) — FAILED / REJECTED:**
   - Omitting soft ECM interior responsibilities caused severe overestimation across all budgets (`ratio = 0.3847` at $N=40$, `0.5557` at $N=80$, `0.5918` at $N=120$) because wall-clipped target transitions produce large non-Gaussian residuals that explode the empirical outer-product meat $M_{\mathrm{HC0}}$.
   - **Conclusion:** Soft EM interior responsibilities are strictly mandatory for empirical Huber-White covariance estimation.
2. **Episode Cluster-Robust Sandwich (`wls_cluster`) — REJECTED IN FAVOR OF `wls_hc1`:**
   - Because residual lag-1 autocorrelation in `Cluster_A` is small (`0.067–0.173`), episode clustering ($G = N/20$) offered no bias reduction over `wls_hc1` (`1.2246` vs `1.1810` at $N=120$) while degrading finite-sample coverage at $N=40$ (`cov95 = 0.8889` vs `0.9861` for `wls_hc1`) due to having only $G=2$ clusters.
3. **Model-Based `wls_sandwich` Alone for Boundary Uncertainty — INSUFFICIENT AT $N = 80, 120$:**
   - Even on 72 fresh pairs, model-based `wls_sandwich` remained slightly outside `P19H-H2` at $N=80$ (`1.2655`, `cov95 = 0.875`) and $N=120$ (`1.2668`, `cov95 = 0.879`). It remains mandatory for the **Safeguard C dynamics compatibility gate** (zero target residuals), while `wls_hc1` takes over post-compatibility for alignment/boundary uncertainty.

---

## 2. Residual Trade-Offs & Unresolved Weaknesses

### 2.1 Low-Budget `C2_exp_205` Expansion Power at $N = 40$ (`0.475 → 0.150`)
- At $N = 40$, `wls_hc1`'s finite-sample degrees-of-freedom factor $\frac{N_{\mathrm{eff}}}{N_{\mathrm{eff}} - 10}$ increases `pred_rms` from `0.163` (`wls_sandwich`) to `0.189` (`ratio = 0.8186`, slightly conservative). Combined with `geo_hessian`, `C2_exp_205` recall at $N = 40$ dropped from `0.475` (`19g`) and `0.325` (`Stage 2`) to **`0.150`**, before recovering to `0.700` at $N = 80$ and `0.950` at $N = 120$.
- **Significance:** At $N = 40$ with $p = 10$ estimated alignment parameters, `wls_hc1` is near the edge of `[0.80, 1.25]` (`0.819`), trading low-$N$ subtle-expansion recall for strict Type-I error control (`C2` FP = `0.025`).

### 2.2 `C6_combined` Raw vs Platt-Calibrated Recall & Proper-Score Trade-Off
- Under frozen `19g` thresholds (`z >= 2.8`), `C6` recall at $N = 120$ dropped from `0.72` to `0.44`. Out-of-sample `PriorOddsPlattCalibrator` recovered `C6` recall to **`0.60`** at $N=120$ (and `0.565` at $N=80$, `0.400` at $N=40$) while cutting `ECE` by `4.4×` (`0.0834 → 0.0188`).
- **Honest Remaining Gap:** Overall Brier (`0.0725` vs `0.0580`) and Log Loss (`0.2547` vs `0.2013`) on `C1–C6` remain slightly higher for `C2a_s21_platt` than frozen `C0_19g_logistic` because honest uncertainty widens the score distribution on `C6` (lower `resolution`: `0.1535` vs `0.1777`), even though calibration (`reliability`: `0.0027` vs `0.0159`) and `ECE` (`0.0188` vs `0.0834`) are vastly superior.

### 2.3 Five-Category Label Priority Overlap (`shared_source_low_Nsrc80` & `insufficient_evidence_N12`)
- While `clean_C1` (`96%`), `nonlinear_quad_misspec` (`100%`), and `non_isomorphic_C7` (`96%`) achieved near-perfect classification, two boundary-case triggers showed label overlap:
  - `shared_source_low_Nsrc80` (`N_src = 80`) routed `14/25` (`56%`) to `INSUFFICIENT_EVIDENCE` (higher priority in `classify_five_categories`) and only `5/25` (`20%`) to primary `DYNAMICS_UNCERTAINTY`.
  - `insufficient_evidence_N12` (`N = 12`) routed `10/25` (`40%`) to `INSUFFICIENT_EVIDENCE`, `9/25` (`36%`) to `DYNAMICS_UNCERTAINTY`, and `6/25` (`24%`) to `GENUINE_INCOMPATIBILITY`.
- **Significance:** All `25/25` trials in both stress tests were safely abstained/rejected (zero false `COMPATIBLE_VERIFIED` acceptances!), but the priority hierarchy between `INSUFFICIENT_EVIDENCE` and `DYNAMICS_UNCERTAINTY` is blurred at extreme low sample sizes.

### 2.4 Negative-Transfer Frequency in Investigation E (`0.060 → 0.065`)
- In Investigation E (`n = 25` seeds × 8 conditions = `200` trials), `D1_s21` cut false-negative transfer rate by `27%` (`0.1000 → 0.0733`) with `0/50` `C7/C7b` false accepts and identical `CVaR_0.20` (`255.315`), but overall mean return was `-0.050` (`95% CI [-0.295, +0.112]`) with 1 additional negative-transfer trial (`13/200` vs `12/200`) on `C3`/`C5`. This is statistically indistinguishable from parity (`p > 0.5`), confirming Stage 2.1 improves uncertainty calibration and safety **without** regressing utility, while also showing that `clip_aware` rescue does not automatically yield large aggregate utility gains on standard `C5` (`state_bound = 1.15`).
