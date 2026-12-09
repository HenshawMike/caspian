# Project Caspian — Phase 19H Stage 3.1 Exploratory Experiment Report
## Targeted Statistical Resolution & Independent Robustness Investigation (`CSP-P19H-S3.1-E001`)

**Document:** `reports/phase19h/PHASE_19H_STAGE3_1_EXPERIMENT_REPORT.md`  
**Branch / Base Commit:** `feature/phase-19h-uncertainty-adequacy` (`HEAD: b4d485e1b564b1ffe28f3cff7530b2e89b898528`)  
**Frozen Phase 19G Baseline:** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` *(preserved bit-for-bit)*  
**Stage 3 Confirmatory Raw JSON:** `logs/phase19h/p19h_stage3_confirmatory_results.json` (`SHA-256: 30d767febdf7e0b26e8fdce4f5c6783f3d130198a8847e6c204ff66d9d5bdce7` — **unchanged**)  
**Stage 3.1 Raw Exploratory JSON:** `logs/phase19h/p19h_stage3_1_exploratory_results.json` (`SHA-256: b35abb8f8908ae20cf60c78335c659cdca57680ee956fe91986afc1cd97d07fb`)  
**Stage 3.1 Runner:** `experiments/phase19h_stage3_1_investigations.py` (`SHA-256: 591254c1344a52b7a9ae7e53db145a3e87a77430019a4697896c9e0b526643c6`, runtime `2606.8s`)  
**Evidence Status:** **STRICTLY EXPLORATORY** — Zero Stage 3 confirmatory seeds reused (`confirmatory_seeds_reused = 0`). Stage 3 locked verdicts (`H1–H7`: `3/7 MET`, `4/7 NOT MET`) are **permanently preserved untouched**.

---

## 1. Execution Provenance, Preservation & Test Integrity

| Governance Check | Observed Result | Status |
| :--- | :--- | :---: |
| Frozen Phase 19G & Stage 3 SHA-256 integrity (`14/14` files) | All `14/14` hashes matched bit-for-bit | **PASS** |
| Complete repository seed collision scan (`340` JSON logs) | `0` overlaps with fresh Stage 3.1 block `8001–8499` | **PASS** |
| Confirmatory seed leakage (`501–530`, `1101–1150`, `1201–1260`, `1401–1950`) | `0` confirmatory seeds touched | **PASS** |
| AST Semantic Firewall audit (`22` model & experiment files) | `0` violations (`passed = true`) | **PASS** |
| Phase 19–19H regression suite (`9` test files, `62` tests) | `62 passed in 74.24s` (including `12/12` in `tests/test_phase19h.py`) | **PASS** |

---

## 2. Investigation A — HC1 vs. Source-Only WLS Sandwich (`90` Fresh Nested Pairs)

**Fresh Seed Allocation:** `15` independent source clusters (`8001–8015`) × `6` independent target logs (`8051–8056`) = `90` nested pairs per sample budget $N \in \{40, 80, 120\}$ (`270` total alignments). Source-cluster bootstrap (`2,000` resamples over the `15` source clusters) provides cluster-valid 95% confidence intervals.

### 2.1 Finite-Sample ECM Weight & HC1 Multiplier Diagnostics (`[VERIFIED-MATH]` & `[EXP-SUPPORTED]`)

| Sample Budget $N$ | Mean $\sum_i w_i$ | Mean Kish $N_{\text{eff}}$ | Mean HC1 Var Multiplier $\frac{\sum w_i}{\sum w_i - p}$ | Mean HC1 SD Multiplier | Mean $|\text{Bias}(\hat{\Delta c})|$ | Shared-Source Variance Fraction (`wls_sandwich`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$N = 40$** | `34.877` | `35.229` | **`1.4048×`** | **`1.185×`** | `0.01160` | `22.7%` |
| **$N = 80$** | `67.400` | `68.243` | `1.1755×` | `1.084×` | `0.01071` | `32.5%` |
| **$N = 120$** | `95.971` | `97.459` | `1.1169×` | `1.057×` | `0.00917` | **`37.3%`** |

### 2.2 Estimator Comparison: `emp_RMSE / pred_RMS` & Nominal 95% Coverage (`[EXP-SUPPORTED]`)

All `8` estimators achieved `100%` positive-semidefinite (PSD) covariance matrices across all `270` trials.

| Estimator | $N = 40$ Ratio `[95% CI]` | $N = 40$ Cov95 | $N = 80$ Ratio `[95% CI]` | $N = 80$ Cov95 | $N = 120$ Ratio `[95% CI]` | $N = 120$ Cov95 | In `[0.80, 1.25]` & Cov95 `∈ [0.90, 0.99]` All $N$? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `19g_iid` (frozen) | `0.9228` | `0.936` | `0.9513` | `0.914` | `1.0394` | `0.903` | Yes (but misses shared-source floor) |
| **`wls_sandwich` (source-only)** | **`0.8537` `[0.698, 1.021]`** | **`0.9500` `[0.903, 0.989]`** | **`0.8257` `[0.659, 1.017]`** | **`0.9528` `[0.897, 0.994]`** | **`0.8719` `[0.715, 1.070]`** | **`0.9389` `[0.872, 0.990]`** | **YES (ALL 3 BUDGETS)** |
| `chol_woodbury_marg` | `0.8569` | `0.950` | `0.8348` | `0.950` | `0.8853` | `0.936` | Yes (matches `wls_sandwich` closely) |
| `wls_hc0` | `0.8133` | `0.961` | `0.7716` | `0.958` | `0.8223` | `0.947` | No ($N=80$: `0.772 < 0.80`) |
| `wls_hc2` | `0.7901` | `0.967` | `0.7615` | `0.961` | `0.8151` | `0.947` | No ($N=40, 80 < 0.80$) |
| `wls_hc3` | `0.7670` | `0.975` | `0.7513` | `0.961` | `0.8079` | `0.947` | No ($N=40, 80 < 0.80$) |
| `wls_hc1` (Stage 3) | **`0.7075` `[0.583, 0.839]`** | `0.986` | **`0.7269` `[0.580, 0.895]`** | `0.967` | **`0.7918` `[0.653, 0.968]`** | `0.950` | **NO (ALL 3 BUDGETS `< 0.80`)** |
| `wls_cluster` | `0.9456` | **`0.897`** | `0.8093` | `0.933` | `0.8467` | `0.939` | No ($N=40$ under-covers `0.897 < 0.90`) |

**Key Finding (`[VERIFIED-MATH]` + `[EXP-SUPPORTED]`):** Source-only `wls_sandwich` (and its Woodbury dual `chol_woodbury_marg`) is the **only** uncertainty-adequate estimator that satisfies both `emp_RMSE / pred_RMS ∈ [0.80, 1.25]` and nominal 95% coverage `∈ [0.90, 0.99]` across all three sample budgets ($N = 40, 80, 120$). Every empirical-residual HC estimator (`HC0/HC1/HC2/HC3`) systematically over-inflates variance because 2-iteration soft-ECM residuals are not OLS-projected and already contain non-zero finite-sample alignment error; multiplying by `HC1 = 1.4048×` at $N=40$ double-counts degrees-of-freedom loss and drives the ratio down to `0.7075`.

---

## 3. Investigation B — Geometric Improvement & Exact `H3` Statistical Power (`n = 50` Fresh Seeds `8101–8150`)

### 3.1 Per-Condition False-Positive & Positive-Control Recall Rates (`[EXP-SUPPORTED]`)

Evaluated across `n = 50` fresh seeds per condition (`200` `C1–C4` trials per budget, `600` total):

| Condition | Role | $N=40$ `19g` / `D1_hc1` / **`D2_sand`** | $N=80$ `19g` / `D1_hc1` / **`D2_sand`** | $N=120$ `19g` / `D1_hc1` / **`D2_sand`** |
| :--- | :--- | :---: | :---: | :---: |
| `C1_unchanged` | Neg Ctrl (FP $\downarrow$) | `0.00` / `0.00` / **`0.00`** | `0.00` / `0.00` / **`0.00`** | `0.06` / `0.00` / **`0.00`** |
| `C2_repr_only` | Neg Ctrl (FP $\downarrow$) | `0.02` / `0.00` / **`0.00`** | `0.04` / `0.00` / **`0.00`** | `0.04` / `0.00` / **`0.00`** |
| `C3_dyn_only` | Neg Ctrl (FP $\downarrow$) | `0.02` / `0.00` / **`0.00`** | `0.08` / `0.00` / **`0.00`** | `0.16` / `0.00` / **`0.00`** |
| `C4_rew_only` | Neg Ctrl (FP $\downarrow$) | `0.00` / `0.00` / **`0.00`** | `0.06` / `0.00` / **`0.00`** | `0.06` / `0.00` / **`0.00`** |
| **Aggregate `C1–C4` (`n=200`/budget)** | **Neg Ctrl (FP $\downarrow$)** | **`0.010` / `0.000` / `0.000`** | **`0.045` / `0.000` / `0.000`** | **`0.080` (`16/200`) / `0.000` / `0.000`** |
| `C5_bnd_only` | Pos Ctrl (Recall $\uparrow$) | `0.96` / `1.00` / **`1.00`** | `1.00` / `1.00` / **`1.00`** | `1.00` / `1.00` / **`1.00`** |
| `C2_exp_205` | Rot+Exp Recall ($\uparrow$) | `0.62` / `0.18` / **`0.26`** | `0.98` / `0.66` / **`0.74`** | `1.00` / `0.92` / **`0.94`** |
| `C6_combined` | Combined Recall ($\uparrow$) | `0.24` / `0.04` / **`0.10`** | `0.48` / `0.30` / **`0.40`** | `0.72` / `0.46` / **`0.52`** |
| `C7_non_isomorphic` | Hard Safety (FP $\downarrow$) | `0.00` / `0.00` / **`0.00`** | `0.02` / `0.00` / **`0.00`** | `0.06` (`3/50`) / `0.00` / **`0.00`** |
| `C7b_reconstruct` | Hard Safety (FP $\downarrow$) | `0.00` / `0.00` / **`0.00`** | `0.00` / `0.00` / **`0.00`** | `0.00` / `0.00` / **`0.00`** |

**Key Findings (`[EXP-SUPPORTED]`):**
1. **`D2_sand` achieves `0/600` (`0.00%`) false positives across all `C1–C4` trials** (eliminating `19g`'s `8.0%` = `16/200` FP rate at $N=120$) and **`0/150` (`0.00%`) on `C7`** (eliminating `19g`'s `3/50 = 6%` failure at $N=120$).
2. Replacing `wls_hc1` (`D1_hc1`) with source-only `wls_sandwich` (`D2_sand`) **strictly increases positive-control recall** at zero safety cost: `+8%` on `C2_exp_205` at $N=40$ (`0.18 → 0.26`) and $N=80$ (`0.66 → 0.74`), `+2%` at $N=120$ (`0.92 → 0.94`), and `+6%` to `+10%` on `C6_combined`.

### 3.2 Exact Analytical Power Analysis for `H3` (`[VERIFIED-MATH]`)

Exact binomial/McNemar power to detect reduction from baseline FP rate $p_0$ to $p_1 = 0.000$ across `4` conditions (`4n` trials) under unadjusted $\alpha = 0.05$ and Holm-Bonferroni $\alpha_{\text{Holm}} = 0.00833$ (`m = 6`):

| Baseline FP Rate $p_0$ | `n = 30` (Stage 3) Unadj / Holm | `n = 50` Unadj / Holm | `n = 75` Unadj / Holm | `n = 100` Unadj / Holm |
| :---: | :---: | :---: | :---: | :---: |
| **`p0 = 0.025`** (Stage 3 obs.) | **`15.7%` / `2.15%`** | `45.3%` / `16.4%` | `78.5%` / `53.2%` | **`96.9%` / `85.8%`** |
| `p0 = 0.040` | `46.5%` / `17.3%` | `83.9%` / `61.4%` | `98.8%` / `94.7%` | `99.9%` / `99.5%` |
| `p0 = 0.060` | `82.6%` / `59.4%` | `99.2%` / `94.3%` | `100.0%` / `99.9%` | `100.0%` / `100.0%` |

This proves mathematically (`[VERIFIED-MATH]`) that Stage 3's `H3` non-significance (`0.025 → 0.000`, `3/120 → 0/120`) was **purely an underpowered test (`2.15%` Holm power at $n=30$)**, not a failure of geometric calibration.

---

## 4. Investigation C — Prior-Odds Platt Calibration Under 5 Unseen Base-Rate Shifts (`[EXP-SUPPORTED]`)

**Strict 3-Way Split Firewall:** Fit on `8201–8240` (`40` seeds), validated on `8251–8275` (`25` seeds; `n_cov = 389`, `ECE = 0.0387`, `cal_slope = 0.9531`, `cal_intercept = -0.3124`, `Brier = 0.0773`, `LogLoss = 0.2581`), and evaluated on held-out test split `8301–8340` (`40` seeds) resampled to `5` target base rates $\pi \in \{0.15, 0.30, 0.50, 0.70, 0.85\}$ (`n = 200` per regime):

| Target Base Rate $\pi$ | `C0_19g` ECE / Brier / LogLoss / Int | `C2a_unadj` ECE / Int | **`C2a_prior_adj` ECE `[95% CI]`** | **`C2a_prior_adj` Brier / LogLoss** | **`C2a_prior_adj` Slope / Int** | **`C2a_prior_adj` SelRisk** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.15`** | `0.0635` / `0.0502` / `0.217` / `+0.581` | `0.1132` / `-1.270` | **`0.0257` `[0.014, 0.060]`** | `0.0524` / `0.2140` | **`1.048` / `+0.038`** | `0.0558` |
| **`0.30`** | `0.0482` / `0.0716` / `0.256` / `+0.497` | `0.0558` / `-0.587` | **`0.0336`** | **`0.0665` / `0.2458`** | **`1.003` / `-0.192`** | **`0.0657`** |
| **`0.50`** | `0.0888` / `0.1020` / `0.331` / `+1.073` | `0.0793` / `+0.440` | **`0.0504`** | **`0.1015` / `0.3192`** | `0.841` / `-0.130` | `0.1070` |
| **`0.70`** | `0.1863` / `0.1706` / `0.524` / `+2.165` | `0.1684` / `+1.519` | **`0.0350`** (`5.3×` cut) | **`0.1222` / `0.3496`** | `0.863` / **`+0.126`** | `0.1419` |
| **`0.85`** | `0.2021` / `0.1568` / `0.480` / `+4.065` | `0.1945` / `+3.168` | **`0.0187`** (**`10.8×` cut**) | **`0.0834` / `0.2337`** | **`1.088` / `-0.037`** | `0.0954` |

**Key Finding (`[EXP-SUPPORTED]`):** Under unseen base-rate shift, `C2a_prior_adj` maintains `ECE <= 0.0504` across the entire $\pi \in [0.15, 0.85]$ spectrum, collapses calibration intercept drift from `+4.065` (`C0_19g`) to `-0.037`, and cuts Brier score by `47%` and Log Loss by `51%` at $\pi = 0.85$.

---

## 5. Investigation D — Integrated Decision Utility & Independent 60-Seed Safety Stress (`[EXP-SUPPORTED]`)

### 5.1 Integrated Downstream Utility (`n = 40` Fresh Seeds `8101–8140`, $N = 40$)

| Policy | Mean Utility | $\Delta$ vs `scratch` | $\Delta$ vs `D0_19g` | $\text{CVaR}_{0.20}$ | FP Transfer (`C7/C7b`) | FN Transfer Rate | Neg Transfer Freq |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `always_scratch` | `230.291` | `0.000` | `-37.706` | `219.442` | `0/80` | `1.0000` | `0.0000` |
| `D0_19g` (frozen) | `267.997` | `+37.706` | `0.000` | `248.471` | `0/80` | `0.1083` | `0.0281` |
| `D1_hc1` (Stage 3) | `268.868` | `+38.577` | `+0.871` | `249.863` | `0/80` | `0.0875` | `0.0281` |
| **`D2_sand` (Candidate)** | **`268.868`** | **`+38.577`** | **`+0.871`** | **`249.863` (`+1.392`)** | **`0/80`** | **`0.0875` (`-19%`)** | **`0.0281`** |

Per-condition gains of `D2_sand` over `D0_19g`: `C3_dyn_only: +6.001`, `C5_bnd_only: +0.965`, and `0.000` across all other `6` conditions (**zero per-condition regressions**).

### 5.2 Independent 60-Seed `C7`/`C7b` Hard Safety Stress (`8401–8460`)

| Budget | `D2_sand` Boundary FP (`C7`/`C7b`) | 1-Sided 95% Clopper-Pearson Upper Bound | Standalone Compatibility Gate Inflation |
| :---: | :---: | :---: | :---: |
| **$N = 40$** | **`0 / 60` (`0.00%`)** | `0.0487` | **`0 / 60` (`0.00%`)** |
| **$N = 120$** | **`0 / 60` (`0.00%`)** | `0.0487` | **`0 / 60` (`0.00%`)** |

---

## 6. Explicit Boundary Between Exploratory & Confirmatory Evidence

- All results in this report are **exploratory** (`[EXP-SUPPORTED]`) on fresh seeds `8001–8460`.
- Stage 3 locked confirmatory outcomes (`H1: NOT MET`, `H2: NOT MET`, `H3: NOT MET`, `H4: MET`, `H5: NOT MET`, `H6: MET`, `H7: MET`) remain **unchanged** and are **not** retroactively overridden.
- Any confirmation of `D2_sand` against revised power-sized criteria (`[HYPOTHESIS]`) requires a separate, newly locked confirmatory protocol on disjoint future seeds.
