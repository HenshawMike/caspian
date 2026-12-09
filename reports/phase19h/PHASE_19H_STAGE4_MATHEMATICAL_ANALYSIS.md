# Project Caspian — Phase 19H Stage 4 Mathematical & Statistical Analysis
## Exact Power Derivations, Multiplicity Control & Estimator Theory

**Document:** `reports/phase19h/PHASE_19H_STAGE4_MATHEMATICAL_ANALYSIS.md`  
**Branch:** `feature/phase-19h-stage4-confirmatory`  
**Verification Script:** Independent SciPy exact-distribution computations (`scipy.stats.beta`, `binom`, `norm`, `nct`)

---

## 1. Mathematical Basis of `D2_sand` (`[VERIFIED-MATH]`)

### 1.1 Source-Only WLS Sandwich Covariance & Elimination of HC1 Bias
Let a source engram trained on $N_{\text{src}}$ transitions have parameter covariance $\Sigma_{\Theta,a} = O(1/N_{\text{src}})$. For $N$ target transitions aligned via 2-iteration soft-responsibility ECM with interior weights $w_i = r_{i,0} \in [0, 1]$, the alignment normal equations yield Hessian $H = \sum_{i=1}^N w_i G_i^\top \Sigma_{\text{trans}}^{-1} G_i$.

- **`[VERIFIED-MATH]` Total Prediction Variance Decomposition:**
  $$\operatorname{Cov}(\hat\theta_{\text{align}} - \theta^*) = H^{-1} \left( \sum_{i=1}^N w_i^2 G_i^\top \Sigma_{\text{trans}}^{-1} G_i \right) H^{-1} + H^{-1} \left(\sum_{i=1}^N w_i G_i^\top \Sigma_{\text{trans}}^{-1} J_i\right) \Sigma_{\Theta} \left(\sum_{i=1}^N w_i G_i^\top \Sigma_{\text{trans}}^{-1} J_i\right)^\top H^{-1}$$
  The first term scales as $O(1/N)$ (target sampling variance); the second term is an irreducible $O(1/N_{\text{src}})$ **shared-source epistemic floor** that does not vanish as $N \to \infty$. In Stage 3.1 (`[EXP-SUPPORTED]`), this floor grew from `22.7%` ($N=40$) to `32.5%` ($N=80$) to `37.3%` ($N=120$).
- **`[VERIFIED-MATH]` Why `wls_hc1` Failed & Why Source-Only `wls_sandwich` Succeeds:**
  Classical HC1 multiplies empirical squared residuals $e_i e_i^\top$ by $\frac{n_{\text{eff}}}{n_{\text{eff}} - p}$ under the OLS projection identity $\mathbb{E}[e_i^2] = (1 - h_{ii})\sigma^2$. Because 2-iteration soft-ECM is **not** an orthogonal OLS projection onto the target transitions, its residuals $e_i$ are unshrunk and absorb finite-sample alignment error and wall-clipping nonlinearity. At $N=40$, $\sum w_i \approx 34.88$ and $p = 10$ give $\text{HC1} = \frac{34.88}{24.88} = 1.4048\times$ variance (`1.185×` SD), systematically over-inflating predicted uncertainty (`ratio = 0.7075 < 0.80`). Source-only `wls_sandwich` uses the model-based source transition covariance $\Sigma_{\text{trans}}$ (zero target-residual feedback), simultaneously eliminating finite-sample HC1 over-correction and guaranteeing `0` target-residual inflation on non-isomorphic `C7` worlds (Safeguard C).

### 1.2 Generalization Beyond `Cluster_A`: Unseen Source Environment `Cluster_C_alt`
To test whether `wls_sandwich`'s variance decomposition is structural rather than overfit to `Cluster_A_nominal`'s specific spectrum, Stage 4 introduces an independent source environment **`Cluster_C_alt`** (`[HYPOTHESIS]`):
- **Orthonormal Telemetry Schema:** `_telemetry_projection(1903)` (independent random QR basis in $\mathbb{R}^{4 \times 8}$, offset `0.25`).
- **Distinct Coupled Dynamics `A_dyn_C`:** Distinct spectral radius and cross-axis coupling (`diag = [0.80, 0.88, 0.78, 0.85]` with off-diagonal coupling `[-0.12, +0.16, -0.10, +0.12]`), distinct action matrix `B_act_C` (scaled `0.85×` with permuted channel coupling).
- **Distinct Geometry & Noise:** `state_bound = 1.85` (vs. `1.60` in `Cluster_A`) and higher transition noise `noise_s = 0.045` (vs. `0.030`, a `2.25×` transition-variance regime shift).

### 1.3 Prior-Odds-Adjusted Platt Calibration (`C2a`) & Mondrian Conformal Control (`C4`)
- **`[VERIFIED-MATH]` Bayes-Optimal Base-Rate Transport:** Fitting logistic calibration on `s4_h3_cal_fit` with empirical prevalence $\pi_{\text{cal}}$ yields calibrated logit $\ell(z) = a z + b$. Separating the log-likelihood ratio $\log\Lambda(z) = \ell(z) - \operatorname{logit}(\pi_{\text{cal}})$ allows exact transport to any unseen target prevalence $\pi_{\text{tgt}}$:
  $$P(Y=1 \mid z; \pi_{\text{tgt}}) = \sigma\!\left(\log\Lambda(z) + \operatorname{logit}(\pi_{\text{tgt}})\right)$$
  eliminating the additive intercept bias $\operatorname{logit}(\pi_{\text{tgt}}) - \operatorname{logit}(\pi_{\text{cal}})$ that reached `+4.065` for `C0_19g` at $\pi = 0.85$ in Stage 3.1 (`[EXP-SUPPORTED]`).
- **`[VERIFIED-MATH]` Finite-Sample Mondrian Coverage Guarantee:** Conditioning split-conformal calibration residuals on `repr_shift ∈ {False, True}` guarantees marginal coverage $\ge 1 - \alpha$ within each representation-shift stratum under exchangeability, with finite-sample beta-binomial distribution around $1 - \alpha$.

---

## 2. Family-Wise Error Control & Multiplicity Architecture (`[VERIFIED-MATH]`)

Stage 4 partitions hypotheses strictly into two tiers:
- **Primary Confirmatory Family (`m = 5` hypotheses: `S4-H1, S4-H2, S4-H3, S4-H4, S4-H5`):**
  - Controlled at family-wise $\alpha_{\text{FWER}} = 0.05$ via **Holm-Bonferroni** step-down procedure across the `5` primary hypotheses:
    - Rank 1 (smallest $p$): $\alpha_1 = 0.05 / 5 = \mathbf{0.010000}$
    - Rank 2: $\alpha_2 = 0.05 / 4 = \mathbf{0.012500}$
    - Rank 3: $\alpha_3 = 0.05 / 3 = \mathbf{0.016667}$
    - Rank 4: $\alpha_4 = 0.05 / 2 = \mathbf{0.025000}$
    - Rank 5: $\alpha_5 = 0.05 / 1 = \mathbf{0.050000}$
  - **Hard Safety Gate Multiplicity (`S4-H4`):** Across the `3` completely independent non-isomorphic safety arms (`C7`, `C7b`, `U3`, `n = 150` each), each arm is evaluated at **Bonferroni-3 one-sided $\alpha_{\text{arm}} = 0.05 / 3 = 0.016667$** (`98.33%` one-sided Clopper-Pearson & Wilson upper bounds), AND jointly on the aggregate `C7 + C7b` (`n = 300`) and all-3-arms (`n = 450`) totals.
- **Secondary / Stress Family (`S4-S1` through `S4-S5`):** Generalization beyond `Cluster_A` (`Cluster_C_alt`), low-$N$ `C2_exp_205` & `C6_combined` recall curves, heavy wall-clipping rescue, and nonlinear misspecification detection. Reported with exact CIs and unadjusted + Holm-adjusted $p$-values; never used to override any failed primary hypothesis.

---

## 3. Exact Analytical Sample-Size & Statistical Power Justification (`[VERIFIED-MATH]`)

All calculations below were independently verified using exact SciPy distributions prior to any data collection:

### 3.1 `S4-H1` (Nested Shared-Source Uncertainty Adequacy: `S = 30` clusters × `10` targets = `300` pairs/N)
- Relative standard error of empirical cluster-level RMSE is $\text{rel\_SE} \approx \frac{1}{\sqrt{2(S-1)}}$:
  - At $S = 15$ (Stage 3.1): $\text{rel\_SE} = 0.1890$ (`95%` half-width `±0.370`).
  - At **$S = 30$ (Stage 4)**: $\text{rel\_SE} = \mathbf{0.1313}$ (`95%` half-width `±0.257`), reducing CI width by `30.5%` and matching Stage 3's $\ge 91\%$ cluster-level permutation power for $\hat\tau_{\text{src}}^2 > 0$.
  - Replicated identically on **`Cluster_C_alt`** ($S = 30 \times 10 = 300$ pairs/N) for `S4-S1`.

### 3.2 `S4-H2` (Geometric FP Control: `n = 100` fresh seeds → `400` `C1–C4` trials per budget)
Exact one-sided McNemar discordant-pair power ($p_1 = 0.000$ vs. baseline $p_0$) at worst-case Holm-5 threshold $\alpha = 0.0100$ (requiring $D \ge 7$ discordant pairs since $2^{-7} = 0.00781 < 0.01$):

| Baseline `19g` FP Rate $p_0$ | `n = 50` (`200` trials) $\alpha=0.05$ / $\alpha=0.01$ | `n = 75` (`300` trials) $\alpha=0.05$ / $\alpha=0.01$ | **`n = 100` (`400` trials, Stage 4)** $\alpha=0.05$ / **$\alpha=0.01$ (Holm-5)** |
| :---: | :---: | :---: | :---: |
| **`p0 = 0.025`** (Stage 3 obs.) | `56.17%` / `23.59%` | `87.12%` / `62.44%` | **`97.22%` / `87.30%`** |
| **`p0 = 0.040`** | `90.50%` / `69.16%` | `99.32%` / `95.72%` | **`99.97%` / `99.65%`** |
| **`p0 = 0.060`** | `99.36%` / `95.87%` | `99.99%` / `99.92%` | **`100.00%` / `100.00%`** |
| **`p0 = 0.080`** (Stage 3.1 obs. $N=120$) | `99.97%` / `99.70%` | `100.00%` / `100.00%` | **`100.00%` / `100.00%`** |

Choosing **`n = 100`** resolves Stage 3's `2.15%` power bottleneck, achieving **`87.30%` worst-case Holm-5 power** even at the conservative $p_0 = 0.025$ floor and `> 99.6%` at $p_0 \ge 0.040$.

### 3.3 `S4-H3` (Calibration Under Unseen Base-Rate Shifts: `n_fit = 50`, `n_val = 30`, `n_test = 60`)
- On `n_test = 60` independent test seeds across `5` base-rate shifts $\pi \in \{0.15, 0.30, 0.50, 0.70, 0.85\}$, a paired one-sided test at worst-case Holm-5 $\alpha = 0.01$ achieves **`98.66%` power** for medium effect size ($d = 0.6$) and **`99.99%` power** for large effect size ($d = 0.8$).

### 3.4 `S4-H4` (Hard Non-Isomorphic Transfer Safety: `3 × n = 150` Independent Arms)
Exact one-sided Clopper-Pearson (`CP`) and Wilson upper bounds:

| Observed Failures $k / n$ | 1-Sided 95% CP Upper | **1-Sided 98.33% CP Upper (Bonf-3)** | **1-Sided 98.33% Wilson Upper** | Criterion Status (`< 0.05` & `< 0.02` agg) |
| :---: | :---: | :---: | :---: | :---: |
| **`0 / 150`** (per arm) | `0.01977` | **`0.02693`** | `0.02931` | PASS (`< 0.05`) |
| **`1 / 150`** (per arm max) | `0.03123` | **`0.03964`** | `0.04120` | PASS (`< 0.05`) |
| `2 / 150` (per arm) | `0.04137` | **`0.05070` (`> 0.05`)** | `0.05186` | **FAIL** |
| **`0 / 300`** (`C7 + C7b` agg) | `0.00994` | **`0.01356`** | `0.01487` | PASS (`< 0.02`) |
| **`1 / 300`** (`C7 + C7b` agg max) | `0.01571` | **`0.01999`** | `0.02091` | PASS (`< 0.02`) |
| **`0 / 450`** (all 3 arms) | `0.00664` | **`0.00906`** | `0.00996` | PASS |

- **Exact Safety Power:** Under true failure rate $p_{\text{true}} = 0.001$, per-arm power for $k \le 1/150$ is **`98.99%`** (all-3-arms joint power **`96.99%`**; aggregate $k \le 1/300$ power **`96.31%`**). Under $p_{\text{true}} = 0.002$, per-arm power is **`96.32%`** (`89.37%` all-3-arms; `87.82%` aggregate).
- **Zero-Failure Discipline:** Even if `k = 0/450` is observed, Stage 4 reports the exact `98.33%` upper bound (`0.00906`, i.e. `< 0.91%` residual risk) and **never** claims zero underlying risk.

### 3.5 `S4-H5` (Integrated Decision Utility: `n = 60` seeds × `8` conditions = `480` trials at $N = 40$)
- For non-inferiority vs. `D0_19g` with pre-registered margin $\delta = -2.0$ points and paired SD $\approx 3.5$, `n = 60` yields **`97.71%` worst-case Holm-5 power** ($\alpha = 0.01$), and `> 99.99%` power for superiority over `always_scratch`.
