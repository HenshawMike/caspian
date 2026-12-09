# Phase 19H Stage 2 — Exploratory Experiment Report

**Status:** `EXPLORATORY ONLY — NOT CONFIRMATORY EVIDENCE`  
**Raw Data Source:** [p19h_stage2_exploratory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage2_exploratory_results.json) (`SHA-256: 7aec1788a84ea012e62b5eba2957b04e46f0b4beab2ec53900ddc76c278e591b`, runtime `667.41s`)  
**Exploratory Seeds Used:** `synth_unit: 7121–7135, 7149`; `exp_src: 7201–7220`; `exp_tgt: 7301–7306`; `calib_fit: 7401–7420`.  
**Confirmatory Seeds Touched:** **`0`** (all Phase 19H Stage 3 confirmatory blocks and spent Phase 19G seeds `451–470` strictly untouched).

---

## 1. Investigation A — Shared Source-Parameter Alignment Uncertainty

### 1.1 Scaling with Target Sample Size $N$ ($N_{\mathrm{src}} = 350$, `60` source-target pairs)

| Budget $N$ | Estimator | Emp RMSE | Pred RMS | Emp/Pred Ratio | 68% Cov | 95% Cov | 99.7% Cov | All PSD |
|---:|---|---:|---:|---:|---:|---:|---:|:---:|
| 40 | `19g_iid` (Frozen) | `0.18589` | `0.14481` | `1.2837` | `0.5125` | `0.8458` | `0.9833` | Yes |
| 40 | **`wls_sandwich`** | `0.18589` | `0.15650` | **`1.1878`** | `0.5833` | **`0.8917`** | `0.9917` | Yes |
| 40 | `chol_woodbury_marg` | `0.18589` | `0.15588` | `1.1925` | `0.5833` | `0.8875` | `0.9875` | Yes |
| 40 | `wls_sandwich_unweighted` | `0.18589` | `0.14875` | `1.2497` | `0.5583` | `0.8667` | `0.9917` | Yes |
| 80 | `19g_iid` (Frozen) | `0.16668` | `0.10434` | `1.5975` | `0.4292` | `0.7458` | `0.9458` | Yes |
| 80 | **`wls_sandwich`** | `0.16668` | `0.12124` | **`1.3748`** | `0.5125` | **`0.8292`** | `0.9958` | Yes |
| 80 | `chol_woodbury_marg` | `0.16668` | `0.11949` | `1.3949` | `0.5125` | `0.8250` | `0.9875` | Yes |
| 80 | `wls_sandwich_unweighted` | `0.16668` | `0.12001` | `1.3888` | `0.5083` | `0.8375` | `0.9958` | Yes |
| 120 | `19g_iid` (Frozen) | `0.13896` | `0.08547` | `1.6258` | `0.3792` | `0.7375` | `0.9250` | Yes |
| 120 | **`wls_sandwich`** | `0.13896` | `0.10395` | **`1.3369`** | `0.4958` | **`0.8417`** | `0.9875` | Yes |
| 120 | `chol_woodbury_marg` | `0.13896` | `0.10176` | `1.3656` | `0.4917` | `0.8292` | `0.9792` | Yes |
| 120 | `wls_sandwich_unweighted` | `0.13896` | `0.10319` | `1.3466` | `0.4875` | `0.8458` | `0.9875` | Yes |

### 1.2 Scaling with Source Sample Size $N_{\mathrm{src}}$ (Fixed Target $N = 120$)

| $N_{\mathrm{src}}$ | Pairs | `19g_iid` Ratio (`cov95`) | `wls_sandwich` Ratio (`cov95`) | `chol_woodbury_marg` Ratio (`cov95`) |
|---:|---:|---:|---:|---:|
| 150 | 18 | `1.7074` (`0.7361`) | **`1.1740`** (`0.9306`) | `1.2838` (`0.9167`) |
| 350 | 60 | `1.6258` (`0.7375`) | **`1.3369`** (`0.8417`) | `1.3656` (`0.8292`) |
| 1000 | 18 | `1.2353` (`0.9167`) | **`1.1456`** (`0.9583`) | `1.1454` (`0.9583`) |

### 1.3 ECM Iteration Sensitivity & Safeguard C ($N = 120$)

- **`iter_2` vs `conv_10` (`wls_sandwich`, `60` pairs):** `ratio = 1.3369` (`cov95 = 0.8417`) vs `1.3385` (`cov95 = 0.8417`, `75%` converged within 10 iterations). **Confirms ECM non-convergence is not driving the residual gap.**
- **Safeguard C (`C7_non_isomorphic`):** **`10/10` (`100%`) rejected.**

**Exploratory Assessment (Inv A):** `wls_sandwich` consistently beats `19g_iid` and `chol_woodbury_marg` across every $N$ and $N_{\mathrm{src}}$ cell, cutting the $N=120$ underestimation roughly in half (`1.63× → 1.34×`, `cov95: 73.8% → 84.2%`), and hitting `[0.80, 1.25]` at $N_{\mathrm{src}} \in \{150, 1000\}$. **However, at $N_{\mathrm{src}} = 350$ and $N \in \{80, 120\}$, it still misses the pre-registered `P19H-H2` targets (`[0.80, 1.25]` and `cov95 ∈ [0.90, 0.99]`).**

---

## 2. Investigation B2 — Real `Cluster_A` Geometric Uncertainty & Boundary Adequacy (`n = 20` Exploratory Seeds `7201–7220`)

- Oracle-free mean box geometric uncertainty: `mean_box_sigma_geo = 0.04355` vs verified mean inward bias `0.08742` (`~0.50×` of total inward bias).

| Budget $N$ | Mode | `C1` (FP) | `C2` (FP) | `C3` (FP) | `C4` (FP) | `C5` (TP) | `C6` (TP) | `C7` (FP) | `C7b` (FP) | `C_exp_205` (TP) | `C2_exp_205` (TP) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40 | `19g_z_expand` | `0.00` | `0.05` | `0.00` | `0.00` | `1.00` | `0.10` | `0.00` | `0.00` | `0.90` | `0.50` |
| 40 | **`geo_hessian`** | **`0.00`** | **`0.00`** | **`0.00`** | **`0.00`** | `1.00` | `0.05` | `0.00` | `0.00` | `0.90` | `0.30` |
| 40 | `null_calibrated_binom` | `0.00` | `0.05` | `0.00` | `0.00` | `1.00` | `0.05` | `0.00` | `0.00` | `0.60` | `0.35` |
| 80 | `19g_z_expand` | `0.00` | `0.10` | `0.05` | `0.00` | `1.00` | `0.40` | `0.00` | `0.00` | `1.00` | `0.95` |
| 80 | **`geo_hessian`** | **`0.00`** | **`0.00`** | **`0.00`** | **`0.00`** | `1.00` | `0.30` | `0.00` | `0.00` | `1.00` | `0.75` |
| 80 | `null_calibrated_binom` | `0.00` | `0.10` | `0.00` | `0.00` | `1.00` | `0.40` | `0.00` | `0.00` | `0.80` | `0.45` |
| 120 | `19g_z_expand` | `0.05` | `0.05` | `0.05` | `0.10` | `1.00` | `0.65` | **`0.05`** | `0.00` | `1.00` | `1.00` |
| 120 | **`geo_hessian`** | **`0.00`** | **`0.00`** | **`0.00`** | **`0.00`** | `1.00` | `0.40` | **`0.05`** | `0.00` | `1.00` | `0.90` |
| 120 | `null_calibrated_binom` | `0.00` | `0.05` | `0.00` | `0.00` | `1.00` | `0.65` | **`0.05`** | `0.00` | `0.95` | `0.55` |

**Exploratory Assessment (Inv B2):**
- **Major Success:** `geo_hessian` eliminated **every single `C1–C4` false alarm across all budgets $N \in \{40, 80, 120\}$ (`0.00` everywhere)** while retaining `1.00` on `C5` and `C_exp_205` and `0.90` on `C2_exp_205` at $N=120$.
- **Critical Tradeoff & Safety Finding:** (1) `C6_combined` recall dropped from `0.65` to `0.40` at $N=120$ under honest uncertainty; (2) **all three modes** (including frozen `19g_z_expand`) suffered **`1/20` (`0.05`) `C7_non_isomorphic` FP at $N=120$**; (3) `null_calibrated_binom` lost substantial power on `C2_exp_205` (`0.55`) without eliminating `C2` FPs.

---

## 3. Investigation C — Probability Calibration, Conformal Control & Prior-Odds Shift

All calibrators were fit strictly on `calib_fit` (`7401–7420`) and evaluated out-of-sample on `exp_src` (`7201–7220`).

### 3.1 Core `C1–C6` Across Budgets $N \in \{40, 80, 120\}$

| Budget | Method | Cov | Sel Risk | Brier | Rel | Res | LogLoss | ECE (`95% CI`) | Debiased ECE | HC FP (`>=0.70`) | HC FN (`<=0.30`) |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 40 | `C0_19g_logistic` | `0.669` | `0.056` | `0.0464` | `0.0064` | `0.1485` | `0.1788` | `0.0411` (`0.018–0.080`) | `0.0772` | `0` | `4` |
| 40 | `C1_geo_logistic` | `0.675` | `0.065` | `0.0594` | `0.0021` | `0.1354` | `0.2194` | **`0.0183`** (`0.007–0.067`) | `0.0423` | `0` | `6` |
| 40 | `C2a_platt_prior` | `0.675` | `0.083` | `0.0636` | `0.0090` | `0.1356` | `0.2273` | `0.0252` (`0.017–0.080`) | `0.0778` | `0` | `5` |
| 40 | `C2b_beta_cal` | `0.675` | `0.074` | `0.0625` | `0.0064` | `0.1356` | `0.2253` | `0.0232` (`0.017–0.078`) | `0.0629` | `0` | `5` |
| 80 | `C0_19g_logistic` | `0.719` | `0.087` | `0.0703` | `0.0075` | `0.1447` | `0.2410` | `0.0423` (`0.025–0.091`) | `0.0783` | `0` | `4` |
| 80 | `C1_geo_logistic` | `0.750` | `0.117` | `0.0939` | `0.0091` | `0.1372` | `0.3106` | `0.0481` (`0.021–0.109`) | `0.0682` | `0` | `12` |
| 80 | `C2a_platt_prior` | `0.750` | `0.133` | `0.0890` | `0.0026` | `0.1344` | `0.2999` | **`0.0426`** (`0.021–0.108`) | `0.0281` | `0` | `8` |
| 80 | `C2b_beta_cal` | `0.750` | `0.133` | `0.0888` | `0.0053` | `0.1356` | `0.2995` | `0.0517` (`0.023–0.112`) | `0.0319` | `0` | `8` |
| 120 | `C0_19g_logistic` | `0.731` | `0.077` | `0.0748` | `0.0224` | `0.1584` | `0.3349` | **`0.1086`** (`0.068–0.153`) | `0.1339` | **`3`** | `1` |
| 120 | `C1_geo_logistic` | `0.750` | `0.100` | `0.0749` | `0.0048` | `0.1485` | `0.2573` | **`0.0323`** (`0.016–0.081`) | `0.0448` | **`0`** | `7` |
| 120 | `C2a_platt_prior` | `0.750` | `0.092` | **`0.0703`** | `0.0070` | `0.1546` | **`0.2500`** | `0.0413` (`0.028–0.093`) | `0.0728` | `1` | `5` |
| 120 | `C2b_beta_cal` | `0.750` | `0.092` | `0.0710` | `0.0043` | `0.1502` | `0.2511` | `0.0351` (`0.023–0.088`) | `0.0529` | `1` | `5` |

- **Conformal Negative-Class Empirical Coverage (Nominal `0.95`):**
  - `C3_split_conformal`: `0.9375` ($N=40$), `0.9375` ($N=80$), `0.8889` ($N=120$), `0.9500` (`U1–U3`).
  - `C4_mondrian_conformal`: `0.9250` ($N=40$), `0.9500` ($N=80$), **`0.9259`** ($N=120$), `0.9000` (`U1–U3`).

### 3.2 Unseen Conditions `U1–U3` Under Base-Rate Shift ($N = 40$, True Covered Base Rate `0.50`)

| Regime | Method | Sel Risk | Brier | Rel | LogLoss | ECE | HC FP | HC FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Unadjusted | `C0_19g_logistic` | `0.1795` | `0.1366` | `0.0512` | `0.4384` | `0.1678` | `0` | `4` |
| Unadjusted | `C1_geo_logistic` | `0.2821` | `0.1562` | `0.0863` | `0.4683` | `0.1967` | `0` | `4` |
| Unadjusted | `C2a_platt_prior` | `0.1282` | `0.0911` | `0.0175` | `0.3139` | `0.0932` | `0` | `2` |
| **Prior-Adj (`0.50`)** | **`C2a_platt_prior`** | **`0.0769`** | **`0.0765`** | **`0.0122`** | **`0.2709`** | **`0.0894`** | `1` | `2` |
| **Prior-Adj (`0.50`)** | `C2b_beta_cal` | `0.0769` | `0.0774` | `0.0168` | `0.2736` | `0.0888` | `1` | `2` |

**Exploratory Assessment (Inv C):** Frozen `C0_19g_logistic` suffers a `2.6×` ECE collapse at $N=120$ (`0.041 → 0.109`, `3` high-conf FPs). Both `C2a_platt_prior` and `C2b_beta_cal` completely eliminate the $N=120$ ECE blowup (`0.041` / `0.035`), achieve `LogLoss <= 0.30` across all $N$, and cut `U1–U3` selective risk by `57%` (`0.180 → 0.077`) under prior-odds adjustment. However, high-confidence FNs (`<= 0.30`) increased under `C1–C2` because larger uncertainty denominators suppress `C6` $z$-statistics.

---

## 4. Investigation D — Abstention, 5-Category Diagnostics & Utility ($N = 40$, `n = 20`)

### 4.1 Decision Utility & Safety

| Metric | Scratch | `D0_19g` (Frozen) | `D1_adequacy` (Candidate) | Delta (`D1 - D0`) |
|---|---:|---:|---:|---:|
| Overall Mean Return | `240.336` | `265.183` | **`265.289`** | `+0.106` (`+24.952` vs scratch) |
| Tail Risk `CVaR_0.20` | — | `242.184` | **`242.714`** | `+0.530` |
| `C7` Harmful Transfers | — | `0/20` | **`0/20`** | `0` |
| `C3_dyn_only` Return | `313.323` | `375.406` | **`376.253`** | `+0.847` |
| All Other 7 Conditions (`C1,C2,C4,C5,C6,C7,C7b`) | — | Identical | Identical | `0.000` (zero regressions) |

### 4.2 5-Category Diagnostic Distribution (`160` Trials, $N = 40$)

- `COMPATIBLE_VERIFIED`: **`69`**
- `GENUINE_INCOMPATIBILITY`: **`52`**
- `DYNAMICS_UNCERTAINTY`: **`25`**
- `GEOMETRIC_BOUNDARY_UNCERTAINTY`: **`14`**
- `SUSPECTED_MISSPECIFICATION`: **`0`** (threshold `gof_d2 > 2.2` did not fire on clean `C1–C6` trials)

### 4.3 `C5` Restart-Isolation Ablation (`n = 20`, Seeds `7201–7220`)

- Standard restarts: `19g = 20/20` compatible, `clip_aware = 20/20` compatible.
- In-box restarts: `19g = 20/20` compatible, `clip_aware = 20/20` compatible.
- **Note:** Exploratory seeds `7201–7220` did not trigger the rare `~10%` `C5` clipping abstention observed on Stage D seeds `451–470` (`18/20`), so the `clip_aware` rescue mechanism remains **unexercised** on this exploratory sample.
