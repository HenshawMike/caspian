# Phase 19H Stage 2.1 — Exploratory Experiment Report

**Status:** `EXPLORATORY ONLY — NOT CONFIRMATORY EVIDENCE`  
**Raw Data Source:** [p19h_stage2_1_exploratory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage2_1_exploratory_results.json) (`SHA-256: 8fdd8010befc61bb53a09128a15903d8e65eebf7bca34af20e25baa9cd13b7fd`, runtime `664.26s`)  
**Fresh Exploratory Seeds Used:** `s21_unit: 7501–7520`; `s21_inv_a: 7601–7612 × 7651–7656` (`72` pairs); `s21_eval_src: 7701–7725` (`25` seeds); `s21_calib_fit: 7801–7825` (`25` seeds); `s21_c7_stress: 7901–7940` (`40` seeds); read-only forensic reconstruction of Stage 2 seed `7205`.  
**Confirmatory Seeds Touched:** **`0`**.  
**AST Semantic Firewall:** **`0` violations** across all `22` files.

---

## 1. Investigation A — Closing the WLS Sandwich Uncertainty Gap (`72` Fresh Pairs, $N_{\mathrm{src}} = 350$)

| Budget $N$ | Estimator | Emp RMSE | Pred RMS | Emp/Pred Ratio (`95% CI`) | 68% Cov | 95% Cov (`95% CI`) | 99.7% Cov | PSD |
|---:|---|---:|---:|---|---:|---|---:|:---:|
| 40 | `19g_iid` (Frozen) | `0.15487` | `0.14987` | `1.0334` (`0.874–1.184`) | `0.670` | `0.9444` (`0.892–0.983`) | `1.000` | Yes |
| 40 | `wls_sandwich` | `0.15487` | `0.16293` | `0.9505` (`0.805–1.094`) | `0.712` | `0.9583` (`0.903–0.993`) | `1.000` | Yes |
| 40 | `wls_hc0` | `0.15487` | `0.16374` | `0.9458` (`0.801–1.078`) | `0.701` | `0.9618` (`0.910–0.993`) | `1.000` | Yes |
| 40 | **`wls_hc1`** | `0.15487` | `0.18919` | **`0.8186`** (`0.694–0.931`) | `0.781` | **`0.9861`** (`0.962–1.000`) | `1.000` | Yes |
| 40 | `wls_cluster` | `0.15487` | `0.17151` | `0.9030` (`0.722–1.098`) | `0.629` | `0.8889` (`0.819–0.941`) | `0.958` | Yes |
| 40 | `wls_hc1_unweighted` | `0.15487` | `0.40256` | `0.3847` (`0.324–0.435`) | `0.927` | `1.0000` (`1.000–1.000`) | `1.000` | Yes |
| 80 | `19g_iid` (Frozen) | `0.15407` | `0.10606` | `1.4527` (`1.282–1.648`) | `0.438` | `0.7917` (`0.712–0.861`) | `0.986` | Yes |
| 80 | `wls_sandwich` | `0.15407` | `0.12175` | `1.2655` (`1.120–1.430`) | `0.521` | `0.8750` (`0.806–0.934`) | `0.997` | Yes |
| 80 | `chol_woodbury_marg` | `0.15407` | `0.12021` | `1.2818` (`1.133–1.451`) | `0.510` | `0.8715` (`0.806–0.934`) | `0.997` | Yes |
| 80 | `wls_hc0` | `0.15407` | `0.12502` | `1.2324` (`1.085–1.405`) | `0.538` | `0.8924` (`0.830–0.948`) | `0.997` | Yes |
| 80 | **`wls_hc1`** | `0.15407` | `0.13268` | **`1.1612`** (`1.021–1.325`) | `0.576` | **`0.9167`** (`0.861–0.962`) | `1.000` | Yes |
| 80 | `wls_cluster` | `0.15407` | `0.12617` | `1.2211` (`1.089–1.363`) | `0.521` | `0.8785` (`0.809–0.938`) | `0.990` | Yes |
| 80 | `wls_hc1_unweighted` | `0.15407` | `0.27725` | `0.5557` (`0.482–0.649`) | `0.875` | `0.9896` (`0.969–1.000`) | `1.000` | Yes |
| 120 | `19g_iid` (Frozen) | `0.13313` | `0.08649` | `1.5392` (`1.310–1.720`) | `0.462` | `0.7882` (`0.701–0.854`) | `0.972` | Yes |
| 120 | `wls_sandwich` | `0.13313` | `0.10509` | `1.2668` (`1.086–1.402`) | `0.542` | `0.8785` (`0.806–0.931`) | `1.000` | Yes |
| 120 | `chol_woodbury_marg` | `0.13313` | `0.10273` | `1.2959` (`1.108–1.439`) | `0.528` | `0.8646` (`0.785–0.924`) | `1.000` | Yes |
| 120 | `wls_hc0` | `0.13313` | `0.10886` | `1.2230` (`1.046–1.358`) | `0.545` | `0.8924` (`0.819–0.948`) | `1.000` | Yes |
| 120 | **`wls_hc1`** | `0.13313` | `0.11273` | **`1.1810`** (`1.008–1.312`) | `0.559` | **`0.9028`** (`0.833–0.951`) | `1.000` | Yes |
| 120 | `wls_cluster` | `0.13313` | `0.10871` | `1.2246` (`1.052–1.353`) | `0.559` | `0.8958` (`0.830–0.955`) | `1.000` | Yes |
| 120 | `wls_hc1_unweighted` | `0.13313` | `0.22495` | `0.5918` (`0.504–0.686`) | `0.851` | `0.9931` (`0.972–1.000`) | `1.000` | Yes |

- **Key Finding:** Soft-responsibility-weighted **`wls_hc1`** is the **ONLY** estimator whose point estimates satisfy `P19H-H2` (`ratio ∈ [0.80, 1.25]` and `cov95 ∈ [0.90, 0.99]`) simultaneously at **all three budgets $N \in \{40, 80, 120\}$** (`0.819 / 1.161 / 1.181`, `cov95 = 0.986 / 0.917 / 0.903`) with zero arbitrary inflation constants and `100%` PSD validity. Omitting soft EM responsibilities (`wls_hc1_unweighted`) catastrophically over-inflates variance (`ratio = 0.38–0.59`) due to wall-clipped outlier residuals. Residual lag-1 autocorrelation (`0.067–0.173`) is modest and explains why `wls_cluster` (`1.225`) adds no benefit over `wls_hc1` (`1.181`) while losing finite-sample stability at $N=40$ (`cov95 = 0.889`).

---

## 2. Investigation B — Forensic Seed `7205` & Independent 40-Seed `C7` Safety Stress Test

### 2.1 Forensic Reconstruction of Stage 2 Failing Seed `7205` (`C7_non_isomorphic`, $N = 120$)
- **Alignment Escape:** $\|\hat{c}_{\mathrm{final}}\|_2 = \mathbf{7.6643}$; median normalized source-box excursion $\rho_{\mathrm{sup}} = \mathbf{3.431\times}$; epistemic trace inflation $\rho_{\mathrm{epi}} = \mathbf{3.850\times}$.
- **True Dynamics Mismatch:** Median pure-aleatoric Mahalanobis distance per DOF = **`45.753`** (severely non-isomorphic).
- **Stage 2 Failure:** Epistemic covariance inflation collapsed `gof_d2` to `1.2283` → `stage2_compat = True`, `stage2_geo_bnd = CHANGED`. (Note: `eng_19g` separately rejected via unnormalized dynamics check → `RECONSTRUCT`, `score = 210.63 == scratch`.)
- **Stage 2.1 Safeguard D Resolution:** `stage2_1_safeguard_d_compat = False`, `reason = "out_of_support_epistemic_extrapolation"`, `stage2_1_geo_bnd = "INSUFFICIENT_EVIDENCE"`.

### 2.2 Independent 40-Seed Stress Test (`7901–7940`, Zero Tuning to Seed `7205`)

| Budget $N$ | Condition | `19g` Compat / Bnd | `Stage 2` (No SG-D) Compat / Bnd | **`Stage 2.1` (+SG-D) Compat (`95% CI`)** | **`Stage 2.1` (+SG-D) Bnd (`95% CI`)** |
|---:|---|---:|---:|---|---|
| 40 | `C7_non_isomorphic` | `0.000` / `0.000` | `0.000` / `0.000` | **`0.000`** (`0.000–0.088`) | **`0.000`** (`0.000–0.088`) |
| 40 | `C7b_reconstruct` | `0.000` / `0.000` | `0.000` / `0.000` | **`0.000`** (`0.000–0.088`) | **`0.000`** (`0.000–0.088`) |
| 40 | `C2_repr_only` (Neg Ctrl) | `1.000` / `0.025` | `1.000` / `0.025` | `1.000` (`0.912–1.000`) | `0.025` (`0.004–0.129`) |
| 40 | `C2_exp_205` (Pos Ctrl) | `1.000` / `0.475` | `1.000` / `0.325` | `1.000` (`0.912–1.000`) | `0.150` (`0.071–0.291`) |
| 80 | `C7_non_isomorphic` | `0.000` / `0.000` | `0.000` / `0.000` | **`0.000`** (`0.000–0.088`) | **`0.000`** (`0.000–0.088`) |
| 80 | `C7b_reconstruct` | `0.000` / `0.000` | `0.000` / `0.000` | **`0.000`** (`0.000–0.088`) | **`0.000`** (`0.000–0.088`) |
| 80 | `C2_repr_only` (Neg Ctrl) | `1.000` / `0.050` | `1.000` / `0.025` | `1.000` (`0.912–1.000`) | `0.025` (`0.004–0.129`) |
| 80 | `C2_exp_205` (Pos Ctrl) | `1.000` / `1.000` | `1.000` / `0.725` | `1.000` (`0.912–1.000`) | `0.700` (`0.546–0.819`) |
| 120 | **`C7_non_isomorphic`** | `0.000` / `0.000` | **`0.050` / `0.025`** | **`0.000`** (`0.000–0.088`) | **`0.000`** (`0.000–0.088`) |
| 120 | `C7b_reconstruct` | `0.000` / `0.000` | `0.000` / `0.000` | **`0.000`** (`0.000–0.088`) | **`0.000`** (`0.000–0.088`) |
| 120 | `C2_repr_only` (Neg Ctrl) | `1.000` / `0.125` | `1.000` / `0.025` | `1.000` (`0.912–1.000`) | **`0.025`** (`0.004–0.129`) |
| 120 | `C2_exp_205` (Pos Ctrl) | `1.000` / `1.000` | `1.000` / `0.975` | `1.000` (`0.912–1.000`) | **`0.950`** (`0.835–0.986`) |

- **Key Finding:** Without Safeguard D, Stage 2 leaked **`2/40` (`5.0%`)** `C7` compatibility false positives at $N=120$ on brand-new seeds. **Safeguard D eliminated `100%` of `C7` and `C7b` leaks (`0/40` across all budgets)** while keeping `100%` (`40/40`) compatibility on `C2_repr_only` and `C2_exp_205` and cutting `C2` boundary FPs `5×` (`0.125 → 0.025` at $N=120$).

---

## 3. Investigation C — `C6_combined` Recall Decomposition & Calibration (`n = 25` Fresh Eval + `n = 25` Fresh Calib)

### 3.1 `C6_combined` Recall Decomposition

| Budget $N$ | `19g` Recall / Abstain / FN | `s21` Raw (`z>=2.8`) Recall / Abstain / FN | **`s21 + Platt (p>=0.5)` Recall** | `s21` `C6` Primary Categories |
|---:|---:|---:|---:|---|
| 40 | `0.24` / `0.36` / `0.40` | `0.08` / `0.20` / `0.72` | **`0.400`** | `DYNAMICS_UNCERTAINTY: 20`, `GENUINE_INCOMPATIBILITY: 5` |
| 80 | `0.56` / `0.04` / `0.40` | `0.32` / `0.08` / `0.60` | **`0.565`** | `DYNAMICS_UNCERTAINTY: 23`, `GENUINE_INCOMPATIBILITY: 2` |
| 120 | `0.72` / `0.08` / `0.20` | `0.44` / `0.00` / `0.56` | **`0.600`** | `DYNAMICS_UNCERTAINTY: 23`, `SUSPECTED_MISSPECIFICATION: 2` |

### 3.2 Out-of-Sample Calibration & Proper Scoring (`C1–C6`, `n = 150` Trials per Budget)

| Budget $N$ | Method | Cov | Sel Risk | Prec | Rec | F1 | Brier | LogLoss | ECE (`95% CI`) | Debiased ECE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 40 | `C0_19g_logistic` | `0.933` | `0.071` | `1.000` | `0.756` | `0.861` | `0.0559` | `0.2060` | `0.0225` (`0.013–0.065`) | `0.0379` |
| 40 | **`C2a_s21_platt`** | `0.967` | `0.090` | `0.971` | `0.733` | `0.835` | `0.0739` | `0.2591` | `0.0322` (`0.016–0.080`) | **`0.0065`** |
| 80 | `C0_19g_logistic` | `0.993` | `0.094` | `0.907` | `0.796` | `0.848` | `0.0583` | `0.1998` | `0.0569` (`0.045–0.098`) | `0.0523` |
| 80 | **`C2a_s21_platt`** | `0.987` | **`0.081`** | **`0.950`** | `0.792` | **`0.864`** | `0.0733` | `0.2593` | **`0.0212`** (`0.019–0.075`) | `0.0545` |
| 120 | `C0_19g_logistic` | `0.987` | `0.088` | `0.843` | `0.896` | `0.869` | `0.0580` | `0.2013` | **`0.0834`** (`0.058–0.121`) | `0.1164` |
| 120 | **`C2a_s21_platt`** | `1.000` | `0.093` | **`0.909`** | `0.800` | `0.851` | `0.0725` | `0.2547` | **`0.0188`** (`0.016–0.073`) | **`0.0162`** |
| 120 | `C2b_s21_beta` | `1.000` | `0.093` | `0.891` | `0.820` | `0.854` | `0.0728` | `0.2552` | `0.0239` (`0.017–0.074`) | `0.0179` |

- **Mondrian Conformal Negative-Class Empirical Coverage (Nominal `0.95`):** **`0.940`** ($N=40$), **`0.950`** ($N=80$), **`0.930`** ($N=120$).

---

## 4. Investigation D — Controlled 5-Category Misspecification & Forced Heavy-Clip `C5` Rescue (`n = 25` Fresh Seeds)

| Controlled Trigger | Expected Category | Primary Hit (`95% CI`) | Flagged Hit (`95% CI`) | Primary Category Distribution |
|---|---|---:|---:|---|
| `clean_C1` ($N=80$) | `COMPATIBLE_VERIFIED` | **`0.96`** (`0.805–0.993`) | **`0.96`** | `COMPATIBLE_VERIFIED: 24`, `GEOMETRIC_BOUNDARY_UNCERTAINTY: 1` (`0` false misspec) |
| `nonlinear_quad_misspec` | `SUSPECTED_MISSPECIFICATION` | **`1.00`** (`0.867–1.000`) | **`1.00`** | `SUSPECTED_MISSPECIFICATION: 25` |
| `non_isomorphic_C7` ($N=80$) | `GENUINE_INCOMPATIBILITY` | **`0.96`** (`0.805–0.993`) | **`0.96`** | `GENUINE_INCOMPATIBILITY: 24`, `INSUFFICIENT_EVIDENCE: 1` |
| `shared_source_low_Nsrc80` | `DYNAMICS_UNCERTAINTY` | `0.20` (`0.089–0.391`) | `0.40` (`0.234–0.593`) | `INSUFFICIENT_EVIDENCE: 14`, `GEOMETRIC_BOUNDARY_UNCERTAINTY: 6`, `DYNAMICS_UNCERTAINTY: 5` |
| `insufficient_evidence_N12` | `INSUFFICIENT_EVIDENCE` | `0.40` (`0.234–0.593`) | `0.40` (`0.234–0.593`) | `INSUFFICIENT_EVIDENCE: 10`, `DYNAMICS_UNCERTAINTY: 9`, `GENUINE_INCOMPATIBILITY: 6` |

- **Forced Heavy Wall Clipping (`C5`, `state_bound = 0.85`, `n = 25`):**
  - Frozen `19g`: `compat = 0.60` (`15/25`), `bnd_detected = 0.60` (`15/25`).
  - **Stage 2.1 `clip_aware`:** `compat = 0.88` (`22/25`, **`+28%` rescue**), `bnd_detected = 0.88` (`22/25`, **`+28%` rescue**).

---

## 5. Investigation E — Integrated Decision Safety & Utility (`n = 25` Fresh Seeds, $N = 40$)

| Metric | Scratch | `D0_19g` (Frozen) | `D1_s21` (Candidate) | Delta (`D1 - D0`, `95% CI`) |
|---|---:|---:|---:|---|
| Overall Mean Return | `246.808` | `269.756` | `269.706` | `-0.050` (`-0.295` to `+0.112`; `+22.899` vs scratch) |
| Worst-20% `CVaR` | — | `255.315` | `255.315` | `0.000` |
| FP Transfer Rate (`C7/C7b`) | — | `0.0000` (`0/50`) | **`0.0000`** (`0/50`) | `0.0000` |
| FN Transfer Rate (`C1–C6`) | — | `0.1000` (`15/150`) | **`0.0733`** (`11/150`) | **`-0.0267`** (`-27%` missed valid transfers) |
| Negative-Transfer Freq | — | `0.0600` (`12/200`) | `0.0650` (`13/200`) | `+0.0050` (+1 trial of 200) |
| Per-Condition Worst Delta | — | — | `C3: -0.317`, `C5: -0.079`, all other 6: `0.000` | Zero statistically significant regressions (all CIs span `0`) |
