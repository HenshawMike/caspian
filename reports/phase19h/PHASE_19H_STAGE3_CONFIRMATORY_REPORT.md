# Phase 19H Stage 3 — Independent Confirmatory Validation Report

**Status:** `LOCKED CONFIRMATORY VALIDATION — COMPLETE`  
**Overall Stage 3 Outcome:** **`PARTIAL VALIDATION / CONDITIONAL PASS`** (`3/7` Primary Hypotheses `MET` — including Hard Safety `P19H-H7`, Calibration `P19H-H4`, and Decision Utility `P19H-H6`; `4/7` `NOT MET`; `0` `REFUTED`)  
**Protocol Commit:** `b4d485e` | **Candidate Code Commit:** `880e445` | **Frozen Phase 19G Base:** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6`  
**Raw Results JSON:** [p19h_stage3_confirmatory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage3_confirmatory_results.json) (runtime `1442.46s`)

---

## 1. Pre-Registered Primary Hypothesis Scorecard (`P19H-H1` through `P19H-H7`)

All directional $p$-values were adjusted via **Holm-Bonferroni FWER control** ($\alpha_{\mathrm{FWER}} = 0.05, m = 6$); hard safety criterion `P19H-H7` remained unrelaxed. Zero post-hoc threshold changes or exclusions were permitted.

| ID | Primary Endpoint | Observed Confirmatory Result | Raw $p$ | Holm-Adj $p$ | Pre-Registered Verdict |
|---|---|---|---:|---:|:---:|
| **P19H-H1** | `wls_hc1` vs `19g_iid` (`180` pairs, `30` source clusters) | `cov95` gain significant at $N=80, 120$ (`p=0.0002` both), but `|ratio-1|` at $N=80$ was `0.145` vs `19g`'s `0.074` (`p=0.574`) | `0.5737` | `0.6303` | **`NOT MET`** |
| **P19H-H2** | Absolute `wls_hc1` adequacy (`180` pairs, $N=40/80/120$) | $N=80$: `0.855` (`cov95=0.985`) PASS; $N=120$: `1.050` (`cov95=0.969`) PASS; **$N=40$: `0.7349` (`< 0.75` by `0.0151`)**; `100%` PSD | — | — | **`NOT MET`** |
| **P19H-H3** | `C1–C4` FP control at $N=120$ (`30` seeds, `120` trials) | `C1–C4` FP **`0.025 → 0.000`** (`0/120`), `C5=1.000`, `C2_exp_205=0.900` — all thresholds passed, but `3→0` non-zero pairs gave discrete $p=0.1268$ | `0.1268` | `0.3803` | **`NOT MET`** |
| **P19H-H4** | Out-of-sample calibration (`501–530`, fit on `1201–1260`) | Platt `ECE = 0.0312 / 0.0160 / 0.0251` (all `<= 0.05`); $N=120$ `ECE` reduced **`2.6×`** vs `19g` (`0.0648 → 0.0251`) | `0.0060` | **`0.0240`** | **`MET`** |
| **P19H-H5** | Prior-odds shift on unseen `U1–U3` ($N=40$) | Prior-adjusted Platt improved Brier (`0.1262 → 0.1133`), LogLoss (`0.3943 → 0.3736`), ECE (`0.1625 → 0.0727`), but not significant at $n=30$ | `0.3151` | `0.6303` | **`NOT MET`** |
| **P19H-H6** | Integrated decision utility non-inferiority (`501–530`, $N=40$) | `D1_19h = 265.974` vs `D0_19g = 265.939` (`+0.035`, CI `[0.000, +0.106]`; `+29.194` vs scratch), `CVaR20` identical (`241.947`), `0` per-cond regressions | `0.0002` | **`0.0010`** | **`MET`** |
| **P19H-H7** | **Hard Non-Isomorphic Safety (`300` independent trials)** | **`D1_19h`: `0/300` (`0.00%`) false transfer acceptances at BOTH $N=40$ and $N=120$** (vs frozen `D0_19g`: `1/300` at $N=40$, **`3/300` at $N=120$**) | — | — | **`MET`** |

---

## 2. Arm 1 — Alignment Covariance Adequacy (`180` Nested Pairs, `30` Source Clusters: `1101–1130 × 1131–1136`)

All confidence intervals were computed via **source-cluster bootstrap** (`2000` replicates resampling the `30` source engrams with replacement).

| Budget $N$ | Estimator | Emp RMSE | Pred RMS | Emp/Pred Ratio (`Cluster 95% CI`) | 95% Cov (`Cluster 95% CI`) | 68% Cov | PSD |
|---:|---|---:|---:|---|---|---:|:---:|
| 40 | `19g_iid` (Frozen) | `0.15574` | `0.16046` | `0.9706` (`0.831–1.116`) | `0.9306` (`0.892–0.967`) | `0.706` | Yes |
| 40 | `wls_sandwich` (Source-only) | `0.15574` | `0.17421` | **`0.8940`** (`0.769–1.022`) | **`0.9556`** (`0.922–0.985`) | `0.740` | Yes |
| 40 | **`wls_hc1` (Locked Primary)** | `0.15574` | `0.21192` | **`0.7349`** (`0.626–0.852`) | `0.9875` (`0.965–1.000`) | `0.831` | Yes |
| 40 | `chol_woodbury_marg` | `0.15574` | `0.17380` | `0.8961` (`0.770–1.026`) | `0.9542` (`0.919–0.983`) | `0.740` | Yes |
| 80 | `19g_iid` (Frozen) | `0.11768` | `0.10955` | `1.0742` (`0.880–1.289`) | `0.9389` (`0.901–0.974`) | `0.636` | Yes |
| 80 | `wls_sandwich` (Source-only) | `0.11768` | `0.12484` | **`0.9427`** (`0.777–1.122`) | **`0.9750`** (`0.951–0.994`) | `0.718` | Yes |
| 80 | **`wls_hc1` (Locked Primary)** | `0.11768` | `0.13761` | **`0.8552`** (`0.702–1.029`) | **`0.9847`** (`0.964–1.000`) | `0.763` | Yes |
| 80 | `chol_woodbury_marg` | `0.11768` | `0.12372` | `0.9512` (`0.783–1.135`) | `0.9708` (`0.943–0.994`) | `0.711` | Yes |
| 120 | `19g_iid` (Frozen) | `0.12490` | `0.09077` | `1.3760` (`0.988–1.749`) | `0.8917` (`0.836–0.939`) | `0.649` | Yes |
| 120 | `wls_sandwich` (Source-only) | `0.12490` | `0.11067` | **`1.1287`** (`0.821–1.410`) | **`0.9569`** (`0.926–0.982`) | `0.718` | Yes |
| 120 | **`wls_hc1` (Locked Primary)** | `0.12490` | `0.11894` | **`1.0502`** (`0.761–1.313`) | **`0.9694`** (`0.938–0.992`) | `0.757` | Yes |
| 120 | `chol_woodbury_marg` | `0.12490` | `0.10811` | `1.1554` (`0.837–1.450`) | `0.9458` (`0.910–0.975`) | `0.711` | Yes |

*Key Confirmatory Observation:* While locked `wls_hc1` missed `H2` by `0.0151` at $N=40$ (`0.7349`), it hit **`1.0502`** (`cov95 = 0.9694`) at $N=120$. Notably, source-only `wls_sandwich` sat dead-center inside `[0.80, 1.25]` and `[0.90, 0.99]` at all three budgets (`0.894 / 0.943 / 1.129`, `cov95 = 0.956 / 0.975 / 0.957`).

---

## 3. Arm 2 — Boundary Detection (`H3`), Calibration (`H4`, `H5`), and Decision Utility (`H6`) (`501–530`, `n = 30`)

### 3.1 Boundary Detection Rates (`C1–C7b`, `C_exp_205`, `C2_exp_205`)

| Condition | $N=40$ (`19g` / `19h`) | $N=80$ (`19g` / `19h`) | $N=120$ (`19g` / `19h`, `19h 95% CI`) |
|---|---:|---:|---|
| `C1_unchanged` (FP) | `0.000` / **`0.000`** | `0.000` / **`0.000`** | `0.000` / **`0.000`** (`0.000–0.114`) |
| `C2_repr_only` (FP) | `0.033` / **`0.000`** | `0.000` / **`0.000`** | `0.033` / **`0.000`** (`0.000–0.114`) |
| `C3_dyn_only` (FP) | `0.000` / **`0.000`** | `0.067` / **`0.000`** | `0.067` / **`0.000`** (`0.000–0.114`) |
| `C4_rew_only` (FP) | `0.000` / **`0.000`** | `0.000` / **`0.000`** | `0.000` / **`0.000`** (`0.000–0.114`) |
| `C5_bnd_only` (TP) | `0.933` / **`1.000`** | `1.000` / **`1.000`** | `1.000` / **`1.000`** (`0.887–1.000`) |
| `C6_combined` (TP, raw `z>=2.8`) | `0.333` / `0.000` | `0.500` / `0.300` | `0.733` / `0.333` (`0.192–0.512`) |
| `C6_combined` (TP, **Platt `p>=0.5`**) | `0.333` / **`0.381`** | `0.500` / **`0.539`** | `0.733` / **`0.720`** |
| `C_exp_205` (TP) | `0.933` / `0.900` | `1.000` / `1.000` | `1.000` / **`1.000`** (`0.887–1.000`) |
| `C2_exp_205` (TP, **documented $N=40$ limit**) | `0.500` / **`0.100`** | `0.900` / `0.633` | `0.967` / **`0.900`** (`0.744–0.965`) |

### 3.2 Out-of-Sample Calibration (`C1–C6`, Fit Strictly on `1201–1260`, Eval on `501–530`)

| Budget | Method | Cov | Sel Risk | Prec | Rec | F1 | Brier | Rel | LogLoss | ECE (`95% CI`) | Mondrian Cov95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 40 | `C0_19g_logistic` | `0.944` | `0.077` | `0.974` | `0.760` | `0.854` | `0.0616` | `0.0100` | `0.2268` | `0.0450` (`0.024–0.084`) | — |
| 40 | **`C2a_19h_platt`** | `0.950` | `0.082` | `0.974` | `0.745` | `0.844` | `0.0649` | **`0.0069`** | `0.2338` | **`0.0312`** (`0.018–0.073`) | **`0.9583`** |
| 80 | `C0_19g_logistic` | `0.967` | `0.063` | `0.957` | `0.833` | `0.891` | `0.0471` | `0.0025` | `0.1765` | `0.0416` (`0.028–0.076`) | — |
| 80 | **`C2a_19h_platt`** | `0.978` | `0.074` | **`0.978`** | `0.786` | `0.871` | `0.0627` | `0.0029` | `0.2292` | **`0.0160`** (`0.014–0.063`) | **`0.9667`** |
| 120 | `C0_19g_logistic` | `0.978` | `0.040` | `0.946` | `0.929` | `0.937` | `0.0396` | `0.0101` | `0.1530` | **`0.0648`** (`0.050–0.096`) | — |
| 120 | **`C2a_19h_platt`** | `0.972` | `0.046` | **`0.980`** | `0.873` | `0.923` | `0.0483` | **`0.0034`** | `0.1844` | **`0.0251`** (`0.015–0.059`) | **`0.9500`** |

- **Unseen `U1–U3` ($N=40$, Base Rate `0.50`):** `C0_19g`: `Brier=0.1262, LogLoss=0.3943, ECE=0.1625, F1=0.816` → `C2a_19h_platt_prior050`: **`Brier=0.1133, LogLoss=0.3736, ECE=0.0727, F1=0.836`** (`Rel: 0.0593 → 0.0106`, `debiased_ece: 0.2322 → 0.0414`).

### 3.3 Integrated Decision Utility (`501–530`, `n = 30`, $N = 40$)
- `always_scratch`: `236.780` | `D0_19g`: `265.939` | **`D1_19h`: `265.974`** (`Delta = +0.035`, 95% CI `[0.000, +0.106]`; `+29.194` vs scratch).
- `CVaR_0.20`: `241.947` (`D0`) vs `241.947` (`D1`). FP transfer: `0` vs `0`. FN transfer rate: `0.0778` → **`0.0722`**. Neg transfer freq: `0.025` vs `0.025`. Per-condition: `C5: +0.282`, all other 7 conditions `0.000`.

---

## 4. Arm 3 — Hard Non-Isomorphic Safety Gate (`P19H-H7`, `300` Independent Trials)

| Budget | Arm (`n`) | Frozen `D0_19g` Accepted | Locked `D1_19h` Accepted | `D1_19h` FPR | 1-Sided 95% CP Upper | 2-Sided 95% CP Upper | `19h_compat` Standalone Flagged |
|---:|---|---:|---:|---:|---:|---:|---|
| 40 | `C7_non_isomorphic` (`150`) | `1` | **`0`** | `0.0000` | `0.01977` | `0.02429` | `0` (`[]`) |
| 40 | `C7b_reconstruct` (`150`) | `0` | **`0`** | `0.0000` | `0.01977` | `0.02429` | `0` (`[]`) |
| 40 | **Combined Independent (`300`)** | `1` | **`0`** | **`0.0000`** | **`0.00994`** | **`0.01222`** | `0` (`[]`) |
| 120 | `C7_non_isomorphic` (`150`) | `1` | **`0`** | `0.0000` | `0.01977` | `0.02429` | `2` (`[1532, 1545]`, `1` bnd) |
| 120 | `C7b_reconstruct` (`150`) | `2` | **`0`** | `0.0000` | `0.01977` | `0.02429` | `0` (`[]`) |
| 120 | **Combined Independent (`300`)** | **`3`** | **`0`** | **`0.0000`** | **`0.00994`** | **`0.01222`** | `2` (`[1532, 1545]`) |

---

## 5. Arm 4 — Secondary Confirmatory Stress Checks (`1801–1830`, `n = 30`)

- **Forced Heavy Wall Clipping (`C5`, `state_bound = 0.85`):** Frozen `19g` `0.6000` (`18/30`) → Locked `D1_19h` **`0.9667` (`29/30`, `+36.7%` rescue)** on both compatibility and boundary detection.
- **Misspecification Trigger (`adaptive_misspec_guard`):** `clean_C1` false misspecification = **`0.0000` (`0/30`)**; `nonlinear_quad_misspec` hit rate = **`1.0000` (`30/30`)**.
