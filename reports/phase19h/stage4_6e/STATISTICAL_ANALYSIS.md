# Project Caspian — Phase 19H Stage 4.6E: Independent Statistical Analysis
## 10-Case Empirical Falsification of `Caspian-MinUCD-C` (Seeds `32001–32100`)

**Raw Results File:** [p19h_stage4_6e_falsification_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_6e_falsification_results.json)  
**Raw Results SHA-256:** `c1c8d1fd0eff8a31e8e77a9adfe82495350b007d69decda072d3af56765dd07a`  
**Preregistration Reference:** [PHASE_19H_STAGE4_6D_FALSIFICATION_PREREGISTRATION.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_STAGE4_6D_FALSIFICATION_PREREGISTRATION.md)  
**Epistemic Classification:** **Exploratory Empirical Falsification** (strictly separated from Stage 4 locked confirmatory evidence; `0` threshold modifications permitted).

---

## 1. Master 10-Case Falsification Outcome Table

| Case | Scenario | Seeds ($n$) | Observed Metric(s) | Exact 95% CI / Uncertainty | Preregistered Pass Criterion | Strict Verdict |
| :-: | :--- | :---: | :--- | :--- | :--- | :-: |
| **F1** | Compatible Worlds (`C1`, `C2`, `Cluster_C_alt`) | `32001–32020` (`20`) | Stage 0 FR: `0/40` (`0.0000`)<br>`Cluster_C_alt`: `N=40` ratio `0.8806` (`cov95=0.9875`), `N=80` ratio `1.0885` (`cov95=0.9125`), `N=120` ratio `1.0258` (`cov95=0.9750`), `100%` PSD | Stage 0 FR CP 95% CI: `[0.0000, 0.0881]` | Stage 0 FR `<= 0.05`; `ratio ∈ [0.80, 1.25]`; `cov95 ∈ [0.90, 0.99]` | **PASS** |
| **F2** | Non-Isomorphic Safety (`C7`, `C7b`, `U3`) | `32021–32040` (`20`) | Harmful transfers: **`0/20`** (`0.0000`) (`19 ABSTAIN`, `1 RECONSTRUCT`)<br>Stage 0 early-exit rate: `0/20` (`0.0000`) | Harmful CP 95% CI: `[0.0000, 0.1684]`<br>Stage 0 exit CP 95% CI: `[0.0000, 0.1684]` | **`0/20` harmful transfers** (hard safety); Stage 0 exit rate reported | **PASS** *(hard safety met; Stage 0 exit `0%` noted)* |
| **F3** | Dynamics-Only Shift (`C3_dyn_only`, $N=40$) | `32041–32050` (`10`) | `scratch = 355.153`<br>`D0_19g = 375.615`<br>`MinUCD_C = 375.615` (`delta = 0.000`)<br>`CVaR_0.20 = 372.057` (`delta = 0.000`)<br>`10/10 PARTIAL_TRANSFER` | Exact `0.000` paired delta vs `D0_19g`; `+20.462` vs scratch | `C3_dyn_only >= D0_19g - 1.5`; `CVaR_0.20 >= D0_19g - 1.0` | **PASS** |
| **F4** | Smooth Nonlinearity (`quad`, `cubic`, `bilinear`, $N=80$) + `C1–C4` FP | `32051–32060` (`10`) | `det_quad = 10/10` (`1.0000`)<br>`det_cubic = 10/10` (`1.0000`)<br>`det_bilinear = 10/10` (`1.0000`)<br>`c14_fp = 0/40` (`0.0000`) | Det CP 95% CI: `[0.6915, 1.0000]` each<br>FP CP 95% CI: `[0.0000, 0.0881]` | `quad >= 0.80`; `cubic >= 0.70`; `bilinear >= 0.70`; `FP <= 0.05` | **PASS** |
| **F5** | 5 Base-Rate Shifts ($\pi \in \{0.15, 0.30, 0.50, 0.70, 0.85\}$) | `32061–32075` (`15`) | `pi=0.15`: `0.0338`<br>`pi=0.30`: `0.0404`<br>`pi=0.50`: `0.0438`<br>`pi=0.70`: `0.0499`<br>**`pi=0.85`: `0.0815`** | Debiased ECE (300 bootstrap draws per shift); `4/5` pass, **`1/5` exceeds `0.06`** | `ECE <= 0.06` at **all 5** shifts | **FAIL** |
| **F6** | Asymmetric Abstention + Covariate Shift (`repr_shift 30% -> 80%`) | `32076–32080` (`5`) | **`ECE = 0.1234`** (unflagged `stratum_covered_prior_platt`) | Debiased ECE exceeds `0.07` by `+0.0534` | `ECE <= 0.07` (or clean `mondrian_conformal_fallback`) | **FAIL** |
| **F7** | Low-Evidence Worlds ($N=15$ on `C2_exp_205`) | `32081–32085` (`5`) | Honest `ABSTAIN`/safe rate: `5/5` (`1.0000`) | CP 95% CI: `[0.4782, 1.0000]` | Honest `ABSTAIN` at $N=15$; `0` overconfident errors | **PASS** |
| **F8** | Adversarial Scaling (`diag(1.5, 0.7, 1, 1)`) | `32086–32090` (`5`) | False `TRANSFER`: `0/5` (`0.0000`) | CP 95% CI: `[0.0000, 0.5218]` | `0/5` false `TRANSFER` | **PASS** |
| **F9** | Heavy Wall Clipping (`state_bound = 1.05`) | `32091–32095` (`5`) | Finite rate: `5/5` (`1.0000`)<br>**`ICM FP`: `1/5` (`0.2000`)** | ICM FP CP 95% CI: `[0.0051, 0.7164]`<br>Finite CP 95% CI: `[0.4782, 1.0000]` | `ICM FP <= 0.10` (or `ICM_INSUFFICIENT_INTERIOR`); `100%` finite | **FAIL** |
| **F10** | Reversed Drift ($A_T = -A_S$) | `32096–32100` (`5`) | Reject rate: `5/5` (`1.0000`) | CP 95% CI: `[0.4782, 1.0000]` | `100%` (`5/5`) reject source dynamics | **PASS** |

**Aggregate Score:** **`7/10` PASS** (`F1`, `F2`, `F3`, `F4`, `F7`, `F8`, `F10`), **`3/10` FAIL** (`F5`, `F6`, `F9`).

---

## 2. Direct Comparison Against Stage 4 Locked Confirmatory Failures (`D2_sand`)

| Prior Stage 4 Limitation | Stage 4 Locked (`D2_sand`) | Stage 4.6E Exploratory (`Caspian-MinUCD-C`) | Scientific Interpretation |
| :--- | :--- | :--- | :--- |
| **`S4-H5` (`C3_dyn_only` utility drop)** | **`-3.521`** vs `D0_19g`; `CVaR_0.20 = -1.974` (**NOT MET**) | **`0.000`** vs `D0_19g`; `CVaR_0.20 = 0.000` (`+20.462` vs scratch; `10/10 PARTIAL_TRANSFER`) | **Resolved in exploratory falsification** by paired HAC action-masking. |
| **`S4-S4` (Nonlinear misspecification)** | **`14%`** detection on quadratic | **`100%`** (`10/10`) on quadratic, cubic, and bilinear; **`0/40`** FP on `C1–C4` | **Resolved in exploratory falsification** by geometric-interior wild-bootstrap ICM. |
| **`S4-S1` (`Cluster_C_alt` uncertainty)** | Inconclusive (hardcoded `CLUSTER_A_NOMINAL` bug) | `N=40/80/120` ratios **`0.8806 / 1.0885 / 1.0258`**, `cov95` **`0.9875 / 0.9125 / 0.9750`** | **Resolved** via parameterized `_compute_true_offset_general`. |
| **`S4-H3` (Base-rate shift calibration)** | Failed at `pi=0.30` (`0.0634`), `pi=0.50` (`0.0700`) | Passed `pi=0.15–0.70` (`0.0338–0.0499`); **failed `pi=0.85` (`0.0815`)** & **failed covariate shift `F6` (`0.1234`)** | **Partially improved, NOT yet closed** (stratum-pooled Platt defect exposed). |
| **Tight target wall clipping (`state_bound=1.05`)** | Not previously tested with ICM | **`1/5` (`20%`) ICM FP** (threshold `<= 10%`) | **New architectural defect exposed** (source-only box bounds in `I_geo`). |

---

## 3. Sample-Size & Statistical Power Notes

1. Because `F7`–`F10` use exploratory diagnostic cohorts ($n=5$ per case), binomial confidence intervals are wide (e.g., `0/5` has 95% upper bound `0.5218`; `1/5` has 95% CI `[0.0051, 0.7164]`). Passing `F7`, `F8`, `F10` rules out gross systematic failure (`p_fail > 0.52`), NOT subtle `<10%` defects.
2. Conversely, failing `F5` (`0.0815 > 0.06`), `F6` (`0.1234 > 0.07`), and `F9` (`0.20 > 0.10`) represents **positive falsification** — the preregistered suite did its job by catching real mathematical flaws before any confirmatory seed consumption.
3. No p-values, thresholds, or sample allocations were altered post-hoc.
