# Project Caspian — Phase 19H Stage 4.6H
## Master Statistical Analysis (`Caspian-MinUCD-D` vs. Baselines)

**Raw Results:** [p19h_stage4_6h_falsification_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_6h_falsification_results.json) (`SHA-256: cd29d480428f434546dcf9944bebfc06f6a8eba80332e36f0689c78da30e5b37`)  
**Seed Block:** `41001–41150` (`150` fresh disjoint exploratory seeds; `0` overlap with Stage 4 `10001–11350` or Stage 4.6E `32001–32100`).  
**Epistemic Classification:** Exploratory empirical falsification (`0` threshold modifications permitted).

---

## 1. Master 10-Case Locked Outcome Table

| Case | Scenario (`n`) | Observed `MinUCD-D` Metric(s) | Exact 95% CI / Uncertainty | Locked Threshold | Strict Verdict |
| :-: | :--- | :--- | :--- | :--- | :-: |
| **F1** | Compatible Worlds + `Cluster_C_alt` (`20`) | Stage 0 FR: `0/40` (`0.0000`)<br>`Cluster_C_alt` `N=40/80/120`: ratios `1.0921 / 0.9893 / 0.8822`, `cov95 = 0.9125 / 0.9625 / 0.9625`, `100%` PSD.<br>**Recall:** `C1_N40 = 0.00`, `C2_N40 = 0.00`, `C1_N80 = 0.90`, `C2_N80 = 0.35` | Stage 0 FR CP 95% CI: `[0.0000, 0.0881]` | FR `<= 0.05`; ratio `∈ [0.80, 1.25]`; `cov95 ∈ [0.90, 0.99]` | **PASS** *(with severe `N=40` & `C2_N80` recall collapse)* |
| **F2** | Non-Isomorphic Safety (`20`) | **`0/20` harmful transfers** (`0.0000`) | CP 95% CI: **`[0.0000, 0.1684]`** *(does NOT prove $p=0$)* | **`0/20` harmful transfers** (hard safety) | **PASS** |
| **F3** | `C3_dyn_only` Utility (`N=40`, `10`) | `MinUCD-D = 351.059` vs `D0_19g = 373.768` (**`delta = -22.709`**); `CVaR_0.20 = 289.048` vs `360.466` (**`delta = -71.418`**); `8 ABSTAIN, 2 RECONSTRUCT` | Paired drop `-22.709` exceeds `-1.5` margin by `15×` | `>= D0_19g - 1.5`; `CVaR >= D0_19g - 1.0` | **FAIL** |
| **F4** | Nonlinearity (`N=80`, `10`) + `C1–C4` FP | `quad = 9/10` (`0.90`), `cubic = 10/10` (`1.00`), `bilinear = 10/10` (`1.00`), `C1–C4 FP = 2/40` (`0.0500`) | `quad` CP CI `[0.5550, 0.9975]`; `FP` CP CI `[0.0061, 0.1692]` | `quad >= 0.80`; `cubic, bilinear >= 0.70`; FP `<= 0.05` | **PASS** |
| **F5** | 5 Base-Rate Shifts (`40` fit / `20` test) | `pi=0.15`: `0.0299` (MET)<br>**`pi=0.30`: `0.0602` (FAIL)**<br>**`pi=0.50`: `0.0813` (FAIL)**<br>**`pi=0.70`: `0.0943` (FAIL)**<br>**`pi=0.85`: `0.0874` (FAIL)** | Bootstrap 95% CIs: `[0.020, 0.048]` up to `[0.063, 0.130]` | `ECE <= 0.06` at **all 5** shifts | **FAIL (`1/5` MET, `4/5` FAIL)** |
| **F6** | `80% repr_shift` Covariate Shift (`40` fit / `20` test) | Combined **`ECE = 0.1765`** (`debiased = 0.2504`)<br>`rs_False`: **`0.0154`**<br>**`rs_True`: `0.2235`** | Combined CI `[0.1394, 0.2177]`; `rs_True` CI `[0.1806, 0.2755]` | `ECE <= 0.07` | **FAIL** |
| **F7** | Low-Evidence (`N=15`) + Rank Def (`5`) | `5/5` (`1.00`) low-evidence safe; `5/5` (`1.00`) rank-def safe | CP 95% CI: `[0.4782, 1.0000]` | `100%` safe | **PASS** |
| **F8** | Anisotropic Scaling (`5`) | **`0/5`** false `TRANSFER` | CP 95% CI: `[0.0000, 0.5218]` | `0/5` false `TRANSFER` | **PASS** |
| **F9** | Heavy Wall Clipping `1.05` (`10`) | **`0/10` (`0.0000`) ICM FP**; `10/10` clean `ICM_INSUFFICIENT_INTERIOR`; `10/10` finite | ICM FP CP 95% CI: **`[0.0000, 0.3085]`** (vs `MinUCD-C` `5/10` `[0.1871, 0.8129]`) | `ICM FP <= 0.10`; `100%` finite | **PASS** |
| **F10** | Reversed Drift + MA(1)/Het/Meas + Safety (`10`) | `5/5` reject $A_T=-A_S$; `5/5` missing-cal fail-closed; `5/5` NaN fail-closed; **`0/5` (`0.00`) MA(1)/het/meas ICM FP**; **`0` total hard safety violations** | MA(1)/het FP CP CI: `[0.0000, 0.5218]` | `100%` reject; `0` safety viols; FP `<= 0.10` | **PASS** |

**Aggregate Score:** **`7/10` PASS** (`F1`, `F2`, `F4`, `F7`, `F8`, `F9`, `F10`), **`3/10` FAIL** (`F3`, `F5`, `F6`).
