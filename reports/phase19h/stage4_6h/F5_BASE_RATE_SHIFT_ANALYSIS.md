# Project Caspian — Phase 19H Stage 4.6H
## F5 Base-Rate Shift Calibration Analysis (`40` Fit / `20` Test Seeds)

**Verdict on F5:** **`FAIL`** (`1/5` shifts `<= 0.06`; `4/5` shifts exceed `0.06`).

---

## 1. Calibrator Fit Diagnostics (Non-Overridable Gates Cleared Naturally)

| Stratum | `n0_total / n1_total` | `n0_cov / n1_cov` (`>= 25`) | `q0_hat / q1_hat` | `delta_q_se` (`<= 0.20`) | `beta_hat` | `beta_wald_z` (`> 2.0`) | `hessian_cond` (`<= 1e8`) | `z_support` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rs_False` | `160 / 160` | `160 / 159` | `0.9938 / 0.9877` | `0.0108` | `1.4911` | `5.5855` | `1817.57` | `[0.0, 53.6049]` |
| `rs_True` | `80 / 80` | `79 / 80` | `0.9756 / 0.9878` | `0.0216` | `1.4878` | `6.9305` | `1847.33` | `[0.0, 13.1294]` |

Every Stage 4.6G.2 calibration gate (`MIN_COVERED_CLASS_N = 25`, `MAX_DELTA_Q_SE = 0.20`, `MIN_PLATT_WALD_Z = 2.0`, `MAX_HESSIAN_COND = 1e8`) cleared cleanly with `0` conformal fallbacks and `0` out-of-support queries.

---

## 2. Unconditional-Then-Covered Base-Rate Shift Results

| Target Prior $\pi_t$ | `n_valid_platt` | ECE (`<= 0.06`) | Debiased ECE | 95% Bootstrap CI | Brier | Log Loss | Cal Slope | Cal Intercept | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :-: |
| `0.15` | `200` | **`0.0299`** | `0.0841` | `[0.0202, 0.0484]` | `0.0224` | `0.0987` | `1.0244` | `-0.0175` | **MET** |
| `0.30` | `200` | **`0.0602`** | `0.1369` | `[0.0406, 0.0906]` | `0.0555` | `0.1915` | `0.9861` | `-0.0193` | **NOT MET** |
| `0.50` | `200` | **`0.0813`** | `0.1764` | `[0.0477, 0.1117]` | `0.0672` | `0.1970` | `0.9736` | `-0.0141` | **NOT MET** |
| `0.70` | `200` | **`0.0943`** | `0.1885` | `[0.0634, 0.1297]` | `0.0705` | `0.1949` | `0.9793` | `-0.0041` | **NOT MET** |
| `0.85` | `200` | **`0.0874`** | `0.1682` | `[0.0608, 0.1227]` | `0.0529` | `0.1579` | `0.9723` | `0.0262` | **NOT MET** |

---

## 3. Root Cause
As revealed directly by the `F6` per-stratum decomposition, `rs_False` is near-perfectly calibrated (`ECE = 0.0154`), while `rs_True` has a **non-monotonic point mass of `y=1` at `z = 0.0`** (`C2_exp_205` at `N=40`), which violates Platt's monotonic log-linear likelihood-ratio assumption and drags the mixed `F5` ECE above `0.06` whenever $\pi_t \ge 0.30$.
