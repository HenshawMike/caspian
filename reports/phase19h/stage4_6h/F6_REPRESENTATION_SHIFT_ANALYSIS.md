# Project Caspian — Phase 19H Stage 4.6H
## F6 Representation / Covariate Shift Analysis (`80% repr_shift=True`)

**Verdict on F6:** **`FAIL`** (Combined `ECE = 0.1765 > 0.07`; `rs_True ECE = 0.2235`).

---

## 1. Per-Stratum & Combined Calibration Breakdown

| Subset | `n` | ECE (`<= 0.07`) | Debiased ECE | 95% Bootstrap CI | Brier | Log Loss | Cal Slope | Cal Intercept |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Combined (`80% rs_True`)** | `200` | **`0.1765`** | `0.2504` | `[0.1394, 0.2177]` | `0.1143` | `0.3424` | `1.0098` | `-0.0580` |
| **`rs_False` Stratum (`20%`)** | `40` | **`0.0154`** | `0.0203` | `[0.0084, 0.0231]` | `0.0008` | `0.0159` | `1.0327` | `-0.0300` |
| **`rs_True` Stratum (`80%`)** | `160` | **`0.2235`** | `0.2885` | `[0.1806, 0.2755]` | `0.1427` | `0.4240` | `1.0007` | `-0.0629` |

`n_conformal_fallback = 0`, `n_invalid = 0`, `n_out_of_support = 0`. Zero sentinel coercion occurred.

---

## 2. Smoking-Gun Reliability Diagram (`rs_True` Stratum — Non-Monotonicity at `z = 0`)

| Predicted Probability Bin | `n` | Mean Predicted `p` | Empirical Positive Rate `emp_y` | Gap `|mean_p - emp_y|` |
| :---: | :---: | :---: | :---: | :---: |
| `[0.00, 0.20)` | `37` | `0.1830` | **`0.4054`** (`15/37` positive!) | `0.2224` |
| `[0.20, 0.40)` | `26` | `0.2761` | **`0.0000`** (`0/26` positive!) | `0.2761` |
| `[0.40, 0.60)` | `10` | `0.4400` | **`0.0000`** (`0/10` positive!) | `0.4400` |
| `[0.60, 0.80)` | `17` | `0.6645` | **`0.0000`** (`0/17` positive!) | `0.6645` |
| `[0.80, 1.00]` | `70` | `0.9335` | **`1.0000`** (`70/70` positive!) | `0.0665` |

### Exact Empirical Discovery
1. On **`rs_False`**, `StratumPlattConformalCalibrator` works remarkably well (`ECE = 0.0154`, Brier `0.0008`, Log loss `0.0159`) because `max_z_stat` is cleanly monotonic in $Y$.
2. On **`rs_True`**, `max_z_stat` at `N=40` has a **U-shaped / bimodal distribution**: `15/37` instances with `z = 0.0` are `y = 1` (because when `MinUCD-D` aborts in Stage 1/2 on `C2_exp_205` at `N=40`, `rep.details` is `{}` $\implies$ `z = 0.0`, while `C2_repr_only` `y=0` sits in `z ∈ [0.5, 2.5]` where `emp_y = 0.0000`!).
3. **Critical Lesson:** Even when every observable calibration gate (`n >= 25`, `SE <= 0.20`, `Wald z = 6.93`, `cond = 1847`) passes, **Platt's monotonic logistic assumption is violated** whenever missing/aborted `z = 0.0` defaults are mixed into the `covered` score pool!
