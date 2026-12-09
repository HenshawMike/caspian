# Project Caspian — Phase 19H Stage 4.6G
## Test & Mathematical Verification Report (`Caspian-MinUCD-D`)

**Test Command Executed:**
```bash
.venv/bin/pytest -q tests/test_caspian_min_ucd_d.py tests/test_caspian_min_ucd.py tests/test_phase19h.py tests/test_phase19h_stage4_3_opt.py tests/test_phase19h_stage4_4.py
```

---

## 1. Exact Test Counts & Execution Summary

| Test Suite | Passed | Failed | Runtime | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| `tests/test_caspian_min_ucd_d.py` *(new)* | **`76`** | **`0`** | `~3.0 s` | All 20 Stage 4.6G adversarial categories + brute-force ridge-PRESS LOO + 48 exhaustive non-silent-escalation combinations |
| `tests/test_caspian_min_ucd.py` *(MinUCD-C baseline)* | **`8`** | **`0`** | — | Proves immutable MinUCD-C baseline unaffected |
| `tests/test_phase19h.py` + `stage4_3_opt` + `stage4_4` | **`18`** | **`0`** | — | Proves Phase 19H & Stage 4.4 fast kernels unaffected |
| **Combined Total** | **`102`** | **`0`** | **`21.85 s`** | Zero regressions; zero failures |

---

## 2. Independent Reference & Numerical Tolerance Verification

| Verification Check | Independent Reference Method | Measured Max Abs Error | Required Tolerance | Status |
| :--- | :--- | :---: | :---: | :-: |
| **Generalized Ridge-PRESS** (`N=40, K=4, A=5`) | Brute-force 40× leave-one-out linear solves | **`1.388e-16`** | `<= 1e-12` | **VERIFIED** |
| **Stratum Platt Prior-Odds Correction** | Hand-computed $\sigma(\hat g_s - \operatorname{logit}\hat\pi_{\text{cal,cov}} + \operatorname{logit}\pi_{\text{cov,tgt}})$ | **`3.715e-07`** *(6-dp rounding)* | `<= 1e-5` | **VERIFIED** |
| **Delta-Method $\operatorname{SE}(\hat\delta_q)$** | Hand-computed $\sqrt{\frac{1-q_1}{n_1 q_1} + \frac{1-q_0}{n_0 q_0}}$ | **`0.000e+00`** | `<= 1e-12` | **VERIFIED** |
| **5-Fold Cross-Fitting Self-Influence** | Mutate `Z_t[0] = 999.0` and diff `L_bounds[0], U_bounds[0]` | **`0.000e+00`** | `== 0.0` | **VERIFIED** |
| **Combined Margin $\sigma_{\text{tot}}$** | Hand-computed $\sqrt{\sigma_{\text{trans}}^2 + \sigma_{\text{align}}^2 + \sigma_{\text{meas}}^2}$ | **`<= 1e-12`** | `<= 1e-12` | **VERIFIED** |
| **Bartlett DWB Matrix $W_{ab}$ (original time indices)** | Hand-computed $\max(0, 1 - |t_a - t_b|/\ell_n)$ on `[0, 1, 5, 6]` | **`1.110e-16`** | `<= 1e-12` | **VERIFIED** |
| **Mondrian Conformal P-Value** (`n0_cov = 19`) | Brute-force $(1 + \sum \mathbb{I}(z_i \ge z))/(1 + 19) = 0.05$ | **`<= 1e-12`** | `<= 1e-12` | **VERIFIED** |
| **Exhaustive Non-Silent Escalation** | All `48` combinations (`3 ICM × 4 Cal × 4 Actions`) | `0` forbidden `TRANSFER` | `0` | **VERIFIED** |
| **Deterministic Reproducibility** | Identical seed repeated end-to-end `diagnose()` | Exact match | Exact match | **VERIFIED** |
| **Semantic Firewall AST Scan** | AST walk of `models/caspian_min_ucd_d.py` | **`0` violations** | `0` | **VERIFIED** |

---

## 3. Epistemic Reminder
Passing all `102` tests proves **implementation faithfulness and algebraic/control-flow correctness only**. It does **not** constitute empirical validation on `F1`–`F10` or confirmatory evidence.
