# Project Caspian — Phase 19H Stage 4.6G.1
## Audit G: Test Quality & Adversarial Completeness Audit

**Inspected Suite:** [test_caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/tests/test_caspian_min_ucd_d.py) (`76` collected test items across `21` test functions)  
**Overall Test-Quality Assessment:** **`MODERATE DEFECTS (F-05)`** — Strong algebraic/reference verification for ridge-PRESS, Bayes prior-odds, cross-fitting isolation, and Bartlett matrix, **but** key adversarial gaps allowed `F-01a`, `F-01b`, `F-01c`, `F-02`, `F-03`, and `F-04a` to slip through!

---

## 1. Test-by-Test Forensic Evaluation

| Test Function | Type | Actual Scope Exercised | Independent of Implementation? | Critical Weaknesses / Blind Spots |
| :--- | :--- | :--- | :-: | :--- |
| `test_01` (stratum isolation) | Regression | Perturbs `rs=True`, checks `rs=False` unchanged | YES | Does not test absent/empty stratum (`0` rows in `rs=True`). |
| `test_02` (`prior_type` + Bayes odds) | Math Reference | Hand formula vs `predict()` (`3.715e-07`) | **PARTIAL** *(reads `st.alpha_hat, beta_hat` from fitted calibrator)* | Verifies prior-odds algebra, NOT MLE accuracy itself. |
| `test_03` (`MIN_COVERED_CLASS_N`) | Guard Test | `n0_cov=24` triggers fallback; checks `__init__` sig | YES | Does not test `n1_cov=24` symmetrically. |
| `test_04` (`delta_q_se` gate) | **WEAK / WORKAROUND** | Mutates `st.delta_q_se = 0.35` directly! | **NO** | **Masked dead gate `F-04a`!** Because `sup SE = 0.2774 < 0.30` when `n_cov >= 25`, this gate is unreachable without manual mutation! |
| `test_05` (non-positive slope) | Guard Test | `sep_f = -2.5` yields $\hat\beta < 0$ | YES | Does not test near-zero noisy positive slope ($\hat\beta = +10^{-4}$, Wald $z < 2$). |
| `test_06` (6 bad inputs) | Negative Test | NaN/Inf/negative $N$/invalid $\pi$ in `predict()` | YES | Does not test NaN/Inf in `fit()`, complete separation, or singular Hessian. |
| `test_07` (`NonNumericSentinel`) | Type-Safety | `or 0.5`, `float()`, `int()`, `>` raise `TypeError` | YES | Strong. |
| `test_08` (5-fold cross-fitting) | Isolation Reference | `Z_next` absent; `Z_t[0]=999` gives `0.0` diff | YES | Strong for self-influence; does not test temporal neighbor leakage. |
| `test_09` (tight wall `1.05`) | Smoke / Bound | Checks `max(U_bounds) <= 1.05` | YES | Does not verify wall-clipped transitions are excluded from `idx_int` or check false-abstention rate on `1.60`. |
| `test_10` (`sigma_tot` + align dom) | Formula / Guard | Reproduces `sqrt(0.04^2 + sig_al^2 + 0.05^2)` | **NO** *(reproduces the double-counting formula `F-03`!)* | **Classic circular reference:** verified the buggy double-counting formula against itself! |
| `test_11` (`n_int < 20`) | Guard Test | `N = 18` returns `ICM_INSUFFICIENT_INTERIOR` | YES | Does not test `N = 80` with `n_int = 19` or `interior_ratio < 0.25`. |
| `test_12` (`tau_nuis` gate) | Guard Test | `sig_al = 0.025` triggers `ICM_NUISANCE_DOMINATED` | **NO** *(tests translation `sig_al`, missing `F-02`!)* | Passed using translation uncertainty instead of rotation uncertainty! |
| `test_13` (6 block lengths + $W$) | Math Reference | Hand Bartlett matrix on `[0, 1, 5, 6]` (`1.110e-16`) | YES | Strong for matrix construction; does NOT establish DWB size validity. |
| `test_14` (MA(1) + nonlinear) | **SMOKE TEST** | 1 seed MA(1) linear + 1 seed `quad`/`bilinear` | YES | **Omits `cubic`**; 1 seed cannot verify Type-I error or power! |
| `test_15_16` (conformal 18 vs 19) | Math Reference | Brute-force `p_conf = 1/20 = 0.05`, `pred_set = (1,)` | YES | Does not test **exact score ties** (`z_val == null_score`). |
| `test_17` (48 sentinel combos) | Exhaustive Guard | Checks `act != "TRANSFER"` and `conf_cert is False` | YES | **CRITICAL OMISSION:** Never asserted **`assert act in safe_set`** — missing `F-01a` (`PARTIAL_TRANSFER ∉ ("RECONSTRUCT", "ABSTAIN")`)! |
| `test_18_19` (E2E + determinism) | Integration / Smoke | 1 linear dataset with `cal_inv` repeated twice | YES | Does not test `calibrator=None` fail-open (`F-01b`) or `NaN` in `Z_t` (`F-01c`). |
| `test_20` (AST Semantic Firewall) | Static Analysis | `0` forbidden tokens in `caspian_min_ucd_d.py` | YES | Strong. |
| `test_21` (Ridge-PRESS LOO) | Math Reference | 40× brute-force LOO refits (`1.388e-16`) | **YES (genuinely independent)** | Strongest mathematical test in the suite. |

---

## 2. Explicit Missing Adversarial Coverage Checklist
Absent from `tests/test_caspian_min_ucd_d.py`:
- Complete / quasi-complete separation & singular Hessian in Platt MLE.
- Extreme priors (`1e-4`, `0.9999`) and missing/empty stratum (`n=0`).
- Concept drift & covariate shift negative tests (verifying honest limitation).
- Multimodal / disconnected / heavy-tailed target support.
- Conformal score ties (`z_val == null_cov_scores[k]`).
- `NaN`/`Inf` and malformed dimensions in `CaspianMinUCDD.diagnose()`.
- `assert act in safe_set` invariant across all 48 sentinel combinations.
- Multi-seed empirical size check for DWB-ICM under MA(1) and `cubic` nonlinearity.
