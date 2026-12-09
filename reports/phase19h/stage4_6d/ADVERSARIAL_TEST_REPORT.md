# Project Caspian — Phase 19H Stage 4.6D: Adversarial Test Report
## 14-Category Unit & Edge-Case Verification (`tests/test_caspian_min_ucd.py`)

**Document:** `reports/phase19h/stage4_6d/ADVERSARIAL_TEST_REPORT.md`  
**Test Suite:** [test_caspian_min_ucd.py](file:///home/henshawmike/Projects/Project_Caspian/tests/test_caspian_min_ucd.py) (**`26 passed in 17.35s`** alongside `test_phase19h.py`, `test_phase19h_stage4_3_opt.py`, `test_phase19h_stage4_4.py`)  
**Important Governance Note:** Passing unit tests verifies implementation fidelity and edge-case handling — it does **NOT** constitute experimental validation of `Caspian-MinUCD-C`.

---

| # | Required Adversarial Category | Test Function | Observed Outcome |
| :-: | :--- | :--- | :---: |
| 1 | Mathematical identity (generalized ridge-PRESS) | `test_01_generalized_ridge_press_exact_identity` | **PASS** (`3.25e-15` vs brute-force LOO) |
| 2 | Numerical equivalence (fast vs scalar E-step) | `test_02_numerical_equivalence_fast_vs_orig_estep` | **PASS** (`< 1e-10` z-stat, exact decision match) |
| 3–5 | Rank deficiency (`Z[:,3]=Z[:,0]`), singular, extreme leverage (`n_a=1`, `1e4` outlier) | `test_03_rank_deficiency_singular_and_extreme_leverage` | **PASS** (all 3 set `valid_pooled=False` cleanly) |
| 6–7 | Heteroscedasticity (`20` null draws) & AR(1) temporal dependence (`rho=0.7`) | `test_04_heteroscedasticity_and_temporal_dependence` | **PASS** (mean $p \approx 0.48$, HAC SE handles AR(1)) |
| 8 & 12 | Small calibration strata (`n=20 < 25`) & Mondrian conformal fallback | `test_05_small_calibration_strata_conformal_fallback` | **PASS** (auto-switches to `mondrian_conformal_fallback`) |
| 9 | Nonlinear dynamics (quadratic, cubic, bilinear on $\mathcal{I}_{\text{geo}}$) | `test_06_nonlinear_dynamics_quadratic_cubic_bilinear` | **PASS** (all 3 detected at $p < 0.0167$!) |
| 10 | Harmful transfer ($A_T = -A_S$ Counterexample 1 & non-isomorphic `C7`) | `test_07_harmful_transfer_reversed_drift_and_c7` | **PASS** (Stage 0 screens $A_T=-A_S$; `C7` rejected) |
| 11, 13, 14 | Covered-prior shift (`q1=0.95, q0=0.60`), Holm FWER, & deterministic repeatability | `test_08_covered_prior_holm_and_reproducibility` | **PASS** (`pi_cov > 0.58`, exact Holm, `0.0` repeat diff) |
