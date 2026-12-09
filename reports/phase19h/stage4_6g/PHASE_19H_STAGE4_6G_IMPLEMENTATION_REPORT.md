# Project Caspian — Phase 19H Stage 4.6G
## Implementation Report & Mathematical-to-Code Traceability Matrix (`Caspian-MinUCD-D`)

**Isolated Module:** [caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_d.py) *(strictly opt-in; zero default routing)*  
**Implementation Contract:** [PHASE_19H_STAGE4_6G_IMPLEMENTATION_CONTRACT.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6g/PHASE_19H_STAGE4_6G_IMPLEMENTATION_CONTRACT.md)  
**Adversarial Test Suite:** [test_caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/tests/test_caspian_min_ucd_d.py)  
**Epistemic Status:** **Implementation-Complete (`0` exploratory/confirmatory seeds consumed).** Implementation verification proves algebraic/algorithmic faithfulness ONLY — empirical validity remains **unverified** pending separately authorized Stage 4.6H.

---

## 1. Summary of Isolated Implementation

- **Zero Modifications to Protected Artifacts:** Frozen Phase 19G (`dcc4d68`), immutable `Caspian-MinUCD-C` ([caspian_min_ucd.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd.py), `SHA-256: 3db764b842c23b3fb2104832fd0b10748a7ab28b94b5181fa7be7eb26f415686`), and all prior Stage 3.1–4.6F logs/manifests remain untouched.
- **Five Critical Areas Implemented Faithfully:**
  - **Area A (Stratum-Specific Calibration):** `StratumPlattConformalCalibrator` fits independent regularized logistic MLE models for `repr_shift=False` and `repr_shift=True`, estimates separate $\hat\pi_{\text{cal,cov}}(s)$, enforces explicit `prior_type ∈ {"unconditional", "covered"}`, enforces non-overridable gates (`MIN_COVERED_CLASS_N = 25`, `MAX_DELTA_Q_SE = 0.30`, $\hat\beta_s > 0$), and returns non-coercible `NonNumericSentinel` on failure.
  - **Area B (Target-Support Geometry):** `estimate_cross_fitted_target_interior` takes strictly `(Z_t, A_t)` (with `Z_next` structurally absent from its signature), runs deterministic 5-fold cross-fitting with trimmed quantiles $\tau = \max(0.025, 2/N_{-f})$, intersects with source box constraints, computes $\sigma_{\text{tot}} = \sqrt{\sigma_{\text{trans}}^2 + \sigma_{\text{align}}^2 + \sigma_{\text{meas}}^2}$, and enforces `min_interior_n = 20`, `interior_ratio >= 0.25`, non-collapsed span, and alignment-dominance abstention (`ICM_INSUFFICIENT_INTERIOR`).
  - **Area C (Structural Adequacy DWB-ICM):** `compute_dwb_geo_interior_icm` preserves strictly ascending original time indices $t_i$, computes $\ell_n = \max(2, \lceil n_{\text{int}}^{1/3}\rceil)$, builds Bartlett temporal correlation matrix $W_{ab} = \max(0, 1 - |t_a - t_b|/\ell_n)$ over original time indices, runs vectorized Gaussian DWB via Cholesky $L_W$, and enforces alignment-nuisance gate $\tau_{\text{nuis}} = 0.25$ (`ICM_NUISANCE_DOMINATED`).
  - **Area D (Mondrian Conformal Fallback):** Enforces non-overridable `MIN_CONFORMAL_NULL_N = 19` per stratum, returns conformal p-value and prediction set `(0, 1)` or `(1,)` (never an invented posterior probability), and returns `CALIBRATION_INVALID` when $n_{0,\text{cov}}(s) < 19$.
  - **Area E (Unified Four-Action Engine & Non-Silent Escalation):** `CaspianMinUCDD` + `apply_non_silent_escalation_guard` enforce that none of `{CALIBRATION_INVALID, MONDRIAN_CONFORMAL_ONLY, ICM_INSUFFICIENT_INTERIOR, ICM_NUISANCE_DOMINATED}` can ever silently authorize confident `TRANSFER`, with a complete auditable `decision_trace`.

---

## 2. Mathematical-to-Code Traceability Matrix

| Stage 4.6F Equation / Gate / Invariant | Implementation Location (`models/caspian_min_ucd_d.py`) | Verification Tests (`tests/test_caspian_min_ucd_d.py`) | Epistemic Classification |
| :--- | :--- | :--- | :--- |
| **Generalized Ridge-PRESS** $\hat e_{i,\text{PRESS}} = \hat e_i / (1 - h_{ii})$ | `fit_pooled_target_sufficient_stats_d` (`L115–L192`) | `test_21_ridge_press_exact_vs_brute_force_loo` (`1.388e-16`) | Exact algebraic identity |
| **Stage 0 Gauge Pre-Screen** (`tr(A)`, `G_delta`) | `screen_stage0_gauge_invariants_d` (`L195–L222`) | `test_18_19_end_to_end_gate_and_determinism` | Conservative necessary-condition heuristic |
| **Per-Stratum Platt Logistic MLE** $\hat g_s(z, N)$ & $\hat\pi_{\text{cal,cov}}(s)$ | `StratumPlattConformalCalibrator.fit` & `_fit_logistic_mle` (`L477–L555`) | `test_01`, `test_05`, `test_06` | Asymptotic MLE under A7 (no concept drift) |
| **Explicit `prior_type` & Covered-Prior Bayes Identity** | `StratumPlattConformalCalibrator.predict` (`L595–L664`) | `test_02_prior_type_contract_and_no_mixing` (`3.715e-07`) | Exact Bayes identity under A7 |
| **Non-Overridable Class-Count Gate** ($n_{0,\text{cov}}, n_{1,\text{cov}} \ge 25$) | `MIN_COVERED_CLASS_N = 25` (`L469`, `L539`) | `test_03_insufficient_class_counts_non_overridable` | Finite-sample safeguard |
| **Delta-Method SE Gate** ($\operatorname{SE}(\hat\delta_q) \le 0.30$) | `MAX_DELTA_Q_SE = 0.30` (`L470`, `L526–L528`, `L628`) | `test_04_delta_method_se_gate_failure` (`0.000e+00`) | Asymptotic delta-method safeguard |
| **Non-Coercible Typed Failure Sentinel** (`prob or 0.5` raises `TypeError`) | `NonNumericSentinel` (`L53–L86`) | `test_07_typed_sentinel_forbids_silent_coercion` | Exact type-safety invariant |
| **5-Fold Cross-Fitted Trimmed Target Support $\cap$ Source Box** | `estimate_cross_fitted_target_interior` (`L247–L356`) | `test_08` (`0.000e+00` self-influence), `test_09`, `test_11` | Exact $(Z_t, A_t)$ measurability + conservative bound |
| **Combined Margin** $\sigma_{\text{tot}} = \sqrt{\sigma_{\text{trans}}^2 + \sigma_{\text{align}}^2 + \sigma_{\text{meas}}^2}$ | `estimate_cross_fitted_target_interior` (`L299`) | `test_10_boundary_measurement_noise_and_combined_sigma_tot` (`<= 1e-12`) | Exact algebraic formula |
| **DWB Block Length** $\ell_n = \max(2, \lceil n_{\text{int}}^{1/3}\rceil)$ & Bartlett $W_{ab}$ | `dwb_block_length`, `build_bartlett_dwb_matrix` (`L363–L377`) | `test_13_temporal_ordering_and_block_length` (`1.110e-16`) | Exact formula; asymptotic Shao (2010) DWB |
| **Alignment-Nuisance Gate** ($\rho_{\text{nuis}} > \tau_{\text{nuis}}$) | `compute_dwb_geo_interior_icm` (`L409–L422`) | `test_12_alignment_nuisance_gate_failure` | Finite-sample nuisance safeguard |
| **DWB-ICM Under Dependence & Nonlinearity** | `compute_dwb_geo_interior_icm` (`L380–L487`) | `test_14_dwb_behavior_under_ma1_and_nonlinearity` | Asymptotic test under mixing (NOT exact finite-sample) |
| **Mondrian Conformal Fallback** ($n_{0,\text{cov}} \ge 19$, prediction set) | `_conformal_fallback` (`L557–L593`) | `test_15_16_conformal_min_count_and_non_posterior` (`<= 1e-12`) | Exact finite-sample Type-I control under A9 exchangeability |
| **Non-Silent-Escalation Invariant** | `apply_non_silent_escalation_guard` (`L686–L723`) | `test_17` (`48/48` combinations), `test_18_19` | Exact control-flow invariant |
| **Semantic Firewall Purity** | Entire module | `test_20_semantic_firewall_ast_compliance` (`0` violations) | Exact AST invariant |
