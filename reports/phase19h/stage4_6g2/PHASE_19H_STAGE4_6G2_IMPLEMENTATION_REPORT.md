# Project Caspian — Phase 19H Stage 4.6G.2
## Implementation Report: Defect Repairs `F-01`–`F-05` (`Caspian-MinUCD-D`)

**Branch:** `research/phase-19h-stage4-6g2-defect-repair`  
**Repaired Module:** [caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_d.py) *(opt-in, isolated)*  
**Repaired Test Suite:** [test_caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/tests/test_caspian_min_ucd_d.py)  
**Seeds Consumed:** `0` | **Immutable MinUCD-C & Frozen Phase 19G:** `100%` unchanged.

---

## 1. Defect-by-Defect Repair Traceability

| Defect ID | Stage 4.6G.1 Finding | Exact Repair Applied (`models/caspian_min_ucd_d.py`) | Verification Test(s) |
| :-: | :--- | :--- | :--- |
| **F-01a** | `PARTIAL_TRANSFER ∉ safe_set=("RECONSTRUCT","ABSTAIN")` under `CALIBRATION_INVALID` / `MONDRIAN_CONFORMAL_ONLY` | `apply_non_silent_escalation_guard` (`L756–L804`) downgrades **both** `TRANSFER` and `PARTIAL_TRANSFER` to `ABSTAIN` whenever `not confidence_certified` and enforces `action in safe_set` unconditionally. | `test_17_non_silent_escalation_exhaustive` (`64/64` combos, asserting `act in safe_set`) |
| **F-01b** | `diagnose(calibrator=None)` failed open with `confidence_certified=True` | `apply_non_silent_escalation_guard` treats `calibration_result is None` as fail-closed (`confidence_certified=False`, `safe_set=("RECONSTRUCT","ABSTAIN")`, reason `"missing_calibration_evidence_blocks_..."`). | `test_17`, `test_18b_18c_nan_inf_and_missing_calibrator_fail_closed` |
| **F-01c** | `NaN`/`Inf` in `Z_t` raised unhandled `LinAlgError` in `matrix_rank` | Added pre-SVD finite-value & shape guards at entry of `fit_pooled_target_sufficient_stats_d` (`L132–L151`) and `CaspianMinUCDD.diagnose` (`L822–L848`), returning typed `ABSTAIN`. | `test_18b_18c_nan_inf_and_missing_calibrator_fail_closed` |
| **F-02** | `compute_dwb_geo_interior_icm` gated on translation `sigma_pos_box_diag` instead of rotation `cov_omega` | Added `compute_rotation_nuisance_variance` (`L379–L427`) using Stage 1's canonical `_so_k_basis(K)` Jacobian centered over $\mathcal{I}_{\text{safe}}$ and `rep.sigma_omega`; fails closed with `ICM_NUISANCE_UNIDENTIFIED` if `cov_omega` is missing/non-PSD under `repr_shift=True`; zero dependence on `sigma_pos_box_diag`. | `test_12_rotation_nuisance_gate_and_missing_cov_omega` + brute-force ref (`2.385e-18`) |
| **F-03** | `sigma_tot` double-counted process noise $\sigma_{\text{trans}}^2$ via `sig_trans^2 + sig_meas^2` | Replaced with `sigma_tot = sqrt(np.maximum(sig_trans**2, sig_eps_box_sq) + sig_align**2)` (`L301–L304`) in aligned `U_box` coordinates. | `test_10_boundary_measurement_noise_and_combined_sigma_tot` (`1.387e-07` from `1e-8` Cholesky jitter) |
| **F-04a** | `MAX_DELTA_Q_SE = 0.30` mathematically unreachable (`sup = 0.2774`) under `MIN_COVERED_CLASS_N = 25` | Replaced with derived active non-overridable bound `MAX_DELTA_Q_SE = 0.20` (`L543`), rejecting heavy-abstention regimes (`q < 0.50` at `k_cov=25`) without manual mutation. | `test_04_delta_method_se_gate_failure` (`delta_q_se = 0.213751 > 0.20`, `k0=k1=28`) |
| **F-04b** | Omitted Wald $z(\hat\beta_s) > 2.0$, Hessian conditioning, complete separation, and out-of-support `z` checks | Restored complete-separation guard, exact Fisher Hessian conditioning (`cond <= 1e8`), Wald `z(beta_s) > 2.0` (`L560–L614`), and out-of-support `[z_min_cal, z_max_cal]` check (`L717–L721`). | `test_05b_complete_separation_and_insignificant_wald_slope`, `test_05c_out_of_support_query_rejected_to_conformal` |
| **F-05** | Test-coverage gaps (`safe_set`, manual mutation, ties, `cubic`, `NaN`, `cov_omega`, `calibrator=None`) | Expanded `tests/test_caspian_min_ucd_d.py` from `76` to **`96` tests** covering every Stage 4.6G.1 audit gap. | All `122/122` tests passing (`0` failures) |
