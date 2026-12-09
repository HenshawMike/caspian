# Project Caspian — Phase 19H Stage 4.6G.1
## Unresolved Questions & Required Reconstructions Before Stage 4.6H

**Primary Recommendation:** Execute a bounded, `0`-seed **Stage 4.6G.2** revision to close the 5 actionable implementation/test defects below, verify with a lightweight re-audit, and *only then* preregister Stage 4.6H.

---

## 1. Mandatory Code & Test Repairs (Stage 4.6G.2 — `0` Seeds Consumed)

1. **Close `F-01` (Control-Flow & Fail-Open Defects in `CaspianMinUCDD`):**
   - In `apply_non_silent_escalation_guard`: downgrade **both** `TRANSFER` and `PARTIAL_TRANSFER` to `ABSTAIN` whenever `CALIBRATION_INVALID` or `MONDRIAN_CONFORMAL_ONLY` sets `safe_set = ("RECONSTRUCT", "ABSTAIN")`, guaranteeing the exact invariant `action in safe_set` across all states.
   - In `CaspianMinUCDD.diagnose`: when `calibrator is None`, set `confidence_certified = False` (and never silently certify uncalibrated `TRANSFER`).
   - Add explicit `np.all(np.isfinite(...))` input validation at the top of `fit_pooled_target_sufficient_stats_d` and `CaspianMinUCDD.diagnose` so `NaN`/`Inf` escalates cleanly to `ABSTAIN` instead of raising `LinAlgError`.
2. **Close `F-02` (Wrong Nuisance Quantity in DWB-ICM):**
   - Compute rotation-induced linear drift variance on $\mathcal{I}_{\text{safe}}$ from Stage 1's `wls_sandwich` rotation covariance (`cov_omega`, or zero when `repr_shift=False`) rather than translation `sigma_pos_box_diag` (which mean-centering already eliminates).
3. **Close `F-03` (Double-Counting Process Noise in `sigma_tot`):**
   - Replace `sqrt(sig_trans**2 + sig_align**2 + sig_meas**2)` with `sqrt(np.maximum(sig_trans**2, sig_eps_box_diag) + sig_align**2)` (equivalently adding only excess measurement variance `max(0, sig_eps_box_diag - sig_trans**2)`), eliminating the $\sqrt{2}$ double-count on linear compatible worlds.
4. **Close `F-04` (Dead Gate & Omitted Stage 4.6F Calibration Checks):**
   - Tighten `MAX_DELTA_Q_SE` (or explicitly document its mathematical bound $\sqrt{2/26} = 0.2774$ under `MIN_COVERED_CLASS_N = 25`), add Hessian-based Wald significance $z(\hat\beta_s) > 2.0$ + conditioning check in `_fit_logistic_mle`, and add an explicit out-of-support `z` extrapolation flag in `predict()`.
5. **Close `F-05` (Test Suite Gaps):**
   - Add `assert act in safe_set` to `test_17`; remove the manual `st.delta_q_se = 0.35` mutation hack in `test_04`; add adversarial tests for `NaN` in `diagnose()`, `calibrator=None`, conformal ties, complete separation / near-zero slope, and `cubic` nonlinearity.

---

## 2. Unresolved Empirical Questions (Strictly Deferred to Preregistered Stage 4.6H)

These questions **cannot** be resolved by static analysis or unit tests and must form the explicit preregistered hypotheses of Stage 4.6H (on fresh disjoint exploratory seeds, never reusing `10001–11350` or `32001–32100`):
1. **Finite-Sample DWB-ICM Size at $n_{\text{int}} \in [20, 60]$:** Does DWB-ICM empirically control false positives at $\le 0.05$ on `C1–C4` and `F9` (`state_bound = 1.05`) without losing `F4` power (`quad`, `cubic`, `bilinear`)?
2. **Transfer Recall Under Conservative Cross-Fitted Interior:** At $N = 40$ on `C1_unchanged` and `C2_repr_only`, what is the empirical abstention rate once `F-03` double-counting is fixed?
3. **Per-Stratum Platt Calibration Under Base-Rate & Covariate Shift (`F5`, `F6`):** With $\ge 35$ fresh fit seeds (satisfying non-overridable $n_{y,\text{cov}}(s) \ge 25$) and properly separated `unconditional` vs `covered` resampling, does per-stratum Platt achieve `ECE <= 0.06` across all 5 base-rate shifts (`0.15–0.85`) and `ECE <= 0.07` under `80% repr_shift`?
