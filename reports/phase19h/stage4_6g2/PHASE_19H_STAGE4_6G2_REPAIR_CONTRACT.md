# Project Caspian — Phase 19H Stage 4.6G.2
## First-Principles Defect Repair Contract (`Caspian-MinUCD-D`)

**Working Branch:** `research/phase-19h-stage4-6g2-defect-repair` (branched cleanly from `b4d485e1b564b1ffe28f3cff7530b2e89b898528`)  
**Scope:** Bounded, zero-seed mathematical repair of the 4 `MAJOR` defects (`F-01`–`F-04`) and 1 `MODERATE` test-coverage gap (`F-05`) independently verified in Stage 4.6G.1 ([PHASE_19H_STAGE4_6G1_INDEPENDENT_AUDIT.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6g1/PHASE_19H_STAGE4_6G1_INDEPENDENT_AUDIT.md)).  
**Protected Baselines:** Frozen Phase 19G (`dcc4d68`), immutable MinUCD-C (`models/caspian_min_ucd.py`, `SHA-256: 3db764b842c23b3fb2104832fd0b10748a7ab28b94b5181fa7be7eb26f415686`), all prior reports, logs, and manifests remain 100% untouched.

---

## 1. Exact Mathematical Repair Specifications

### Repair F-01 — Fail-Closed Decision Safety (`apply_non_silent_escalation_guard`, `CaspianMinUCDD.diagnose`, `fit_pooled_target_sufficient_stats_d`)
1. **Unconditional `action in safe_set` Invariant:** Whenever `safe_set == ("RECONSTRUCT", "ABSTAIN")` (equivalently `confidence_certified == False`), **BOTH** `TRANSFER` and `PARTIAL_TRANSFER` are downgraded to `ABSTAIN` with an explicit trace entry and reason code.
2. **Fail-Closed Missing Calibration (`calibrator is None`):** When `calibrator is None`, `confidence_certified = False`, `safe_set = ("RECONSTRUCT", "ABSTAIN")`, and any proposed `TRANSFER` or `PARTIAL_TRANSFER` is downgraded to `ABSTAIN` with reason `"missing_calibration_evidence"`.
3. **Pre-SVD Finite-Value Validation:** At entry of both `fit_pooled_target_sufficient_stats_d` and `CaspianMinUCDD.diagnose`, verify `np.all(np.isfinite(...))` on `Z_t`, `Z_next`, `A_t`, `Q0`, `c0` (and `X_obs` if supplied). Non-finite inputs return a typed `ABSTAIN` report (`reason="non_finite_input_telemetry"`, `confidence_certified=False`, `safe_set=("RECONSTRUCT", "ABSTAIN")`) instead of raising `LinAlgError`.

### Repair F-02 — Rotation-Induced ICM Nuisance (`compute_dwb_geo_interior_icm`)
1. **Coordinate-Consistent Jacobian Propagation:** Using Stage 1's exact $\mathfrak{so}(K)$ basis $E_m$ (`_so_k_basis(K)`, $m=0,\dots,d-1$, $d=K(K-1)/2$) and row-vector drift $D_a = \theta_{\text{trans}}[a, 1:, :] \in \mathbb{R}^{K \times K}$, the first-order rotation Jacobian of transition $i$ is:
   $$J_{\omega,i,m} = (\Delta Z_i) E_m - (Z_i - c_{\text{hat}}) E_m D_{a_i} \in \mathbb{R}^{1 \times K}$$
2. **Mean-Centering Alignment:** Because `R_perp = R_int - mean(R_int)` removes any constant shift across $\mathcal{I}_{\text{safe}}$, center the Jacobian over $\mathcal{I}_{\text{safe}}$: $\tilde J_{\omega,i} = J_{\omega,i} - \bar J_\omega \in \mathbb{R}^{K \times d}$.
3. **Exact Expected Squared Rotation-Induced Residual Variance:** Given Stage 1's `wls_sandwich` rotation covariance $\Sigma_\omega = \texttt{rep.sigma\_omega} \in \mathbb{R}^{d \times d}$:
   $$V_{\text{rot}} = \frac{1}{n_{\text{int}}} \sum_{i \in \mathcal{I}_{\text{safe}}} \operatorname{tr}\!\left(\tilde J_{\omega,i}\,\Sigma_\omega\,\tilde J_{\omega,i}^\top\right), \qquad \rho_{\text{nuis}} = \frac{V_{\text{rot}}}{\max\!\bigl(\operatorname{tr}(\hat\Sigma_{\varepsilon,T}),\ 10^{-8}\bigr)}$$
4. **Fail-Closed Identifiability Rule:** When `repr_shift=False`, $\Sigma_\omega = 0 \implies \rho_{\text{nuis}} = 0.0$. When `repr_shift=True` and `cov_omega` is `None`, wrong shape `(d, d)`, non-finite, or non-PSD (`min_eig < -1e-8`), fail closed with explicit typed status **`"ICM_NUISANCE_UNIDENTIFIED"`** (which `apply_non_silent_escalation_guard` treats identically to `ICM_INSUFFICIENT_INTERIOR`, blocking `TRANSFER` and `PARTIAL_TRANSFER`).
5. **Translation Independence:** `sigma_pos_box_diag` is **never** used in `compute_dwb_geo_interior_icm`.

### Repair F-03 — Eliminate Process-Noise Double-Counting (`estimate_cross_fitted_target_interior`)
1. **Coordinate Consistency Verification:** Both $\sigma_{\text{trans},a,k}^2 = (U_{\text{box}}^\top \Sigma_{\text{cov,trans},a} U_{\text{box}})_{kk}$ and $\sigma_{\varepsilon,\text{box},k}^2 = (U_{\text{box}}^\top \hat\Sigma_{\varepsilon,T} U_{\text{box}})_{kk}$ are variances of single-step transition residuals in the exact same aligned box coordinate basis $U_{\text{box}}$.
2. **Non-Double-Counted Variance Decomposition:** Because $\hat\Sigma_{\varepsilon,T}$ already includes process noise plus any excess measurement noise, define excess measurement variance $\sigma_{\text{meas,excess},k}^2 = \max(0, \sigma_{\varepsilon,\text{box},k}^2 - \sigma_{\text{trans},a,k}^2)$ so:
   $$\sigma_{\text{tot},i,k} = \sqrt{\max\!\bigl(\sigma_{\text{trans},a_i,k}^2,\ \sigma_{\varepsilon,\text{box},k}^2\bigr) + \sigma_{\text{align},k}^2}$$
   This prevents negative variance differences, eliminates the $\sqrt{2}$ double-counting on compatible linear worlds ($\sigma_{\varepsilon,\text{box}}^2 \approx \sigma_{\text{trans}}^2$), and preserves exact 5-fold cross-fitting and strict $(Z_t, A_t)$ measurability.

### Repair F-04 — Active Calibration Gates & Restored Stage 4.6F Checks (`StratumPlattConformalCalibrator`)
1. **Attainable Bound Derivation for `MAX_DELTA_Q_SE`:** Under `MIN_COVERED_CLASS_N = 25` and Laplace-smoothed $\hat q_y = (k_y + 1)/(n_y + 2)$, the global supremum of $\operatorname{SE}(\hat\delta_q)$ is $\sqrt{2/26} = 0.27735$, while at $k_0 = k_1 = 25, q_0 = q_1 = 0.50$ ($n_0 = n_1 = 50$), $\operatorname{SE}(\hat\delta_q) = 0.2000$. Setting non-overridable **`MAX_DELTA_Q_SE = 0.20`** makes the gate mathematically active and reachable: it passes healthy coverage ($q_y \ge 0.60$ at $k_y \ge 25 \implies \operatorname{SE} \le 0.179$) and rejects heavy-abstention regimes ($q_y < 0.50$ at $k_y = 25 \implies \operatorname{SE} > 0.20$).
2. **Hessian Conditioning & Wald Slope Significance (`MIN_PLATT_WALD_Z = 2.0`, `MAX_HESSIAN_COND = 1e8`):** Compute exact regularized Fisher information $I(\hat w) = X^\top \operatorname{diag}(\hat p(1-\hat p)) X + n\operatorname{diag}(0, \lambda, \lambda)$. Reject fit if $\lambda_{\min}(I) \le 10^{-10}$, $\kappa(I) > 10^8$, or $\operatorname{SE}(\hat\beta_s) = \sqrt{(I^{-1})_{11}}$ yields $z_{\text{Wald}}(\hat\beta_s) = \hat\beta_s / \operatorname{SE}(\hat\beta_s) \le 2.0$. (Under complete separation, $\hat p(1-\hat p) \to 0$ drives $I$ ill-conditioned and/or $\operatorname{SE}(\hat\beta_s)$ huge, cleanly rejecting separation!)
3. **Out-of-Support Query Detection:** Record `[z_min_cal, z_max_cal]` per stratum on covered calibration rows; in `predict()`, if `z_val < z_min_cal` or `z_val > z_max_cal`, flag `out_of_support = True` and fall back to Mondrian conformal / `CALIBRATION_INVALID` instead of extrapolating Platt outside calibration support.

### Repair F-05 — Adversarial Test Coverage (`tests/test_caspian_min_ucd_d.py`)
Add tests for: `action in safe_set` on all combinations; real reachable `SE > 0.20` without manual mutation; complete separation & noisy near-zero slope ($z_{\text{Wald}} \le 2$); out-of-support `z`; conformal exact ties; `NaN`/`Inf` at `diagnose()`; `cubic` nonlinearity in DWB-ICM; high/low rotation uncertainty vs translation-invariance of ICM nuisance; missing `cov_omega` (`ICM_NUISANCE_UNIDENTIFIED`); and `calibrator=None` fail-closed behavior.
