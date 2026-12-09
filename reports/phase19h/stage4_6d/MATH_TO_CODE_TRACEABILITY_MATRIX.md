# Project Caspian — Phase 19H Stage 4.6D: Mathematical-to-Code Traceability Matrix
## Pre-Implementation Contract Mapping Every Closed Equation to `models/caspian_min_ucd.py`

**Document:** `reports/phase19h/stage4_6d/MATH_TO_CODE_TRACEABILITY_MATRIX.md`  
**Target Module:** `models/caspian_min_ucd.py` *(strictly opt-in; zero edits to frozen Phase 19G)*

---

## 1. Pre-Implementation Mathematical Verification Results (`[VERIFIED-MATH]`)

1. **Generalized Ridge-PRESS Identity With Unpenalized Action Intercepts:**
   With $\Lambda = \operatorname{diag}(\lambda I_K, 10^{-8} I_A)$ ($\lambda = 10^{-2}$ on drift slope only; action intercepts unpenalized so $\hat\delta_a = \hat b_a - \hat b_0$ is unbiased for $G_\delta$), verified independently against brute-force $N$-fold LOO refits: **`max |E_press - E_loo_brute| < 1e-13`**!
2. **Temporal-Dependence-Robust Paired Loss Difference:**
   For paired per-transition loss differences $d_i = \|e_{\text{src},i}\|_2^2 - \|\hat e_{\text{PRESS},i}\|_2^2$ on action $a$, standard error uses **Bartlett lag-1 Newey-West HAC variance**: $\hat\sigma_{\text{HAC},a}^2 = \max(\hat\gamma_0 + \hat\gamma_1,\; 0.5\,\hat\gamma_0)$ (clamped below at `0.5 * gamma_0` for finite-sample stability), giving $\text{UCB}_{0.95}(\bar d_a) = \bar d_a + t_{1-\alpha_{\text{act}},\, n_a - 1} \frac{\hat\sigma_{\text{HAC},a}}{\sqrt{n_a}}$.
3. **Individual Gate Calibration Before Multiplicity:**
   - Tier-1 gates (`Safeguard D`, `adaptive_misspec_guard`, $T_{\text{ICM}}^\perp$) use Bonferroni-adjusted $\alpha_{\text{ICM}} = \alpha / 3$ (`0.01667` at $\alpha = 0.05$).
   - Per-action paired tests use Holm-Bonferroni step-down across $A$ actions ($\alpha_{\text{act}} = \alpha / A$).

---

## 2. Exact Equation-to-Function Traceability Contract

| Mathematical Component | Equation / Invariant | Exact Function in `models/caspian_min_ucd.py` | Explicit Guards / Fallbacks |
| :--- | :--- | :--- | :--- |
| **Shared Pooled-Drift Fit & Generalized PRESS** | $\hat\Theta = (\Phi^\top \Phi + \Lambda)^{-1}\Phi^\top \Delta Z$, $\hat e_{i,-i} = \hat e_i / (1 - h_{ii})$, $\hat\Sigma_{\varepsilon,T} = \frac{\hat E^\top \hat E}{N - p}$ | `fit_pooled_target_sufficient_stats(Z_t, A_t, Z_next, n_actions, ridge_slope=1e-2)` | `min_n_a >= 3`, `rank == K + A`, `max_h_ii < 0.90`; else `valid_pooled = False` |
| **Stage 0 Conservative Gauge Pre-Screen** | $\sigma(\hat A_T)$ vs $\sigma(A_S)$ and $G_{\delta,T} = \Delta\hat B \Delta\hat B^\top$ vs $G_{\delta,S}$ | `screen_stage0_gauge_invariants(src_dyn, stats, z_thresh=4.0)` | Only rejects if `stats.valid_pooled` AND `> 4σ` mismatch; never a safety guarantee |
| **Stage 1 Single-Pass Batched Soft-ECM + `wls_sandwich`** | Reuses Stage 4.4 `compute_mixture_responsibilities_fast` & `estimate_shared_source_alignment_uncertainty_fast` | `CaspianMinUCDC.diagnose(...)` | Checks `rank_info_c == K`, `rank_info_omega == d`, `psd_valid`; else `ABSTAIN` |
| **Stage 2 Projected Geo-Interior Wild-Bootstrap ICM** | $\mathcal{I}_{\text{geo}} = \{\text{dist}(\hat u_i, \partial\mathcal{B}) > 2.5\hat\sigma_{\text{box}}\}$, $\tilde R_\perp = (I - P_\Phi)\tilde R$, $T_{\text{ICM}}^\perp$ | `compute_projected_geo_interior_icm(Z_t, A_t, Z_next, dyn_f, box_margin_sigma=2.5, n_boot=500, seed=0)` | Strictly $z_t$-measurable mask; abstains (`ICM_INSUFFICIENT_INTERIOR`) if `n_int < 16` |
| **Stage 3 Paired HAC Loss-Difference + Holm FWER** | $d_i = \|e_{\text{src},i}\|^2 - \|\hat e_{\text{PRESS},i}\|^2$, Newey-West lag-1 HAC SE, Holm-Bonferroni across actions | `evaluate_paired_action_transfer_mask(src_errs_sq, press_errs_sq, A_t, n_actions, alpha=0.05)` | Falls back to `RECONSTRUCT` when `n_a < 3` or `valid_pooled == False` |
| **Stratum-Conditional Covered-Prior Platt + Mondrian** | $\pi_{\text{cov}} = \frac{\pi \hat q_1}{\pi \hat q_1 + (1-\pi)\hat q_0}$ stratified by `repr_shift` | `StratumCoveredPriorCalibrator` | Requires `n_cell >= 25` for prior shift; else falls back to prior-free `MondrianConformal` |
| **Unified 4-Action Decision Rule** | $u \in \{\text{TRANSFER}, \text{PARTIAL\_TRANSFER}, \text{RECONSTRUCT}, \text{ABSTAIN}\}$ inside stochastic $\widehat{\mathcal{A}}_{\text{safe}}$ | `CaspianMinUCDC.diagnose(...)` | `RECONSTRUCT` & `ABSTAIN` axiomatically always in $\widehat{\mathcal{A}}_{\text{safe}}$ |
