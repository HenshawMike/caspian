# Project Caspian — Phase 19H Stage 4.6E: First-Principles Failure Analysis
## Root-Cause Diagnosis of F5, F6, F9 Failures & F2 Stage-0 Observation

Every unmet preregistered criterion (`F5`, `F6`, `F9`) and notable behavioral anomaly (`F2` `0%` Stage-0 early-exit rate) is diagnosed below from exact first-principles mathematics and source-code inspection — with **zero** post-hoc patching or threshold weakening.

---

## 1. Failure #1 — Case F6 (`covariate_shift_80pct_repr_ece = 0.1234 > 0.07`)

### Mathematical Root Cause (Architectural Defect in `StratumCoveredPriorCalibrator`)
In [caspian_min_ucd.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd.py#L375-L416), `StratumCoveredPriorCalibrator.fit()` fits **one pooled logistic Platt curve** across both `repr_shift = False` and `repr_shift = True`:
```python
self.platt.fit(z[cov], N_arr[cov], y[cov])
```
By Bayes' theorem, the true covered posterior log-odds in stratum $s \in \{\text{rs}=0, \text{rs}=1\}$ is:
$$\operatorname{logit} P(Y=1 \mid z, C=1, S=s) = \log \frac{p(z \mid Y=1, C=1, S=s)}{p(z \mid Y=0, C=1, S=s)} + \operatorname{logit} \pi_{\text{cov}}(s)$$
Under `repr_shift = True`, alignment covariance $\Sigma_{\text{align}}$ enters the denominator of $z = \Delta_{\text{bnd}} / \sigma_{\text{total}}$, compressing the score distribution relative to `repr_shift = False`. Consequently:
1. The conditional likelihood-ratio slope $p(z \mid Y=1, C=1, S=1) / p(z \mid Y=0, C=1, S=1)$ differs fundamentally from $S=0$.
2. In the F5/F6 calibration pool (`6` conditions), `repr_shift = True` accounts for only `33.3%` (`2/6`) of conditions, so the pooled Platt model is dominated by `repr_shift = False`.
3. When F6 shifts the test mixture to **`80% repr_shift = True`**, the pooled Platt slope/intercept is miscalibrated for the `rs=1` likelihood ratio AND `predict()` subtracts the pooled calibration prior $\operatorname{logit}\pi_{\text{cal,cov}}$ rather than the stratum-specific calibration prior $\operatorname{logit}\pi_{\text{cal,cov}}(s)$, producing **`ECE = 0.1234`** (failing `<= 0.07` by `+0.0534`).

### Required First-Principles Revision
Replace the single pooled `PriorOddsPlattCalibrator` with **stratum-specific Platt models** `(a_s, b_s)` fitted separately for `rs=False` and `rs=True`, each using its own stratum-specific covered calibration prior $\pi_{\text{cal,cov}}(s)$, and enforce the preregistered `min_cell_n = 25` guard (falling back to `mondrian_conformal_fallback` whenever either stratum lacks sufficient support).

---

## 2. Failure #2 — Case F5 (`pi = 0.85`: `ECE = 0.0815 > 0.06`)

### Observed Pattern
- `pi = 0.15`: `0.0338` (MET)
- `pi = 0.30`: `0.0404` (MET — resolves Stage 4 `D2_sand` `0.0634`)
- `pi = 0.50`: `0.0438` (MET — resolves Stage 4 `D2_sand` `0.0700`)
- `pi = 0.70`: `0.0499` (MET)
- **`pi = 0.85`: `0.0815` (NOT MET)**

### Mathematical Root Cause (Two Compounding Effects)
1. **Covered-Prior vs. Resampled-Covered-Pool Mismatch:** In [phase19h_stage4_6d_falsification.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase19h_stage4_6d_falsification.py#L385-L395), `F5` resamples `pos_p` (`y=1, covered=True`) and `neg_p` (`y=0, covered=True`) directly at proportion $\pi_t = 0.85$, so the test sample's **covered** positive rate is $0.85$. However, `cal.predict(..., deploy_prior=0.85)` transforms `0.85` through $\pi_{\text{cov},t} = \frac{\pi_t q_1}{\pi_t q_1 + (1-\pi_t) q_0}$. Because positive boundary expansions abstain more often than nulls ($q_1 < q_0$), $\pi_{\text{cov},t}$ is pulled downward below $0.85$, creating a systematic calibration underestimate at extreme $\pi_t = 0.85$ (`ECE = 0.0815`).
2. **Relaxed Cell Guard & Small Fit Cohort:** The runner instantiated `StratumCoveredPriorCalibrator(min_cell_n=10)` on only `10` fit seeds instead of enforcing the preregistered `min_cell_n = 25` guard. With `n0, n1` in the `10–20` range, Laplace-smoothed `(q0, q1)` and the pooled Platt slope suffer high finite-sample variance at the extreme tail $\pi_t = 0.85$.

### Required First-Principles Revision
1. Restore and strictly enforce `min_cell_n = 25` (no runner override).
2. In the F5 evaluation protocol, resample from the **unconditional** `(y=1, y=0)` test pool at base rate $\pi_t$ and *then* condition on `covered=True` (so the covered test base rate matches the true generative $\pi_{\text{cov}}(\pi_t) = \frac{\pi_t q_1}{\pi_t q_1 + (1-\pi_t) q_0}$), AND pair this with the stratum-specific Platt model from Failure #1.

---

## 3. Failure #3 — Case F9 (`state_bound = 1.05`: `ICM FP = 1/5 = 0.20 > 0.10`)

### Mathematical Root Cause (Genuine Architectural Bug in `compute_projected_geo_interior_icm`)
In [caspian_min_ucd.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd.py#L238-L244):
```python
U_unc = Z_unc @ U_box
margin_lo = U_unc - z_min
margin_hi = z_max - U_unc
min_margin_sig = np.min(np.minimum(margin_lo, margin_hi) / np.maximum(box_std, 1e-8), axis=1)
idx_int = np.where(min_margin_sig > float(box_margin_sigma))[0]
```
Here `z_min` and `z_max` are the **SOURCE** environment's box walls (`[-1.6, +1.6]` for `Cluster_A_NOMINAL`), **NOT** the target environment's box walls!
- In `F9` (`CLUSTER_HEAVY_CLIP_105`), the **target** environment's wall is tightened to `[-1.05, +1.05]`.
- Any transition whose unconstrained prediction `U_unc` lies in `[1.05, 1.45]` is more than $2.5\sigma$ inside the *source* wall `1.60`, so `I_geo` erroneously labels it an **"interior"** transition — even though the **target wall at `1.05` clipped it**!
- Because wall clipping at `1.05` creates a piecewise-linear kink inside `I_geo`, the Bierens ICM test detects non-zero conditional mean residual structure (`E[r | z] != 0`) and fires a false-positive nonlinearity rejection (`1/5 = 20% > 10%`).

### Required First-Principles Revision
Define the strictly $z_t$-measurable geometric interior mask against the **intersection** of the source box and the **empirical target-state support box** (estimated from $Z_t$ only — preserving strict $z_t$-measurability with zero dependence on $Z_{\text{next}}$ or residuals $r_i$!):
$$z_{\min}^{\text{int}} = \max(z_{\min}^{\text{src}},\ \min_{i} (Z_{t,i} U_{\text{box}})), \qquad z_{\max}^{\text{int}} = \min(z_{\max}^{\text{src}},\ \max_{i} (Z_{t,i} U_{\text{box}}))$$
Because $Z_t$ lies strictly inside the target box `[-1.05, +1.05]`, intersecting with the empirical $Z_t$ support box immediately excludes all transitions predicted to hit a tighter target wall, without ever touching $Z_{\text{next}}$ or residuals $r_i$!

---

## 4. Notable Observation — Case F2 (`0/20` Harmful Transfers, `0%` Stage-0 Early Exit)

- **Hard Safety Result:** `0/20` harmful transfers (`19/20 ABSTAIN` via Stage 1 identifiability/rank/effective-sample-size gate; `1/20 RECONSTRUCT` via Stage 2 compatibility safety filter). **PASS.**
- **Why `stage0_early_exit_rate = 0.0`:** Stage 0 (`screen_stage0_gauge_invariants`) was intentionally calibrated conservatively (`trace_z > 4.0`, `gram_rel > 1.25`) so it achieves `0.00` false-reject rate on `F1` compatible worlds while catching gross reversals like `F10` ($A_T = -A_S$, `100%` reject). On `C7`, `C7b`, and `U3`, `|tr(A_T) - tr(A_S)|` and `gram_rel` fall below those extreme thresholds, so Stage 0 passes them to Stage 1, which safely abstains (`19/20`).
- **Implication:** Stage 0 does **not** deliver compute savings on `C7/C7b/U3` (only on extreme drift reversals like `F10`); however, runtime for all 100 seeds was already only `113.61s`, so relaxing Stage 0 thresholds is unnecessary and would risk `F1` false rejections.
