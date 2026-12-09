# Project Caspian — Phase 19H Stage 4.6G
## Documented Limitations & Epistemic Boundaries (`Caspian-MinUCD-D`)

This document records every known mathematical, statistical, and finite-sample limitation of the Stage 4.6G implementation in [caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_d.py).

---

## 1. Calibration Limitations (`StratumPlattConformalCalibrator`)
1. **Passing Count/SE Gates Does NOT Guarantee Good Calibration:** Clearing $n_{0,\text{cov}}(s), n_{1,\text{cov}}(s) \ge 25$, $\operatorname{SE}(\hat\delta_q) \le 0.30$, and $\hat\beta_s > 0$ only rules out gross small-sample instability and inverted scores. Under **concept drift** ($p_{\text{tgt}}(z \mid Y, C=1, S) \neq p_{\text{cal}}(z \mid Y, C=1, S)$), stratified Platt calibration can still be arbitrarily miscalibrated without any observable signal.
2. **Mondrian Conformal Fallback Limitations:** Exact finite-sample Type-I error control $P(p_{\text{conf}} \le \alpha \mid Y=0, C=1, S=s) \le \alpha$ holds **strictly under within-stratum exchangeability of covered nulls**. Null concept drift violates exchangeability. Moreover, conformal prediction sets `(0, 1)` / `(1,)` are **never** posterior probabilities and cannot be used in Bayes expected-utility equations.
3. **Protocol Sizing Requirement:** Because `MIN_COVERED_CLASS_N = 25` is non-overridable, any future empirical evaluation (Stage 4.6H) testing Platt calibration must supply $\ge 25$ covered positives and $\ge 25$ covered negatives per stratum (requiring $\ge 35$ fit seeds, not `10`).

## 2. Target-Support Geometry Limitations (`estimate_cross_fitted_target_interior`)
1. **Does NOT Identify Physical Target Walls:** Trimmed cross-fitted empirical $Z_t$ quantiles estimate a conservative reachable interior envelope only. They do **not** identify unobserved physical boundaries.
2. **Finite-Sample & Exploration-Policy Sensitivity:** On narrowly explored linear trajectories (as directly observed during `test_14` development), the conservative trimmed envelope minus $2.5\sigma_{\text{tot}}$ can trigger `ICM_INSUFFICIENT_INTERIOR`, conservatively blocking `TRANSFER` (safe, zero negative transfer, but reduces transfer recall).
3. **Measurement Noise & Nonstationarity:** Heavy observation noise can still inflate outer quantiles outward, and nonstationary state drift can cause fold-to-fold support mismatch; both are mitigated only partially by the alignment-dominance and interior-ratio abstention gates.

## 3. Structural Adequacy DWB-ICM Limitations (`compute_dwb_geo_interior_icm`)
1. **Asymptotic, Not Exact Finite-Sample:** Implementing $\ell_n = \max(2, \lceil n_{\text{int}}^{1/3}\rceil)$ and original-time Bartlett weights $W_{ab}$ does **not** automatically guarantee exact finite-sample size across all MA(1), heteroskedastic, or nonstationary processes at $n_{\text{int}} \in [20, 60]$.
2. **Regularity Assumptions Required:** Consistency of Shao (2010) DWB requires weak dependence (mixing), finite fourth moments, stationary innovation correlation structure, and negligible alignment-rotation leakage ($\rho_{\text{nuis}} \le \tau_{\text{nuis}}$).
3. **Unverified Empirical Performance:** Empirical performance of `Caspian-MinUCD-D` on `F1`–`F10` (including `C1/C2` $N=40$ recall and `F5/F6/F9` resolution) remains **completely unverified** until separately authorized Stage 4.6H.
