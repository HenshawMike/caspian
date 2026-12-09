# Phase 19H Stage 2 — Failure Analysis & Review Gate Assessment

**Status:** `EXPLORATORY ONLY — NOT CONFIRMATORY EVIDENCE`  
**Recommended Stage 2 Verdict:** **`CONDITIONAL — ADDITIONAL EXPLORATION REQUIRED`**

This document reports **every** observed failure, shortfall, trade-off, and unexercised edge case from Stage 2 exploratory testing with full candor. No threshold was adjusted and no unfavorable cell was concealed.

---

## 1. Summary of Observed Failures & Root Causes

### Failure 1 (HIGH PRIORITY): Residual `1.34×` Underestimation Gap in Investigation A on `Cluster_A` ($N_{\mathrm{src}} = 350, N \in \{80, 120\}$)
- **What Failed:** While `wls_sandwich` cut the frozen `19g_iid` underestimation roughly in half (`1.6258 → 1.3369` at $N=120$, `cov95: 73.75% → 84.17%`), it **still missed** the pre-registered `P19H-H2` adequacy window (`ratio ∈ [0.80, 1.25]`, `cov95 ∈ [0.90, 0.99]`) at $N=80$ (`1.3748`, `82.92%`) and $N=120$ (`1.3369`, `84.17%`).
- **What Was Ruled Out:**
  1. *Linear algebra / shared-source covariance bug:* **Ruled out** by Investigation E Steps 1–4 (`ratio = 1.0296–1.1068`, `cov95 = 92.1%–94.0%`).
  2. *ECM 2-iteration non-convergence:* **Ruled out** by `iter_2` (`1.3369`) vs `conv_10` (`1.3385`, `75%` converged) — virtually identical.
- **Actual Root Cause:** Comparison of Step 4 (`1.1068`) vs Step 5 (`1.3369`) isolates an **unmodeled physical variance component in `Cluster_A`**: `sigma_tgt_sd = 0.125` + `tau_src_sd = 0.057` + `mean_abs_source_bias = 0.023` reflect **nonlinear boundary-clipped target transitions and heteroscedastic residual variance** that are not captured by the homoscedastic linear-Gaussian `cov_trans` posterior. At $N_{\mathrm{src}} = 150$ (`1.1740`, `cov95 = 93.1%`) and $N_{\mathrm{src}} = 1000$ (`1.1456`, `cov95 = 95.8%`), `wls_sandwich` already meets `P19H-H2`; the miss is concentrated in the intermediate $N_{\mathrm{src}} = 350$ cell where target-side empirical residual dispersion exceeds the Gaussian plug-in.
- **Required Before Stage 3:** Investigate whether a **Huber-White empirical residual sandwich** (using observed target residuals $r_i r_i^\top$ in the meat matrix instead of the model-based homoscedastic plug-in) closes the `1.34× → ~1.05×` gap on exploratory seeds without inflating variance on clean Step 0–4 synthetic worlds.

---

### Failure 2 (CRITICAL SAFETY FINDING): `1/20` (`5%`) `C7_non_isomorphic` False Positive at $N = 120$ Across ALL Three Expansion Modes
- **What Failed:** In Investigation B2 at $N = 120$, **all three** modes — frozen `19g_z_expand`, `geo_hessian`, and `null_calibrated_binom` — emitted **`1/20` (`0.05`) `C7_non_isomorphic` false expansion/compatibility alarm** (while `0/20` at $N=40, 80$ and `0/20` on `C7b` at all $N$).
- **Why This Matters:** Pre-registered safety hypothesis `P19H-H7` requires `k <= 1` false acceptance across `150` non-isomorphic trials (`FPR <= 0.67%`). A `5%` exploratory rate at $N = 120$ is a major red flag if `N = 120` is ever used in safety-critical evaluation or if the failure mechanism also occurs at $N = 40$ on a larger sample.
- **Required Before Stage 3:** Inspect the exact failing exploratory seed in `7201–7220` at $N = 120$ to determine whether Safeguard C failed to gate that `C7` trial or whether `compare_constraints_adequacy` was evaluated independently of Safeguard C's dynamics gate in B2. (Note that in Investigation A, Safeguard C rejected `10/10` `C7` trials, and in Investigation D at $N=40$, `C7` harmful transfer was `0/20`.)

---

### Failure 3 (ACCURACY / CALIBRATION TRADEOFF): `C6_combined` Recall Drop (`0.65 → 0.40` at $N = 120$) and Increased High-Confidence False Negatives
- **What Failed:**
  - In Inv B2, `geo_hessian` + `wls_sandwich` reduced `C6_combined` recall at $N = 120$ from `0.65` (`19g_z_expand`) to **`0.40`** (`N=40: 0.10 → 0.05`, `N=80: 0.40 → 0.30`).
  - In Inv C, high-confidence false negatives (`p <= 0.30` on true positives) increased under `C1_geo_logistic` (`6 / 12 / 7` across $N=40/80/120$ vs `4 / 4 / 1` for `C0_19g_logistic`) and `C2a_platt_prior` (`5 / 8 / 5`).
- **Root Cause:** As predicted in [PHASE_19H_REVISED_MATHEMATICAL_ANALYSIS.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_REVISED_MATHEMATICAL_ANALYSIS.md) §D.2, replacing an **overconfident** variance denominator (`19g_iid`, zero geometric variance) with an **honest** denominator (`wls_sandwich` + `geo_hessian`) lowers all $z$-statistics simultaneously. While this eliminates `100%` of `C1–C4` false alarms (`0.00` across all $N$), moderate-effect `C6_combined` shifts fall below the frozen Phase 19G threshold, and the unadjusted logistic mapping turns smaller $z$-scores into overconfident negative probabilities (`p <= 0.30`).
- **Required Before Stage 3:** Verify whether `C2a_platt_prior` + `MondrianConformal` abstention band properly routes borderline `C6` trials into `GEOMETRIC_BOUNDARY_UNCERTAINTY` / `DYNAMICS_UNCERTAINTY` rather than emitting high-confidence `p <= 0.30` false negatives.

---

### Failure 4 (SECONDARY COMPARATOR FAILURE): `null_calibrated_binom` Underperformed `geo_hessian`
- **What Failed:** `null_calibrated_binom` suffered severe power loss on `C2_exp_205` (`0.55` at $N=120$ vs `0.90` for `geo_hessian`) and `C_exp_205` (`0.60` at $N=40$ vs `0.90` for `geo_hessian`) while still incurring `0.05–0.10` `C2` false positives.
- **Recommendation:** **DROP / DO NOT ADVANCE** `null_calibrated_binom`. `geo_hessian` strictly dominates it on both Type-I error and power.

---

### Failure 5 (UNEXERCISED / INSENSITIVE DIAGNOSTICS): `SUSPECTED_MISSPECIFICATION = 0` & Unexercised `C5` Clipping Rescue
- **`SUSPECTED_MISSPECIFICATION` (`0/160` trials):** The `gof_d2 > 2.2` trigger never fired on `C1–C6` at $N=40$. While `0` false triggers on clean worlds is desirable, we have not yet verified on a deliberate **misspecified synthetic world** (e.g., quadratic/nonlinear dynamics) that `SUSPECTED_MISSPECIFICATION` actually fires with high sensitivity.
- **`C5` Clip-Aware Rescue (`20/20` on both standard and in-box restarts):** Because exploratory seeds `7201–7220` did not trigger the rare `~10%` `C5` boundary-clipping abstention seen in Stage D (`18/20`), `evaluate_clip_aware_compatibility` was not stress-tested on a failing `C5` seed.
- **Observation Noise Fragility (`80%` FP at $\sigma_{\mathrm{obs}} = 0.08$):** Confirmed as a real external-validity limitation of extreme-value box diagnostics when observation noise is unmodeled.

---

## 2. Candidate-by-Candidate Advance / Hold / Drop Recommendation

| Candidate Correction | Exploratory Performance Summary | Recommendation |
|---|---|---|
| **`wls_sandwich` (Inv A)** | Exact on Steps 0–4 (`1.03–1.11×`), cuts `Cluster_A` gap in half (`1.63 → 1.34×`), `100%` PSD & scale-invariant, but misses `P19H-H2` at $N_{\mathrm{src}}=350, N=80/120$ | **HOLD FOR TARGETED EXPLORATION** (test empirical Huber-White residual meat on exploratory seeds) |
| **`chol_woodbury_marg` (Inv A)** | Numerically stable at $\Sigma_\Theta=0$, slightly worse than `wls_sandwich` (`1.37×` vs `1.34×`) | **KEEP AS SECONDARY COMPARATOR** |
| **`geo_hessian` (Inv B)** | **Eliminates `100%` of `C1–C4` FPs across all $N$ (`0.00`)**, keeps `C5=1.00`, `C_exp_205=1.00`, `C2_exp_205=0.90`; drops `C6` recall `0.65 → 0.40` | **ADVANCE (CONDITIONAL)** — audit `1/20` `C7@N120` seed first |
| **`null_calibrated_binom` (Inv B)** | Low power (`C2_exp_205 = 0.55`) and non-zero `C2` FPs (`0.05–0.10`) | **DROP** |
| **`PriorOddsPlattCalibrator` (`C2a`) & `BetaCalibrator` (`C2b`) (Inv C)** | Eliminates $N=120$ ECE blowup (`0.109 → 0.035–0.041`), `LogLoss <= 0.30`, cuts `U1–U3` selective risk `57%` (`0.180 → 0.077`) | **ADVANCE** (`C2a_platt_prior` preferred for 2-param parsimony) |
| **`MondrianConformal` (`C4`) (Inv C)** | Outperforms unstratified Split Conformal at $N=120$ (`0.926` vs `0.889`), distribution-free finite-sample control | **ADVANCE** |
| **5-Category Schema & `clip_aware` (Inv D)** | `+0.106` utility (`+0.530` `CVaR_0.20`), `0` regressions, `0/20` `C7` harmful transfer; `SUSPECTED_MISSPECIFICATION` & `clip_aware` rescue unexercised | **HOLD FOR TARGETED EXPLORATION** (add deliberate misspecification + forced-clip stress tests on exploratory seeds) |

---

## 3. Final Stage 2 Verdict

**Verdict:** **`CONDITIONAL — ADDITIONAL EXPLORATION REQUIRED`**

Stage 2 succeeded in proving the core mathematical fixes (`wls_sandwich` exactness on Steps 0–4, `geo_hessian` `0%` `C1–C4` FPR across all $N$, and `PriorOddsPlattCalibrator` / `MondrianConformal` calibration stability) while **honestly surfacing three concrete gaps** (`1.34×` residual `Cluster_A` variance gap, `1/20` `C7@N120` FP, and unexercised `SUSPECTED_MISSPECIFICATION` / `clip_aware` triggers) that should be resolved in a short, focused **Stage 2.1 exploratory pass** (using only authorized exploratory seeds) **before** locking configurations for Stage 3 confirmatory validation.
