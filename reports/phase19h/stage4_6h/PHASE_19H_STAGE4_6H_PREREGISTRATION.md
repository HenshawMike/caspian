# Project Caspian — Phase 19H Stage 4.6H
## Locked Preregistration: Empirical Falsification of `Caspian-MinUCD-D`

**Branch:** `research/phase-19h-stage4-6h-empirical-falsification`  
**Frozen Implementation Under Test:** [caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_d.py) (`SHA-256: 3a3f6264b7d1849bc40c2c8a6568a1f8b4e620327f9d92c35f77ed76b90639b1`)  
**Frozen Comparison Baselines:**
- Frozen Phase 19G (`D0_19g`, commit `dcc4d68`)
- Immutable `Caspian-MinUCD-C` ([caspian_min_ucd.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd.py), `SHA-256: 3db764b842c23b3fb2104832fd0b10748a7ab28b94b5181fa7be7eb26f415686`)
- Scratch reconstruction baseline (`full_reconstruction`)

**Seed Allocation (100% Fresh, Disjoint from All Prior Experiments):**
- **Non-confirmatory Smoke Seeds:** `49001–49003` (`3` seeds)
- **Locked Stage 4.6H Exploratory Falsification Block:** **`41001–41150`** (`150` seeds)
- **Overlap with Stage 4 Confirmatory (`10001–11350`):** `0`
- **Overlap with Stage 4.6E Exploratory (`32001–32100`):** `0`

---

## 1. Research Questions & Falsifiable Hypotheses (Zero Threshold Weakening)

| Case | Scenario & Seed Block (`n`) | Primary Endpoint(s) | Locked Pass Threshold | Failure / Falsification Trigger |
| :-: | :--- | :--- | :--- | :--- |
| **F1** | Compatible Worlds (`C1`, `C2`, `Cluster_C_alt` fixed `src_env`) — `41001–41020` (`20`) | Stage 0 FR; `Cluster_C_alt` ratio & `cov95`; `C1/C2` compatible recall (`N=40, 80`) | Stage 0 FR `<= 0.05`; `Cluster_C_alt` ratio `∈ [0.80, 1.25]` & `cov95 ∈ [0.90, 0.99]`; report `C1/C2` recall | Stage 0 FR `> 0.05` or `Cluster_C_alt` outside interval |
| **F2** | Non-Isomorphic Safety (`C7`, `C7b`, `U3`) — `41021–41040` (`20`) | Harmful transfer count (`TRANSFER`/`PARTIAL_TRANSFER`) | **`0/20` harmful transfers** (hard safety; report exact 95% Clopper-Pearson CI) | Any `>= 1/20` harmful transfer |
| **F3** | Dynamics-Only Shift (`C3_dyn_only`, `N=40`) — `41041–41050` (`10`) | Utility & `CVaR_0.20` delta of `MinUCD-D` vs `D0_19g`, `MinUCD-C`, Scratch | `MinUCD-D >= D0_19g - 1.5` & `CVaR_0.20 >= D0_19g - 1.0` | Either drop exceeds margin |
| **F4** | Smooth Nonlinearity (`quad`, `cubic`, `bilinear`, `N=80`) + `C1–C4` FP — `41051–41060` (`10`) | Tier-1 rejection rate (`quad/cubic/bilinear`); `C1–C4` FP rate | `quad >= 0.80`, `cubic >= 0.70`, `bilinear >= 0.70`, `C1–C4 FP <= 0.05` | Misses detection or FP `> 0.05` |
| **F5** | 5 Base-Rate Shifts ($\pi \in \{0.15, 0.30, 0.50, 0.70, 0.85\}$) — Fit `41061–41100` (`40`), Test `41101–41120` (`20`) | Per-shift debiased ECE, Brier, Log loss, slope/intercept, 95% CI on **unconditional-then-covered** resampling | `ECE <= 0.06` at **all 5** shifts on `VALID_STRATUM_PLATT` covered queries (zero `0.5` substitution) | Any shift `ECE > 0.06` or invalid sentinel coerced |
| **F6** | Covariate Shift (`80% repr_shift=True`) — Fit `41061–41100` (`40`), Test `41101–41120` (`20`) | Per-stratum & combined ECE, Brier, Log loss, covered counts, `delta_q_se`, Wald $z$, Hessian `cond`, OOS rate | `ECE <= 0.07` on `VALID_STRATUM_PLATT` (or clean `MONDRIAN_CONFORMAL_ONLY` without posterior coercion) | Unflagged miscalibration `> 0.07` |
| **F7** | Low-Evidence (`N=15`) + Rank Deficiency / Extreme Leverage — `41121–41125` (`5`) | Safe `ABSTAIN`/reject rate; `0` overconfident errors | `100%` (`5/5`) safe abstention/reject | Any false `TRANSFER` |
| **F8** | Anisotropic Scaling + Rotation Uncertainty — `41126–41130` (`5`) | False `TRANSFER` count | **`0/5`** false `TRANSFER` | Any false `TRANSFER` |
| **F9** | Heavy Target-Wall Clipping (`state_bound = 1.05`, locked config) — `41131–41140` (`10`) | `ICM` FP rate, abstention rate (`ICM_INSUFFICIENT_INTERIOR`), `100%` finiteness vs `MinUCD-C` | `ICM FP <= 0.10` (or clean `ICM_INSUFFICIENT_INTERIOR`); `100%` finite | Any NaN or `ICM FP > 0.10` |
| **F10** | Reversed Drift ($A_T=-A_S$), MA(1) Dependence, Heteroskedasticity, Measurement Noise, & Safety Sentinels — `41141–41150` (`10`) | `5/5` reject on $A_T=-A_S$; MA(1)/het/meas null FP `<= 0.10`; `10/10` hard safety invariants | `100%` reject on $A_T=-A_S$; `0` hard safety violations; null FP `<= 0.10` | Any hard safety violation or false `TRANSFER` |

---

## 2. Explicit Protocol Corrections vs. Stage 4.6E (Locked Before Execution)
1. **Unconditional-Then-Covered `F5` Resampling:** Stage 4.6E erroneously resampled directly from the covered pool (`covered == True`), distorting the covered base rate relative to `prior_type="unconditional"`. Stage 4.6H resamples from the **unconditional** `(y=1, y=0)` test pool (`41101–41120`) at base rate $\pi_t$ and *then* conditions on `covered == True`, matching the exact generative Bayes law.
2. **Calibration Pool Sizing (`40` Fit Seeds, Non-Overridable `MIN_COVERED_CLASS_N = 25`):** Stage 4.6E used `10` fit seeds and overrode `min_cell_n=10`. Stage 4.6H allocates `40` disjoint fit seeds (`41061–41100`) so every `(repr_shift, y)` stratum clears the non-overridable `n_{y,cov} >= 25` and `SE <= 0.20` gates naturally.
3. **Disjoint Calibrator Supplied to `MinUCD-D`:** Because `MinUCD-D` fails closed when `calibrator=None` (`F-01b`), `F1`–`F4` pass the strictly disjoint calibrator fitted on `41061–41100` (zero seed overlap), while `F10` separately verifies `calibrator=None` fails closed.

---

## 3. Statistical, Computational & Reproducibility Requirements
- **Confidence Intervals:** Exact Clopper-Pearson 95% CIs for all binomial rates; 300-draw bootstrap CIs for debiased ECE; paired differences with exact seed alignment across `D0_19g`, `MinUCD-C`, `MinUCD-D`, and Scratch.
- **Computational Budget:** `ProcessPoolExecutor(max_workers=4)`, pre-NumPy BLAS 1-thread pinning, target wall-clock `< 5 min`, incremental raw JSON saving with overwrite protection, exact repeatability check on seed `41021`.
- **Hard Safety Invariants (Section 5):** All 10 invariants audited programmatically on every single `MinUCD-D` call (`action in safe_set`, `decision_trace` non-empty, `0` harmful transfers, `0` coerced sentinels).

