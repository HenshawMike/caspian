# Project Caspian — Phase 19H Stage 4.6F
## 8. Architecture Reconstruction (`Caspian-MinUCD-D` Specification)

**Design Principle:** Preserve the **minimal single-pass architecture** of `Caspian-MinUCD-C` (`~350–420` LOC, zero new heavy dependencies, zero changes to frozen Phase 19G). Apply **strictly surgical, first-principles mathematical replacements** to the three components falsified or exposed in Stage 4.6E.

---

## 1. Architectural Delta: `Caspian-MinUCD-C` $\to$ `Caspian-MinUCD-D`

| Stage / Component | `Caspian-MinUCD-C` (Immutable Baseline) | `Caspian-MinUCD-D` (Proposed Reconstruction) | Defect Closed |
| :--- | :--- | :--- | :--- |
| **Stage 0: Shared Pooled-Drift Fit & Gauge Pre-Screen** | 9-param unpenalized-intercept ridge-PRESS (`3.25e-15` exact), `tr(A)` & `G_delta` pre-screen | **Unchanged** (`0/40` FR in `F1`, `5/5` reject in `F10`) | Already closed |
| **Stage 1: Single-Pass Soft-ECM + `wls_sandwich` + Identifiability Gate** | Stage 4.4 fast batched E-step & `wls_sandwich`; rank + PSD + `n_eff >= K+d` gate | **Unchanged** (`0/20` harmful in `F2`, `0.88–1.09` ratio in `F1`) | Already closed |
| **Stage 2a: Target Geometric Interior $\mathcal{I}_{\text{safe}}$** | Source-only box `[z_min_src, z_max_src]` with `2.5 * box_std` margin, `min_int = 16` | **Cross-fitted (`K=5`-fold) trimmed empirical $Z_t$ support** $\cap$ source box, total margin $\sigma_{\text{tot}} = \sqrt{\sigma_{\text{trans}}^2 + \sigma_{\text{align}}^2 + \sigma_{\text{meas}}^2}$, `min_int = 20`, plus span & alignment-dominance abstention gates | **Closes `F9` (`state_bound = 1.05`)** |
| **Stage 2b: Structural Adequacy ICM** | Mean-centered source-aligned residuals + i.i.d. Rademacher wild bootstrap | **Mean-centered source-aligned residuals + Shao (2010) Dependent Wild Bootstrap (DWB)** using original time indices $t_i$ ($\ell_n = \max(2, \lceil n_{\text{int}}^{1/3}\rceil)$) + **alignment-nuisance dominance gate** ($\tau_{\text{nuis}}$) | **Closes MA(1) temporal dependence & $\delta Q$ nuisance leakage** |
| **Stage 2c: ICM Abstention Handling** | `ICM_INSUFFICIENT_INTERIOR` silently allowed full `TRANSFER` | **`ICM_INSUFFICIENT_INTERIOR` or `ICM_NUISANCE_DOMINATED` forbids full `TRANSFER`** (caps safe set at `{RECONSTRUCT, ABSTAIN}` unless boundary-only mode) | **Closes silent unverified transfer** |
| **Stage 3: Paired HAC + Holm Action Mask** | Paired $d_i = \|e_{\text{src},i}\|^2 - \|\hat e_{\text{PRESS},i}\|^2$, Bartlett lag-1 HAC, Holm FWER | **Unchanged** (`0.000` delta vs `D0_19g` in `F3`, `10/10 PARTIAL_TRANSFER`) | Already closed |
| **Layer 2: Calibration Module (`StratumPlattConformalCalibrator`)** | Single pooled Platt across `rs=0/1` + `(q0, q1)` table (`min_cell_n=25` overridable) | **Separate per-stratum Platt models** `(a_s, b_s, c_s)` + stratum-specific $\pi_{\text{cal,cov}}(s)$ + explicit `prior_type ∈ {"unconditional", "covered"}` + hard non-overridable gate ($n_{0,\text{cov}}(s), n_{1,\text{cov}}(s) \ge 25$, $\operatorname{SE}(\hat\delta_q) \le 0.30$, $\hat\beta_s > 0$) + Mondrian conformal (`n_{0,\text{cov}} >= 19`) + typed `CALIBRATION_INVALID` sentinel | **Closes `F6` (`0.1234`) & `F5` (`0.0815`) + non-silent escalation** |

---

## 2. Clean Dataflow Diagram (`Caspian-MinUCD-D`)

```
(Z_t, A_t, Z_next, X_obs)
   │
   ├─► [Stage 0] fit_pooled_target_sufficient_stats (9-param ridge-PRESS)
   │      └─► screen_stage0_gauge_invariants ──(extreme violation)──► RECONSTRUCT
   │
   ├─► [Stage 1] Single-Pass Batched Soft-ECM + wls_sandwich (Stage 4.4 fast kernels)
   │      └─► Identifiability Gate (PSD, rank_c, rank_w, n_eff >= K+d) ──(fail)──► ABSTAIN
   │
   ├─► [Stage 2] Tier-1 Safety Filter (Bonferroni alpha/3)
   │      ├─► Safeguard D + Epistemic Ratio ──(fail)──► RECONSTRUCT
   │      ├─► Cross-Fitted Safe Interior I_safe (Z_t-only, source ∩ target support, sigma_tot)
   │      ├─► Nuisance-Dominance Gate & n_int >= 20 ──(abstain)──► ABSTAIN (no silent TRANSFER)
   │      └─► Dependent Wild Bootstrap ICM (original time indices t_i) ──(p < alpha/3)──► RECONSTRUCT
   │
   ├─► [Stage 3] Paired HAC Loss-Difference + Holm FWER Action Mask
   │      ├─► n_ok == A ──► TRANSFER
   │      ├─► n_ok >= ceil(A/2) ──► PARTIAL_TRANSFER
   │      └─► else ──► RECONSTRUCT
   │
   └─► [Layer 2] StratumPlattConformalCalibrator (Decoupled, Typed Validity Contract)
          ├─► VALID_STRATUM_PLATT ──► calibrated prob_covered(z, s, prior_type)
          ├─► MONDRIAN_CONFORMAL_ONLY ──► p_conf(z, s) ONLY (prob_covered = None; TypeError if coerced)
          └─► CALIBRATION_INVALID ──► boundary = INSUFFICIENT_EVIDENCE (never escalates to confident TRANSFER)
```

---

## 3. Simplicity & Isolation Audit
- **Total estimated code size:** `~420` LOC in a new isolated module (e.g. `models/caspian_min_ucd_d.py`, **never** overwriting `models/caspian_min_ucd.py` or frozen Phase 19G).
- **Zero new external libraries:** Pure NumPy + SciPy (`scipy.stats.t`, `scipy.linalg.cholesky`, `scipy.optimize.minimize`).
- **Zero Semantic Firewall risk:** Strictly neutral latent telemetry `(Z_t, A_t, Z_next, X_obs)`.
