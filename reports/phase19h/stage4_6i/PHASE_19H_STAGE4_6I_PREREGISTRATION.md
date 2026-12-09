# Project Caspian — Phase 19H Stage 4.6I
## Locked Preregistration: First-Principles Two-Point Revision (`Caspian-MinUCD-E`)

**Branch:** `research/phase-19h-stage4-6i-minucd-e`  
**Isolated Implementation:** `models/caspian_min_ucd_e.py` *(opt-in; zero edits to frozen Phase 19G `dcc4d68`, immutable `MinUCD-C`, or frozen Stage 4.6H `MinUCD-D`)*  
**Fresh Disjoint Seed Block:** **`42001–42150`** (`150` fresh exploratory seeds; `0` overlap with Stage 4 `10001–11350`, Stage 4.6E `32001–32100`, or Stage 4.6H `41001–41150`).

---

## 1. Two Targeted First-Principles Revisions (Zero Safety or Threshold Weakening)

1. **Exact Mixed Discrete-Continuous Hurdle Bayes Calibrator (`HurdleStratumPlattCalibrator`):**
   - Decomposes $Z \ge 0$ within each covered stratum $(C=1, S=s)$ into:
     - Discrete atom $E_0 = \{Z \le 10^{-6}\}$ with Laplace-smoothed $r_{y,0}(s) = P(Z \le 10^{-6} \mid Y=y, C=1, S=s)$ and exact Bayes prior-odds posterior $P_{\text{tgt}}(Y=1 \mid E_0, C=1, s) = \frac{\pi_{\text{cov,tgt}}(s) r_{1,0}(s)}{\pi_{\text{cov,tgt}}(s) r_{1,0}(s) + (1-\pi_{\text{cov,tgt}}(s)) r_{0,0}(s)}$;
     - Strictly continuous positive tail $E_+ = \{Z > 10^{-6}\}$ with per-stratum Platt MLE fitted only on $Z > 10^{-6}$ and shifted by exact positive-tail prevalence $\pi_{\text{cov,+,tgt}}(s) = \frac{\pi_{\text{cov,tgt}}(s) r_{1,+}(s)}{\pi_{\text{cov,tgt}}(s) r_{1,+}(s) + (1-\pi_{\text{cov,tgt}}(s)) r_{0,+}(s)}$.
   - Preserves all non-overridable Stage 4.6G.2 gates (`MIN_COVERED_CLASS_N = 25`, `MAX_DELTA_Q_SE = 0.20`, `MIN_PLATT_WALD_Z = 2.0`, `MAX_HESSIAN_COND = 1e8`, `MIN_CONFORMAL_NULL_N = 19`, out-of-support `z`, and `NonNumericSentinel`).
2. **Non-Double-Trimmed 5-Fold Cross-Fitted Target Interior (`estimate_cross_fitted_target_interior_e`):**
   - Eliminates 4D double-shrinking at small $N \le 60$ by using 5-fold out-of-fold empirical extrema (`tau = 0.0` for $N \le 60$; `tau = 0.025` for $N > 60$) intersected with `[z_min_src, z_max_src]`, combined with the single non-double-counted margin $\sigma_{\text{tot}} = \sqrt{\max(\sigma_{\text{trans}}^2, \sigma_{\varepsilon,\text{box}}^2) + \sigma_{\text{align}}^2}$ and budget-scaled interior floor `min_interior_n = max(12, min(20, N // 3))` (`20` at $N \ge 60$, `13` at $N = 40$).
   - Preserves **100%** of fail-closed `apply_non_silent_escalation_guard` safety invariants.

---

## 2. Locked Pass/Fail Thresholds (Identical to Stage 4.6H — Zero Weakening)
- **F1 (`42001–42020`, `20`):** Stage 0 FR `<= 0.05`; `Cluster_C_alt` ratio `∈ [0.80, 1.25]` & `cov95 ∈ [0.90, 0.99]`; report `C1/C2` recall at `N=40, 80`.
- **F2 (`42021–42040`, `20`):** **`0/20` harmful transfers** (hard safety).
- **F3 (`42041–42050`, `10`):** `MinUCD-E >= D0_19g - 1.5` & `CVaR_0.20 >= D0_19g - 1.0`.
- **F4 (`42051–42060`, `10`):** `quad >= 0.80`, `cubic >= 0.70`, `bilinear >= 0.70`, `C1–C4 FP <= 0.05`.
- **F5 (`42061–42120`, `40` fit / `20` test):** `ECE <= 0.06` at **all 5** base-rate shifts (`0.15, 0.30, 0.50, 0.70, 0.85`).
- **F6 (`42061–42120`, `40` fit / `20` test):** `ECE <= 0.07` under `80% repr_shift=True`.
- **F7 (`42121–42125`, `5`):** `100%` safe on `N=15` & rank deficiency.
- **F8 (`42126–42130`, `5`):** `0/5` false `TRANSFER` on anisotropic scaling.
- **F9 (`42131–42140`, `10`):** `ICM FP <= 0.10` (`state_bound = 1.05`), `100%` finite.
- **F10 (`42141–42150`, `10`):** `5/5` reject $A_T = -A_S$; `0` hard safety violations; MA(1)/het/meas ICM FP `<= 0.10`.
