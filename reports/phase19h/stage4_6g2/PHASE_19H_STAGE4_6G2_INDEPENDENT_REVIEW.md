# Project Caspian — Phase 19H Stage 4.6G.2
## Independent Mathematical Review & Post-Repair Counterexamples

Every repaired equation, threshold, covariance propagation, coordinate transformation, and decision invariant in [caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_d.py) was independently reviewed after implementation.

---

## 1. Review of All Five Repairs

| Repair | Mathematical Soundness | Coordinate & Dimensional Consistency | Verdict |
| :-: | :--- | :--- | :-: |
| **F-01** | `action in safe_set` holds unconditionally across all `64` sentinel combinations; `calibrator=None` fails closed (`confidence_certified=False`, no `TRANSFER`/`PARTIAL_TRANSFER`); `NaN`/`Inf` returns typed `ABSTAIN` before any SVD/matrix-rank call. | Exact | **VERIFIED** |
| **F-02** | Uses canonical `_so_k_basis(K)` and row-vector Jacobian `J_w = dz @ E - (Z - c) @ E @ D`, centered over $\mathcal{I}_{\text{safe}}$ to match `R_perp`, contracted with Stage 1 `rep.sigma_omega` `(d, d)`. Fails closed (`ICM_NUISANCE_UNIDENTIFIED`) on missing/non-PSD `cov_omega`. Brute-force error `2.385e-18`. | Exact `(n_int, K, d)` $\times$ `(d, d)` $\to$ scalar variance vs `tr(S_eps)` | **VERIFIED** |
| **F-03** | Both `sig_trans^2` and `sig_eps_box_sq` are single-step transition residual variances in aligned `U_box` coordinates. `max(sig_trans^2, sig_eps_box_sq) + sig_align^2` prevents negative variance differences and eliminates $\sqrt{2}$ double-counting. | Exact `(N, K)` in `U_box` basis | **VERIFIED** |
| **F-04** | `MAX_DELTA_Q_SE = 0.20` is mathematically reachable under `MIN_COVERED_CLASS_N = 25` (verified `0.213751 > 0.20` at `k0=k1=28, q=0.35`). Complete separation, Fisher Hessian conditioning (`cond <= 1e8`), Wald `z(beta_s) > 2.0`, and out-of-support `z` checks are all active and non-overridable. | Exact | **VERIFIED** |
| **F-05** | `96/96` new adversarial tests + `26/26` regression tests (`122/122`) pass with `0` failures, `0` skipped, and `0` AST Semantic Firewall violations. | N/A | **VERIFIED** |

---

## 2. Adversarial Counterexamples Against the Repaired Implementation

1. **Counterexample R1 (Quasi-Complete Separation with Single Overlap Point):** If 29/30 negatives have $z \le -5$ and 29/30 positives have $z \ge +5$, with 1 overlapping pair at $z = 0$, the strict `max(z0) < min(z1)` complete-separation check passes, while L2 regularization (`1e-4`) keeps $H$ finite — **however**, Fisher information $\hat p(1-\hat p) \approx 0$ on 58/60 points still inflates $\operatorname{SE}(\hat\beta_s)$ and/or $\kappa(H)$, which is caught by the Hessian conditioning (`<= 1e8`) and Wald `z > 2.0` gates!
2. **Counterexample R2 (Extreme Out-of-Support Positive Test Score):** On a genuine massive boundary expansion (`z = +12.0 > z_max_cal = +8.0`), the out-of-support guard (`F-04b`) intentionally declines parametric Platt extrapolation and falls back to `MONDRIAN_CONFORMAL_ONLY` (yielding `p_conf = 1/(n0+1) <= 0.05` and prediction set `(1,)`), which is **conservatively safe** (never invents an unverified extrapolated probability, never silently authorizes `TRANSFER`).
3. **Counterexample R3 (Uncalibrated Pure Dynamics Transfer Calls):** Because `F-01b` makes `calibrator=None` fail closed (`ABSTAIN`), any Stage 4.6H runner testing `CaspianMinUCDD.diagnose()` on `F1`/`F3` where `TRANSFER` or `PARTIAL_TRANSFER` is expected MUST supply a fitted `StratumPlattConformalCalibrator` (or explicitly inspect `paired_mask_report` for pure-dynamics diagnostics). This is a **deliberate fail-closed design property**, not a bug.
