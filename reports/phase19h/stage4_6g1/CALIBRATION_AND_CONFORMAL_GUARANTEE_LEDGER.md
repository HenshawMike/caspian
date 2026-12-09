# Project Caspian — Phase 19H Stage 4.6G.1
## Audits B & E: Calibration and Mondrian Conformal Guarantee Ledger

---

## Part I — Audit B: Stratum-Conditional Platt Calibration

### B1. Stratum Isolation (`Directly verified`)
- `StratumPlattConformalCalibrator.fit()` loops over `flag in (False, True)`, slicing `m_cov = (rs == flag) & cov` independently for `repr_shift=False` and `repr_shift=True`. Zero cross-stratum leakage in parameters, priors, or null scores.
- Stratum membership `repr_shift: bool` is observable at prediction time from Stage 1 alignment. If a stratum is absent or sparse (`< 25` covered per class), `platt_fitted = False` cleanly routes to `_conformal_fallback()`.

### B2. First-Principles Bayes Prior-Odds Derivation (`Mathematically established`)
Within fixed stratum $s$ and covered event $C=1$, logistic regression on calibration data estimates $\hat g_s(z, N) \approx \log \frac{p_{\text{cal}}(z, N \mid Y=1, C=1, s)}{p_{\text{cal}}(z, N \mid Y=0, C=1, s)} + \operatorname{logit}\pi_{\text{cal,cov}}(s)$. Subtracting $\operatorname{logit}\hat\pi_{\text{cal,cov}}(s)$ isolates $\hat\ell_s(z, N)$, and adding $\operatorname{logit}\pi_{\text{cov,tgt}}(s)$ yields the exact target covered log-odds.
- Verified in code (`L634–L637`): applied **exactly once**, in the **correct direction** (`g_s - logit(pi_cal_cov) + logit(pi_cov_t)`).
- Under `prior_type="unconditional"`, $\pi_{\text{cov,tgt}} = \frac{\pi_{\text{tgt}} q_1}{\pi_{\text{tgt}} q_1 + (1-\pi_{\text{tgt}}) q_0}$; under `prior_type="covered"`, $\pi_{\text{cov,tgt}} = \pi_{\text{tgt}}$. Mixing raises `ValueError`.

### B3. Numerical Estimation & Gate Audit (`MAJOR Defect F-04`)
1. **Dead Gate (`F-04a` — Directly verified):** With Laplace smoothing $\hat q_y = (k_y + 1)/(n_y + 2)$ and $k_0, k_1 \ge 25$, $\sup \operatorname{SE}(\hat\delta_q) = \sqrt{2/26} = 0.27735 < 0.30$. Thus `MAX_DELTA_Q_SE = 0.30` can **never** trigger after `MIN_COVERED_CLASS_N = 25` passes!
2. **Omitted Wald & Hessian Checks (`F-04b` — Directly verified):** `_fit_logistic_mle` only checks `w[1] <= 0.0` (with L2 penalty `1e-4`, which prevents infinite weights under complete separation but does **not** detect near-zero noisy slopes $\hat\beta_s = 10^{-5}$ or singular/ill-conditioned Hessians). Stage 4.6F's $z_{\text{Wald}}(\hat\beta_s) > 2.0$ and in-support $z$ checks were omitted.
3. **Nature of Thresholds:** `n0_cov >= 25`, `n1_cov >= 25`, `SE <= 0.30` are **engineering / asymptotic heuristics**, NOT exact finite-sample calibration bounds.

### B4. Calibration Claim Ledger

| Calibration Claim | Classification | Exact Basis & Boundary |
| :--- | :-: | :--- |
| Calibration within fixed observed stratum under invariant $p(z \mid Y, C=1, s)$ & large $n_{y,\text{cov}}$ | **Assumption-dependent** | Requires log-linear LLR, well-conditioned MLE, Wald $z(\hat\beta_s) > 2$, and no concept drift. |
| Calibration under prior-probability (label) shift $\pi_{\text{tgt}}(s)$ | **Assumption-dependent** | Valid iff $\pi_{\text{tgt}}(s)$ is known, `prior_type` matches, and $q_y(s), p(z \mid Y, C=1, s)$ are invariant. |
| Calibration under covariate / stratum shift $P(S)$ | **Established** *(asymptotically under A7)* | Separate per-stratum models make $P(Y=1 \mid z, C=1, s)$ invariant to $P(S)$. |
| Calibration under concept drift ($p(z \mid Y, C=1, s)$ shifts) | **False / Unsupported** | Unidentifiable from unlabeled target data; Platt can be arbitrarily miscalibrated. |
| Calibration under representation shift (`rs=True`) | **Assumption-dependent** | Valid only within the `rs=True` stratum if alignment-noise distribution matches calibration. |
| Calibration on covered population ($C=1$) vs. unconditional target population | **Covered only** | Emits $P(Y=1 \mid z, C=1, s)$ on covered points only; **never** calibrated on abstained ($C=0$) points. |
| "Distributionally robust calibration" | **False** | Must **never** be claimed. |

---

## Part II — Audit E: Mondrian Conformal Fallback Guarantee Ledger

- **Conformity Score & P-Value (`Directly verified`):** Nonconformity score is $z$ (`max_z_stat`); tie-inclusive formula $p_{\text{conf}} = \frac{1 + \sum_{i=1}^{n_0} \mathbb{I}(z_i \ge z)}{1 + n_0}$ handles ties conservatively (increases $p_{\text{conf}}$, protecting Type-I error).
- **Prediction Set (`Directly verified`):** Returns `(0, 1)` when $p_{\text{conf}} > \alpha$ and `(1,)` when $p_{\text{conf}} \le \alpha$; `prob_covered` is `NonNumericSentinel` (cannot be coerced to posterior).
- **Resolution at `n0_cov = 19`:** Minimum attainable p-value is $1/20 = 0.05$, which is the bare mathematical floor to ever reject at $\alpha = 0.05$ (`p_conf <= 0.05` only if $z$ strictly exceeds all 19 calibration nulls — very low power!).

| Conformal Claim | Classification | Exact Scope & Limitation |
| :--- | :-: | :--- |
| Finite-sample Type-I control $P(0 \notin \Gamma_\alpha \mid Y=0, C=1, S=s) \le \alpha$ | **Established** *(under A9)* | Conditional on fixed stratum $S=s$ and covered population $C=1$, **strictly under within-stratum exchangeability of covered nulls**. |
| Marginal unconditional coverage across $C \in \{0, 1\}$ | **Unsupported** | Adaptive post-data selection of $C=1$ restricts guarantee to the covered subpopulation. |
| Coverage under representation shift or null concept drift | **Assumption-dependent / False under drift** | If `rs=True` test nulls are not exchangeable with `rs=True` calibration nulls (e.g. shifted noise floor), exchangeability breaks and Type-I error inflates. |
| Ambiguous set `(0, 1)` cannot authorize transfer | **Failed on `PARTIAL_TRANSFER` (`F-01a`)** | Blocks `TRANSFER`, but `apply_non_silent_escalation_guard` fails to block `PARTIAL_TRANSFER` under `MONDRIAN_CONFORMAL_ONLY`! |
