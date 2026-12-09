# Project Caspian — Phase 19H Stage 4.6G
## Implementation Contract: `Caspian-MinUCD-D` (`models/caspian_min_ucd_d.py`)

**Authority:** Strictly derived from the approved Stage 4.6F mathematical and architectural reconstruction ([ARCHITECTURE_RECONSTRUCTION.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6f/ARCHITECTURE_RECONSTRUCTION.md), [MATHEMATICAL_CLAIMS_LEDGER.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6f/MATHEMATICAL_CLAIMS_LEDGER.md)).  
**Isolation Mandate:** Implemented exclusively in a new opt-in module `models/caspian_min_ucd_d.py`. **Zero** edits to `models/caspian_min_ucd.py` (immutable MinUCD-C baseline), frozen Phase 19G (`dcc4d68`), or any prior stage logs/manifests.  
**Epistemic Boundary:** Passing implementation tests verifies algebraic/algorithmic faithfulness only — **NOT** empirical validation.

---

## 1. Module Boundaries, Public API & Typed Sentinels

### 1.1 Typed Failure Sentinels (Non-Coercible)
```python
class CalibrationStatus(str, Enum):
    VALID_STRATUM_PLATT = "VALID_STRATUM_PLATT"
    MONDRIAN_CONFORMAL_ONLY = "MONDRIAN_CONFORMAL_ONLY"
    CALIBRATION_INVALID = "CALIBRATION_INVALID"

class NonNumericSentinel:
    """Typed non-numeric sentinel that raises TypeError on float(), int(), or bool()
    coercion — making silent `prob or 0.5` substitution mathematically impossible."""
    def __init__(self, code: str, reason: str): ...
    def __bool__(self) -> bool: raise TypeError(...)
    def __float__(self) -> float: raise TypeError(...)
```

### 1.2 Public Functions & Classes in `models/caspian_min_ucd_d.py`
| Symbol | Signature & Role | Return Type |
| :--- | :--- | :--- |
| `fit_pooled_target_sufficient_stats_d` | `(Z_t, A_t, Z_next, n_actions, ridge_slope=1e-2, intercept_eps=1e-8)` — Exact 9-param unpenalized-intercept ridge-PRESS sufficient statistics (independent clean implementation, zero coupling to `caspian_min_ucd.py` mutation). | `PooledTargetStatsD` |
| `screen_stage0_gauge_invariants_d` | `(src_dyn, stats, trace_z_thresh=4.0, gram_rel_thresh=1.25)` — Conservative gauge-invariant pre-screen. | `Dict[str, Any]` |
| `estimate_cross_fitted_target_interior` | `(Z_t, A_t, dyn_f, sigma_align_box_diag, sigma_eps_hat, box_margin_sigma=2.5, n_folds=5, min_interior_n=20)` — Strictly $(Z_t, A_t)$-measurable 5-fold cross-fitted trimmed support $\cap$ source box interior estimator. | `TargetInteriorReport` |
| `compute_dwb_geo_interior_icm` | `(Z_t, A_t, Z_next, dyn_f, interior_report, sigma_align_box_diag, sigma_eps_hat, tau_nuis=0.25, n_boot=500, seed=0)` — Shao (2010) Dependent Wild Bootstrap ICM over original time indices $t_i$ with alignment-nuisance gate. | `Dict[str, Any]` |
| `evaluate_paired_action_mask_d` | `(src_errs_sq, press_errs_sq, A_t, n_actions, valid_pooled, alpha=0.05, mean_tol=0.05)` — Paired Bartlett lag-1 HAC + Holm-Bonferroni FWER action mask. | `Dict[str, Any]` |
| `StratumPlattConformalCalibrator` | Non-overridable gates (`MIN_COVERED_CLASS_N=25`, `MAX_DELTA_Q_SE=0.30`, `MIN_CONFORMAL_NULL_N=19`). Separate Platt models for `repr_shift=False/True`, explicit `prior_type ∈ {"unconditional", "covered"}`, Mondrian conformal prediction set fallback, typed `CALIBRATION_INVALID` sentinel. | `CalibrationResult` |
| `CaspianMinUCDD` | Four-action unified decision engine (`TRANSFER`, `PARTIAL_TRANSFER`, `RECONSTRUCT`, `ABSTAIN`) with auditable `decision_trace` and strict non-silent-escalation invariants. | `MinUCDDDecisionReport` |

---

## 2. Exact Mathematical Equations Mapped to Implementation

### A. Stratum-Specific Calibration (`StratumPlattConformalCalibrator`)
1. **Per-stratum covered logistic fit** ($s \in \{\text{False}, \text{True}\}$): on rows $(C_i = 1) \land (S_i = s)$, minimize L2-regularized (`1e-4` on non-intercept weights for numerical stability without distorting MLE) negative log-likelihood for:
   $$\hat g_s(z, N) = \hat\alpha_s + \hat\beta_s z + \hat\gamma_s \log(N)$$
2. **Stratum covered calibration prior:** $\hat\pi_{\text{cal,cov}}(s) = \operatorname{clip}\!\bigl(\frac{1}{n_{\text{cov}}(s)}\sum_{i \in \mathcal{D}_{\text{cov},s}} y_i,\ 10^{-4},\ 1-10^{-4}\bigr)$.
3. **Log-likelihood ratio:** $\hat\ell_s(z, N) = \hat g_s(z, N) - \operatorname{logit}\hat\pi_{\text{cal,cov}}(s)$.
4. **Selection probabilities & delta-method SE:**
   $$\hat q_y(s) = \frac{k_y(s) + 1}{n_y(s) + 2}, \qquad \operatorname{SE}(\hat\delta_q(s)) = \sqrt{\frac{1 - \hat q_1(s)}{n_1(s)\,\hat q_1(s)} + \frac{1 - \hat q_0(s)}{n_0(s)\,\hat q_0(s)}}$$
5. **Explicit `prior_type` contract (raises `ValueError` for any other value):**
   - `prior_type == "unconditional"`: $\pi_{\text{cov,tgt}}(s) = \frac{\pi_{\text{tgt}}\,\hat q_1(s)}{\pi_{\text{tgt}}\,\hat q_1(s) + (1-\pi_{\text{tgt}})\,\hat q_0(s)}$ (requires $\operatorname{SE}(\hat\delta_q(s)) \le 0.30$).
   - `prior_type == "covered"`: $\pi_{\text{cov,tgt}}(s) = \pi_{\text{tgt}}$.
6. **Non-overridable gates:** $n_{0,\text{cov}}(s) \ge 25$, $n_{1,\text{cov}}(s) \ge 25$, $\hat\beta_s > 0$ (and finite converged fit), $\operatorname{SE}(\hat\delta_q(s)) \le 0.30$ (for `unconditional`), finite `deploy_prior ∈ (0, 1)`.
7. **Mondrian conformal fallback:** requires $n_{0,\text{cov}}(s) \ge 19$:
   $$p_{\text{conf}}(z, s) = \frac{1 + \sum_{i \in \mathcal{D}_{0,\text{cov},s}} \mathbb{I}(z_i \ge z)}{1 + n_{0,\text{cov}}(s)}, \qquad \Gamma_\alpha(z, s) = \begin{cases} (0, 1) & p_{\text{conf}} > \alpha \\ (1,) & p_{\text{conf}} \le \alpha \end{cases}$$

### B. Target-Support Geometry (`estimate_cross_fitted_target_interior`)
1. Deterministic 5-fold partition of `{0, ..., N-1}` (`fold(i) = i % 5`). For each fold $f \in \{0,\dots,4\}$, compute trimmed quantiles over $\mathcal{U}_{-f,k} = \{u_{j,k} : j \notin \text{fold } f\}$ with $\tau = \max(0.025, 2.0 / N_{-f})$.
2. Intersect with source box: $L_{i,k} = \max(z_{\min,k}^{\text{src}}, \hat q_{\text{lo},k}^{(-f)})$, $U_{i,k} = \min(z_{\max,k}^{\text{src}}, \hat q_{\text{hi},k}^{(-f)})$.
3. Combined uncertainty margin: $\sigma_{\text{tot},i,k} = \sqrt{\sigma_{\text{trans},a_i,k}^2 + \sigma_{\text{align},k}^2 + \sigma_{\text{meas},k}^2}$, where $\sigma_{\text{meas},k} = \sqrt{\max((U_{\text{box}}^\top \hat\Sigma_{\varepsilon,T} U_{\text{box}})_{kk}, 10^{-8})}$.
4. Admission: $\min_k \frac{\min(u_{\text{unc},i,k} - L_{i,k},\ U_{i,k} - u_{\text{unc},i,k})}{\sigma_{\text{tot},i,k}} > 2.5$.
5. Abstention (`ICM_INSUFFICIENT_INTERIOR`) if ANY of: $n_{\text{int}} < 20$, collapsed interior span ($< 3\bar\sigma_{\text{tot},k}$), alignment-dominance ($\max_k \sigma_{\text{align},k} > 0.25 \cdot \frac{\text{span}_k}{2}$), or $n_{\text{int}} / N < 0.25$.

### C. Structural Adequacy DWB-ICM (`compute_dwb_geo_interior_icm`)
1. Alignment-nuisance gate: $\rho_{\text{nuis}} = \frac{\sum_k \sigma_{\text{align},k}^2}{\max(\sum_k \sigma_{\text{meas},k}^2, 10^{-8})} > \tau_{\text{nuis}}$ (`0.25`) $\implies$ `ICM_NUISANCE_DOMINATED`.
2. Block length: $\ell_n = \max(2, \lceil n_{\text{int}}^{1/3} \rceil)$.
3. Bartlett temporal correlation over **original time indices $t_i = \texttt{idx\_int}[i]$**:
   $$W_{ab} = \max\!\left(0.0,\ 1.0 - \frac{|t_a - t_b|}{\ell_n}\right), \qquad W + 10^{-10}I = L_W L_W^\top$$
4. Vectorized Gaussian DWB ($\Xi = L_W G$, $G \sim \mathcal{N}(0, I_{n_{\text{int}} \times B})$), mean-recentered residuals $R_\perp^{(b)}$, $T_n^{(b)} = \frac{1}{n_{\text{int}}(n_{\text{int}}-1)}\operatorname{tr}(K_\gamma R_\perp^{(b)} R_\perp^{(b)\top})$, $p_{\text{ICM}} = \frac{1 + \sum_b \mathbb{I}(T_n^{(b)} \ge T_n)}{1 + B}$.

### D. Non-Silent-Escalation Invariants (`CaspianMinUCDD`)
- **Hard Rule:** None of `{CALIBRATION_INVALID, MONDRIAN_CONFORMAL_ONLY, ICM_INSUFFICIENT_INTERIOR, ICM_NUISANCE_DOMINATED}` may ever emit confident `TRANSFER` (`action == "TRANSFER"` is strictly forbidden; `confidence_certified = False`; explicit reason code and `decision_trace` entry required).

---

## 3. Explicit Epistemic Classification of Claims

| Category | Components in `Caspian-MinUCD-D` |
| :--- | :--- |
| **Exact Algebraic / Control-Flow Identities** | Ridge-PRESS LOO identity (`tol <= 1e-12`); cross-fitting fold disjointness; non-coercible sentinel enforcement; non-silent-escalation control-flow invariants; Semantic Firewall AST purity. |
| **Exact Finite-Sample Statistical Property** | Mondrian conformal Type-I error $\le \alpha$ **strictly under within-stratum exchangeability of covered nulls** (A9). |
| **Asymptotic Statistical Claims** | Per-stratum Platt Bayes-odds calibration (under A7, no concept drift); delta-method $\operatorname{SE}(\hat\delta_q)$; Shao (2010) DWB-ICM under mixing + weak dependence; Bartlett lag-1 paired HAC. |
| **Finite-Sample Heuristics / Safeguards** | `min_interior_n = 20`, `tau_nuis = 0.25`, `gamma_wall = 2.5`, `mean_tol = 0.05`, `min_cell_n = 25`, `SE(delta_q) <= 0.30`. Passing these gates does **NOT** guarantee good calibration or exact finite-sample size. |
| **Unverified Empirical Claims** | All real-world performance on `F1`–`F10` (deferred strictly to separately authorized Stage 4.6H). |
