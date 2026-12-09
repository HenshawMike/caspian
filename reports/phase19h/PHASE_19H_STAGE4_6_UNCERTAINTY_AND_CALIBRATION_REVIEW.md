# Project Caspian — Phase 19H Stage 4.6: Uncertainty, Calibration & Abstention Review
## 6-Way Uncertainty Taxonomy, Exact Validity of Covered-Prior Transport & Calibration Alternatives

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6_UNCERTAINTY_AND_CALIBRATION_REVIEW.md`

---

## 1. Complete 6-Way Uncertainty Taxonomy & Propagation Map (`[VERIFIED-MATH]`)

| Uncertainty Type | Mathematical Source in Caspian | Scales With $N$? | Current Representation | Missing / Failure Mode |
| :--- | :--- | :---: | :--- | :--- |
| **1. Aleatoric** | Target transition & SLA noise ($\Sigma_{\text{trans}}$, $\sigma_{\text{sla}}^2$) | $O(1/N)$ in parameter est.; irreducible per step | `M_eps_w` in `wls_sandwich` | Accurate on Gaussian interior; skewed by heavy wall clipping. |
| **2. Epistemic (Target)** | Finite target log size $N$, alignment $(Q, c)$ estimation | $O(1/N)$ | $H_w^{-1} M_{\varepsilon,w} H_w^{-1}$ | Accurate (`S4-H1: MET`). |
| **3. Shared-Source Parameter** | Finite source engram $N_{\text{src}}$ ($\Sigma_{\Theta,a}$, $\hat\sigma_{\text{geo}}$) | **$O(1/N_{\text{src}})$ — NON-VANISHING in $N$!** | $H_w^{-1} (\sum_a B_{w,a} \Sigma_{\Theta,a} B_{w,a}^\top) H_w^{-1}$ + `geo_hessian` | Validated (`37.3%` of total var at $N=120$; `S4-H1: MET`). |
| **4. Structural / Model** | Functional form departure (non-isomorphic `C7`, smooth nonlinearity `S4-S4`) | **Does NOT vanish with $N$ or $N_{\text{src}}$** | Safeguard D + `adaptive_misspec_guard` | Scale-only guard misses smooth nonlinearity (`14%` on `S4-S4`). |
| **5. Distribution-Shift** | Label shift ($\pi_{\text{tgt}} \ne \pi_{\text{cal}}$), covariate shift ($N$, `repr_shift` mix), concept drift | Non-vanishing | `PriorOddsPlatt` + `MondrianConformal` | Selection bias from abstention broke $\pi=0.30/0.50$ (`S4-H3`). |
| **6. Decision** | Tail-risk uncertainty on downstream utility $U(u) - U(\text{RECONSTRUCT})$ | Shrinks with $N$ | None (ad-hoc overrides in `D2_sand`) | Caused `C3_dyn_only` `-3.521` & `CVaR_0.20` `-1.974` (`S4-H5`). |

---

## 2. Exact Validity & Failure Boundaries of Covered-Population Prior Transport (`[VERIFIED-MATH]`)

Consider the covered-population prior-transport formula:
$$\pi_{\text{covered}} = \frac{\pi \, q_1}{\pi \, q_1 + (1 - \pi)\, q_0}, \qquad q_y = P(C = 1 \mid Y = y)$$

### When It IS Mathematically Exact:
- **Pure Label Shift:** $P_T(S, C \mid Y = y) = P_{\text{cal}}(S, C \mid Y = y)$ for $y \in \{0, 1\}$, AND target prevalence $\pi$ is known (or consistently estimated via Saerens-Latinne-Decaestecker EM / BBSE).
- Under pure label shift, $q_0^T = q_0^{\text{cal}}$ and $q_1^T = q_1^{\text{cal}}$ are strictly invariant, so shifting the covered-trained Platt logit by $\operatorname{logit}(\pi_{\text{covered}}^T) - \operatorname{logit}(\pi_{\text{covered}}^{\text{cal}})$ is **Bayes-exact** and eliminates Stage 4's `S4-H3` bias at $\pi = 0.30$ and $\pi = 0.50$ without hurting $\pi = 0.15$ or $\pi = 0.85$.

### Three Regimes Where Covered-Prior Transport FAILS:
1. **Covariate Shift Affecting Coverage ($q_y^T \ne q_y^{\text{cal}}$):** If target deployment has a different budget $N$ (e.g., $N=40$ vs $N=120$) or a different fraction of `repr_shift=True` worlds, then $P_T(C=1 \mid Y=y) \ne P_{\text{cal}}(C=1 \mid Y=y)$!
   - *Solution:* Stratify $(q_0, q_1)$ by observable covariates $X_{\text{meta}} = (N, \text{repr\_shift})$ — i.e., **Stratum-Conditional Covered-Prior Transport** $q_y(N, \text{repr\_shift})$!
2. **Concept Drift ($P_T(S \mid Y, C=1) \ne P_{\text{cal}}(S \mid Y, C=1)$):** If the target environment has different transition noise (`Cluster_C_alt` `noise_s = 0.045`) or unmodeled nonlinearity, the log-likelihood ratio $\log \Lambda(S)$ itself shifts. Prior adjustment **cannot** fix concept drift; only pivotal test statistics ($z$-scores properly normalized by $\hat\sigma_{\text{total}}$) + Mondrian conformal p-values protect against it.
3. **Unknown Deployment Prevalence $\pi$:** In real autonomous operation, $\pi$ is not handed to the agent by an oracle! If $\pi$ is unknown, an online EM / Black-Box Shift Estimator (BBSE) can estimate $\hat\pi$ from unlabeled deployment batches, OR when operating single-shot ($n_{\text{deploy}} = 1$), the agent must fall back to **Mondrian conformal $p$-values** (which are strictly **prior-free**!).

---

## 3. Comparison of Calibration Alternatives

| Method | Handles Label Shift? | Handles Asymmetric Abstention? | Handles Covariate Shift ($N$, `repr_shift`)? | Small-Sample Stability (`n_fit=50`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Unadjusted Platt (`C2a_unadj`) | No (`ECE=0.173` @ `0.85`) | Implicitly at $\pi_{\text{cal}}$ | No | High (`3` params) | Rejected |
| Stage 4 Raw-Prior Platt (`C2a_prior_adj`) | Yes (extremes) | **No** (`S4-H3` failed @ `0.30/0.50`) | No | High | Insufficient |
| **Stratum-Conditional Covered-Prior Platt** | **Yes** | **Yes** (exact $(q_0, q_1)$) | **Yes** (stratified by `repr_shift`) | **High** (`+4` counts) | **RECOMMENDED** |
| Temperature-Scaled Beta Calibration | Partial | No (unless paired with $(q_0,q_1)$) | No | Medium | Marginal gain |
| **Mondrian Split-Conformal (`C4`)** | **Prior-free!** | **Exact conditional null** | **Yes** (`repr_shift` strata) | **Exact finite-sample** | **RETAIN AS COMPANION** |
