# Project Caspian — Phase 19H Stage 4.6A: Red-Team Audit of Calibration & Conformal Validity
## Auditing Covered-Population Prior Transport, Uncertainty-Based Selection & Mondrian Guarantees

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6A_CALIBRATION_CONFORMAL_AUDIT.md`  
**Audit Classification:** **`VERIFIED UNDER EXPLICIT ASSUMPTIONS`** (covered-prior identity) / **`OVERSTATED WITHOUT EXCHANGEABILITY`** (conformal fallback under shift).

---

## 1. Exact Assumptions Required for $\pi_{\text{cov}} = \frac{\pi q_1}{\pi q_1 + (1-\pi)q_0}$

By Bayes' theorem, for binary label $Y \in \{0, 1\}$ and coverage indicator $C \in \{0, 1\}$, $P_T(Y=1 \mid C=1) = \frac{\pi_T q_1^T}{\pi_T q_1^T + (1-\pi_T) q_0^T}$ is an **exact probability identity** — **ONLY IF** $(q_0^T, q_1^T)$ are the true target coverage rates!
Using calibration-split estimates $(\hat q_0^{\text{cal}}, \hat q_1^{\text{cal}})$ to predict target covered probabilities requires **five strong assumptions**:
1. **Strict Label Shift:** $P_T(S, C \mid Y = y) = P_{\text{cal}}(S, C \mid Y = y)$ for $y \in \{0, 1\}$.
2. **Known Target Prevalence $\pi_T$:** Unknown in live autonomous deployment (requires unlabeled batch BBSE/EM estimation; impossible for $n_{\text{deploy}} = 1$).
3. **Invariant Uncertainty-Based Selection Mechanism:** In Caspian, $C = \mathbb{I}[\text{status} \ne \text{INSUFFICIENT\_EVIDENCE}]$ is a deterministic function of **estimated uncertainty $\hat\sigma_{\text{total}}$**. Whenever target budget $N$, excitation rank, or transition noise (`noise_s`) changes between calibration and deployment, $\hat\sigma_{\text{total}}$ changes, so **$q_y^T \ne q_y^{\text{cal}}$**!
4. **No Concept Drift:** Class-conditional score distribution $P_T(S \mid Y, C=1)$ is unchanged.
5. **Non-Sparse Calibration Strata:** With `n_fit = 50` stratified by `repr_shift ∈ {False, True}` and $Y \in \{0, 1\}$, sparse cells (`n_cell < 15`) induce substantial Laplace-smoothed bias toward $0.5$ in $\hat q_y$, which distorts $\operatorname{logit}(\hat\pi_{\text{cov}})$ when true $q_y \in \{0.95, 0.55\}$.

---

## 2. Audit of Mondrian Conformal Guarantees (Distinguishing Three Coverage Types)

| Coverage Type | Mathematical Definition | Guaranteed by Mondrian `C4`? | Exact Condition Required |
| :--- | :--- | :---: | :--- |
| **Marginal Coverage** | $P(p(Z_{\text{test}}) \ge \alpha \mid Y=0) \ge 1-\alpha$ | **YES** | Exchangeability of $(Z_{\text{cal}}, Z_{\text{test}})$ under $Y=0$. |
| **Group-Conditional Coverage** | $P(p(Z_{\text{test}}) \ge \alpha \mid Y=0, \text{repr\_shift}=r) \ge 1-\alpha$ | **YES** | **Within-stratum exchangeability** of $(Z_{\text{cal}}, Z_{\text{test}})$ for each $r \in \{0, 1\}$. |
| **Object-Conditional Coverage** | $P(p(Z_{\text{test}}) \ge \alpha \mid Y=0, z_{\text{test}}) \ge 1-\alpha \;\;\forall z_{\text{test}}$ | **NO (IMPOSSIBLE distribution-free)** | Never guaranteed by split-conformal. |

### Where the Stage 4.6 Guarantee Is Overstated:
- Stage 4.6 called Mondrian `C4` a *"prior-free fallback"* against distribution shift. While it IS **prior-free** (invariant to label shift $\pi_T$), it **FAILS under covariate shift or unseen-world shift** (e.g., `Cluster_C_alt` with `noise_s = 0.045`, or changing $N = 40 \to 120$) because $(Z_{\text{cal}}, Z_{\text{test}})$ are **no longer exchangeable** unless the conformity score $z_{\text{stat}}$ is strictly pivotal!
- **Smallest Defensible Correction:** Explicitly state that Mondrian `C4` guarantees **group-conditional null coverage ONLY under within-stratum exchangeability**, and pair Laplace smoothing with Beta-binomial uncertainty intervals on $\hat q_y$ (requiring $n_{\text{cell}} \ge 25$).
