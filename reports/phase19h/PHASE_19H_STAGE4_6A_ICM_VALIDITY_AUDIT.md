# Project Caspian — Phase 19H Stage 4.6A: Red-Team Audit of Wild-Bootstrap Bierens ICM
## Exposing the $w_i > 0.85$ Selection-Truncation Defect & Finite-Sample Limitations

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6A_ICM_VALIDITY_AUDIT.md`  
**Audit Classification:** **`INVALID AS FORMULATED (SELECTION-TRUNCATION BIAS ON $w_i(r_i) > 0.85$ + ESTIMATION-EFFECT IGNORED)`**

---

## 1. Exact Mathematical Specification of the Proposed Test

- **Null Hypothesis ($H_0$):** $\mathbb{E}[\tilde r_i \mid z_i] = 0$ almost surely for interior transitions, where $\tilde r_i = L_i^{-1}(z'_i - \hat f(z_i, a_i))$.
- **Alternative Hypothesis ($H_1$):** $\mathbb{E}[\tilde r_i \mid z_i] = \delta(z_i) \not\equiv 0$ on a set of positive measure.
- **Proposed Statistic:** $T_{\text{ICM}} = \frac{1}{(\sum w_i)^2}\sum_{i \ne j} w_i w_j \langle \tilde r_i, \tilde r_j \rangle \exp(-\|z_i - z_j\|^2 / 2\gamma^2)$, restricted in Stage 4.6's Independent Review to $w_i > 0.85$, calibrated via Rademacher wild bootstrap $\tilde r_i^* = \xi_i \tilde r_i$ ($\xi_i \in \{-1, +1\}$).
- **Complexity:** $O(N^2 K + B_{\text{boot}} N^2)$ (`~0.4 ms` at $N=80, B=500$).

---

## 2. Three Fundamental Mathematical Defects Exposed by Red-Team Audit

### Defect 1 — Fatal Selection-Truncation Bug From Conditioning on $w_i(r_i) > 0.85$ (`INVALID`)
In Soft-ECM, the interior responsibility $w_i = P(z_i = \text{int} \mid r_i)$ is an **explicit nonlinear decreasing function of the residual magnitude $\|r_i\|$**! Restricting the ICM test to $\{i : w_i(r_i) > 0.85\}$ causes **two simultaneous failures**:
1. **Under $H_1$ (Destroys Power):** Any state region where nonlinear drift $\delta(z_i)$ is large produces large residuals $\|r_i\|$, which Soft-ECM immediately assigns **low $w_i$** (classifying them as `mutated` or `boundary`)! Filtering to $w_i > 0.85$ **systematically deletes the exact nonlinear observations** the test is supposed to detect!
2. **Under $H_0$ (Invalidates Wild Bootstrap):** Near a one-sided wall, the boundary class density $p(r_i \mid z_i = \text{bnd})$ is asymmetric in $r_i$ (outward residuals get higher boundary weight). Therefore, conditioning on $w_i(r_i) > 0.85$ truncates $r_i$ **asymmetrically**, yielding $\mathbb{E}[\tilde r_i \mid z_i, w_i > 0.85] \ne 0$ even under $H_0$ — directly violating the zero-conditional-mean assumption of the Rademacher wild bootstrap!

### Defect 2 — Parameter-Estimation Effect & Markov Trajectory Dependence
1. **Durbin/Bierens Estimation Effect:** The test uses **estimated residuals** $\hat r_i = \varepsilon_i - J_i(\hat\theta - \theta^*)$, not true innovations $\varepsilon_i$. Naive wild bootstrap $\xi_i \hat r_i$ fails to replicate the projection $-J_i(\hat\theta - \theta^*)$ (which has $O_p(N^{-1/2})$ correlation across all $i, j$), distorting Type-I error unless the score influence term is projected out or residuals are computed via **out-of-fold / cross-fitted** alignment!
2. **Temporal Dependence:** `ops_env.py` generates 12-step Markov trajectories. Under $H_0$, true innovations $\varepsilon_t$ form a martingale difference sequence (so wild bootstrap is asymptotically valid *only* if $\hat\theta$ estimation error is accounted for); under $H_1$, autocorrelation inflates variance.

### Defect 3 — Overstated "Omnibus Consistency" Claim at $N = 40$–$80$
Bierens' theorem proves **asymptotic consistency** ($P(\text{reject} \mid H_1) \to 1$ as $N \to \infty$ for fixed $K$). It does **NOT** guarantee finite-sample detection at $N = 40$–$80$ in $K = 4$ dimensions:
- In $\mathbb{R}^4$, `40` points have mean nearest-neighbor distance `~1.1`, so an RBF kernel either over-smooths (losing power on localized/high-frequency alternatives) or under-smooths ($k_\gamma(z_i, z_j) \approx 0$ for $i \ne j$, collapsing $T_{\text{ICM}} \to 0$).
- Any nonlinearity concentrated near the walls (outside the interior mask) has **literally zero power**.

---

## 3. Smallest Defensible Correction
1. **Replace residual-dependent $w_i(r_i) > 0.85$ with a strictly $z_t$-measurable geometric interior mask:** Select transitions strictly by predicted pre-clip margin $\mathcal{I}_{\text{geo}} = \{i : \text{dist}(\hat z_{\text{unc}}(z_i, a_i), \partial\mathcal{B}) > 2.5\hat\sigma_{\text{box}}\}$. Because $\mathcal{I}_{\text{geo}}$ depends **ONLY on $(z_i, a_i)$ and NEVER on $r_i$**, $\mathbb{E}[\varepsilon_i \mid z_i, i \in \mathcal{I}_{\text{geo}}] = 0$ holds **identically** under $H_0$, AND large nonlinear residuals under $H_1$ are **never truncated**!
2. **Account for $\hat\theta$ estimation effect:** Project $\hat r_i$ onto the orthogonal complement of the alignment Jacobian (or use 2-fold split residuals) before wild bootstrapping, and state explicitly that finite-sample power at $N=40$ is **EXPERIMENTALLY UNVERIFIED**.
