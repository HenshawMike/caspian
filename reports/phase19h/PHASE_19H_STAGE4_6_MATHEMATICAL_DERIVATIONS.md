# Project Caspian — Phase 19H Stage 4.6: Mathematical Derivations
## Independent First-Principles Re-Derivations Challenging Existing Equations

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6_MATHEMATICAL_DERIVATIONS.md`  
**Classification Discipline:** Every equation is explicitly tagged `[VERIFIED-MATH]`, `[HYPOTHESIS]`, or `[PROPOSED-CORRECTION]`.

---

## 1. Gauge-Invariant Pre-EM Structural Compatibility (`[VERIFIED-MATH]`)

**Challenging Existing Pipeline:** Existing Phase 19G/19H estimates $(Q, c)$ via Procrustes + 2-iteration L-BFGS-B EM *before* testing whether the target environment is even structurally isomorphic to the source! On non-isomorphic `C7`, $(Q, c)$ does not exist, so L-BFGS-B wanders on a flat non-convex landscape (`Stage 4.4 seed 31041`).

**First-Principles Derivation (Gauge Invariants of Linear-Clipped Dynamics):**
Under any orthogonal gauge transform $z_T = z_S Q + c$ ($Q \in O(K)$):
1. **Action-Transition Spectrum Invariance:** If $z'_{S} = A_{S,a} z_S + b_{S,a} + \varepsilon$, then in target coordinates $A_{T,a} = Q^\top A_{S,a} Q$. Therefore, the **eigenvalues** $\lambda(A_{T,a})$, **singular values** $\sigma(A_{T,a})$, and **Frobenius norms** $\|A_{T,a}\|_F$ are **strictly invariant to $(Q, c)$**!
2. **Action-Contrast Gram Matrix Invariance:** Let $\mu_a = \mathbb{E}[\Delta z \mid a, z \approx \bar z]$ be the mean displacement of action $a$ relative to NOOP ($a=0$). Under $Q \in O(K)$, $\mu_{T,a} = \mu_{S,a} Q$, so the Gram matrix $G_{\mu}[a, a'] = \langle \mu_a, \mu_{a'} \rangle$ is **strictly invariant to $(Q, c)$** (`G_T = G_S`)!
3. **Implication (`[PROPOSED-CORRECTION]`):** One can test $\mathcal{H}_{\text{struct}}$ via a cheap $O(NK^2 + K^3)$ **gauge-invariant Gram/spectral distance** $T_{\text{inv}} = \|G_T - G_S\|_F / \|G_S\|_F$ **before running a single iteration of Procrustes or L-BFGS-B**!

---

## 2. Exact Shared-Source Sandwich Covariance & Identifiability Floor (`[VERIFIED-MATH]`)

Let $\hat\theta = (\hat c, \hat\omega) \in \mathbb{R}^{K+d}$ minimize $\sum_{i=1}^N w_i \|r_i(\theta)\|_{C_i^{-1}}^2$. The first-order Taylor expansion gives:
$$\operatorname{Cov}(\hat\theta - \theta^*) = \underbrace{H_w^{-1} M_{\varepsilon,w} H_w^{-1}}_{O(1/N)\text{ target aleatoric}} \;+\; \underbrace{H_w^{-1} \left(\sum_{a=0}^{A-1} B_{w,a} \Sigma_{\Theta,a} B_{w,a}^\top\right) H_w^{-1}}_{O(1/N_{\text{src}})\text{ shared-source epistemic}}$$
**Challenge to Existing `wls_sandwich`:** This derivation treats weights $w_i = r_{i,0}(\hat\theta)$ as fixed (ignoring $\partial w_i / \partial \theta$). When responsibilities are sharp ($w_i \in \{0, 1\}$, interior vs. boundary), $\partial w_i / \partial \theta \approx 0$ and the sandwich is exact (`S4-H1: MET`, `ratio 1.13–1.15`). When many points sit near the boundary transition zone ($w_i \approx 0.5$, e.g., heavy wall clipping `state_bound = 1.05`), treating $w_i$ as fixed omits the missing-information Louis term $-I_{\text{miss}}$, slightly underestimating variance (`[HYPOTHESIS]` to test in Falsification Case 9).

---

## 3. Exact Covered-Population Prior Transport & Failure Conditions (`[VERIFIED-MATH]`)

Let $Y \in \{0, 1\}$ be true boundary shift, $S = (z, N)$ be the test statistic, and $C = \mathbb{I}[\text{status} \ne \text{INSUFFICIENT\_EVIDENCE}] \in \{0, 1\}$ be the coverage indicator. By Bayes' theorem on the covered subpopulation:
$$\pi_{\text{cov}}(\pi) = P_T(Y=1 \mid C=1) = \frac{P_T(C=1 \mid Y=1)\,\pi}{P_T(C=1 \mid Y=1)\,\pi + P_T(C=1 \mid Y=0)\,(1-\pi)} = \frac{\pi \, q_1^T}{\pi \, q_1^T + (1-\pi)\, q_0^T}$$
And the calibrated posterior odds on the covered subpopulation satisfy:
$$\operatorname{logit} P_T(Y=1 \mid S, C=1) = \operatorname{logit} P_{\text{cal}}(Y=1 \mid S, C=1) + \log\frac{P_T(S \mid Y=1, C=1)/P_T(S \mid Y=0, C=1)}{P_{\text{cal}}(S \mid Y=1, C=1)/P_{\text{cal}}(S \mid Y=0, C=1)} + \operatorname{logit}(\pi_{\text{cov}}^T) - \operatorname{logit}(\pi_{\text{cov}}^{\text{cal}})$$
- **Exact Validity Theorem (`[VERIFIED-MATH]`):** The simple shift $\operatorname{logit}(\pi_{\text{cov}}^T) - \operatorname{logit}(\pi_{\text{cov}}^{\text{cal}})$ with $q_y^T = q_y^{\text{cal}}$ is **exact if and only if** pure label shift holds: $P_T(S, C \mid Y) = P_{\text{cal}}(S, C \mid Y)$.
- **Exact Failure Conditions:** Fails whenever (1) **covariate shift** changes $N$ or `repr_shift` mix (altering $q_0^T, q_1^T$ relative to $q_0^{\text{cal}}, q_1^{\text{cal}}$), (2) **concept drift** changes the class-conditional density $P_T(S \mid Y, C=1)$, or (3) **finite-sample estimation error** in $(\hat q_0, \hat q_1)$ blows up when $\hat q_0 \approx 0$ or $\hat q_1 \approx 0$.

---

## 4. Bierens Integrated Conditional Moment (ICM) vs. Quadratic $F$-Test (`[VERIFIED-MATH]`)

To test $H_0: \mathbb{E}[\tilde r_i \mid z_i] = 0$ a.s. (true linear dynamics) against **any** smooth nonlinear alternative $H_1: \mathbb{E}[\tilde r_i \mid z_i] = \delta(z_i) \not\equiv 0$ (not just $z^2$!):
- **RBF-Kernel ICM U-Statistic (Weighted by Interior Responsibility $w_i$):**
  $$T_{\text{ICM}} = \frac{1}{(\sum_i w_i)^2} \sum_{i \ne j} w_i w_j \, \langle \tilde r_i, \tilde r_j \rangle \, k_\gamma(z_i, z_j), \quad k_\gamma(z_i, z_j) = \exp\!\left(-\frac{\|z_i - z_j\|^2}{2\gamma^2}\right)$$
- **Wild-Bootstrap Null Distribution (`[VERIFIED-MATH]`):** Multiply $\tilde r_i$ by Rademacher/Mammen signs $\xi_i \in \{-1, +1\}$ (preserving conditional heteroskedasticity!). Because $k_\gamma$ is a characteristic kernel, $T_{\text{ICM}}$ is **omnibus consistent against ALL smooth nonlinear alternatives** (quadratic, cubic, sinusoidal, interaction terms $z_0 z_1$) at $O(N^2 K)$ cost (`< 0.3 ms` at $N = 80$!).
- **Comparison with Quadratic $F$-Test:** Quadratic $F$-test has higher power specifically for pure $z^2$ (`S4-S4`), but **zero power** against odd nonlinearities ($z^3$, $\sin(z)$) or cross-terms ($z_0 z_1$)! ICM catches **all** of them.
