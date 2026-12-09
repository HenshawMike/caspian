# Project Caspian — Phase 19H Stage 4.5 First-Principles Mathematical Review
## Independent Re-Derivation of All 12 Core Mathematical Components & Disciplined Alternatives

**Document:** `reports/phase19h/PHASE_19H_STAGE4_5_FIRST_PRINCIPLES_MATHEMATICAL_REVIEW.md`  
**Evidence Standard:** Every derivation is explicitly classified as `[VERIFIED-MATH]`, `[EXP-SUPPORTED]`, `[HYPOTHESIS]`, or `[PROPOSED-CORRECTION]`.

---

## 1. WLS Sandwich, Shared-Source Decomposition & Effective Sample Size (`[VERIFIED-MATH]`)

- **Re-Derivation:** Let $\hat\theta = \arg\min_\theta \sum_{i=1}^N w_i \|r_i(\theta)\|_{C_i^{-1}}^2$ where $r_i(\theta) = \Delta z_i - f(z_i, a_i; \theta, \hat\Theta_{\text{src}})$. Expanding around $(\theta^*, \Theta^*)$:
  $$\hat\theta - \theta^* \approx H_w^{-1} \sum_{i=1}^N w_i J_i^\top C_i^{-1} \varepsilon_i \;+\; H_w^{-1} \sum_{a} B_{w,a} (\hat\Theta_a - \Theta_a^*)$$
  Taking covariance yields $\operatorname{Cov}(\hat\theta) = H_w^{-1} M_{\varepsilon,w} H_w^{-1} + H_w^{-1} (\sum_a B_{w,a} \Sigma_{\Theta,a} B_{w,a}^\top) H_w^{-1}$, where $M_{\varepsilon,w} = \sum_i w_i^2 J_i^\top C_i^{-1} \Sigma_{\text{trans},a_i} C_i^{-1} J_i$.
- **Why Source-Only `wls_sandwich` Beat Every Empirical HC Variant (`[VERIFIED-MATH]` + `[EXP-SUPPORTED]`):**
  Under 2-iteration soft-ECM, residuals $e_i$ are **not** orthogonally projected onto the column space of $J$; $\mathbb{E}[e_i e_i^\top] \ne (1 - h_{ii})\Sigma_i$. Thus HC1's Kish/DOF inflation $\frac{\sum w_i}{\sum w_i - p} = 1.405\times$ at $N=40$ double-counts variance. Source-only `wls_sandwich` is exact under correct specification and strictly immune to `C7` target-residual inflation (Safeguard C), validated in Stage 4 (`S4-H1: MET`, `ratio = 1.13–1.15`, `cov95 = 0.91–0.93`).
- **Disciplined Alternative Considered — Marginalized Laplace / Woodbury (`chol_woodbury_marg`):**
  - *Formulation:* Marginalizes $\Theta_{\text{src}}$ before maximizing $\theta$, giving $I_{\text{marg}} = J^\top R^{-1} J - U (\Sigma_\Theta^{-1} + V)^{-1} U^\top$.
  - *Verdict:* Empirically equivalent to `wls_sandwich` (`0.857 vs 0.854` in Stage 3.1) at higher matrix-inversion cost ($O(A K^3 P^3)$). **Prefer simpler `wls_sandwich`.**

---

## 2. REML Variance Components & Permutation Testing (`[VERIFIED-MATH]`)

- **Re-Derivation:** For $S$ source clusters each evaluated on $m$ targets, $Y_{sj} = \mu + u_s + e_{sj}$ with $u_s \sim (0, \tau_{\text{src}}^2)$, $e_{sj} \sim (0, \sigma_{\text{tgt}}^2)$. The unbiased ANOVA/REML estimator for balanced clusters is $\hat\tau_{\text{src}}^2 = \max\!\left(0, \frac{\text{MS}_B - \text{MS}_W}{m}\right)$, and the permutation $F$-test permutes observations across clusters under $H_0: \tau_{\text{src}}^2 = 0$.
- **Limitation:** Scalar error-norm permutation (`||dc_box||`) discards directional sign consistency across the $K=4$ box axes (e.g., systematic inward bias vs. zero-mean cluster variance).
- **Proposed Simplification (`[PROPOSED-CORRECTION]`):** Keep exact balanced-cluster vectorized permutation (`38.3×` faster) and report multivariate Hotelling/MANOVA trace $\operatorname{tr}(\hat\Sigma_B) / \operatorname{tr}(\hat\Sigma_W)$ as a companion diagnostic; falsifiable if directional bias dominates random source variance.

---

## 3. Geometric Hessian (`geo_hessian`), Mixture Responsibilities & PSD Regularization (`[VERIFIED-MATH]`)

- **Geometric Hessian:** Lie-algebra Gauss-Newton Hessian on $SO(K)$ yields $\hat\sigma_{\text{geo},k}$ strictly from source transitions, eliminating `23/400` `19g` FPs at $N=120$ (`S4-H2: MET`, $p = 1.19 \times 10^{-7}$). Retain as-is.
- **3-Class Mixture Responsibilities:** Batched 3D Cholesky + exact scalar-multiple identity for Class 2 ($\log|\kappa_{\text{mut}}\Sigma| = K\log\kappa_{\text{mut}} + \log|\Sigma|$, $d_{\text{mut}}^2 = d_{\text{int}}^2/\kappa_{\text{mut}}$) is mathematically identical (`max diff = 6.38e-16`) at `38.65×` lower cost.
- **PSD Regularization:** Scale-invariant relative floor (`min_eig >= -1e-8 * max_eig`, clamping `< 1e-10 * max_eig`) is mathematically sound; however, on flat non-isomorphic `C7` surfaces, L-BFGS-B M-step iterations can wander into ill-conditioned basins (`seed 31041`). **Fix:** Reject structurally incompatible worlds *before* L-BFGS-B M-step.

---

## 4. Prior-Odds Calibration Under Selective Abstention (`S4-H3` Exact Re-Derivation — `[VERIFIED-MATH]`)

- **Why Stage 4 `S4-H3` Failed at $\pi = 0.30$ (`0.0634`) and $\pi = 0.50$ (`0.0700`):**
  Let $C \in \{0, 1\}$ denote coverage (`status != INSUFFICIENT_EVIDENCE`). Under deployment prevalence $\pi_{\text{tgt}} = P_{\text{tgt}}(Y=1)$, the **covered-subpopulation prevalence** is:
  $$\pi_{\text{tgt}}^{\text{cov}} = P_{\text{tgt}}(Y=1 \mid C=1) = \frac{\pi_{\text{tgt}} \, q_1}{\pi_{\text{tgt}} \, q_1 + (1 - \pi_{\text{tgt}}) \, q_0}, \quad q_y \equiv P(C=1 \mid Y=y)$$
  Because `INSUFFICIENT_EVIDENCE` abstains asymmetrically ($q_1 \ne q_0$, abstaining on `~25%` of low-SNR negatives), the exact Bayes-optimal logit shift on the covered population is:
  $$\Delta\ell_{\text{exact}} = \operatorname{logit}(\pi_{\text{tgt}}^{\text{cov}}) - \operatorname{logit}(\pi_{\text{cal}}^{\text{cov}}) = \operatorname{logit}(\pi_{\text{tgt}}) - \operatorname{logit}(\pi_{\text{cal}}^{\text{raw}}) + \underbrace{\log\frac{q_1^{\text{tgt}}/q_0^{\text{tgt}}}{q_1^{\text{cal}}/q_0^{\text{cal}}}}_{\text{ignored in Stage 4!}}$$
  Stage 4 plugged **raw** $\pi_{\text{tgt}}$ into a calibrator whose intercept encoded **covered** $\pi_{\text{cal}}^{\text{cov}}$, creating an exact systematic bias $\Delta b = \operatorname{logit}(\pi_{\text{cal}}^{\text{raw}}) - \operatorname{logit}(\pi_{\text{cal}}^{\text{cov}})$!
- **Proposed Correction (`[PROPOSED-CORRECTION]`):** Estimate $(q_0, q_1)$ on `cal_fit` and transport via $\pi_{\text{tgt}}^{\text{cov}} = \frac{\pi_{\text{tgt}} \hat q_1}{\pi_{\text{tgt}} \hat q_1 + (1-\pi_{\text{tgt}})\hat q_0}$.
  - *Complexity:* $O(1)$ arithmetic (2 extra floats).
  - *Falsification Criterion:* Must reduce `ECE` below `0.06` at $\pi = 0.30, 0.50$ on fresh unseen seeds **without** degrading $\pi = 0.15$ (`0.0235`) or $\pi = 0.85$ (`0.0344`).

---

## 5. Smooth Nonlinear Misspecification Detection (`S4-S4` Re-Derivation — `[PROPOSED-CORRECTION]`)

- **Why `max_epistemic_ratio = 2.5` Failed (`14%` detection on `+0.12 * s^2`):**
  A variance ratio test checks $\frac{\|r\|^2}{\operatorname{tr}(\Sigma)} > 2.5$, which has power only when $\|\delta_{\text{nl}}\|^2 \gg \sigma^2$. For smooth quadratic drift $\delta_{\text{nl}}(z) = \Gamma (z \odot z)$ with $\|\delta_{\text{nl}}\| \approx 0.08$, the scalar variance ratio is $\approx 1.3 < 2.5$.
- **Simple, Exact First-Principles Alternative — Residual Quadratic Predictability $F$-Test:**
  Regress whitened interior residuals $\tilde r_i = L_i^{-1} r_i$ onto centered quadratic features $\phi_2(z_i) = z_i \odot z_i \in \mathbb{R}^K$. Under $H_0$ (true linear dynamics), $\mathbb{E}[\tilde r_i \mid \phi_2(z_i)] = 0$, so the exact $F$-statistic:
  $$F_{\text{nl}} = \frac{\|\hat P_{\Phi_2} \tilde R\|_F^2 / (K^2)}{\|\tilde R - \hat P_{\Phi_2} \tilde R\|_F^2 / (K(N - K - 1))} \sim F_{K^2,\; K(N-K-1)}$$
  has high power whenever residuals correlate with $z^2$, even when total residual variance is tiny!
  - *Complexity:* $O(N K^2 + K^3)$ (`< 0.05 ms` at $N=80, K=4$!).
  - *Risk:* Could increase FPs on heavy wall clipping (`state_bound=1.05`) if boundary-clipped points are not down-weighted by $w_i = r_{i,0}$.
  - *Falsification Criterion:* Must achieve `>= 80%` detection on `+0.12*s^2` (`S4-S4`) while keeping `C1–C4` and `state_bound=1.05` FP `<= 0.05`.

---

## 6. Constrained Decision-Theoretic Utility & `CVaR` (`S4-H5` Re-Derivation — `[PROPOSED-CORRECTION]`)

- **Problem with Current Rule:** Independent safeguards + ad-hoc `RECONSTRUCT → ADAPT` override violated monotonicity on `C3_dyn_only` (`-3.521`, `CVaR_0.20 = -1.974`).
- **Principled Formulation:** Express transfer selection as a **lexicographic safety-constrained risk rule**:
  1. **Hard Safety Constraint (Lexicographic Tier 1 — Never Traded Off):** Reject transfer if Safeguard D (`excursion > 2.0`), `adaptive_misspec_guard` (`ratio > 2.5`), or $F_{\text{nl}}$ fails.
  2. **Component-Consistent Adaptation (Tier 2):** Only adapt dynamics if **both** global `c_compat` AND per-action dynamics invariance hold (never override a per-action `dyn_shift` `RECONSTRUCT` decision).
  3. **Tail-Risk Control:** Among Tier-1/2 feasible policies, prefer `ADAPT` over `RECONSTRUCT` only when upper confidence bound on dynamics mismatch is below the scratch-learning MSE floor ($\hat\delta_{\text{dyn}}^2 + z_{0.95}\hat\sigma_{\delta}^2 < \text{MSE}_{\text{scratch}}(N)$).
  - *Falsification Criterion:* Must eliminate the `-3.521` `C3_dyn_only` drop and `-1.974` `CVaR_0.20` drop while preserving `0/450` `C7/C7b/U3` harmful transfers.
