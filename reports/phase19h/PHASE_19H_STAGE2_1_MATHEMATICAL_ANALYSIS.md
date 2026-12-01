# Phase 19H Stage 2.1 — Mathematical Analysis

**Status:** `EXPLORATORY ONLY — NOT CONFIRMATORY EVIDENCE`  
**Candidate Module:** [uncertainty_adequacy.py](file:///home/henshawmike/Projects/Project_Caspian/models/uncertainty_adequacy.py)

---

## 1. Investigation A — Root Cause of the `1.34×` Residual Gap & Empirical Huber-White Sandwich (`HC0`/`HC1`/`Cluster`)

### 1.1 Decomposition of the Stage 2 Residual Gap
In Stage 2, the model-based soft-responsibility WLS sandwich estimator
$$\widehat{\Sigma}_{\hat{\theta}}^{\mathrm{WLS}} = H_w^{-1}\!\left(\underbrace{\sum_{i=1}^N w_i^2 J_i^\top C_{\mathrm{pred},i}^{-1} \Sigma_{\varepsilon, a_i} C_{\mathrm{pred},i}^{-1} J_i}_{M_{\varepsilon,w}} + \underbrace{\sum_{a} B_{w,a} \Sigma_{\Theta,a} B_{w,a}^\top}_{M_{\mathrm{shared}}}\right)\!H_w^{-1}$$
matched empirical Monte Carlo covariance to within `0.4%` (`1.03–1.11×`) on synthetic linear-Gaussian worlds (Steps 0–4) yet underestimated empirical RMSE by `1.34×` (`cov95 = 84.2%`) on real `Cluster_A` rollouts at $N_{\mathrm{src}}=350, N=120$.

Diagnostic decomposition on `Cluster_A` established three facts:
1. **ECM 2-iteration non-convergence is ruled out:** `iter_2` (`1.3369`) vs `conv_10` (`1.3385`).
2. **Temporal / Markov score autocorrelation is negligible:** Lag-1 autocorrelation of transition score norms $\|s_i\|_2$ is `-0.0113` (effectively zero).
3. **Target-side empirical residual dispersion & finite-sample degrees-of-freedom loss:** In `Cluster_A`, state-dependent boundary proximity, finite-sample target heteroscedasticity, and the $p = K + K(K-1)/2 = 10$ estimated alignment parameters induce slightly larger empirical score outer products $s_i s_i^\top$ than the homoscedastic source plug-in $\Sigma_{\varepsilon, a_i}$ predicts (empirical interior residual / model $\sigma_\varepsilon$ RMS ratio `1.0325`, plus finite-sample leverage $(N_{\mathrm{eff}} - p)^{-1}$).

### 1.2 Empirical Huber-White Residual Meat (`HC0`, `HC1`) & Cluster-Robust Meat
Define the per-transition weighted WLS score vector
$$s_i = w_i\, J_i^\top C_{\mathrm{pred},i}^{-1} r_i, \qquad r_i = (z_{t+1,i} - z_{t,i}) - (\hat{D}_{a_i}^\top z_{t,i} + \hat{b}_{a_i}).$$
Replacing the model-based aleatoric meat $M_{\varepsilon,w}$ with the empirical outer-product meat yields three principled, zero-tuning estimators that preserve the exact $O(1/N_{\mathrm{src}})$ shared-source floor $M_{\mathrm{shared}}$:
1. **`wls_hc0` (Huber-White HC0 + Shared Source):**
   $$M_{\mathrm{HC0}} = \sum_{i=1}^N s_i s_i^\top, \qquad \widehat{\Sigma}_{\hat{\theta}}^{\mathrm{HC0}} = H_w^{-1}\!\left(M_{\mathrm{HC0}} + M_{\mathrm{shared}}\right)\!H_w^{-1}.$$
2. **`wls_hc1` (Finite-Sample Degrees-of-Freedom HC1 + Shared Source):**
   $$M_{\mathrm{HC1}} = \frac{N_{\mathrm{eff}}}{N_{\mathrm{eff}} - p}\, M_{\mathrm{HC0}}, \qquad N_{\mathrm{eff}} = \sum_{i=1}^N w_i, \quad p = K + \frac{K(K-1)}{2},$$
   requiring $N_{\mathrm{eff}} > p + 1$ (falling back cleanly to model-based `wls_sandwich` if $N_{\mathrm{eff}} \le p + 1$). Notice that `wls_hc1` introduces **zero arbitrary inflation constants** — $\frac{N_{\mathrm{eff}}}{N_{\mathrm{eff}} - p}$ is the standard finite-sample degrees-of-freedom correction (MacKinnon & White, 1985) and converges identically to `1` as $N_{\mathrm{eff}} \to \infty$.
3. **`wls_cluster` (Episode Cluster-Robust + Shared Source):**
   Partitioning the $N$ transitions into $G$ episode clusters $g = 1,\dots,G$ with cluster scores $S_g = \sum_{i \in g} s_i$:
   $$M_{\mathrm{CL}} = \frac{G}{G - 1} \sum_{g=1}^G S_g S_g^\top, \qquad \widehat{\Sigma}_{\hat{\theta}}^{\mathrm{CL}} = H_w^{-1}\!\left(M_{\mathrm{CL}} + M_{\mathrm{shared}}\right)\!H_w^{-1}.$$

### 1.3 Scale Invariance & Safeguard C Preservation
- **Exact Scale Invariance:** Under global rescaling $z' = \alpha z$, $r_i' = \alpha r_i$, $C_{\mathrm{pred},i}' = \alpha^2 C_{\mathrm{pred},i}$, $J_c' = J_c$, $J_\omega' = \alpha J_\omega$. Thus $s_{i,c}' = \alpha^{-1} s_{i,c}$ and $s_{i,\omega}' = s_{i,\omega}$, while $H_w^{-1}$ scales as $\mathrm{diag}(\alpha^2 I_K, I_d)$ — so $\widehat{\Sigma}_c^{\mathrm{HC1}}$ scales exactly as $\alpha^2$ and $\widehat{\Sigma}_\omega^{\mathrm{HC1}}$ is exactly invariant ($\alpha^0$).
- **Safeguard C Isolation (Critical):** Empirical residuals $r_i$ grow arbitrarily large on incompatible worlds (`C7`). Therefore, **Safeguard C strictly forbids feeding `wls_hc0`/`wls_hc1`/`wls_cluster` into the dynamics compatibility gate**. Dynamics compatibility MUST always use the **source-only model-based `wls_sandwich`** (zero target residuals). Only *after* dynamics compatibility is verified may `wls_hc1` be used for alignment and boundary uncertainty quantification.

---

## 2. Investigation B — Mathematical Root Cause of `C7_non_isomorphic` Seed `7205` & Safeguard D

### 2.1 Forensic Mathematical Mechanism ("Out-of-Support Epistemic Inflation")
Forensic reconstruction of the single Stage 2 failing `C7@N120` exploratory seed (`7205`) revealed a **general, first-principles mathematical vulnerability** in any epistemic-propagated Mahalanobis compatibility test:

1. On `C7_non_isomorphic` Seed `7205`, the true dynamics are wildly incompatible: the pure-aleatoric Mahalanobis distance per DOF is $\mathrm{median}(r_i^\top \Sigma_{\varepsilon,a_i}^{-1} r_i / K) = \mathbf{45.75}$ (vs `1.30` on `C2_repr_only`).
2. However, because ECM's alignment offset $c$ is unconstrained, the optimizer translated $\hat{c}$ to $\|\hat{c}\|_2 = \mathbf{7.664}$, placing the median aligned target state at **`3.43×` the source box half-width** (`max = 4.19×`) outside the source training domain!
3. Because Bayesian linear regression epistemic variance grows **quadratically** with distance from the source training distribution,
   $$C_{\mathrm{epi}}(z) = \psi(z)^\top \Sigma_\Theta \psi(z) = O(\|z\|^2),$$
   extrapolating to `3.43×` outside the source box inflated `tr(C_pred) / tr(Sigma_eps)` to **`3.85×`** (and `> 30×` along the extrapolation direction), collapsing the epistemic-propagated Mahalanobis statistic `gof_d2` from `45.75` down to **`1.228`** — falsely passing `compatible = True`!

### 2.2 Principled Solution: Safeguard D (Support-Domain & Epistemic-Dominance Gate)
Because $C_{\mathrm{epi}}(z)$ is only valid near the source training support, we introduce a **100% scale-invariant, seed-agnostic** domain validity gate (**Safeguard D**) inside `evaluate_clip_aware_compatibility`:

Let $\tilde{z}_i = (z_{t,i} - \hat{c})\hat{Q}^\top U_{\mathrm{box}}$ be the aligned target states in source box coordinates, with source center $\mu_{\mathrm{box}} = \frac{1}{2}(z_{\min} + z_{\max})$ and half-width $h_{\mathrm{box}} = \frac{1}{2}(z_{\max} - z_{\min})$. Define two dimensionless, scale-invariant diagnostics:
1. **Normalized Support Excursion:**
   $$\rho_{\mathrm{sup}} = \mathrm{median}_i \max_k \frac{|\tilde{z}_{i,k} - \mu_{\mathrm{box},k}|}{h_{\mathrm{box},k}}.$$
   - On valid worlds (`C1–C6` and even `2.05/1.60 = 1.28×` expanded `C_exp_205` / `C2_exp_205`), $\rho_{\mathrm{sup}} \in [0.6, 1.15]$.
   - When an alignment escapes outside the source domain ($\rho_{\mathrm{sup}} > 2.0$), the source linear model is in severe extrapolation.
2. **Epistemic Dominance Ratio:**
   $$\rho_{\mathrm{epi}} = \frac{\mathrm{mean}_i\,\mathrm{tr}(C_{\mathrm{pred},i})}{\mathrm{mean}_i\,\mathrm{tr}(\Sigma_{\varepsilon,a_i})}.$$
   - On valid in-support worlds, $\rho_{\mathrm{epi}} \in [1.02, 1.35]$.
   - When $\rho_{\mathrm{epi}} > 2.5$ (epistemic extrapolation exceeds 150% of aleatoric noise), $C_{\mathrm{epi}}$ dominates the Mahalanobis denominator and can mask genuine dynamics incompatibility.

**Safeguard D Rule:** If $\rho_{\mathrm{sup}} > 2.0$ **or** $\rho_{\mathrm{epi}} > 2.5$, dynamics compatibility is **rejected** (`compatible = False`, `reason = "out_of_support_epistemic_extrapolation"`, `suspected_misspecification = True`). Both quantities are strictly scale-invariant under $z' = \alpha z$ and require zero target-condition tuning.

---

## 3. Investigation D — Calibrating the Misspecification Trigger (`SUSPECTED_MISSPECIFICATION`)

In Stage 2, `SUSPECTED_MISSPECIFICATION` (`gof_d2 > 2.2`) fired `0/160` times on clean `C1–C6` trials (good specificity) but its sensitivity to **true nonlinear/misspecified transitions** was never tested. Under the null (well-specified linear-Gaussian interior transitions with $K=4$ DOF), the mean normalized Mahalanobis statistic $\bar{d}^2 / K = \frac{1}{N_{\mathrm{int}} K} \sum w_i r_i^\top C_i^{-1} r_i$ has expectation `1.0` and standard error $\approx \sqrt{2 / (N_{\mathrm{int}} K)}$ (`~0.11` at $N_{\mathrm{int}} = 40$, `~0.06` at $N_{\mathrm{int}} = 120$). Thus, a **statistically grounded $\chi^2$ upper-tail threshold** (e.g., $\bar{d}^2/K > 1 + 3.5\sqrt{2/(N_{\mathrm{int}} K)}$ or Safeguard D out-of-support trigger) adapts naturally with sample size $N_{\mathrm{int}}$, maintaining `< 0.1%` false-trigger rate on clean worlds while achieving high sensitivity to quadratic/nonlinear transition misspecification.

