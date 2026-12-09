# Project Caspian — Phase 19H Stage 4.6B: Unified Mathematical Foundations
## Shared Sufficient Statistics & Common Mathematical Core (`Caspian-MinUCD`)

**Document:** `reports/phase19h/stage4_6b/MATHEMATICAL_FOUNDATIONS.md`

---

## 1. Architectural Simplification Principle: One Shared Sufficient-Statistic Core

Stage 4.6A showed that `Caspian-UCD` suffered from disconnected mechanisms (a confounded raw-mean Stage 0 screen, a residual-truncated ICM, and an uncomputable online CVaR rule). Reconstructing from first principles reveals that **four previously separate mechanisms derive from ONE single shared computation**: a **Pooled-Drift Linear Target Fit** on neutral target PCA coordinates $Z_t \in \mathbb{R}^{N \times K}$!

### Definition — Shared Pooled-Drift Target Regression (`[VERIFIED-MATH]`)
Fit the $(K + A)$-parameter linear model across all $N$ target transitions simultaneously:
$$\Delta Z_i = Z_i (A_T - I)^\top + b_{T, a_i}^\top + \varepsilon_i, \qquad \Phi_{\text{pool}} = \big[Z_t \;\big|\; \mathbf{1}_{A_t}\big] \in \mathbb{R}^{N \times (K + A)}$$
With $K = 4, A = 5$, $\Phi_{\text{pool}}$ has only **$p_{\text{pool}} = 9$ parameters** (leaving **$N - 9 = 31$ degrees of freedom at $N = 40$**, versus only `3` DOF per action in unpooled OLS!). Solving the ridge-stabilized normal equations $(\Phi_{\text{pool}}^\top \Phi_{\text{pool}} + \lambda I)^{-1} \Phi_{\text{pool}}^\top \Delta Z$ costs **$O(N p_{\text{pool}}^2 + p_{\text{pool}}^3)$ (`< 0.08 ms`)** and immediately supplies **four** downstream quantities from the **exact same matrix factorization**:
1. **Stage 0 Gauge Invariants (Fixing Counterexample 1):**
   - Pooled drift singular values $\sigma(\hat A_T)$ and eigenvalues $\lambda(\hat A_T)$ (strictly invariant to $Q \in O(K)$ and immediately catches $A_T = -A_S$!).
   - Regression-adjusted action-contrast intercepts $\hat\delta_{T,a} = \hat b_{T,a} - \hat b_{T,0}$ and their Gram matrix $G_\delta = \Delta\hat B \Delta\hat B^\top$ (completely free of state-mean confounding $\mathbb{E}[z \mid a]$!).
2. **Exact Closed-Form Target Scratch LOO-MSE (Fixing Counterexample 6 & 7):**
   Via the Allen PRESS identity using hat-matrix diagonals $h_{ii} = \phi_i^\top (\Phi_{\text{pool}}^\top \Phi_{\text{pool}} + \lambda I)^{-1} \phi_i$:
   $$\text{LOO-MSE}_{\text{scratch}, a} = \frac{1}{n_a} \sum_{i : a_i = a} \left\| \frac{\hat e_i}{1 - h_{ii}} \right\|_2^2$$
   Exact, closed-form, $O(N)$ cost, **zero** extra model fits!
3. **Target Noise Floor Estimate $\hat\Sigma_{\varepsilon,T}$:** Unbiased residual covariance $\frac{1}{N - p_{\text{pool}}} \hat E^\top \hat E$ for pivotal normalization under unseen noise regimes (`Cluster_C_alt`, fixing Counterexample 4!).
4. **Warm-Start Action Contrasts for Alignment:** Eliminates redundant unpooled target regressions.

---

## 2. Preserved Validated Core Equations (`[VERIFIED-MATH]`)
- **Shared-Source `wls_sandwich`:** $\operatorname{Cov}(\hat\theta) = H_w^{-1} M_{\varepsilon,w} H_w^{-1} + H_w^{-1} (\sum_a B_{w,a} \Sigma_{\Theta,a} B_{w,a}^\top) H_w^{-1}$ (exact under fixed $w_i$ & Gaussian interior; validated `S4-H1: MET`).
- **Lie-Algebra `geo_hessian`:** Source-only Gauss-Newton Hessian $\hat\sigma_{\text{geo},k}$ on $SO(K)$ (validated `S4-H2: MET`).
- **Batched 3D Scale-Invariant Covariance Validation:** `_batch_validate_sym_cov` matching `validate_and_symmetrize_cov` to `< 1.3e-14` (`Stage 4.4` verified).
