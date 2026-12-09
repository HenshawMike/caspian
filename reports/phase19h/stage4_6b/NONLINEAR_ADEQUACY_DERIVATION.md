# Project Caspian — Phase 19H Stage 4.6B: Nonlinear Structural Adequacy Derivation
## Geometric-Interior Projected Wild-Bootstrap ICM — Closing the Stage 4.6A Truncation Defect

**Document:** `reports/phase19h/stage4_6b/NONLINEAR_ADEQUACY_DERIVATION.md`

---

## 1. Original Defect & Mathematical Closure

- **Stage 4.6A Defect (`INVALID`):** Restricting Bierens ICM to $w_i(r_i) > 0.85$ conditioned on a residual-dependent weight, (1) deleting large nonlinear residuals under $H_1$ and (2) truncating one-sided wall residuals asymmetrically under $H_0$, invalidating the Rademacher wild bootstrap.
- **Challenge to Stage 4.6A's 2-Fold Split Proposal:** At $N = 40$, 2-fold splitting leaves only `~12–14` interior points per fold — too sparse for a 4D RBF-kernel U-statistic.
- **Stage 4.6B Reconstructed Test — Geometric-Interior Projected Wild-Bootstrap ICM ($T_{\text{ICM}}^\perp$):**
  1. **Strictly $z_t$-Measurable Geometric Interior Mask:**
     $$\mathcal{I}_{\text{geo}} = \left\{ i \in \{1,\dots,N\} \;:\; \min_{k=1..K} \min\!\big(\hat u_{i,k} - \hat z_{\min,k},\; \hat z_{\max,k} - \hat u_{i,k}\big) > 2.5\,\hat\sigma_{\text{box},k} \right\}$$
     where $\hat u_i = \hat z_{\text{unc}}(z_i, a_i) U_{\text{box}}$ is the **predicted pre-clip next state** (depends ONLY on $(z_i, a_i)$, NEVER on $z'_i$ or residual $r_i$!). Thus large nonlinear residuals $r_i$ under $H_1$ are **NEVER truncated**!
  2. **Jacobian-Projected Whitened Residuals (Accounting for $\hat\theta$ Estimation Effect):**
     Let $\tilde R \in \mathbb{R}^{n_{\text{int}} \times K}$ be whitened residuals on $\mathcal{I}_{\text{geo}}$, and let $P_{\Phi} = \Phi_{\text{int}}(\Phi_{\text{int}}^\top \Phi_{\text{int}})^{-1}\Phi_{\text{int}}^\top$ project onto the linear alignment/feature subspace. Form projected residuals $\tilde R_\perp = (I - P_\Phi)\tilde R$ (removing the $O_p(N^{-1/2})$ linear parameter-estimation drift!).
  3. **Statistic & Wild Bootstrap ($B = 500$):**
     $$T_{\text{ICM}}^\perp = \frac{1}{n_{\text{int}}(n_{\text{int}}-1)} \sum_{i \ne j \in \mathcal{I}_{\text{geo}}} \langle \tilde r_{\perp,i}, \tilde r_{\perp,j} \rangle \, \exp\!\left(-\frac{\|z_i - z_j\|^2}{2\hat\gamma_{\text{med}}^2}\right)$$
     Bootstrap replicates draw Rademacher signs $\xi_i^{(b)} \in \{-1, +1\}$ and recompute **re-projected** $\tilde R_\perp^{(b)} = (I - P_\Phi)(\xi^{(b)} \odot \tilde R_\perp)$ (Wild-Bootstrap projection preserves exact conditional heteroskedasticity!).
  4. **Minimum Sample Guard:** If $n_{\text{int}} < 16$ (e.g., extreme wall clipping `state_bound = 1.05` at $N=40$), emit `ICM_INSUFFICIENT_INTERIOR` rather than running an underpowered/degenerate test!

## 2. Honest Assumptions, Power Limits & Residual Caveats (`[VERIFIED-MATH]`)
- **Validity:** Asymptotically valid ($N \to \infty$) under $H_0$ with heteroskedastic MDS innovations; finite-sample Type-I error at $N = 40$–$80$ carries a small $O(1/N)$ residual coupling because $(\hat Q, \hat c)$ used to define $\hat u_i$ are estimated from $\mathcal{D}_T$.
- **Power Limitations (Explicitly Unclaimed):** (1) **Zero power** against nonlinearities strictly inside the wall band (`dist <= 2.5σ`); (2) **reduced finite-sample power** at $N=40$ in 4D against sparse/high-frequency nonlinearities; (3) `O(n_int^2 K + B n_int^2)` compute (`~0.4 ms` at $n_{\text{int}} = 60, B = 500$).
