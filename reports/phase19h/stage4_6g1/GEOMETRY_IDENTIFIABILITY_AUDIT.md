# Project Caspian — Phase 19H Stage 4.6G.1
## Audit C: Cross-Fitted Target Support Geometry Identifiability & Adequacy Audit

**Inspected Component:** `estimate_cross_fitted_target_interior` ([caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_d.py#L247-L356))  
**Verdict on Geometry Component:** **`REVISION REQUIRED (MAJOR Defect F-03)`** — sound measurability/cross-fitting foundation, but `sigma_tot` double-counts process noise $\sigma_{\text{trans}}^2$ by $\approx \sqrt{2}$, and hyper-box quantiles have concrete multimodal/anisotropic failure modes.

---

## 1. Point-by-Point Audit of the 11 Required Questions

1. **Does 5-fold cross-fitting prevent self-influence?** **YES (`Directly verified`).** `fold_ids = np.arange(N) % 5` excludes fold `f` when computing `q_lo, q_hi` for every `i` in fold `f` (verified `0.000e+00` self-influence when mutating `Z_t[0] = 999.0`). Note: contiguous temporal neighbors `i-1, i+1` remain in `out_f`, so under strong AR(1) autocorrelation, *temporal* dependence across folds is not eliminated (only exact self-influence).
2. **Observed support vs. physical/deployment boundary?** **Observed finite-sample support ONLY (`Mathematically established`).** Passive observations do NOT identify unobserved physical walls; the estimator approximates the coordinatewise marginal hull of the observed sample `Z_t`.
3. **Deployment-distribution representation assumptions:** Requires stationary logging policy covering the deployment support of interest; if deployment visits states outside observed `Z_t`, interior certification does not apply there.
4. **Statistical consistency of trimmed quantiles:** Coordinatewise $\tau = \max(0.025, 2/N_{-f})$ converges as $N \to \infty$ to the $[2.5\%, 97.5\%]$ **marginal** quantiles of $U_{\text{obs}}$, NOT to the true support boundary (`[0%, 100%]`) — intentionally conservative, trading `5%` tail trimming for outlier robustness.
5. **Multimodal, disconnected, heavy-tailed, sparse, or anisotropic support (`Concrete Counterexamples`):**
   - **Multimodal / Disconnected (Counterexample C1):** If $U_{\text{obs}}$ is supported on two disjoint clusters $[-1.2, -0.7] \cup [0.7, 1.2]$ with an empty hole $(-0.7, 0.7)$, marginal quantiles yield $[-1.15, +1.15]$, **incorrectly classifying the unsupported hole $(-0.7, 0.7)$ as "interior"**!
   - **Diagonal / Anisotropic Ridge (Counterexample C2):** If $U_{\text{obs}}$ lies along $u_1 \approx u_2$ inside $[-1, 1]^2$, marginal coordinatewise quantiles certify the off-diagonal corners $(-0.7, +0.7)$ as "interior" despite zero density there.
   - **Heavy-tailed / Rare Target Region (Counterexample C3):** Any valid target operating mode occupying $< 2.5\%$ of samples in the tails is trimmed away by $\tau = 0.025$.
6. **Can a real rare target region be trimmed away?** **YES** (any region with marginal mass $< \max(0.025, 2/N_{-f})$).
7. **Can unsupported regions be classified as interior?** **YES** (holes in multimodal or non-convex/anisotropic supports, Counterexamples C1 & C2).
8. **Is intersecting with the source box always justified?** **NO (`Assumption-dependent`).** Justified when testing whether *source* dynamics hold inside the common source-target interior; **NOT** justified if the target box strictly expands beyond the source box (`C_exp_205`) and one wishes to test linearity in the newly expanded target region (by design, ICM only tests the *shared* unclipped interior).
9. **Is `sigma_tot = sqrt(sig_trans^2 + sig_align^2 + sig_meas^2)` mathematically valid? (`MAJOR Defect F-03 — FAILED`):**
   - **NO!** Look at `L275`: `sig_meas = sqrt(diag(U_box.T @ pooled.sigma_eps_hat @ U_box))`. Because `pooled.sigma_eps_hat` is the target transition residual covariance $\widehat{\operatorname{Var}}(Z_{t+1} - \hat A_T Z_t - \hat b_{T,a})$, it **already contains process noise $\sigma_{\text{trans}}^2$**!
   - Summing `sig_trans^2 + sig_meas^2` **double-counts $\sigma_{\text{trans}}^2$**, inflating the non-alignment margin by $\approx \sqrt{2} = 1.414\times$ on linear compatible worlds! Furthermore, cross-covariance terms between alignment error $\delta c$ and residual estimation error are omitted.
   - **Smallest Necessary Fix:** Use `sig_meas_excess_sq = np.maximum(0.0, diag(U_box.T @ S_eps @ U_box) - sig_trans**2)` so `sigma_tot = sqrt(sig_trans**2 + sig_align**2 + sig_meas_excess_sq)` (equivalently `sqrt(np.maximum(sig_trans**2, sig_eps_box_diag) + sig_align**2)`).
10. **Edge cases (zero variance, singular covariance, outliers, high dimensions):** Zero variance/singular `S_eps` clamped at `1e-8`; outliers suppressed by `tau >= 2/N_{-f}`; **high-dimensional ($K \gg 4$) curse:** intersecting $K$ coordinatewise margins shrinks accepted volume exponentially as $(1 - 2\tau)^K$ (acceptable at $K=4$, fails at $K \ge 20$).
11. **Is `min_interior_n = 20` defensible for DWB-ICM?** **Engineering heuristic only (`Unresolved` for finite-sample size control).** At $n_{\text{int}} = 20$ with $\ell_n = 3$, there are only $\approx 6.7$ effective blocks; finite-sample DWB Type-I error at $n_{\text{int}} = 20$ is not theoretically guaranteed and remains an empirical question for Stage 4.6H.
