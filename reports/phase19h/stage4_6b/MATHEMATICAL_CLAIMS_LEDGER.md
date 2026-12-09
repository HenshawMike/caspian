# Project Caspian — Phase 19H Stage 4.6B: Mathematical Claims Ledger
## Strict Separation of Proven Results, Conditional Results, Empirical Findings, Hypotheses & Unresolved Questions

**Document:** `reports/phase19h/stage4_6b/MATHEMATICAL_CLAIMS_LEDGER.md`

---

| Claim | Epistemic Status | Exact Scope / Conditions |
| :--- | :---: | :--- |
| Source-only `wls_sandwich` total variance decomposition | **PROVEN MATHEMATICALLY** | Exact under fixed $w_i$, Gaussian interior noise, calibrated $\Sigma_{\Theta,a}$. |
| Pooled-drift $(\operatorname{spec}(A_T), G_\delta)$ gauge invariance under $Q \in O(K)$ | **PROVEN MATHEMATICALLY** | Necessary condition only (not sufficient); assumes shared interior drift $A_T$. |
| Allen PRESS closed-form LOO-MSE from shared pooled ridge fit | **PROVEN MATHEMATICALLY** | Exact identity for linear ridge regression; $O(N)$ cost. |
| Batched 3D Cholesky E-step & `wls_sandwich` numerical equivalence | **EMPIRICALLY VERIFIED (Stage 4.4)** | `< 1.3e-14` continuous diff, `0` decision disagreements, `0.0` repeat diff. |
| `wls_sandwich` (`S4-H1`), `geo_hessian` (`S4-H2`), `Safeguard D` (`S4-H4`) on `Cluster_A` | **EMPIRICALLY VERIFIED (Stage 4)** | Locked 880-seed confirmatory validation (`0/450` harmful transfers). |
| Pre-NumPy BLAS 1-thread pinning (`4 → 1` thr/worker, `1.59×` 7-arm speedup) | **EMPIRICALLY VERIFIED (Stage 4.4)** | Verified via `/proc/self/status` & `scipy_openblas_get_num_threads`. |
| Covered-prior transport $\pi_{\text{cov}} = \frac{\pi q_1}{\pi q_1 + (1-\pi)q_0}$ | **CONDITIONAL RESULT** | Exact iff pure label shift + invariant $q_y(N, \text{repr\_shift})$ + known $\pi$ + $n_{\text{cell}} \ge 25$. |
| Mondrian `C4` null coverage $\ge 1 - \alpha$ | **CONDITIONAL RESULT** | Group-conditional marginal null coverage **only** under within-stratum exchangeability. |
| Projected Geo-Interior Wild-Bootstrap ICM ($T_{\text{ICM}}^\perp$) | **CONDITIONAL RESULT / HYPOTHESIS** | Asymptotically valid & omnibus consistent on $\mathcal{I}_{\text{geo}}$; finite-sample power at $N=40$–$80$ unverified. |
| Per-action `UCB_95(MSE_src,a) < PRESS LOO-MSE` preventing `C3_dyn_only` & `CVaR` drops | **HYPOTHESIS** | Computable & grounded, but 1-step MSE → horizon-3 SLA utility link requires empirical falsification. |
| `wls_sandwich` generalization to `Cluster_C_alt` (`S4-S1`) | **UNRESOLVED QUESTION** | Stage 4 was inconclusive due to hardcoded `CLUSTER_A_NOMINAL` in `_compute_true_c2_offset`. |
| Wall-band nonlinearities (`dist <= 2.5σ`) & unvisited cliffs | **FUNDAMENTALLY UNIDENTIFIABLE** | Impossible to guarantee from open-loop finite $\mathcal{D}_T$. |
