# Project Caspian — Phase 19H Stage 4.6A: Eight Analytical Counterexamples
## Smallest Reproducible Constructions Challenging Each Major `Caspian-UCD` Claim

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6A_COUNTEREXAMPLES.md`  
**Seed Usage:** Purely analytical constructions — **`0` reserved seeds (`32001–32100`) consumed**.

---

| # | Claim Under Attack | Smallest Analytical Counterexample | Consequence |
| :-: | :--- | :--- | :--- |
| **1** | **Stage 0 Gauge-Invariant Gram Screen ($G_T = G_S$)** | Source: $s' = A_S s + B_a + \varepsilon$ on $[-1.6,1.6]^4$ with $\bar s = 0$. Target: **$A_T = -A_S$**, identical $B_a$, identical box $[-1.6,1.6]^4$. | $G_T = B B^\top = G_S$ (`T_inv = 0.0`) AND support excursion `= 1.0 <= 2.0`, yet $A_T = -A_S$ is catastrophically incompatible! |
| **2** | **Selected-Interior ICM ($w_i(r_i) > 0.85$)** | Target drift $\delta(z) = +0.5 \cdot \mathbb{I}[\|z\|_\infty > 1.1]\, z$ (nonlinear near boundary) OR large interior nonlinearity $\delta(z) = 0.6 z^2$ where $\|r_i\| > 4\sigma$. | Soft-ECM assigns $w_i < 0.20$ to large residuals; filtering $w_i > 0.85$ **deletes the nonlinear points**, collapsing ICM power toward `0`! |
| **3** | **Covered-Prior Transport ($\pi_{\text{cov}}$)** | Fit split at $N = 120$ (`q_0 = 0.90, q_1 = 0.98`); target deployment at $N = 40$ (`q_0^T = 0.55, q_1^T = 0.92`, unchanged $\pi = 0.50$). | $\pi_{\text{cov}}^{\text{cal}} = 0.521$, $\pi_{\text{cov}}^T = 0.626$: plug-in $\hat q_y^{\text{cal}}$ incurs a **`+0.43` logit bias** because $C$ depends on $\hat\sigma(N)$! |
| **4** | **Mondrian Conformal Fallback Under Shift** | Calibration nulls drawn from `Cluster_A` (`noise_s = 0.03`); test nulls drawn from `Cluster_C_alt` (`noise_s = 0.045`, `2.25×` noise variance) with unscaled residual score. | Exchangeability within `repr_shift` stratum fails; true null coverage drops below $1 - \alpha$ unless conformity score is strictly pivotal. |
| **5** | **Estimated Safe Set $\widehat{\mathcal{A}}_{\text{safe}}$ Contains Harmful Action** | Target has $A_T = A_S$ on interior $\|z\|_\infty \le 1.0$, but catastrophic cliff $\delta(z) = -2.0 z$ on $\|z\|_\infty \in (1.2, 1.6)$ + unvisited at $N=40$. | Zero interior or sampled violations at $N=40$: `TRANSFER` enters $\widehat{\mathcal{A}}_{\text{safe}}$, causing catastrophic closed-loop SLA breach! |
| **6** | **`RECONSTRUCT` Optimal Yet Optimizer Chooses `TRANSFER`** | Source has small per-action bias $\delta_a = 0.15$ on $a=1, 2$ (below $N=40$ detection power) while $N=200$ target data makes `RECONSTRUCT` nearly exact. | If Tier-2 optimizer does not compare $\text{UCB}(\text{MSE}_{\text{src},a})$ against $\text{LOO-MSE}_{\text{scratch},a}$, it transfers biased source dynamics when `RECONSTRUCT` is strictly better! |
| **7** | **Wrong Uncertainty Breaks CVaR Constraint** | Source underestimates dynamics shift variance on `C3_dyn_only` by `2×` (e.g., ignoring unmodeled bias $\delta_{\text{dyn}}$). | Model-predicted `CVaR_0.20` falsely satisfies $\ge -\tau_{\text{tail}}$, selecting `TRANSFER` while true closed-loop `CVaR_0.20` drops `-4.0` pts! |
| **8** | **Numerical Boundary Case Causing Inconsistent Decisions** | Non-isomorphic `C7` (`Stage 4.4 seed 31041 N=40`) where L-BFGS-B encounters a flat objective ridge with $\Delta L \approx 6.4 \times 10^{-16}$. | ULP-level BLAS/batching order flips L-BFGS-B line search and flips `psd_valid` (`True → False`), proving post-EM flat-landscape checks are numerically fragile. |
