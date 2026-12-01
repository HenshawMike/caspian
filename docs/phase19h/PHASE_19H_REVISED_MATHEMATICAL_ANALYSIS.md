# Phase 19H — Revised Mathematical Analysis (Stage 1.1)
## Uncertainty Model Adequacy of the Phase 19G Probabilistic Transfer Framework

**Document:** `docs/phase19h/PHASE_19H_REVISED_MATHEMATICAL_ANALYSIS.md`  
**Supersedes:** [PHASE_19H_MATHEMATICAL_ANALYSIS.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_MATHEMATICAL_ANALYSIS.md) *(preserved read-only for audit history)*  
**Branch:** `feature/phase-19h-uncertainty-adequacy` · **Frozen Code Under Analysis:** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` (read-only)  
**Epistemic Tags:** `[VERIFIED-MATH]` · `[EXP-SUPPORTED]` · `[HYPOTHESIS]` · `[PROPOSED-CORRECTION]`

---

## 0. Notation & Verified Simulator Invariants

- Latent dimension $K = 4$, discrete actions $a \in \{0, \dots, A-1\}$ ($A = 5$), regressor $\psi_i = [1, z_i] \in \mathbb{R}^{1 \times (K+1)}$ ($P = K + 1 = 5$).
- Per-action source dynamics $\Theta_a \in \mathbb{R}^{P \times K}$ stacked column-major as $\operatorname{vec}(\Theta_a) = [\theta_{a,1}^\top, \dots, \theta_{a,K}^\top]^\top \in \mathbb{R}^{KP}$, with independent per-output posterior covariance blocks $\Sigma_{\Theta_a} = \operatorname{blockdiag}(\Sigma_{a,1}, \dots, \Sigma_{a,K}) \in \mathbb{R}^{KP \times KP}$ (`cov_trans[a, k]`), output rotation `Q_epi`, and aleatoric transition covariance $\Sigma_{\varepsilon, a}$ (`sigma_cov_trans[a]`).
- Alignment parameter vector $\theta = (c, \omega) \in \mathbb{R}^K \times \mathfrak{so}(K)$ ($d = K(K-1)/2 = 6$, $\dim\theta = K + d = 10$).
- Per-transition predictive covariance (`models/probabilistic_diagnostics.py:217–253`):
  $$C_i = \Sigma_{\varepsilon, a_i} + Q_{\text{epi}}^\top \operatorname{diag}\!\big(\psi_i \Sigma_{a_i, k} \psi_i^\top\big)_{k=1}^K Q_{\text{epi}} = \Sigma_{\varepsilon, a_i} + \mathbf{G}_i \Sigma_{\Theta_{a_i}} \mathbf{G}_i^\top.$$
- **Simulator Invariants (`prototype/ops_env.py:108–159`) `[VERIFIED-MATH]`:**
  1. $s_{t+1} = \operatorname{clip}(A s_t + B_a + \eta_t, -b, b)$ with $\eta_t \sim \mathcal{N}(0, 0.03^2 I)$ (clipping applied *after* process noise).
  2. Telemetry is **noiseless** and linear ($x = sM + o$; $\sigma_{\text{obs}} = 0$). All derivations below explicitly assume noiseless observations unless noted in §B.4.
  3. Passive logs restart every 12 steps from $s \sim \mathcal{U}[-1.2, 1.2]^4$. For `C5_bnd_only` ($b = 1.15$), `15.7%` ($1 - (1.15/1.2)^4$) of restart states begin outside $[-1.15, 1.15]^4$, inflating initial clipping frequency (isolated in Exp-D).

---

## Part A — Shared Source-Parameter Epistemic Uncertainty (Revised)

### A.1 Exact Column-Major Jacobian & Block-Structured Joint Covariance `[VERIFIED-MATH]`
For a compatible interior target transition $i \in \{1, \dots, N\}$ taking action $a_i$, the residual at true alignment $\theta^\star$ is:
$$r_i(\theta^\star) = \Delta z_i - \widehat{\Delta z}_i(\theta^\star; \hat\Theta) = \varepsilon_i - \mathbf{G}_i \operatorname{vec}(\delta\Theta_{a_i}) + b_i,$$
where the **exact column-major Jacobian** matching `cov_trans[a, k]` is:
$$\mathbf{G}_i = Q_{\text{epi}}^\top \big(I_K \otimes \psi_i\big) \in \mathbb{R}^{K \times KP}, \qquad \mathbf{G}_i \Sigma_{\Theta_{a_i}} \mathbf{G}_i^\top \equiv Q_{\text{epi}}^\top \operatorname{diag}\!\big(\psi_i \Sigma_{a_i, k} \psi_i^\top\big)_{k=1}^K Q_{\text{epi}}.$$
*(Stage 2 unit test requirement: assert `||G_i @ Sigma_Theta_a @ G_i.T - C_epi[i]||_max < 1e-12`.)*

Because per-action Bayesian regressions are independent across $a \neq a'$ while all transitions taking action $a$ share the **same** $\delta\Theta_a$, the exact joint residual covariance $\mathbf{V} \in \mathbb{R}^{NK \times NK}$ under $b_i = 0$ is:
$$\mathbf{V} = \mathbf{R} + \sum_{a=0}^{A-1} \mathbf{G}_{(a)} \Sigma_{\Theta_a} \mathbf{G}_{(a)}^\top, \qquad \operatorname{Cov}(r_i, r_j) = \mathbf{G}_i \Sigma_{\Theta_a} \mathbf{G}_j^\top \;\; (i \neq j,\; a_i = a_j = a).$$
`models/probabilistic_diagnostics.py:431–450` computes $\mathcal{I}_{\text{19G}} = \sum_{i=1}^N w_i J_i^\top C_i^{-1} J_i$, dropping all off-diagonal blocks and forcing $\Sigma_\theta^{\text{19G}} = O(1/N) \to 0$ instead of the $\Theta(1/N_{\text{src}})$ shared-source floor.

### A.2 Exact Soft-Responsibility ECM Sandwich Covariance (Resolving Weight & Convergence Mismatch) `[VERIFIED-MATH]` / `[PROPOSED-CORRECTION]`
In actual code (`models/probabilistic_diagnostics.py:1190–1250`), the ECM M-step uses **soft interior responsibilities** $w_i = r_{i,0} \in [0, 1]$ (solving the weighted normal equations $H_w \Delta\theta = \sum_{i=1}^N w_i J_i^\top C_i^{-1} r_i$, with $H_w = \sum_{i=1}^N w_i J_i^\top C_i^{-1} J_i$), whereas line `1474` previously called `evaluate_probabilistic_compatibility(..., weights=None)` ($w_i \equiv 1$ on *every* transition, including mutated actions!).

**Proposition A3-Revised (Exact Soft-Weight ECM Sandwich):** Let $w_i = r_{i,0} \in [0, 1]$ be the **same** final interior responsibilities used in the M-step (eliminating the `weights=None` inconsistency). At a stationary point of the weighted interior score $\sum_i w_i J_i^\top C_i^{-1} r_i(\hat\theta) = 0$ with $b_i = 0$, first-order linearization gives $\hat\theta - \theta^\star \approx H_w^{-1} \sum_i w_i J_i^\top C_i^{-1} (\varepsilon_i - \mathbf{G}_i \delta\Theta_{a_i})$. Taking the exact covariance **without assuming $w_i^2 = w_i$** yields:
$$\Sigma_\theta^{\text{ECM-sand}} = H_w^{-1} \Bigg(\underbrace{\sum_{i=1}^N w_i^2 J_i^\top C_i^{-1} \Sigma_{\varepsilon, a_i} C_i^{-1} J_i}_{M_{\varepsilon, w} \;=\; O(N)} \;+\; \underbrace{\sum_{a=0}^{A-1} B_{w,a} \Sigma_{\Theta_a} B_{w,a}^\top}_{\text{Shared source floor } O(N^2 / N_{\text{src}})}\Bigg) H_w^{-1},$$
where $B_{w,a} = \sum_{i: a_i = a} w_i J_i^\top C_i^{-1} \mathbf{G}_i \in \mathbb{R}^{(K+d) \times KP}$.

**Verified Properties `[VERIFIED-MATH]`:**
1. **Asymptotic Floor:** $H_w = O(N)$ and $B_{w,a} = O(N)$, so the aleatoric term shrinks as $O(1/N)$ while the shared-source term converges to $\Theta(\Sigma_\Theta) = \Theta(1/N_{\text{src}})$ as $N \to \infty$.
2. **Exact Soft-Weight Agreement (Vectorized MC Verification, $M = 20{,}000$, $w_i \sim \mathcal{U}(0.05, 0.99)$):**
   - `cov_trans = 0`: `tr(sand) = 0.00122` vs `tr(MC) = 0.00123` (`max_rel_err = 0.0061`).
   - `cov_trans > 0`: `tr(sand) = 0.12649` vs `tr(MC) = 0.12604` (`max_rel_err = 0.0039`).
3. **Exact Scale Invariance & Safeguard C:** Under $z \mapsto \alpha z$, $H_w$ and $B_{w,a}\Sigma_{\Theta_a} B_{w,a}^\top$ scale identically as $\operatorname{diag}(\alpha^{-1}, 1)(\cdot)\operatorname{diag}(\alpha^{-1}, 1)$, giving exact $\alpha^2 / \alpha / 1$ scaling for $(c, c\omega, \omega)$. Zero target residuals enter $\Sigma_\theta^{\text{ECM-sand}}$, preserving Safeguard C strictly.
4. **Finite-Iteration (`max_iters = 2` vs `conv_10`) Disclosure:** Because frozen `max_iters = 2` stops before convergence (`0%` converged in Stage D), $\hat\theta^{(2)}$ blends Procrustes $(Q_0, c_0)$ with 2 Gauss-Newton steps. Exp-A explicitly compares `iter_2` vs `conv_10` to verify whether non-convergence adds measurable variance beyond $\Sigma_\theta^{\text{ECM-sand}}$.

### A.3 Singularity-Free Cholesky Woodbury Form of Marginal Fisher `[VERIFIED-MATH]` / `[PROPOSED-CORRECTION]`
To avoid inverting $\Sigma_{\Theta_a}$ (which is singular whenever `cov_trans = 0` or rank-deficient), factor $\Sigma_{\Theta_a} = L_{\Theta_a} L_{\Theta_a}^\top$ (PSD Cholesky / eigendecomposition with $L_{\Theta_a} = 0$ if $\Sigma_{\Theta_a} = 0$). The exact marginal Fisher information with soft weights $w_i$ is:
$$\mathcal{I}_{\text{marg}} = \sum_{i=1}^N w_i J_i^\top \Sigma_{\varepsilon, a_i}^{-1} J_i \;-\; \sum_{a=0}^{A-1} U_a L_{\Theta_a} \Big(I_{KP} + L_{\Theta_a}^\top V_a L_{\Theta_a}\Big)^{-1} L_{\Theta_a}^\top U_a^\top,$$
where $U_a = \sum_{i: a_i = a} w_i J_i^\top \Sigma_{\varepsilon, a_i}^{-1} \mathbf{G}_i$ and $V_a = \sum_{i: a_i = a} w_i \mathbf{G}_i^\top \Sigma_{\varepsilon, a_i}^{-1} \mathbf{G}_i$. Because $I_{KP} + L_{\Theta_a}^\top V_a L_{\Theta_a} \succeq I_{KP}$ has minimum eigenvalue $\ge 1$, this form is **unconditionally well-conditioned even at $\Sigma_{\Theta_a} = 0$** (verified numerically: `finite = True` at `cov_trans = 0`).

### A.4 Source-Cluster Sample-Size Justification for `P19H-H2` `[VERIFIED-MATH]`
For $S$ independent source engrams and $K = 4$ correlated faces per source (intra-source correlation $\rho_{\text{face}} \in [0, 1]$), the effective degrees of freedom of the pooled squared-error ratio are $\text{df}_{\text{eff}} = 4S / (1 + 3\rho_{\text{face}})$. Under a perfectly calibrated estimator (`true ratio = 1.00`), the exact probability that $\text{emp\_RMSE}/\text{pred\_RMS} \in [0.80, 1.25]$ ($\chi^2_{\text{df}} / \text{df} \in [0.64, 1.5625]$) is:

| Independent Sources $S$ | $\rho_{\text{face}} = 0.0$ ($\text{df}=4S$) | $\rho_{\text{face}} = 0.3$ | $\rho_{\text{face}} = 0.5$ | Worst-Case $\rho_{\text{face}} = 1.0$ ($\text{df}=S$) |
| :---: | :---: | :---: | :---: | :---: |
| `15` *(Stage 1 — underpowered)* | `0.983` | `0.918` | `0.871` | **`0.769`** (`23.1%` false fail) |
| `25` | `0.998` | `0.975` | `0.950` | `0.879` |
| **`30` *(Stage 1.1 locked)* ** | **`0.999`** | **`0.986`** | **`0.968`** | **`0.910`** (`9.0%` worst-case) |

Increasing `conf_nested_src` to **`S = 30`** (`1201–1230`) × `10` targets (`1251–1260`) = `300` pairs per $N$ ensures $\ge 91.0\%$ calibration-interval power even under worst-case perfect face correlation (`96.8%` at $\rho = 0.5$).

---

## Part B — Source Geometry, Dimensionality, Noise & Oracle-Free Orientation Uncertainty (Revised)

### B.1 Support-Function Inflation & $O(\sqrt{K})$ Dimensionality Scaling `[VERIFIED-MATH]`
For a true orthogonal hypercube $[-b, b]^K$ viewed along a unit vector $u_k$ tilted by total angle $\phi$ distributed uniformly over the $K - 1$ orthogonal axes:
$$h_{[-b,b]^K}(u_k) = b \|R u_k\|_1 = b \big(\cos\phi + \sqrt{K - 1}\,\sin\phi\big), \qquad \text{facet offset } f_k = b \cos\phi.$$
Exact inflation factor $\|R u_k\|_1$ grows as $O(\sqrt{K})$:

| Dimension $K$ | $\phi = 2^\circ$ | $\phi = 5^\circ$ | $\phi = 10^\circ$ |
| :---: | :---: | :---: | :---: |
| `2` | `1.0343` | `1.0834` | `1.1585` |
| `4` *(Caspian Phase 19)* | `1.0598` | `1.1472` | `1.2856` |
| `8` | `1.0917` | `1.2268` | `1.4442` |
| `16` | `1.1346` | `1.3337` | `1.6573` |
| `32` | `1.1937` | `1.4815` | `1.9516` |
| `50` | `1.2437` | `1.6063` | `2.2003` |

Meanwhile, hypercube corner visitation probability under passive exploration decays exponentially in $K$. Thus, axis-aligned box discovery in $O(K)$ faces a fundamental $O(\sqrt{K})$ tilt-inflation scaling limit and does **not** generalize to non-orthogonal polytopes, ellipsoids, or non-convex constraints.

### B.2 Noiseless-Observation Scope & Sensor-Noise Impact `[VERIFIED-MATH]`
`prototype/ops_env.py` has $\sigma_{\text{obs}} = 0$ (process noise $\eta_t$ occurs pre-clip). Under additive sensor noise $\nu_t \sim \mathcal{N}(0, \sigma_{\text{obs}}^2 I)$, observed extremes exceed $[-b, b]^K$ by $\Theta(\sigma_{\text{obs}}\sqrt{2\log N})$ even at $\phi = 0^\circ$ and attenuate IRLS drift estimates. Phase 19H derivations apply strictly to the noiseless-sensor regime; any future extension to noisy sensors requires an errors-in-variables / Kalman state estimator.

### B.3 `z_expand` Statistical Inconsistency `[VERIFIED-MATH]`
As proved in Stage 1 Prop. B3, `models/probabilistic_diagnostics.py:815–832` is statistically inconsistent: under any inward bias $\Delta > 2\sigma_{\text{eff}}^\infty$ with positive corner visitation $p > 0$, $P(\text{false alarm}) \to 1$ as $N \to \infty$, and even under a pure Gaussian null $\mathbb{E}[X \mid X > 2] = 2.3732$.

### B.4 Oracle-Free `U_box` Orientation Uncertainty Estimator for Candidate (a) `[PROPOSED-CORRECTION]`
In `models/world_model.py:371–389`, `(U_box, l_box, u_box)` minimizes the post-clip MSE objective $L(U, l, u) = \frac{1}{N_{\text{src}}} \sum_{i=1}^{N_{\text{src}}} \|r_{\text{clip}, i}(U, l, u)\|_2^2$, where $r_{\text{clip}, i} = \operatorname{clip}(Z_{\text{unc}, i} U, l, u) - Z_{\text{next}, i} U$. Perturbing $U(\omega) = U_{\text{box}} \exp(\sum_{m=1}^d \omega_m E_m)$ along the orthonormal $\mathfrak{so}(K)$ basis $\{E_1, \dots, E_d\}$ yields the **exact oracle-free residual Jacobian** at every source transition $i$:
$$J_{\text{box}, i}^{(m)} = \frac{\partial r_{\text{clip}, i}}{\partial \omega_m}\Big|_{\omega = 0} = \big(Z_{\text{unc}, i} U_{\text{box}} E_m\big) \odot \mathbb{I}_{\text{int}, i} - Z_{\text{next}, i} U_{\text{box}} E_m \in \mathbb{R}^K,$$
where $\mathbb{I}_{\text{int}, i} = \mathbb{I}(l_{\text{box}} < Z_{\text{unc}, i} U_{\text{box}} < u_{\text{box}})$. Forming the $d \times d$ Gauss-Newton Hessian strictly from neutral source transitions:
$$H_{\text{box}} = \sum_{i=1}^{N_{\text{src}}} J_{\text{box}, i}^\top J_{\text{box}, i}, \qquad \hat\Sigma_{\omega_{\text{box}}} = \hat\sigma_{\text{clip}}^2 H_{\text{box}}^{-1} \;\; \text{(validated PSD; } \infty \text{ if rank} < d\text{)},$$
where $\hat\sigma_{\text{clip}}^2 = \frac{1}{\max(N_{\text{src}} K - d, 1)} \sum_i \|r_{\text{clip}, i}\|_2^2$. The per-face **oracle-free geometric tilt uncertainty** is then:
$$\hat\sigma_{\text{geo}, k} = \frac{u_{\text{src}, k} - l_{\text{src}, k}}{2} \sum_{j \neq k} \sqrt{\operatorname{Var}(\omega_{jk})} \qquad \text{(strictly scale-invariant, zero oracle access!)}.$$
Candidate (a) propagates $\hat\sigma_{\text{geo}, k}$ into expansion comparisons; Candidate (b) (null-calibrated binomial exceedance-rate test against source self-prediction) requires no hypercube assumption and is compared head-to-head in Exp-B2.

---

## Part C — Probability Calibration, Proper Scoring & Base-Rate Shift (Revised)

1. **Proper Scoring Suite `[VERIFIED-MATH]`:** Exp-C evaluates **Log Loss (Negative Log-Likelihood)** $\text{NLL} = -\frac{1}{n}\sum_i [y_i \log \hat p_i + (1-y_i)\log(1-\hat p_i)]$ (clipping $\hat p_i \in [10^{-6}, 1-10^{-6}]$) **alongside** Murphy-decomposed Brier score (`Reliability − Resolution + Uncertainty`), 5-bin ECE, and debiased ECE with `10,000`-draw bootstrap 95% CIs, paired with a **minimum coverage floor (`>= 0.65`)** so abstention cannot game covered ECE.
2. **Eliminating Calibration Leakage & Overfitting:** Candidate calibrators are fit strictly on the dedicated **`calib_fit` (`7401–7430`, `n = 30`)** split — never on `exp_src` (`7201–7220`) or confirmatory splits. 2D isotonic regression is **removed** (high overfitting risk on `n = 30` clusters); only low-DOF parametric calibrators are evaluated:
   - `C2a_platt_prior`: 1D/2D logistic Platt calibrator outputting **log likelihood ratios** $\log \frac{p(s \mid Y=1)}{p(s \mid Y=0)}$ separated from training prior $\pi_{\text{cal}}$, enabling explicit prior-odds adjustment $\text{logit}\,P_{\text{deploy}}(Y=1 \mid s) = \text{logit}\,\hat p_{\text{cal}}(s) + \log\frac{\pi_{\text{deploy}}/(1-\pi_{\text{deploy}})}{\pi_{\text{cal}}/(1-\pi_{\text{cal}})}$ under base-rate shift (`27–32%` on `C1–C7b` vs `50%` on `U1/U2`).
   - `C2b_beta_cal`: 3-parameter Beta calibration (`a log p + b log(1-p) + c`) fit on `calib_fit`.
   - `C4_mondrian_conformal`: **Mondrian split-conformal p-values** calibrated on `calib_fit` stratified by `repr_shift ∈ {False, True}` (restoring within-stratum exchangeability across `C1/C3/C4` vs `C2`).
3. **Misspecification Disclaimer `[VERIFIED-MATH]`:** Calibrated probabilities remain valid **only under the distribution family of `calib_fit`**; unmodeled misspecification (e.g., non-affine shifts or unseen bias) can still produce overconfident probabilities and must be reported as an explicit confidence caveat rather than claimed as universal calibration.

---

## Part D — 5-Way Uncertainty Taxonomy, Abstention & Tail-Risk Utility (Revised)

1. **Explicit 5-Way Diagnostic Schema `[PROPOSED-CORRECTION]`:** Instead of collapsing distinct failure modes into a single `INSUFFICIENT_EVIDENCE` string, Phase 19H separates:
   1. `GENUINE_INCOMPATIBILITY` (`f_compat < min_compat_frac` or `degenerate_responsibilities` → `REJECT`/`RECONSTRUCT`),
   2. `INSUFFICIENT_EVIDENCE` (compatible dynamics, but `unverified_source_face`, `insufficient_boundary_contact`, or `low_alignment_snr`),
   3. `GEOMETRIC_BOUNDARY_UNCERTAINTY` (quantified via $\hat\sigma_{\text{bnd}}, \hat\sigma_{\text{geo}}$),
   4. `DYNAMICS_UNCERTAINTY` (quantified via $\Sigma_{\text{pred}}, \Sigma_\theta^{\text{ECM-sand}}$),
   5. `SUSPECTED_MISSPECIFICATION` (flagged diagnostically when held-out interior residual goodness-of-fit $\chi^2$ exceeds the $99.9\%$ predictive quantile *despite* `compatible=True` — **never** used to inflate alignment covariance, preserving Safeguard C!).
2. **Clip-Aware Compatibility & `C5` Restart Isolation:** Compares frozen 35th-percentile gate vs interior-responsibility-weighted compatibility (`D1_em_interior_gate`), while explicitly measuring `C5` behavior with and without the `15.7%` out-of-box restarts from `ops_env.py:148–151`.
3. **Per-Condition & Tail-Risk Utility Guards:** Alongside full-denominator aggregate utility, Exp-D enforces:
   - **Per-condition non-regression:** no individual condition (`C1–C7b`) may degrade by `> 3.0` mean utility points vs `D0_19g_frozen`.
   - **Tail-risk guard:** worst-20% $\text{CVaR}_{0.20}$ across all 30 confirmatory seeds must be non-degrading vs `D0_19g_frozen`.
   - **Zero harmful transfer:** `0/30` (`501–530`) and `0/150` (`1401–1950`) acceptance on non-isomorphic worlds (`C7`, `C7b`, `U3`).

---

## Part E — External Validity: Independent `n = 150` Safety Splits & `M = 2000` Stress Ladder (Revised)

### E.1 Exact Bonferroni-3 Bounds & Power (`n = 150` per Independent Condition) `[VERIFIED-MATH]`
Assigning three **disjoint** `n = 150` source-engram splits (`C7`: `1401–1550`, `C7b`: `1601–1750`, `U3`: `1801–1950`) guarantees 100% cross-condition independence. Under family-wise Bonferroni-3 ($\alpha_{\text{fam}} = 0.05 \implies \alpha_{\text{each}} = 0.01667$, two-sided $z = 2.39398$):

| Observed FPs (`n = 150`) | Nominal 95% Wilson / CP Upper | **Bonferroni-3 (98.33%) Wilson / CP Upper** | Power at $p = 0.005$ | Power at $p = 0.010$ |
| :---: | :---: | :---: | :---: | :---: |
| `0 / 150` | `0.02497` / `0.02429` | `0.03680` / `0.03141` | `47.1%` | `22.1%` |
| **`<= 1 / 150` *(Locked H7 rule)*** | `0.03679` / `0.03658` | **`0.04877` / `0.04477` (`< 0.05`!)** | **`82.7%`** | `55.7%` |
| `<= 2 / 150` | **`0.04731` / `0.04733` (`< 0.05`)** | `0.05961` / `0.05632` | `96.0%` | **`80.9%`** |

### E.2 `H7` Monte Carlo Stress Ladder Parameters `[VERIFIED-MATH]`
Locking **`M = 2000`** MC replicates per step reduces variance-ratio relative SE to $\sqrt{2/2000} = 0.0316$ (`3.16%`), well below the `[0.75, 1.30]` acceptance half-width. Step 1 (adding shared `cov_trans`) is evaluated explicitly at **`N = 120`** (and reported at `N = 40` for reference) so `A0_19g_frozen`'s $1/N$ collapse is cleanly separated from finite-sample noise.
