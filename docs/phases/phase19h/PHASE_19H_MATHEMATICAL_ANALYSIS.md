# Phase 19H — Mathematical Analysis
## Uncertainty Model Adequacy of the Phase 19G Probabilistic Transfer Framework

**Branch:** `feature/phase-19h-uncertainty-adequacy` · **Code under analysis:** frozen `dcc4d68` (read-only)
**Status:** Stage 1 analysis. No code was changed. No new experiments were run for this document. Numbers quoted as [EXP-SUPPORTED] come from the Phase 19G Stage D raw JSON or the Phase 19G forensic audit (`logs/phase19g/p19g_forensic_audit_results.json`). Several of those come from diagnostic replay of spent seeds 451–470 and are labelled as such.

**Epistemic tags** (defined in [PHASE_19H_RESEARCH_PLAN.md §4](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_RESEARCH_PLAN.md)):
**[VERIFIED-MATH]** follows from the equations or code as written · **[EXP-SUPPORTED]** backed by existing data · **[HYPOTHESIS]** untested mechanism with a registered test · **[PROPOSED-CORRECTION]** candidate change, not implemented.

---

## 0. Notation and the Simulator Facts Used

- Latent dimension $K=4$, actions $a\in\{0,\dots,4\}$, $\psi_i=[1,z_i]\in\mathbb R^{K+1}$.
- Source per-action dynamics $\Theta_a\in\mathbb R^{(K+1)\times K}$, posterior covariance stored as `cov_trans[a,k]` $=\Sigma_{a,k}\in\mathbb R^{(K+1)\times(K+1)}$ for output $k$, rotated by `Q_epi`; transition noise `sigma_cov_trans[a]` $=\Sigma_{\varepsilon,a}$.
- Alignment parameters $\theta=(c,\omega)\in\mathbb R^{K}\times\mathfrak{so}(K)$, $d=K(K-1)/2=6$, so $\dim\theta=10$.
- Predictive covariance (`probabilistic_diagnostics.py:217–253`):
  $C_i=\Sigma_{\varepsilon,a_i}+Q_{\rm epi}^\top\operatorname{diag}\big(\psi_i^\top\Sigma_{a_i,k}\psi_i\big)_k Q_{\rm epi}$.

Simulator facts (`prototype/ops_env.py:127–159`) **[VERIFIED-MATH]**:
1. $s_{t+1}=\operatorname{clip}(A s_t+B_a+\eta_t,\,-b,\,b)$ with $\eta_t\sim\mathcal N(0,0.03^2 I)$. Clipping happens **after** the noise.
2. Telemetry is noise-free and linear: $x=sM+o$. The latent encoder is linear. Ground-truth latent geometry can therefore be computed exactly, which is how the forensic audit built `true_lo`/`true_hi` and $c_{\rm true}$.
3. Logs restart every 12 steps from $s\sim\mathcal U[-1.2,1.2]^4$ and use uniformly random actions. Exploration is passive. A hypercube corner region is visited only when several coordinates are pushed to the wall at once.
4. For `C5_bnd_only` ($b=1.15$), restart states are drawn from $[-1.2,1.2]^4$, **outside** the target box with probability $1-(1.15/1.2)^4\approx 0.157$. Those $s_t$ are not clipped; only $s_{t+1}$ is. This is a data-generation detail that affects Investigation D.

---

## Part A — Shared Source-Parameter Epistemic Uncertainty

### A.1 Generative model of target residuals

Let $\hat\Theta$ be the source estimate and $\delta\Theta=\hat\Theta-\Theta^\star$ its error. For a compatible target transition $i$ (interior, unclipped), the residual at the true alignment $\theta^\star$ is

$$
r_i(\theta^\star)=\varepsilon_i-\mathbf G_i\,\operatorname{vec}(\delta\Theta_{a_i})+b_i ,
$$

where $\varepsilon_i\sim\mathcal N(0,\Sigma_{\varepsilon,a_i})$ is independent across $i$, $\mathbf G_i=\partial\widehat{\Delta z}_i/\partial\operatorname{vec}\Theta_{a_i}$ (a rotated $\psi_i^\top\otimes I_K$ block), and $b_i$ is any misspecification bias not captured by the Bayesian posterior (for example, attenuation caused by clipped source transitions, or shrinkage).

**[VERIFIED-MATH] Block structure.** The source posterior is fit per action (`world_model.py`, per-action EB regressions), so $\operatorname{Cov}(\operatorname{vec}\delta\Theta_a,\operatorname{vec}\delta\Theta_{a'})=0$ for $a\neq a'$. Hence, with $b_i=0$,

$$
\operatorname{Cov}(r_i,r_j)=
\begin{cases}
C_i, & i=j,\\
\mathbf G_i\,\Sigma_{\Theta_{a}}\,\mathbf G_j^\top, & i\neq j,\ a_i=a_j=a,\\
0, & a_i\neq a_j .
\end{cases}
$$

The joint covariance is $\mathbf V=\mathbf R+\mathbf G\,\Sigma_\Theta\,\mathbf G^\top\in\mathbb R^{NK\times NK}$, where $\mathbf R=\operatorname{blockdiag}(\Sigma_{\varepsilon,a_i})$. The shared term has rank at most $5K(K+1)=100$ and is **block-structured by action**. Transitions under the same action share one parameter error.

### A.2 What Phase 19G computes

`estimate_alignment_uncertainty` (`probabilistic_diagnostics.py:431–450`) forms

$$
\mathcal I_{\rm 19G}=\sum_{i=1}^N w_i\,J_i^\top C_i^{-1}J_i,\qquad \Sigma_\theta^{\rm 19G}=\mathcal I_{\rm 19G}^{-1}.
$$

**[VERIFIED-MATH] Proposition A1 (omitted correlation).** $\mathcal I_{\rm 19G}$ is the Fisher information of a model whose covariance is $\operatorname{blockdiag}(C_i)$. It keeps the epistemic term on the **diagonal** blocks, inside $C_i$, and drops every off-diagonal block $\mathbf G_i\Sigma_{\Theta_a}\mathbf G_j^\top$. Each transition is therefore treated as if it carried an *independent* draw of the source error.

**[VERIFIED-MATH] Corollary A2 (incorrect $1/N$ scaling).** If the per-transition terms have a finite non-zero mean $\bar h=\mathbb E[w J^\top C^{-1}J]$, then $\mathcal I_{\rm 19G}\approx N\bar h$ and $\Sigma_\theta^{\rm 19G}\approx \bar h^{-1}/N\to 0$ as $N\to\infty$. The variance due to $\delta\Theta$ does not vanish as the target sample grows. It is fixed once the source log ($N_{\rm src}=350$) has been collected. $\Sigma_\theta^{\rm 19G}$ is the **conditional** variance of $\hat\theta$ given $\hat\Theta$. It is not the variance of $\hat\theta-\theta^\star$, which is what the boundary comparison needs.

**[EXP-SUPPORTED, diagnostic replay 451–470] Consistency with data.** On `C2_repr_only`, predicted RMS $\sigma_{\rm pos}$ = 0.136 / 0.095 / 0.077 at N = 40 / 80 / 120, a ratio of 1.76 ≈ √3, as Corollary A2 predicts. Empirical offset RMSE = 0.160 / 0.142 / 0.147, which is roughly flat. Empirical/predicted = 1.18 / 1.48 / 1.90. These numbers fit a floor that does not depend on N. They do **not** by themselves show that $\delta\Theta$ is the dominant cause (see A.6).

### A.3 Candidate 1: sandwich covariance of the existing estimator [PROPOSED-CORRECTION]

The ECM M-step (`probabilistic_diagnostics.py:1152–1252`) is, at convergence, a weighted least-squares estimator with weights $W=\operatorname{blockdiag}(w_iC_i^{-1})$. Write $H=\sum_i w_iJ_i^\top C_i^{-1}J_i$ (equal to $\mathcal I_{\rm 19G}$) and the cross-information $B_a=\sum_{i:a_i=a}w_iJ_i^\top C_i^{-1}\mathbf G_i$.

**[VERIFIED-MATH] Proposition A3.** Under A.1 with $b_i=0$ and first-order linearization, the WLS estimator has covariance

$$
\Sigma_\theta^{\rm sand}=H^{-1}\Big(\textstyle\sum_i w_i^2J_i^\top C_i^{-1}\Sigma_{\varepsilon,a_i}C_i^{-1}J_i\;+\;\sum_a B_a\Sigma_{\Theta_a}B_a^\top\Big)H^{-1}.
$$

*Proof sketch.* $\hat\theta-\theta^\star\approx H^{-1}\sum_iw_iJ_i^\top C_i^{-1}r_i$. Substitute $r_i=\varepsilon_i-\mathbf G_i\delta\Theta_{a_i}$. The $\varepsilon$ terms are independent across $i$. The $\delta\Theta$ terms sum coherently within each action, giving $\sum_a B_a\,\delta\Theta_a$. Take the covariance. ∎

Properties **[VERIFIED-MATH]**:
- **Floor.** $B_a=O(N)$ and $H=O(N)$, so the second term tends to $\bar h^{-1}\big(\sum_a\bar b_a\Sigma_{\Theta_a}\bar b_a^\top\big)\bar h^{-1}=O(\Sigma_\Theta)=O(1/N_{\rm src})$, independent of N. The first term is $O(1/N)$.
- **Cost.** $O(N)$ accumulations of $10\times10$ and $10\times 20$ blocks. No $NK\times NK$ inversion.
- **Scale invariance.** Every term is a ratio of quadratic forms in the same units, so the H1 rescaling argument carries over. This must still be unit-tested.
- **Safeguard C.** Only source quantities ($\Sigma_\varepsilon,\Sigma_\Theta$) and target regressors enter. Target residuals do not, so C7 cannot inflate its own uncertainty.
- **Equivalent form.** Because $C_i$ already contains $\mathbf G_i\Sigma_{\Theta}\mathbf G_i^\top$, Proposition A3 can be written $\Sigma^{\rm sand}=H^{-1}+H^{-1}\big(\sum_aB_a\Sigma_{\Theta_a}B_a^\top-D\big)H^{-1}$ with $D=\sum_iw_i^2J_i^\top C_i^{-1}\mathbf G_i\Sigma_{\Theta_{a_i}}\mathbf G_i^\top C_i^{-1}J_i$ (taking $w_i\in\{0,1\}$ for readability). The Phase 19G formula is the case where the coherent sum $\sum_a B_a\Sigma B_a^\top$ is replaced by its diagonal part $D$.

### A.4 Candidate 2: marginal (nuisance-integrated) Fisher information [PROPOSED-CORRECTION]

If $\Theta$ is treated as a nuisance parameter with prior $\mathcal N(\hat\Theta,\Sigma_\Theta)$ and integrated out, the marginal likelihood of the target data has covariance $\mathbf V$. Its Fisher information for $\theta$, by Woodbury, is

$$
\mathcal I_{\rm marg}=\mathbf J^\top\mathbf R^{-1}\mathbf J-\big(\mathbf J^\top\mathbf R^{-1}\mathbf G\big)\big(\Sigma_\Theta^{-1}+\mathbf G^\top\mathbf R^{-1}\mathbf G\big)^{-1}\big(\mathbf G^\top\mathbf R^{-1}\mathbf J\big).
$$

**[VERIFIED-MATH]** (i) $\mathcal I_{\rm marg}$ is the Schur complement of the joint $(\theta,\Theta)$ information with prior, so it is the efficiency bound when the source error is shared. (ii) $\mathcal I_{\rm marg}^{-1}\preceq\Sigma_\theta^{\rm sand}$, by Gauss–Markov, with equality only if the estimator uses GLS weights $\mathbf V^{-1}$. (iii) The inner matrix is at most $100\times100$ and block-diagonal by action, so the cost is $O(N)$.

**Choice between candidates (for Stage 2 review).** Candidate 1 gives the honest variance of the estimator Caspian **actually uses**. Candidate 2 gives the variance of a better estimator Caspian does not use. Using Candidate 2 alongside the current ECM point estimate would **understate** uncertainty. So Candidate 1 is the coherent choice unless the M-step is also changed to GLS. Changing the M-step is a larger change and needs separate review.

### A.5 Candidate 3: empirical variance-component check

In a nested design (sources $s=1..S$, independent targets $t=1..T$ per source), decompose offset errors $e_{st}=\hat c_{st}-c^\star$:

$$
e_{st}=\underbrace{\beta_s}_{\text{shared source error}}+\underbrace{u_{st}}_{\text{target noise}},\qquad
\operatorname{Var}(e)=\tau^2_{\rm src}+\sigma^2_{\rm tgt}(N).
$$

A one-way random-effects ANOVA estimates $\tau^2_{\rm src}$ and $\sigma^2_{\rm tgt}$ for each N. **[HYPOTHESIS A-H1]** $\tau^2_{\rm src}$ does not depend on N, and $\sigma^2_{\rm tgt}\propto1/N$. **[HYPOTHESIS A-H2]** The model-based floor $\bar h^{-1}\sum_a\bar b_a\Sigma_{\Theta_a}\bar b_a^\top\bar h^{-1}$ accounts for $\tau^2_{\rm src}$ to within a factor of $[0.75,1.33]$. If it does not, the residual is evidence of **bias** $b_i\neq0$ that no variance formula can fix (A.6).

### A.6 Alternative explanations that must be ruled out [HYPOTHESIS]

The flat empirical RMSE in A.2 is also consistent with:
1. **Source bias** $b_i$, for example clipped source transitions biasing $\hat\Theta$ toward the interior. This gives a non-zero mean error per source and shows up as $\mathbb E[\beta_s]\neq0$ across sources.
2. **Rotation–offset coupling** through `pos_var_box` (`probabilistic_diagnostics.py:504–530`), which uses a median of rotation variances rather than the per-face maximum.
3. **Correlation between the offset error $\delta c$ and the transformed source bound error $\delta l_{\rm src}$.** The constraint test compares $l_{\rm src}+c\,U'$ against target data. Both terms inherit $\delta\Theta$ and could add or cancel. The relevant variance is $\operatorname{Var}(\delta l_{\rm src}+\delta c\,U')$, not the sum of separate variances.
4. **ECM non-convergence at `max_iters=2`.** 0/400 `iter_2` runs reported convergence (Stage D raw JSON). The point estimate is not a converged WLS estimate, which weakens the linearization behind Proposition A3.

Each is registered with a discriminating measurement in Exp-A.

---

## Part B — Source Geometry and Boundary Bias

### B.1 How the source box is estimated

`_fit_orthogonal_box_boundary` (`world_model.py:295–401`) **[VERIFIED-MATH]**:
1. Per-action IRLS (8 iterations, Cauchy-type weights) estimates the interior drift. Residuals above $2.5\times$MAD are flagged as clipping impulses.
2. $U$ is chosen by maximizing the $L_4$ norm of unit impulse directions on $O(K)$ (10 restarts, 90 Adam steps).
3. $(U,l,u)$ are refined by 180 Adam steps on the post-clip MSE $\frac1N\sum\|\operatorname{clip}(Z^{\rm unc}U,l,u)-Z^{\rm next}U\|^2$, starting from the 1st/99th percentiles.
4. A face with fewer than 3 contacts is opened to $\min/\max\pm0.25$.

Face uncertainty (`probabilistic_diagnostics.py:309–317`) is

$$
\sigma_{\rm bnd}^2=\frac{\max(\sigma_{\rm proj}^2,\,s_c^2)}{n_c}+\frac{\sigma_{\rm proj}^2}{n_c^2}.
$$

**[VERIFIED-MATH] Proposition B1.** $\sigma_{\rm bnd}$ is a pure sampling standard error of a contact mean. It has no bias term, no orientation term, and tends to 0 as $n_c\to\infty$. It therefore **cannot** represent any error that does not shrink with the number of contacts. In particular, it cannot represent geometric misspecification or orientation error. With $n_c\approx 20$–$40$, $\sigma_{\rm bnd}\approx 0.005$–$0.01$ **[EXP-SUPPORTED]**.

### B.2 Support function of a hypercube along a tilted frame

Let the true reachable set in latent space be $\mathcal Z=\{sM'+z_0:\ s\in[-b,b]^K\}$, where $M'$ maps states to latents. For a unit direction $u$:

$$
\max_{z\in\mathcal Z}z^\top u-z_0^\top u=b\,\|M'u\|_1,\qquad
\min_{z\in\mathcal Z}z^\top u-z_0^\top u=-b\,\|M'u\|_1 .
$$

**[VERIFIED-MATH] Proposition B2.** If $M'=\alpha R$ with $R\in O(K)$, then $\|M'u\|_1=\alpha\|Ru\|_1\ge\alpha$, with equality iff $Ru$ is a signed coordinate axis. Any tilt of the learned $u_k$ away from a true face normal **widens** the true extent along $u_k$, because hypercube corners stick out.

Numerical values of $\|Ru\|_1$ (computed exactly):

| Tilt $\phi$ | Toward 1 other axis | Spread over 3 other axes | Implied extent at $b=1.6,\alpha=1$ |
| :---: | :---: | :---: | :---: |
| 2° | 1.034 | 1.060 | 1.655 – 1.696 |
| 5° | 1.083 | 1.147 | 1.733 – 1.835 |
| 10° | 1.159 | 1.286 | 1.854 – 2.057 |

**[EXP-SUPPORTED, diagnostic replay]** The audit's ground-truth extents on failing faces were 1.67–1.80. That is consistent with roughly 2–5° of effective tilt **if** $\alpha\approx1$. **[HYPOTHESIS B-H1]** The inflation comes mainly from orientation error of $U_{\rm box}$ rather than from latent scaling $\alpha\neq1$ or non-orthogonality of $M'$. Exp-B separates these by measuring the principal angles between $U_{\rm box}$ and the true face normals, and the singular values of $M'$.

### B.3 Which quantity does the box fit actually estimate?

With a tilted frame, the scalar box $\{z:l\le zU\le u\}$ is **misspecified**. No choice of $(l,u)$ reproduces the true clipping set. There are two natural reference quantities for face $k$:
- the **support value** $h_k=b\|M'u_k\|_1$, the farthest reachable extent, which is what an expansion test must compare against;
- the **facet offset** $f_k\approx b\,(M'u_k)_{j(k)}=\alpha b\cos\phi_k$, the projected distance of the nearest true facet, which is what governs typical clipping events.

**[VERIFIED-MATH]** $f_k\le\alpha b\le h_k$. Most clipping contacts occur near facet centres, not corners, so the post-clip MSE fit (step 3) is pulled toward $f_k$. **[HYPOTHESIS B-H2]** The fitted bound lies between $f_k$ and $h_k$, typically near $f_k$, which gives an "inward bias" relative to $h_k$ of about $\alpha b(\|Ru_k\|_1-\cos\phi_k)$. For 2° to 5° this is 0.10–0.24. **[EXP-SUPPORTED, diagnostic replay]** Observed mean inward bias was 0.070 and the maximum was 0.263 across 87 verified sides. This is the same order of magnitude, but it is not a proof.

**Consequence for the audit's own reference.** The forensic audit measured bias against $h_k$. Under misspecification, the "bias" partly reflects that the estimand is not well defined, not only that the estimator is poor. Exp-B therefore reports bias against **both** $h_k$ and $f_k$.

### B.4 Five candidate causes and how Exp-B separates them

| # | Cause | Mechanism | Discriminating manipulation |
| :-: | :--- | :--- | :--- |
| 1 | Estimator bias | Percentile initialization, 180-step Adam, IRLS attenuation | Oracle $U$ and oracle interior drift; vary step counts |
| 2 | Insufficient exploration | Passive restarts in $[-1.2,1.2]^4$ rarely reach corners | Corner-seeking policy vs passive; $N_{\rm src}\in\{150,350,1000,3000\}$ |
| 3 | Geometric misspecification | Scalar box on a tilted frame (B.3) | Oracle-aligned $U$ (tilt 0) vs injected tilt with an otherwise perfect fit |
| 4 | Orientation error | $L_4$ objective on mixed multi-face impulses; unequal contacts per face | Measure principal angles; compare $L_4$ init vs oracle init |
| 5 | Interaction | Tilt matters only if corners are visited | Full factorial: tilt × exploration × $N_{\rm src}$ |

### B.5 The `z_expand` statistic is inconsistent under bias

`compare_constraints_probabilistic` (`probabilistic_diagnostics.py:803–832`). For a verified lower face:

$$
\sigma_{\rm eff}=\sqrt{\sigma_{\rm proj}^2/\max(n_{\rm lo},1)+\sigma_{\rm bnd}^2+\sigma_{\rm al}^2},\qquad
z_{\rm el}=\frac{l_{\rm src}-\overline{V}_{\{V<l_{\rm src}-2\sigma_{\rm eff}\}}}{\sigma_{\rm eff}}\quad\text{if }\#\{\cdot\}\ge3 .
$$

**[VERIFIED-MATH] Proposition B3.** Suppose the environment is unchanged but the source bound is biased inward by $\Delta=l_{\rm src}-(-h_k)>2\sigma_{\rm eff}^{\infty}$, where $\sigma_{\rm eff}^{\infty}=\sqrt{\sigma_{\rm bnd}^2+\sigma_{\rm al}^2}$. Suppose also that target states visit the gap region $(-h_k,\,l_{\rm src}-2\sigma_{\rm eff})$ with probability $p>0$ per transition. Then, as $N\to\infty$:
1. the number of exceedances is $\sim\operatorname{Bin}(N,p)\to\infty$, so the "≥3" gate is passed with probability $\to1$;
2. $n_{\rm lo}$ grows with N, so $\sigma_{\rm eff}\downarrow\sigma_{\rm eff}^\infty$;
3. $z_{\rm el}\to(\text{mean gap depth})/\sigma_{\rm eff}^\infty$, which is a fixed positive number. If it exceeds $z_{\rm crit}=3.2$, then $P(\text{false alarm})\to1$.

The test is **inconsistent** in the statistical sense: its false-positive rate tends to 1, not to $\alpha$. When `repr_shift=False`, $\sigma_{\rm al}=0$ (`probabilistic_diagnostics.py:396–415`), so $\sigma_{\rm eff}^\infty=\sigma_{\rm bnd}\approx0.006$–$0.01$. A bias of only 0.03–0.05 is then enough.

**[EXP-SUPPORTED, diagnostic replay]** All 10/10 non-`repr_shift` false positives were `z_expand`. Seed 462 face 0 rose 3.48 → 4.02 → 4.62 with N. Seed 466 `C4` stayed at 4.46 with only 3 exceedances. Both fit Proposition B3.

**[VERIFIED-MATH] Remark (scale mismatch).** $\sigma_{\rm eff}$ is the standard error of a *bound estimate*. The numerator is the depth of *individual target points* beyond that bound. Even with no bias, the two are on different scales. Under a Gaussian null where deviations have scale $\sigma_{\rm eff}$, the conditional tail mean is $\mathbb E[X\mid X>2]=\varphi(2)/\bar\Phi(2)=2.373$ standard units. But target deviations here are bounded by geometry, not Gaussian, so the null distribution of $z_{\rm el}$ is not known in closed form. It must be estimated (Exp-B null simulation).

**[PROPOSED-CORRECTION] candidates** (to be compared in Exp-B, none assumed correct):
- (a) **Bias-aware bound uncertainty:** add a geometric term $\sigma_{\rm geo}^2=b^2(\|Ru_k\|_1-\cos\phi_k)^2$-type bounds, propagated from estimated orientation uncertainty. This is derived, not tuned, and that distinguishes it from inflating `src_sigma_bnd`.
- (b) **Support-function source bound:** estimate $h_k$ directly (convex-hull / extreme-value estimate of source support) instead of a facet fit for the purpose of expansion tests.
- (c) **Null-calibrated expansion test:** compare the *count* of exceedances with a binomial/extreme-value null estimated from the source data's own out-of-bound rate under self-prediction, so the FPR stays at α as N grows.

---

## Part C — Probability Calibration

### C.1 What `prob_bnd` is

`_prob_from_z` (`experiments/phase19g_stage_d.py:100–104`) **[VERIFIED-MATH]**:

$$
\texttt{prob\_bnd}=\begin{cases}0.5,&\text{INSUFFICIENT\_EVIDENCE}\\ \sigma\!\big(0.85\,(\max_k z_k-3.2)\big),&\text{otherwise.}\end{cases}
$$

It is defined in the **experiment runner**, not in `models/`. Its slope and centre are constants. It is a monotone transform of a test statistic, so it is a *score*. It becomes a probability only if $P(Y=1\mid\max z)$ happens to equal that logistic curve, which nothing in the derivation ensures.

### C.2 Taxonomy (Phase 19H reporting standard)

| Quantity | Code | Type | Can be called a probability? |
| :--- | :--- | :--- | :--- |
| $\max_k z_k$ (`rho_bnd`) | `compare_constraints_probabilistic` | Test statistic | No |
| `f_compat` | `evaluate_probabilistic_compatibility` | Fraction of actions passing a χ² test | No |
| `per_action_chi2_sf` | same | Nominal p-value under the χ² model | Only as a nominal p-value under model assumptions |
| `prob_bnd` (19G) | `phase19g_stage_d.py` | Fixed logistic score | No, unless independently validated |
| Calibrated $P(Y=1\mid\text{covered},\text{score})$ | (Phase 19H candidate) | Probability | Yes, if fit out-of-sample and validated on held-out data |
| Abstention | `INSUFFICIENT_EVIDENCE` | Decision | Not a probability. It should not be imputed as 0.5. |

### C.3 Why covered calibration worsens with N

**[VERIFIED-MATH] Proposition C1.** Let $F_N^0$ be the null distribution of $\max_kz_k$ for negatives. Under Parts A and B, the denominators of $z$ shrink with N while the errors they should cover do not. So $F_N^0$ shifts to the right as N grows. A fixed map $g(z)=\sigma(0.85(z-3.2))$ cannot track a moving null. The calibration error $\mathbb E\big|g(Z)-P(Y=1\mid Z)\big|$ is minimized for at most one N.

**[EXP-SUPPORTED, diagnostic replay]** At N=120, the covered bins [0.2, 0.4] and [0.4, 0.6] had empirical positive rates 0/6 and 2/11 against mean scores 0.34 and 0.49. Negatives moved into the middle of the score range.

**[VERIFIED-MATH] Proposition C2 (selection effect).** Covered ECE is computed on a subset that the abstention policy selects, and the subset changes with N (covered n = 110 → 113 → 118). Its class mix changes too. Covered ECE at different N therefore compares different populations. It is not a pure measure of score quality.

**[VERIFIED-MATH from raw JSON] Proposition C3 (imputed 0.5).** Among abstained trials, the positive rate is 10/50 = 0.200 at N=40, 7/47 = 0.149 at N=80, and 2/42 = 0.048 at N=120. Imputing 0.5 for every abstention adds a gap of about $0.5-$rate on that mass. Taken alone, that contributes roughly $(50/160)(0.30)=0.094$ at N=40 and $(42/160)(0.452)=0.119$ at N=120 to all-trial calibration error. This is consistent with all-trial ECE rising from 0.103 to 0.186. It is an artifact of the imputation, not of the boundary score.

**[VERIFIED-MATH] Remark (ECE estimator noise).** With 110 covered trials and only 3–6 trials in the middle bins, 5-bin ECE has large sampling variance and an upward bias. The headline 0.0176 was reported without a CI. Exp-C reports bootstrap CIs and a debiased ECE. **[HYPOTHESIS C-H1]** The N=40 value is partly favourable sampling.

### C.4 Proper evaluation

Brier score decomposes (Murphy) as $\text{BS}=\text{REL}-\text{RES}+\text{UNC}$. Exp-C reports all three. A score can have low Brier and still be miscalibrated if resolution is high. Candidate calibrated outputs **[PROPOSED-CORRECTION]**:
- (i) Platt / beta / isotonic calibration of `max_z` **per N or with N as a covariate**, fit only on exploratory seeds;
- (ii) a likelihood-ratio posterior $P(Y=1\mid z)\propto\pi_1 f_1(z)/(\pi_1f_1(z)+\pi_0f_0(z))$, with $f_0,f_1$ estimated on exploratory data. This makes the dependence on the prior $\pi_1$ explicit, and that prior differs between the benchmark mix and deployment;
- (iii) split-conformal p-values for "boundary unchanged", which give finite-sample FPR control without a probability claim.

Any calibrator is valid only for the distribution it was fit on. Calibration under shift (`U1–U3`) is tested separately and reported as such.

---

## Part D — Abstention Policy and Transfer Utility

### D.1 The `C5` abstentions (seeds 454, 466)

`evaluate_probabilistic_compatibility` (`probabilistic_diagnostics.py:633–657`) **[VERIFIED-MATH]**:
- residual $r_i=z_{i+1}-(z_i+\psi_i^\top\Theta_{a_i})$ uses the **unclipped** linear prediction;
- per action, the statistic is the **35th percentile** of $D_i^2/K$;
- an action is compatible iff that statistic is $\le\chi^2_{0.999,K}/K=18.47/4=4.617$.

**Proposition D1.** Let $p_a$ be the fraction of action-$a$ transitions whose residual is dominated by clipping. If $p_a>0.65$, the 35th percentile is a clipped residual and can exceed 4.617 even though the action's interior dynamics are unchanged. A pure boundary tightening can therefore be classified as dynamics incompatibility. That is exactly the confusion the compatibility gate is meant to prevent. **[VERIFIED-MATH]**

**[EXP-SUPPORTED, diagnostic replay]** On seeds 454 and 466 (`C5`, N=40), actions 1, 2 and 4 had statistics 5.38 / 9.42 / 6.61 and 8.13 / 9.90 / 5.18, so `f_compat` = 0.25 and the decision fell back to RECONSTRUCT. Seed 454 lost 100.07 utility points relative to Config A. **[HYPOTHESIS D-H1]** On these seeds, $p_a>0.65$ for actions 1, 2 and 4. This is measurable directly in Stage 2. The restart detail in §0 fact 4 may contribute.

**[VERIFIED-MATH] Design tension.** The ECM E-step already estimates per-transition boundary responsibilities (`compute_mixture_responsibilities`, `probabilistic_diagnostics.py:1034–1121`), but the compatibility statistic ignores them. **[PROPOSED-CORRECTION]** A clip-aware or interior-responsibility-weighted compatibility statistic. **Risk:** on non-isomorphic worlds, a weighting by responsibility could relabel genuine mismatch as "boundary" and let C7 pass. The boundary class requires outward residuals at the empirical extreme (`probabilistic_diagnostics.py:1097–1104`), which limits this risk but does not remove it. C7/C7b/U3 harmful transfer is therefore a **hard constraint** in Exp-D.

### D.2 The `C6` false negatives

**[VERIFIED-MATH]** The translation-invariant span test (`probabilistic_diagnostics.py:834–858`) requires **both** source faces on an axis to be verified (≥3 contacts each). **[EXP-SUPPORTED, diagnostic replay]** On all 9 covered `C6` FNs, `max_z_span = 0`. Passive source logs verified both sides on 0 axes (5 seeds) or 1 axis (4 seeds). The one-sided test then compares a 0.45 shift with $\sigma_{\rm pos}\approx0.10$–$0.16$, giving $z\lesssim3$, which is below 3.2.

**[VERIFIED-MATH] Consequence of Part A for C6.** C6 recall rose 0.15 → 0.75 with N because $\sigma_{\rm pos}$ fell as $1/\sqrt N$. If Part A is right and $\sigma_{\rm pos}$ has a floor, then **honest uncertainty will lower C6 recall at large N**. Some of the Phase 19G N-scaling "improvement" would then be an artifact of over-confidence. Phase 19H must report this openly if it happens.

### D.3 Where `boundary_status` affects the decision

In `TransferDecisionEngine.diagnose_and_execute` (`models/transfer_decision.py:421–466`), `bnd_shift` enters (i) the all-clean → PRESERVE shortcut, and (ii) arguments to `_fit_adapted_model`. When `repr_shift`, `dyn_shift` or `rew_shift` is already true, the branch taken is the same whatever `bnd_shift` is, and `C7`/`C7b` are gated by global compatibility. **[EXP-SUPPORTED]** D−A utility was exactly 0.0000 on C2, C3, C4, C7 and C7b. The benchmark can only reward boundary diagnosis on C1, C5 and C6.

### D.4 Decision-theoretic formulation [PROPOSED-CORRECTION, for review]

Choose $D^*=\arg\max_D\sum_y P(y\mid\mathcal D)\,U(D,y)$ over $D\in\{\text{PRESERVE},\text{ADAPT},\text{RECONSTRUCT},\text{REJECT}\}$, with a loss matrix that includes an explicit **harmful-transfer penalty** for accepting transfer when the world is non-isomorphic. This requires a calibrated $P(y\mid\mathcal D)$ (Part C). Until Part C is validated, the expected-utility rule cannot be justified. Evaluation rules (fixed in the registry):
1. every trial counts, with the same denominator for every policy;
2. abstention is scored at the return of the action actually executed (RECONSTRUCT ⇒ scratch-model return), never imputed;
3. harmful transfer is counted separately and reported per condition.

---

## Part E — External Validity

### E.1 What `0/n` supports (H2)

For $x=0$ events in $n$ independent trials **[VERIFIED-MATH]** (exact values computed):

| n | Wilson 95% upper | Clopper–Pearson 95% upper |
| ---: | ---: | ---: |
| 20 | 0.1611 | 0.1684 |
| 30 | 0.1135 | 0.1157 |
| 72 | 0.0507 | **0.0499** |
| 73 | **0.04999** | 0.0493 |
| 75 | 0.0487 | 0.0480 |
| 150 | 0.0250 | 0.0243 |
| 189 | 0.0199 | 0.0193 |
| 381 | 0.0100 | 0.0096 |

For the Wilson upper bound to fall below 0.05 requires $z^2/(n+z^2)<0.05$, so $n>19z^2=72.99$: n ≥ 73 (Clopper–Pearson: n ≥ 72). Phase 19H registers **n = 75** for a small margin. **[VERIFIED-MATH]** `0/20` supports only "FPR is probably below about 16%". It does not support FPR ≤ 0.05.

Caveat: the trials must be independent. Seeds share the simulator family. The bound is valid for *this* environment family only.

### E.2 What the H7 Monte Carlo check tests

`_check_scale_invariance_and_mc` (`phase19g_stage_d.py:342–357`) **[VERIFIED-MATH]** uses:
1. the same known $D_{\rm true}$ for all actions, zero intercepts;
2. `cov_trans = 0`, so no source epistemic uncertainty;
3. $Q=I$, `use_joint_fisher=False`, so no rotation estimation;
4. $Z\sim\mathcal U[-1,1]^4$ i.i.d., so no Markov dependence and no clipping;
5. an MC estimator that is the exact GLS solution under that same model.

Under (1)–(5), $\operatorname{Var}(\hat c)=\mathcal I_c^{-1}$ holds exactly, so the expected ratio is 1. The observed ratios 0.92–0.97 are within Monte Carlo error: the relative SD of a variance estimate from $M=500$ draws is about $\sqrt{2/500}\approx0.063$. The check verifies a matrix inversion under a correctly specified model. **It cannot detect any of the effects in Parts A or B**, because each of them violates at least one of (1)–(5).

**Exp-E stress ladder** (relax one at a time, then all together): + non-zero `cov_trans` and shared $\delta\Theta$ → + source bias → + estimated rotation with joint Fisher → + Markov rollouts with clipping → + learned `U_box` tilt. Report the MC/analytical ratio and nominal 95% coverage at each step.

---

## Summary of Findings by Epistemic Status

| ID | Statement | Status |
| :--- | :--- | :--- |
| A1–A2 | 19G alignment information omits shared-source correlation and scales as $1/N$ | [VERIFIED-MATH] |
| A3 | Sandwich covariance with a coherent per-action source term has an N-independent floor | [VERIFIED-MATH], first-order |
| A-H1/H2 | Variance-component floor matches the model-based floor | [HYPOTHESIS] |
| B1 | `src_sigma_bnd` has no bias or orientation term | [VERIFIED-MATH] |
| B2 | Tilt widens the true extent by $\|Ru\|_1$ | [VERIFIED-MATH] |
| B-H1/H2 | Observed inward bias comes mainly from orientation error and facet-vs-support misspecification | [HYPOTHESIS] |
| B3 | `z_expand` FPR → 1 under any bias larger than about $2\sigma_{\rm eff}^\infty$ | [VERIFIED-MATH] |
| C1–C3 | `prob_bnd` is a fixed score; its null moves with N; 0.5 imputation inflates all-trial ECE | [VERIFIED-MATH] (C3 numbers from raw JSON) |
| D1 | The 35th-percentile gate can call pure boundary tightening "dynamics incompatible" | [VERIFIED-MATH] |
| D-H1 | Seeds 454 and 466 have clipped fraction > 0.65 on actions 1, 2, 4 | [HYPOTHESIS] |
| D2 | Honest σ may lower C6 recall at large N | [VERIFIED-MATH] (conditional on Part A) |
| E1 | n ≥ 73 needed for a 0/n Wilson bound below 0.05 | [VERIFIED-MATH] |
| E2 | H7's MC check is an identity check under a correctly specified model | [VERIFIED-MATH] |
