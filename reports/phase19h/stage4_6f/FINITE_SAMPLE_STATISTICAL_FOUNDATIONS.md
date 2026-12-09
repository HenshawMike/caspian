# Project Caspian — Phase 19H Stage 4.6F
## 4. Finite-Sample Statistical Foundations

**Objective:** Establish exact finite-sample vs. asymptotic validity boundaries for every statistical component in `Caspian-MinUCD-D` at Project Caspian's operating budgets ($N \in [15, 120]$, $K = 4$, $A = 5$).

---

## 1. Exact Algebraic Identities vs. Asymptotic Approximations

| Component | Exact Finite-Sample Algebraic Property | Statistical Validity Regime | Known Finite-Sample Distortion |
| :--- | :--- | :--- | :--- |
| **Shared Pooled Ridge-PRESS** (`p = K + A = 9`) | Exact LOO identity $\hat e_{i,\text{PRESS}} = \frac{\hat e_i}{1 - h_{ii}}$ for $\Lambda = \operatorname{diag}(\lambda_s I_K, \epsilon_I I_A)$ (verified `3.25e-15` in Stage 4.6D). | Exact algebra for all $N > p$, `rank == p`, `max(h_ii) < 0.90`. | Slight ridge shrinkage bias on slope $A_T$ ($\lambda_s = 10^{-2}$); zero shrinkage on action intercepts ($\epsilon_I = 10^{-8}$). |
| **Paired Loss-Difference HAC** ($d_i = \|e_{\text{src},i}\|^2 - \|\hat e_{\text{PRESS},i}\|^2$) | Exact pairing removes common innovation variance $\varepsilon_i$. | **Asymptotic** ($n_a \to \infty$); Bartlett lag-1 HAC with $t_{n_a-1}$ reference. | At $n_a \in [5, 10]$ ($N=40, A=5$), `g1` has high variance and $d_i$ is right-skewed (difference of squared norms). Clamping $\hat V_{\text{HAC}} \ge 0.5 g_0$ prevents negative variance but does **not** guarantee exact finite-sample $t$-coverage. |
| **Holm-Bonferroni across $A$ Actions** | Exact FWER control $\le \alpha$ **conditional on valid marginal p-values**. | Exact **only if** individual action p-values are super-uniform under $H_0$. | Inherits any finite-sample size distortion from small-$n_a$ HAC $t$-tests. |
| **Dependent Wild Bootstrap ICM** | Exact finite-sample randomization **only** under symmetric MDS; otherwise **asymptotic** ($n_{\text{int}} \to \infty$). | Asymptotic under weak dependence + mixing + cross-fitted interior. | At $n_{\text{int}} \in [20, 60]$, bandwidth $\ell_n = \lceil n_{\text{int}}^{1/3}\rceil$ and estimated $(\hat Q, \hat c)$ cause $\pm 0.02\text{–}0.04$ finite-sample size uncertainty. |
| **Stratum-Specific Platt Calibration** | Maximum-likelihood logistic fit per stratum $s$. | **Asymptotic** in $n_{y,\text{cov}}(s)$; requires $n_{0,\text{cov}}(s), n_{1,\text{cov}}(s) \ge 25$ and $\operatorname{SE}(\hat\delta_q) \le 0.30$. | Severe small-sample variance and logit-separation risk if $n_{y,\text{cov}}(s) < 25$; Laplace smoothing biases $\hat q_y$ toward $0.5$ at small $n_y$. |
| **Mondrian Conformal Fallback** | Exact finite-sample coverage $P(p_{\text{conf}} \le \alpha \mid Y=0, C=1, S=s) \le \alpha$. | **Exact finite-sample** under within-stratum exchangeability of covered nulls. | Discrete resolution $1/(n_{0,\text{cov}}(s) + 1)$; **breaks** under null concept drift; **cannot** yield posterior probabilities. |

---

## 2. Effective Sample Size & Minimum-Support Laws

At target budget $N$, with $K = 4$ latents, $d = K(K-1)/2 = 6$ rotation parameters, and $A = 5$ actions:
1. **Stage 1 Alignment Identifiability Floor:** Requires $n_{\text{eff}} = \sum_i w_i \ge K + d = 10$, $\operatorname{rank}(I_c) = K$, and (under `repr_shift`) $\operatorname{rank}(I_\omega) = d$. Below this floor, alignment covariance $\Sigma_{\text{align}}$ is singular and the engine **must emit `ABSTAIN`**.
2. **Stage 0/3 Pooled-Fit Floor:** Requires $N \ge K + A + 3 = 12$, $\min_a n_a \ge 3$, $\operatorname{rank}(\Phi) = K + A = 9$, and $\max_i h_{ii} < 0.90$. At $N = 15$ (`F7`), $\mathbb{E}[n_a] = 3$, so by multinomial fluctuations $\min_a n_a < 3$ frequently triggers honest `ABSTAIN`.
3. **Stage 2 ICM Interior Floor:** Raised from `16` to **$n_{\min} = 20$** in `Caspian-MinUCD-D` so the DWB Bartlett kernel ($\ell_n = 3$) has at least $\approx 6\text{–}7$ effectively independent blocks.
4. **Calibration Stratum Floor:** Strictly **$n_{0,\text{cov}}(s) \ge 25$ and $n_{1,\text{cov}}(s) \ge 25$** (covered counts) AND $\operatorname{SE}(\hat\delta_q(s)) \le 0.30$.

---

## 3. Multiplicity Governance Across Stages

`Caspian-MinUCD-D` enforces **two distinct, non-conflated multiplicity budgets**:
- **Tier-1 Safety Filter Family (3 gates: Safeguard D, Epistemic Ratio, DWB-ICM):** Bonferroni $\alpha_{\text{ICM}} = \alpha / 3 \approx 0.0167$ so any single false-rejection gate contributes at most $\alpha/3$ to false-reconstruction rate on compatible worlds.
- **Stage 3 Action-Mask Family ($A = 5$ actions):** Holm-Bonferroni FWER at $\alpha = 0.05$ across the $A$ one-sided paired HAC tests $H_{0,a}: \mathbb{E}[d_a] \le 0$ vs. $H_{1,a}: \mathbb{E}[d_a] > 0$.

**Honest Caveat:** Because Stage 2 (`ICM`, `Safeguard D`) and Stage 3 (`paired action mask`) are evaluated sequentially on the same target log, Stage 3 p-values are **post-screening** (conditional on passing Tier-1). Because passing Tier-1 selects *smaller* source residuals, this conditioning is **conservative** against false `RECONSTRUCT` but slightly anti-conservative for declaring `TRANSFER` on borderline shifts — which is why Stage 3 also enforces the directional mean guard $\bar d_a \le \delta_{\text{tol}}$ and why hard safety is guarded upstream in Stages 1–2.
