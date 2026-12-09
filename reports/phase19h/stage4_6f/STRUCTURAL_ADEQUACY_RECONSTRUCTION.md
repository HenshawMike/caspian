# Project Caspian — Phase 19H Stage 4.6F
## 3. Structural Adequacy (Projected ICM) Reconstruction

**Objective:** Re-examine the geometric-interior Bierens Integrated Conditional Moment (ICM) test from first principles under quadratic, cubic, and bilinear nonlinearities, heteroscedasticity, temporal dependence, estimated nuisance parameters, estimated geometric masks, boundary clipping, and small effective sample sizes.

---

## 1. The Exact Null Hypothesis & The Nuisance-Parameter / Cubic-Power Tradeoff

Let $r_i(\hat\theta) = L_{a_i}^{-1}\bigl(Z_{\text{next},i} - Z_{t,i} - \Psi_i \hat\theta_{a_i}\bigr)$ be the whitened transition residual on the certified geometric interior $i \in \mathcal{I}_{\text{safe}}$ ($n_{\text{int}} = |\mathcal{I}_{\text{safe}}|$), and let the RBF kernel U-statistic be:
$$T_n = \frac{1}{n_{\text{int}}(n_{\text{int}} - 1)} \sum_{\substack{i,j \in \mathcal{I}_{\text{safe}} \\ i \neq j}} K_\gamma(Z_i, Z_j)\,\langle \tilde r_i, \tilde r_j \rangle, \qquad K_\gamma(z, z') = \exp\!\left(-\frac{\|z - z'\|^2}{2\gamma^2}\right)$$

### Theorem 2 (Exact Decomposition of Mean-Centered vs. Linear-Projected ICM)
Consider the two choices for $\tilde r_i$:
1. **Mean-Centered Source-Aligned Residuals** ($\tilde r_i = r_i(\hat\theta_{\text{src,aligned}}) - \bar r_{\text{int}}$, used in `Caspian-MinUCD-C`):
   - **Null Hypothesis Tested ($H_0^{\text{comp}}$):** The *source-aligned linear model* has zero conditional mean residual on $\mathcal{I}_{\text{safe}}$ (up to a constant offset).
   - **Power on Quadratic, Cubic, Bilinear:** Retains **`100%`** of quadratic ($s^2$), cubic ($s^3$), and bilinear ($s_0 s_1$) signal energy (validated empirically in Stage 4.6E `F4`: `10/10` on all three with `0/40` FP on `C1–C4`).
   - **Vulnerability to Estimated Nuisance Parameters $(\hat Q, \hat c)$:** Estimation error $\delta Q = \hat Q - Q^*$ induces a linear residual $\Delta A \cdot Z_t$. Because $Z_t$ is NOT projected out, $\|\Delta A\|_F = O_p(N^{-1/2})$ adds a positive $O_p(N^{-1})$ bias to $T_n$, inflating Type-I error when alignment rotation uncertainty $\sigma_{\omega}$ is large!
2. **Linear-Projected Target Residuals** ($\tilde r_i = (I - P_{[1, Z_{\text{int}}]}) r_i$):
   - **Null Hypothesis Tested ($H_0^{\text{nl}}$):** *Some* linear model fits target dynamics on $\mathcal{I}_{\text{safe}}$.
   - **Vulnerability on Odd/Cubic Nonlinearities:** On any symmetric interval $[-L, L]$, the orthogonal projection of $s^3$ onto $\operatorname{span}\{1, s\}$ removes:
     $$\frac{\langle s^3, s\rangle^2}{\|s^3\|^2 \|s\|^2} = \frac{(2L^5/5)^2}{(2L^7/7)(2L^3/3)} = \frac{21}{25} = 84\%$$
     of the cubic signal variance! At small state excursions ($L \lesssim 1.0$), the remaining `16%` falls below the noise floor $\sigma_\varepsilon$, causing severe power loss (observed in Stage 4.6D unit-test debugging: `p = 0.92` on `0.25 s^3`).

### First-Principles Resolution for `Caspian-MinUCD-D`
Do **NOT** conflate pure nonlinearity testing with source-alignment adequacy! In `Caspian-MinUCD-D`:
- **Keep Mean-Centered Source-Aligned Residuals** for `ICM` (preserving full power on quadratic, cubic, and bilinear alternatives), **AND**
- **Explicitly state its true composite null $H_0^{\text{comp}}$** ("source-aligned linear dynamics hold on $\mathcal{I}_{\text{safe}}$"), **AND**
- **Gate ICM on Alignment-Rotation Precision:** Require that alignment-induced linear residual energy on $\mathcal{I}_{\text{safe}}$ is small relative to noise ($\operatorname{tr}(\Sigma_{\text{align,lin}}) / \operatorname{tr}(\Sigma_{\varepsilon}) \le \tau_{\text{nuis}}$); otherwise either inflate the bootstrap variance or abstain (`ICM_NUISANCE_DOMINATED`). Never pretend mean-centered ICM is invariant to large $\delta Q$!

---

## 2. Heteroscedasticity & Temporal Dependence Analysis

### Case A: Correctly Specified Markov Dynamics (No Observation Noise)
If $s_{t+1} = A s_t + B a_t + \varepsilon_t$ with $\mathbb{E}[\varepsilon_t \mid \mathcal{F}_t] = 0$ and arbitrary state-dependent heteroscedasticity $\operatorname{Var}(\varepsilon_t \mid s_t, a_t) = \Sigma(s_t, a_t)$:
- Even though $s_t$ is a strongly autocorrelated AR(1) process, the innovations $\varepsilon_t$ form a **martingale difference sequence (MDS)**: $\mathbb{E}[\varepsilon_t \varepsilon_{t'}^\top \mid s_t, s_{t'}] = 0$ for all $t \neq t'$.
- Under the MDS property, the standard Rademacher wild bootstrap ($\xi_t \stackrel{\text{i.i.d.}}{\sim} \{-1, +1\}$) is **asymptotically valid under arbitrary heteroscedasticity**.

### Case B: Observation / Measurement Noise or Unobserved Autocorrelation (MDS Fails!)
When telemetry carries measurement noise $X_t = s_t M + \eta_t$, the encoded latent state $Z_t = s_t^{\text{true}} + \tilde\eta_t$ produces transition residuals:
$$r_t = \varepsilon_t + \tilde\eta_{t+1} - A\tilde\eta_t$$
which is an **MA(1) process** with non-zero lag-1 autocorrelation $\operatorname{Cov}(r_t, r_{t+1}) = -\operatorname{Cov}(\tilde\eta_{t+1}, A\tilde\eta_{t+1}) \neq 0$!
- **Under MA(1) / temporal dependence, i.i.d. Rademacher wild bootstrap is INVALID** because multiplying $r_t$ and $r_{t+1}$ by independent signs $\xi_t, \xi_{t+1}$ destroys their true lag-1 covariance!

### Required Bootstrap Procedure (`Caspian-MinUCD-D`): Dependent Wild Bootstrap (DWB)
Replace i.i.d. Rademacher multipliers with **Shao (2010) Dependent Wild Bootstrap (DWB)** multipliers $\boldsymbol{\xi}^{(b)} = (\xi_1^{(b)}, \dots, \xi_{n_{\text{int}}}^{(b)})^\top$ generated with temporal correlation kernel $W_{ij} = \max\!\bigl(0, 1 - \frac{|t_i - t_j|}{\ell_n}\bigr)$ using the **original time indices $t_i$** of the interior points (NOT compressed indices `1..n_int`!):
1. Form the $n_{\text{int}} \times n_{\text{int}}$ PSD Bartlett correlation matrix $W$ with bandwidth $\ell_n = \max(2, \lceil n_{\text{int}}^{1/3} \rceil)$ (so $\ell_n = 3$–$4$ for $n_{\text{int}} \in [20, 60]$).
2. Draw $\boldsymbol{\xi}^{(b)} = L_W \mathbf{g}^{(b)}$ where $W = L_W L_W^\top$ and $\mathbf{g}^{(b)} \sim \mathcal{N}(0, I_{n_{\text{int}}})$ (Gaussian DWB, matching moments $\mathbb{E}[\xi_i] = 0$, $\mathbb{E}[\xi_i^2] = 1$, $\mathbb{E}[\xi_i \xi_j] = W_{ij}$).
3. Compute $R^{(b)} = \operatorname{diag}(\boldsymbol{\xi}^{(b)}) \tilde R$, re-center $R_\perp^{(b)} = R^{(b)} - \bar R^{(b)}$, and evaluate $T_n^{(b)} = \frac{1}{n_{\text{int}}(n_{\text{int}}-1)} \operatorname{tr}(K_\gamma R_\perp^{(b)} R_\perp^{(b)\top})$.
4. Compute $p_{\text{ICM}} = \frac{1 + \sum_{b=1}^B \mathbb{I}(T_n^{(b)} \ge T_n)}{1 + B}$.

**Key Property:** When residuals are MDS (zero lag-1 correlation), DWB remains consistent; when residuals are MA(1) or weakly dependent due to measurement noise, DWB preserves the lag-1..$\ell_n$ covariance structure!

---

## 3. Asymptotic Validity vs. Finite-Sample Reality (Explicit Separation)

| Property | Asymptotic Regime ($n_{\text{int}} \to \infty$, $\ell_n \to \infty$, $\ell_n/n_{\text{int}} \to 0$) | Finite-Sample Regime ($n_{\text{int}} \in [20, 60]$, Project Caspian Target Budgets) |
| :--- | :--- | :--- |
| **Null Distribution** | $n_{\text{int}} T_n \xrightarrow{d} \sum_{m=1}^\infty \lambda_m (\chi_{1,m}^2 - 1)$ (degenerate U-statistic); DWB is consistent. | **NOT exact finite-sample valid.** Skewed finite-sample U-statistic tail + bandwidth $\ell_n$ sensitivity can cause $\pm 0.02\text{–}0.04$ size distortion. |
| **Estimated Geometric Mask $\hat{\mathcal{I}}_{\text{safe}}$** | Converges to fixed deterministic interior; negligible effect. | Cross-fitted support bounds eliminate in-sample selection bias, but random $n_{\text{int}}$ adds variance; requires $n_{\text{int}} \ge 20$. |
| **Estimated Nuisance $(\hat Q, \hat c)$** | $O_p(N^{-1/2})$ estimation error; vanishes if $N_{\text{align}} \gg n_{\text{int}}$ or projected. | At $N = 40\text{–}80$, alignment rotation error $\delta Q$ can leak into mean-centered $T_n$; must be gated by $\tau_{\text{nuis}}$. |
| **Epistemic Claim Permitted** | Asymptotically valid test of $H_0^{\text{comp}}$ under mixing + bounded moments. | **Asymptotically motivated finite-sample safety diagnostic** (must be empirically audited for Type-I error; never claimed as exact finite-sample FWER). |
