# Project Caspian — Phase 19H Stage 4.6F
## 2. Target Geometry Identifiability & Conservative Interior Reconstruction

**Empirical Failure Trigger (Stage 4.6E):** `F9` (`CLUSTER_HEAVY_CLIP_105`, `state_bound = 1.05`): `ICM FP = 1/5 = 0.20 > 0.10`.  
**Core Defect Exposed:** `Caspian-MinUCD-C` defined the geometric interior $\mathcal{I}_{\text{geo}}$ exclusively against **source** walls $[z_{\min}^{\text{src}}, z_{\max}^{\text{src}}]$ (`[-1.6, 1.6]`), allowing transitions clipped by tighter **target** walls (`[-1.05, 1.05]`) to contaminate $\mathcal{I}_{\text{geo}}$.

---

## 1. Fundamental Non-Identifiability of Physical Target Boundaries

Consider target latent trajectories in source-aligned box coordinates $u_t = Z_t U_{\text{box}} \in \mathbb{R}^K$:
$$s_{t+1}^{\text{true}} = \operatorname{clip}\!\bigl(A_T s_t^{\text{true}} + b_{T,a_t} + \varepsilon_t,\ b_{\min,T},\ b_{\max,T}\bigr), \qquad u_t = s_t^{\text{true}} + \eta_t$$
where $\varepsilon_t \sim (0, \Sigma_{\varepsilon,T})$ is process noise and $\eta_t$ is combined encoder/PCA + alignment error $(\delta Q, \delta c)$ with coordinatewise scale $\sigma_{\eta,k}$.

### Theorem 1 (Physical Boundary Non-Identifiability from Passive Samples)
From a finite passive dataset $\{(u_t, a_t, u_{t+1})\}_{t=1}^N$, the physical target wall $b_{\max,T,k}$ is **not point-identified** unless the trajectory has positive probability of censoring against $b_{\max,T,k}$. Even when censoring occurs, the empirical extrema $\hat m_k = \min_t u_{t,k}$ and $\hat M_k = \max_t u_{t,k}$ suffer **two opposing finite-sample biases**:
1. **Inward Support-Coverage Bias (Under-Estimation):** When the exploration policy does not reach $b_{\max,T,k}$, $\mathbb{E}[\hat M_k] < b_{\max,T,k}$ by an arbitrary policy-dependent gap $\Delta_{\text{pol}} \ge 0$. Treating $\hat M_k$ as a physical wall creates **false-tightening** and shrinks the certified interior unnecessarily.
2. **Outward Measurement-Noise Bias (Over-Estimation):** When states do pile up at $b_{\max,T,k}$ with measurement/alignment error $\eta_{t,k} \sim \mathcal{N}(0, \sigma_{\eta,k}^2)$, the sample maximum satisfies:
   $$\mathbb{E}\!\left[\max_{t \in \mathcal{B}_k} (b_{\max,T,k} + \eta_{t,k})\right] \approx b_{\max,T,k} + \sigma_{\eta,k}\sqrt{2\log |\mathcal{B}_k|}$$
   Thus $\hat M_k$ **strictly over-estimates** the true physical wall by $O(\sigma_{\eta,k}\sqrt{2\log N})$!

**Corollary:** *Never assume that empirical minimum and maximum observations identify physical boundaries.*

---

## 2. Reformulating the Goal: Safe Unclipped Interior Without Boundary Identification

Crucially, the ICM structural adequacy test does **NOT** need to identify $b_{\min,T}, b_{\max,T}$! It only needs a **strictly $Z_t$-measurable subset $\mathcal{I}_{\text{safe}} \subset \{1, \dots, N\}$** satisfying two properties:
1. **Zero Residual-Selection Bias (Measurability):** $\mathbb{I}(i \in \mathcal{I}_{\text{safe}})$ must be a function of $(Z_t, A_t)$ ONLY — **never** of $Z_{\text{next}}$ or residuals $r_i$ (otherwise Stage 4.6A Defect #2 re-emerges).
2. **High-Probability Unclipped Certification:** For every $i \in \mathcal{I}_{\text{safe}}$, the probability that the true next state $s_{i+1}^{\text{true}}$ hits ANY physical wall (source OR target) is negligible ($\le \epsilon_{\text{clip}} \approx 0.005$):
   $$P\!\bigl(\exists k : (A_T s_i^{\text{true}} + b_{T,a_i} + \varepsilon_i)_k \notin (b_{\min,T,k}, b_{\max,T,k}) \;\big|\; i \in \mathcal{I}_{\text{safe}}\bigr) \le \epsilon_{\text{clip}}$$

---

## 3. Derivation of the Conservative Cross-Fitted Interior Estimator (`Caspian-MinUCD-D`)

### Step 3.1: Noise-Robust Empirical Target Support Envelope (No Min/Max Extremum!)
Because raw $\min/\max$ is inflated outward by measurement noise $\eta_t$, estimate the observed target support using **leave-one-out / $K$-fold cross-fitted order statistics** on $u_{t,k} = (Z_t U_{\text{box}})_k$ (so point $i$ never influences its own mask!):
- For fold $f$ containing point $i$, let $\mathcal{U}_{-f,k} = \{u_{j,k} : j \notin \text{fold}(i)\}$ with size $N_{-f}$.
- Use the **trimmed empirical quantile bounds** $\hat q_{\text{lo},k}^{(-f)} = \operatorname{Quantile}_{\tau}(\mathcal{U}_{-f,k})$ and $\hat q_{\text{hi},k}^{(-f)} = \operatorname{Quantile}_{1-\tau}(\mathcal{U}_{-f,k})$ with $\tau = \max(0.025, 2 / N_{-f})$ (at least the 2nd order statistic, suppressing single-point noise outliers!).

### Step 3.2: Total Uncertainty-Inflated Safety Margin
To guard against BOTH process noise $\sigma_{\text{trans},k}$ AND alignment/measurement error $\sigma_{\text{align},k}, \sigma_{\text{meas},k}$ (including outward bias of $\hat q_{\text{hi},k}^{(-f)}$), define the total predictive wall margin for transition $i$:
$$\sigma_{\text{tot},i,k} = \sqrt{\sigma_{\text{trans},a_i,k}^2 + \sigma_{\text{align},k}^2 + \sigma_{\text{meas},k}^2}$$
where $\sigma_{\text{align},k}$ is taken directly from Stage 1's `wls_sandwich` diagonal `sigma_pos_box_diag`, and $\sigma_{\text{meas},k}$ is estimated conservatively from the target noise floor $\hat\Sigma_{\varepsilon,T}$ (upper-bounded by $\sqrt{\operatorname{diag}(U_{\text{box}}^\top \hat\Sigma_{\varepsilon,T} U_{\text{box}})}$).

### Step 3.3: Intersected Conservative Interior Box
Intersect the source physical box with the cross-fitted target support box:
$$L_{i,k} = \max\!\bigl(z_{\min,k}^{\text{src}},\ \hat q_{\text{lo},k}^{(-f(i))}\bigr), \qquad U_{i,k} = \min\!\bigl(z_{\max,k}^{\text{src}},\ \hat q_{\text{hi},k}^{(-f(i))}\bigr)$$
Then transition $i$ is admitted to the **certified geometric interior** $\mathcal{I}_{\text{safe}}$ iff its predicted unconstrained next state $u_{\text{unc},i} = Z_{\text{unc},i} U_{\text{box}}$ clears every face by at least $\gamma_{\text{wall}} = 2.5$ total standard deviations:
$$i \in \mathcal{I}_{\text{safe}} \iff \min_{k \in \{1,\dots,K\}} \frac{\min(u_{\text{unc},i,k} - L_{i,k},\ U_{i,k} - u_{\text{unc},i,k})}{\sigma_{\text{tot},i,k}} > \gamma_{\text{wall}}$$

### Why This Solves `F9` (`state_bound = 1.05`) Without Assuming Physical Wall Identification
- In `F9`, all $u_{t,k}$ lie in $[-1.05, 1.05] + \eta_t$, so $\hat q_{\text{hi},k}^{(-f)} \lesssim 1.05$ (trimmed quantile rejects noise spikes above $1.05$).
- Subtracting $2.5\,\sigma_{\text{tot},i,k}$ places the certified interior strictly inside $\approx [-0.85, +0.85]$, **completely excluding all transitions that clip at $\pm 1.05$!**
- Crucially, if the tight wall reduces $|\mathcal{I}_{\text{safe}}|$ below `min_interior_n`, the test **honestly abstains (`ICM_INSUFFICIENT_INTERIOR`)** rather than emitting a false nonlinearity alarm!

---

## 4. Mandatory Conditions Requiring ICM Abstention (`ICM_INSUFFICIENT_INTERIOR`)

The ICM structural test **MUST ABSTAIN** (never run on a contaminated or degenerate subset) whenever ANY of the following holds:
1. **Insufficient Certified Interior Size:** $n_{\text{int}} = |\mathcal{I}_{\text{safe}}| < n_{\min}$ (recommended $n_{\min} = 20$ for $K=4$, up from `16` to stabilize kernel bandwidth and dependent wild bootstrap).
2. **Collapsed Interior Span:** In any coordinate $k$, the certified interior span $\max_{i \in \mathcal{I}_{\text{safe}}} u_{i,k} - \min_{i \in \mathcal{I}_{\text{safe}}} u_{i,k} < 3\,\sigma_{\text{tot},k}$ (no leverage to detect curvature; kernel matrix degenerates).
3. **Heavy Target-Support Compression Indicator:** If the ratio of certified interior to total sample $n_{\text{int}} / N < 0.25$ AND the observed $Z_t$ coordinate interquartile-to-range ratio indicates heavy boundary pileup (kurtosis/tail compression), treat the regime as **boundary-dominated** and abstain from interior nonlinearity claims.
4. **Alignment Uncertainty Dominates Box Half-Width:** If $\max_k \sigma_{\text{align},k} > 0.25\,(U_k - L_k) / 2$, geometric classification itself is uncertain (`GEOMETRY_UNIDENTIFIABLE`), forcing ICM abstention and Stage 1/2 abstention.

---

## 5. Honest Remaining Limitations (No Over-Claiming)
- **Unexplored Wide Box:** If the target policy explores only a tiny sub-region $[-0.4, 0.4]$ of a wide linear box $[-1.6, 1.6]$, the trimmed empirical support will shrink $[L_k, U_k]$ to $[-0.4, 0.4]$ and may trigger `ICM_INSUFFICIENT_INTERIOR` — an **honest** abstention because nonlinearity outside $[-0.4, 0.4]$ is genuinely unidentifiable from the data!
- **Asymmetric One-Sided Shift:** If target dynamics are shifted strongly toward $+1.05$, $\hat q_{\text{hi}}$ tracks $+1.05$ while $\hat q_{\text{lo}}$ tracks the lowest visited state; both sides remain conservative.
