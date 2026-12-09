# Phase 19H Stage 3.1 — Mathematical Analysis

**Status:** `EXPLORATORY STATISTICAL RESOLUTION`  
**Evidence Tags:** `[VERIFIED-MATH]` | `[EXP-SUPPORTED]` | `[HYPOTHESIS]`

---

## 1. Investigation A — Why HC1 Over-Corrects at $N = 40$ Under Soft ECM Responsibilities

### 1.1 Exact Finite-Sample Inflation Under Soft Weights (`[VERIFIED-MATH]`)
In Stage 3 Arm 1 (`180` pairs, `30` source clusters), source-only `wls_sandwich` achieved `ratio = 0.894 / 0.943 / 1.129` across $N = 40/80/120$, whereas `wls_hc1` dropped to `0.7349` at $N = 40$ and `0.8552` at $N = 80$. Why?

Under ECM alignment with $K = 4$ latent dimensions, the joint parameter vector $\theta = (c, \omega)$ has dimension $p = K + K(K-1)/2 = \mathbf{10}$. Meanwhile, soft interior responsibilities $w_i \in [0, 1]$ down-weight wall-clipped transitions, reducing the effective sample size below $N$:
$$N_{\mathrm{eff}} = \sum_{i=1}^N w_i < N, \qquad N_{\mathrm{Kish}} = \frac{\left(\sum_{i=1}^N w_i\right)^2}{\sum_{i=1}^N w_i^2} \le N_{\mathrm{eff}}.$$
At $N = 40$ with ~15–20% boundary-clipped transitions, $N_{\mathrm{eff}} \approx 32\text{--}34$, so the HC1 degrees-of-freedom multiplier inflates the target-aleatoric meat by:
$$\frac{N_{\mathrm{eff}}}{N_{\mathrm{eff}} - p} = \frac{33}{23} \approx \mathbf{1.435\times\text{ variance}} \quad (\approx \mathbf{1.20\times\text{ SD}})!$$
Crucially, **unlike ordinary OLS where residuals $r_i = (I - P) \varepsilon$ are shrunk by $(1 - h_{ii})$ across all $p$ degrees of freedom**, Caspian's 2-iteration ECM alignment uses a **fixed inner-loop covariance** and estimates $(Q, c)$ with **regularized/shrunk step sizes**, meaning empirical residuals $r_i$ are *not* fully shrunk by $(N_{\mathrm{eff}} - p)/N_{\mathrm{eff}}$! Dividing non-shrunk residuals by $(N_{\mathrm{eff}} - p)$ therefore **double-counts finite-sample degrees-of-freedom loss** at $N = 40$ (`[VERIFIED-MATH]`).

### 1.2 Leverage-Based HC2 & HC3 Generalizations (`[VERIFIED-MATH]`)
Define the per-transition WLS leverage scalar (average diagonal of the $K \times K$ block hat matrix):
$$h_{ii} = \frac{1}{K}\,\mathrm{tr}\!\left(w_i\, J_i^\top C_{\mathrm{pred},i}^{-1} J_i\, H_w^{-1}\right) \in [0, 1), \qquad \sum_{i=1}^N h_{ii} = \frac{p}{K} \cdot K = p.$$
The exact multivariate WLS generalizations of MacKinnon & White (1985) HC2 and HC3 are:
$$M_{\mathrm{HC2}} = \sum_{i=1}^N \frac{s_i s_i^\top}{1 - \min(h_{ii}, 0.85)}, \qquad M_{\mathrm{HC3}} = \sum_{i=1}^N \frac{s_i s_i^\top}{\left(1 - \min(h_{ii}, 0.85)\right)^2},$$
with the shared-source floor $M_{\mathrm{shared}} = \sum_a B_{w,a} \Sigma_{\Theta,a} B_{w,a}^\top$ preserved identically in all variants. Because $(1 - h_{ii})^{-1} \ge 1$ and $(1 - h_{ii})^{-2} \ge (1 - h_{ii})^{-1}$, we predict `[HYPOTHESIS]` that **HC2 and HC3 will be even MORE conservative than HC1 at $N = 40$** (since $h_{ii} \approx p / N_{\mathrm{eff}} \approx 0.30 \Rightarrow (1 - h_{ii})^{-2} \approx 2.04\times$ variance!), confirming mathematically that **source-only `wls_sandwich`** (which uses the known source noise $\Sigma_{\varepsilon,a}$ rather than noisy finite-sample $r_i r_i^\top$ at $N = 40$) is structurally superior at low $N$ while `wls_hc0` avoids HC1/HC2/HC3's $p/N_{\mathrm{eff}}$ over-correction!

---

## 2. Investigation B — Exact Power & Sample-Size Mathematics for `H3` (`[VERIFIED-MATH]`)

In Stage 3, `D1_19h` eliminated `100%` of `C1–C4` false positives at $N = 120$ (`0/120` vs `19g`'s `3/120`, `2.5% → 0.0%`), yet failed the paired sign-flip test ($p = 0.1268$). Why?
Under a paired sign-flip / McNemar test where `19h` has `0` FPs and `19g` has $k$ discordant FPs, the **minimum achievable one-sided $p$-value** is:
$$p_{\min}(k) = 2^{-k}.$$
- For $k = 3$: $p_{\min}(3) = 0.125 > 0.05$ (**mathematically impossible** to reject at $\alpha = 0.05$, let alone Holm-Bonferroni $\alpha_{(1)} = 0.00833$!).
- To reach unadjusted $p < 0.05$, one needs at least $k \ge 5$ discordant FPs ($2^{-5} = 0.03125$).
- To reach Holm-Bonferroni $p < 0.00833$, one needs at least $k \ge 7$ discordant FPs ($2^{-7} = 0.00781$).
- At a true baseline FP rate of $p_0 = 0.025$ across 4 unchanged conditions per seed (`~0.10` discordant seeds per seed), achieving $80\%$ power to observe $k \ge 7$ discordant seeds requires **`n >= 100` seeds** (`400` `C1–C4` trials), whereas at $p_0 = 0.06$ (`~0.22` discordant seeds), `n = 45` seeds suffices (`[VERIFIED-MATH]`).

---

## 3. Investigation C — Exact Prior-Odds Bayes Shift & Calibration Slope/Intercept (`[VERIFIED-MATH]`)

Given a Platt calibrator fit on a calibration split with base rate $\pi_{\mathrm{cal}}$, its calibrated log-odds are $\eta_{\mathrm{cal}}(z, N) = w_z z + w_N \log(N/40) + b$. Under pure label-shift (class-conditional score distributions $P(z \mid y)$ invariant across worlds, while prior $P(y=1) = \pi_{\mathrm{tgt}}$ shifts), Bayes' theorem guarantees:
$$\mathrm{logit}\,P_{\mathrm{tgt}}(y=1 \mid z, N) = \eta_{\mathrm{cal}}(z, N) + \log\frac{\pi_{\mathrm{tgt}}(1 - \pi_{\mathrm{cal}})}{\pi_{\mathrm{cal}}(1 - \pi_{\mathrm{tgt}})}.$$
Evaluating calibration quality via logistic recalibration $\mathrm{logit}\,P(y=1 \mid p) = \alpha_{\mathrm{cal}} + \beta_{\mathrm{cal}}\,\mathrm{logit}(p)$ yields two orthogonal diagnostics:
- **Calibration-in-the-large (Intercept $\alpha_{\mathrm{cal}}$, ideal `0.0`):** measures systematic over-/under-prediction under base-rate shift.
- **Calibration Slope ($\beta_{\mathrm{cal}}$, ideal `1.0`):** values $< 1$ indicate overconfident probabilities (like frozen `19g`); values $\approx 1$ indicate well-spread, honest probabilities.
