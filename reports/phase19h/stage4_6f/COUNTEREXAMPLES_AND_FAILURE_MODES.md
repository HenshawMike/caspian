# Project Caspian — Phase 19H Stage 4.6F
## 7. Analytical Counterexamples & Adversarial Failure Modes

**Governance Rule:** Every proposed mathematical guarantee in `Caspian-MinUCD-D` must be attacked with explicit analytical counterexamples *before* any implementation is authorized.

---

## Counterexample 1: Concept Drift Under Constant Stratum & Known Prior (Breaks Stratified Platt)
- **Setup:** Fix $S=0$ (`repr_shift=False`), known $\pi_{\text{tgt}} = 0.50$, and large calibration counts $n_{0,\text{cov}} = n_{1,\text{cov}} = 100$. Suppose calibration positives had boundary expansion $\Delta_{\text{bnd}} = 0.45$, while target positives have $\Delta_{\text{bnd}} = 0.15$ (3× smaller shift magnitude).
- **Result:** All observable gates pass ($n_{y,\text{cov}} \ge 25$, $\operatorname{SE}(\hat\delta_q) < 0.10$, $\hat\beta_0 > 0$), yet $p_{\text{tgt}}(z \mid Y=1, C=1, S=0) \neq p_{\text{cal}}(z \mid Y=1, C=1, S=0)$. Stratified Platt severely under-estimates $P(Y=1 \mid z)$ at moderate $z$ (miscalibration `ECE > 0.15`).
- **Lesson:** **No unsupervised calibrator can detect concept drift on $Y=1$.** Stratified Platt guarantees validity *only* under label shift + stratum shift (A7), never under concept drift.

## Counterexample 2: Null Concept Drift Breaks Mondrian Conformal Fallback
- **Setup:** Target has $Y=0$ (unchanged boundary), $S=0$, $n_{0,\text{cov}} = 50$, but target process noise $\Sigma_{\varepsilon,T} = 2.0\,\Sigma_{\varepsilon,S}$ while source $\Sigma_{\varepsilon,S}$ is plugged into $z$.
- **Result:** Null scores $Z_{\text{tgt}}$ are stochastically larger than calibration nulls $\mathcal{D}_{0,\text{cov},0}$. Within-stratum exchangeability (A9) is violated; Mondrian conformal Type-I error inflates from $\alpha = 0.05$ to $>0.25$.
- **Mitigation:** Stage 2 Safeguard D / epistemic variance ratio catches gross $\Sigma_{\varepsilon,T} \neq \Sigma_{\varepsilon,S}$ upstream, but subtle variance inflation ($1.2\times$) can still slip past Stage 2 and degrade conformal Type-I control.

## Counterexample 3: High-Noise Wall Pileup Defeats Trimmed-Quantile Support
- **Setup:** Target has a very tight physical wall $b_{\max,T} = 0.80$, $N = 60$, and large observation/alignment noise $\sigma_\eta = 0.25$ (so `95%` of states are pinned at $0.80$, producing observed $u_t \sim \mathcal{N}(0.80, 0.25^2)$).
- **Result:** The 97.5% trimmed quantile is $\hat q_{\text{hi}} \approx 0.80 + 1.96(0.25) = 1.29$, which is **well outside** the true wall $0.80$. Even subtracting $2.5\,\sigma_{\text{tot}}$ only brings the threshold to $1.29 - 2.5(0.25) = 0.665$, which still overlaps near-wall points!
- **Mitigation:** In `Caspian-MinUCD-D`, the **alignment-dominance abstention gate** ($\sigma_{\text{align}} > 0.25 (U_k - L_k)/2$) and **low interior-ratio gate** ($n_{\text{int}}/N < 0.25$) fire `ICM_INSUFFICIENT_INTERIOR`, preventing a false nonlinearity call — at the cost of abstaining on high-noise tight-box regimes.

## Counterexample 4: Under-Explored Linear Target Triggers Conservative ICM Abstention
- **Setup:** True target is perfectly linear with wide box $[-1.6, 1.6]$, but the logging policy keeps all $N=80$ states inside $[-0.5, 0.5]$ with $\sigma_{\text{tot}} = 0.08$.
- **Result:** Cross-fitted trimmed support gives $[L_k, U_k] \approx [-0.45, 0.45]$. Subtracting $2.5\sigma_{\text{tot}} = 0.20$ leaves an interior box $[-0.25, 0.25]$, reducing $n_{\text{int}}$ below $20$ and triggering `ICM_INSUFFICIENT_INTERIOR` (forbidding full `TRANSFER`).
- **Lesson:** This is an **irreducible identifiability tradeoff**: if the target never visits outside $[-0.5, 0.5]$, you genuinely *cannot* distinguish a wide linear box $[-1.6, 1.6]$ from a tight wall at $\pm 0.55$ from passive data! Honest abstention is the mathematically correct response, NOT a bug — though it reduces recall of `TRANSFER` under narrow exploration policies.

## Counterexample 5: Localized Boundary-Adjacent Nonlinearity Invisible to Safe Interior
- **Setup:** Target dynamics are linear on $[-1.0, 1.0]$ and strongly nonlinear ($+0.5\,(|s| - 1.0)_+^2$) only on $1.0 < |s| < 1.5$.
- **Result:** Any transition with $|u_{\text{unc}}| > 1.0$ may be excluded from $\mathcal{I}_{\text{safe}}$, rendering DWB-ICM blind to the nonlinearity.
- **Mitigation:** Stage 2 Safeguard D (full-support clip-aware compatibility) and Stage 3 paired PRESS loss-difference operate over the *entire* target dataset (not just $\mathcal{I}_{\text{safe}}$), catching large near-wall nonlinearities through increased source prediction MSE.

## Counterexample 6: Small-Stratum Skewness in Stage 3 Paired HAC ($n_a = 4$)
- **Setup:** $N = 40$, $A = 5$, unbalanced action counts with $n_a = 4$ for one action, and one high-leverage outlier transition makes $d_i = \|e_{\text{src},i}\|^2 - \|\hat e_{\text{PRESS},i}\|^2$ strongly right-skewed.
- **Result:** With $df = 3$, the one-sided $t$-test with Bartlett lag-1 HAC has low power and skewed null distribution; a single shifted action with $n_a = 4$ can have $p_{\text{worse,Holm}} \ge 0.05$ even when $\bar d_a > 0$.
- **Mitigation:** The directional mean guard $\bar d_a \le \delta_{\text{tol}}$ caps the maximum unflagged MSE degradation per action, and Stage 2 blocks gross multi-action shifts.

## Counterexample 7: Large Alignment Rotation Error $\delta Q$ Leaks Into Mean-Centered ICM
- **Setup:** `repr_shift = True`, $N = 40$, weakly distinct singular values of $A_S$ causing rotation error $\|\delta Q\|_F = 0.12$.
- **Result:** Residual $r_i$ contains $\Delta A \cdot Z_i$ with $\|\Delta A\| \approx 0.10$, which is not removed by mean-centering, inflating $T_n$ under $H_0^{\text{comp}}$.
- **Mitigation:** The nuisance-dominance gate $\operatorname{tr}(\Sigma_{\text{align,lin}})/\operatorname{tr}(\Sigma_\varepsilon) > \tau_{\text{nuis}}$ forces `ICM_NUISANCE_DOMINATED` abstention rather than emitting a false nonlinearity rejection or unsafe `TRANSFER`.
