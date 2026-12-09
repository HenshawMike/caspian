# Project Caspian — Phase 19H Stage 4.6: Structural Adequacy Research
## Principled Comparison of Nonlinear, Structural & Causal Misspecification Tests

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6_STRUCTURAL_ADEQUACY_RESEARCH.md`  
**Core Principle:** Do **not** pick a quadratic residual test merely because Stage 4 failed on `+0.12 * s^2`. Compare omnibus and structured alternatives rigorously across null/alt hypotheses, power, sample complexity, compute, and failure modes.

---

## 1. Why Scale-Only Gating (`max_epistemic_ratio = 2.5`) Is Fundamentally Inadequate

A scalar variance-ratio test compares $\hat V_{\text{emp}} / \hat V_{\text{model}} > 2.5$. It measures only the **0th-order energy** of residuals, discarding all **functional dependence** between residuals $\tilde r_i$ and states $(z_i, a_i)$. Consequently:
- It detects **gross structural non-isomorphism** (`C7/C7b/U3`, `100%` rejection) where residual energy exceeds `2.5×` model variance.
- It is **blind** to smooth nonlinear drift (`+0.12 * s^2`: `14%` detection), oscillatory/sinusoidal drift, cross-axis bilinear coupling ($z_0 z_1$), or localized state-dependent regime changes whose average energy is `< 2.5×` noise.

---

## 2. Rigorous Comparison of Five Structural Adequacy Test Families (`[VERIFIED-MATH]`)

| Candidate Test | Null $H_0$ & Alternative $H_1$ | False-Positive Control | Statistical Power Profile | Sample Complexity ($K=4$) | Compute Cost ($N=80$) | Critical Failure Conditions |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **1. Scale-Only Epistemic Ratio** *(current)* | $H_0: \text{tr}(\Sigma_{\text{emp}}) \le \text{tr}(\Sigma_{\text{mod}})$<br>$H_1: \text{ratio} > 2.5$ | Very low FP (`0%` on `C1–C4`) | High on gross `C7`; **near-zero (`14%`) on smooth nonlinearity** | $N \ge 20$ | $O(NK^2)$ (`<0.05 ms`) | Blind to any smooth bias with $\|\delta\|^2 < 1.5\sigma^2$. |
| **2. Gauge-Invariant Pre-EM Action-Contrast Gram Test ($T_{\text{inv}}$)** | $H_0: G_T = G_S$ ($\forall Q \in O(K)$)<br>$H_1: G_T \ne G_S$ | Exact via bootstrap/analytic SE | High on non-isomorphic `C7/C7b/U3` & global scaling **before EM** | $N \ge 30$ | $O(NK^2+K^3)$ (`<0.1 ms`) | Blind to nonlinearities with zero mean action-displacement shift; requires $\ge 2$ samples/action. |
| **3. Whitened Quadratic Residual $F$-Test ($F_{\text{quad}}$)** | $H_0: \mathbb{E}[\tilde r \mid z \odot z] = 0$<br>$H_1: \delta(z) = \Gamma(z \odot z) \ne 0$ | Exact $F_{K^2, K(N-K-1)}$ under Gaussianity | **Maximum power** on pure $z^2$ (`S4-S4`), **ZERO power** on odd ($\sin z, z^3$) or interaction ($z_0 z_1$) drift! | $N \ge 30$ | $O(NK^2+K^3)$ (`<0.05 ms`) | **Overfit to Stage 4's $+0.12 s^2$!** Fails completely on cubic, sinusoidal, or bilinear drift. |
| **4. Weighted Bierens ICM / RBF-Kernel Residual Test ($T_{\text{ICM}}$)** | $H_0: \mathbb{E}[w \tilde r \mid z] = 0$ a.s.<br>$H_1: \mathbb{E}[w \tilde r \mid z] \not\equiv 0$ (**any smooth $\delta(z)$**) | **Exact finite-sample** via Rademacher wild bootstrap (heteroskedasticity-robust!) | **Omnibus consistent** against quadratic ($z^2$), cubic ($z^3$), bilinear ($z_0 z_1$), & sinusoidal drift | $N \ge 40$ | $O(N^2 K + B_{\text{boot}} N^2)$ (`~0.4 ms` at $N=80, B=500$) | Bandwidth $\gamma$ sensitivity (use median heuristic); reduced power if $w_i$ collapses under `>50%` wall clipping. |
| **5. Cross-Fitted Predictive Log-Likelihood Ratio ($\Delta \text{LL}_{\text{CV}}$)** | $H_0: \text{LL}_{\text{lin}} \ge \text{LL}_{\text{nl}}$<br>$H_1: \text{LL}_{\text{nl}} > \text{LL}_{\text{lin}}$ | Controlled via paired $t$/sign-flip on held-out folds | Broad nonparametric power at large $N$ | **$N \ge 120$** (weak at $N=40$) | $O(5 \cdot N^3)$ (`~5–15 ms`) | Poor power at small $N=40$ due to `5`-fold split shrinking training data to `32` points. |

---

## 3. First-Principles Selection: Two-Stage Structural Adequacy Architecture

Rather than overfitting to Stage 4's quadratic failure (`F_quad`), first principles select a **complementary 2-stage structural adequacy architecture**:
1. **Pre-EM Stage (`T_inv` + Support Excursion):** Catches non-isomorphic structural mismatches (`C7/C7b/U3`) in `< 0.1 ms` **before** running Procrustes or L-BFGS-B EM.
2. **Post-EM Stage (`Safeguard D` + `adaptive_misspec_guard` + Weighted Wild-Bootstrap Bierens ICM $T_{\text{ICM}}$):** Preserves `0/450` hard safety on `C7/C7b/U3` while gaining **omnibus nonparametric power** against *any* smooth nonlinear departure ($z^2$, $z^3$, $z_0 z_1$, $\sin z$) at `< 0.5 ms` cost and with exact heteroskedasticity-robust wild-bootstrap FP control! *(Falsification Case 4 & Case 8 explicitly test $T_{\text{ICM}}$ on BOTH quadratic AND cubic/bilinear nonlinearities AND heavy wall clipping `state_bound = 1.05`.)*
