# Project Caspian — Phase 19H Stage 4.6B: Calibration & Conformal Foundations
## Exact Identifiability Conditions for Covered-Prior Transport & Non-Overstated Conformal Guarantees

**Document:** `reports/phase19h/stage4_6b/CALIBRATION_AND_CONFORMAL_FOUNDATIONS.md`

---

## 1. When Covered-Prior Transport Is Identifiable vs. Impossible (`[VERIFIED-MATH]`)

$$\pi_{\text{cov}}(\pi_T) = \frac{\pi_T \, q_1^T}{\pi_T \, q_1^T + (1 - \pi_T)\, q_0^T}, \qquad q_y^T = P_T(C = 1 \mid Y = y)$$

| Deployment Regime | Identifiable? | Exact Mathematical Requirement / Action |
| :--- | :---: | :--- |
| **Pure Label Shift** ($\pi_T$ known, same $N$ & noise) | **YES (Exact)** | $q_y^T = q_y^{\text{cal}}$ holds; plug-in $\hat q_y^{\text{cal}}$ with $n_{\text{cell}} \ge 25$ is Bayes-optimal. |
| **Label + Observable Covariate Shift** (changing $N$ or `repr_shift`) | **YES (Stratified)** | Stratify $\hat q_y(N, \text{repr\_shift})$ on calibration split (requires $n_{\text{cell}} \ge 25$ per stratum; report Beta-binomial CI on $\hat q_y$). |
| **Unknown $\pi_T$ With Unlabeled Batch ($n_{\text{deploy}} \ge 30$)** | **YES (BBSE/EM)** | Estimate $\hat\pi_T$ via Saerens-Latinne-Decaestecker EM on covered batch; then apply covered-prior transport. |
| **Single-Shot Deployment ($n_{\text{deploy}} = 1$) With Unknown $\pi_T$** | **IMPOSSIBLE** | Pointwise posterior probability is unidentifiable without a prior; **MUST fall back to prior-free Mondrian conformal $p$-values**. |
| **Unmodeled Concept Drift / Noise Shift** (`noise_s`: `0.03 → 0.045`) | **IMPOSSIBLE via prior shift** | Normalize conformity/Platt scores using target noise estimate $\hat\Sigma_{\varepsilon,T}$ (from shared pooled-drift fit!) to restore pivotality. |

---

## 2. Exact Non-Overstated Conformal Coverage Statement (`[VERIFIED-MATH]`)

- **What Mondrian Split-Conformal (`C4`) Guarantees:**
  $$P\!\left(p_{\text{conf}}(Z_{\text{test}}) \ge \alpha \;\middle|\; Y = 0,\; \text{repr\_shift} = r\right) \ge 1 - \alpha$$
  — strictly **group-conditional marginal null coverage**, valid **IF AND ONLY IF** $(Z_{\text{cal}}, Z_{\text{test}})$ are **exchangeable within stratum $r$** (same budget $N$ and pivotal score distribution).
- **What It Explicitly Does NOT Guarantee:**
  1. **NOT** object-conditional coverage $P(\cdot \mid z_{\text{test}})$.
  2. **NOT** valid under non-pivotal noise/dynamics shift (`Counterexample 4`) unless scores are studentized by target-adapted $\hat\Sigma_{\varepsilon,T}$ and $\hat\sigma_{\text{total}}$.
  3. **NOT** a substitute for continuous probability calibration when downstream expected-utility ranking is needed.
