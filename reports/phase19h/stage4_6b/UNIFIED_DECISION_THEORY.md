# Project Caspian — Phase 19H Stage 4.6B: Unified Decision Theory
## Computable Predictive-Risk Decision Rule Over `{TRANSFER, PARTIAL_TRANSFER, RECONSTRUCT, ABSTAIN}`

**Document:** `reports/phase19h/stage4_6b/UNIFIED_DECISION_THEORY.md`

---

## 1. Closing the Stage 4.6A Online-CVaR Unidentifiability Defect

Stage 4.6A proved that an online closed-loop `CVaR_0.20` constraint is **uncomputable/unidentifiable** from $N = 40$ open-loop transitions (`INSUFFICIENT INFORMATION`), and that $\widehat{\mathcal{A}}_{\text{safe}}(\mathcal{D}_T)$ is **stochastic** (never deterministic).

## 2. Reconstructed Two-Tier Computable Decision Rule (`[VERIFIED-MATH]`)

### Tier 1 — Stochastic Structural-Safety Filter $\widehat{\mathcal{A}}_{\text{safe}}(\mathcal{D}_T)$
- `RECONSTRUCT` and `ABSTAIN` are **axiomatically** always inside $\widehat{\mathcal{A}}_{\text{safe}}(\mathcal{D}_T)$ (safe set can **never** be empty!).
- `TRANSFER` and `PARTIAL_TRANSFER(M)` enter $\widehat{\mathcal{A}}_{\text{safe}}(\mathcal{D}_T)$ **only if** ALL Tier-1 structural tests pass:
  1. `Safeguard D` (`max_support_excursion <= 2.0`)
  2. `adaptive_misspec_guard` (`max_epistemic_ratio <= 2.5`)
  3. Projected Geometric-Interior ICM ($p_{\text{ICM}}^\perp \ge \alpha_{\text{nl}}$ whenever $n_{\text{int}} \ge 16$)
  4. Alignment identifiability (`rank(H_cc) == K`, `rank(H_ww) == d`, `psd_valid == True`)
- **Explicit Probabilistic Interpretation:** Passing Tier 1 does **not** prove $P(\text{unsafe}) = 0$; empirical safety is bounded via exact one-sided Clopper-Pearson intervals (`CP98.33(0/150) = 0.0269`, `CP98.33(0/450) = 0.0091`).

### Tier 2 — Computable Predictive-Risk Selection (Replacing Uncomputable Online CVaR!)
Given $\mathcal{D}_T$ and the shared pooled-drift target fit (`MATHEMATICAL_FOUNDATIONS.md`), for each action $a \in \{0,\dots,A-1\}$ compute:
1. **Source-Transferred Predictive MSE Upper Confidence Bound:**
   $$\text{UCB}_{0.95}(\text{MSE}_{\text{src},a}) = \widehat{\text{MSE}}_{\text{src},a} + t_{0.95, n_a - 1} \frac{s_{\text{src},a}}{\sqrt{n_a}}$$
   computed directly from interior transition residuals of action $a$ under transported source dynamics.
2. **Closed-Form Target Scratch LOO-MSE** $\text{LOO-MSE}_{\text{scratch},a}$ via Allen's PRESS identity (zero extra fits!).
3. **Action Mask & Exact Decision Conditions:**
   - Define the certified invariant action set $S_{\text{dyn}} = \{a : \text{UCB}_{0.95}(\text{MSE}_{\text{src},a}) < \text{LOO-MSE}_{\text{scratch},a} \text{ AND per-action Mahalanobis } p_a \ge \alpha_{\text{act}}\}$.
   - **`ABSTAIN`:** Selected if alignment is unidentifiable (rank-deficient $H$) OR effective sample size $n_{\text{eff}} < n_{\min}$ (low-evidence regime).
   - **`TRANSFER`:** Selected if `TRANSFER` $\in \widehat{\mathcal{A}}_{\text{safe}}$, $S_{\text{dyn}} = \mathcal{A}$, $m_{\text{bnd}} = 1$, and $m_{\text{rew}} = 1$.
   - **`PARTIAL_TRANSFER(M)`:** Selected if $\in \widehat{\mathcal{A}}_{\text{safe}}$ and $|S_{\text{dyn}}| \ge \lceil A/2 \rceil$ (transfers certified invariant actions $a \in S_{\text{dyn}}$ + representation/boundaries; fits shifted actions $a \notin S_{\text{dyn}}$ and/or shifted reward $\psi_T$ from $\mathcal{D}_T$).
   - **`RECONSTRUCT`:** Selected whenever Tier 1 fails OR $|S_{\text{dyn}}| < \lceil A/2 \rceil$ OR target budget $N$ makes full scratch LOO-MSE strictly lower than source transfer (solving Counterexample 6!).
- **Role of `CVaR_0.20`:** Retained strictly as an **external offline evaluation metric** on closed-loop rollouts — never misrepresented as an online computable constraint.
