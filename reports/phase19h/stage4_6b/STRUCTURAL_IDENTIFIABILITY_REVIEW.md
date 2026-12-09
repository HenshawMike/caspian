# Project Caspian — Phase 19H Stage 4.6B: Structural Identifiability Review
## Re-Deriving Stage 0 Pre-EM Screening, Necessary Conditions & Explicit Failure Boundaries

**Document:** `reports/phase19h/stage4_6b/STRUCTURAL_IDENTIFIABILITY_REVIEW.md`

---

## 1. Why Stage 4.6's Raw Gram Screen Failed & How Pooled-Drift Regression Fixes It

- **Original Failure (Stage 4.6A Counterexample 1):** Raw $\mathbb{E}[\Delta z \mid a]$ was (a) confounded by $\mathbb{E}[z \mid a]$ (falsely rejecting isomorphic `C2_repr_only` under state shift) and (b) blind to reversed drift $A_T = -A_S$.
- **Stage 4.6A Proposed Fix (Unpooled OLS per action):** Unpooled regression on $N=40$ has only `~8` samples per action (`3` DOF), causing massive estimation variance!
- **Stage 4.6B Mathematical Closure (Pooled-Drift Invariants, `31` DOF at $N=40$):**
  Under $z_T = z_S Q + c$ ($Q \in O(K)$) with shared drift $A$ across actions:
  1. $A_T = Q^\top A_S Q \implies \operatorname{spec}(A_T) = \operatorname{spec}(A_S)$ and $\sigma(A_T) = \sigma(A_S)$ (**strictly invariant to $(Q, c)$**; catches $A_T = -A_S$ because $\operatorname{tr}(A_T) = -\operatorname{tr}(A_S)$!).
  2. $\delta_{T,a} \equiv b_{T,a} - b_{T,0} = (b_{S,a} - b_{S,0}) Q \implies G_\delta[a, a'] = \langle \delta_{T,a}, \delta_{T,a'} \rangle = G_{\delta,S}[a, a']$ (**strictly invariant to $(Q, c)$ AND free of $\mathbb{E}[z \mid a]$ confounding**!).

## 2. Proven Necessary Conditions vs. What CANNOT Be Guaranteed (`[VERIFIED-MATH]`)

- **Proven Necessary Condition:** If $\mathcal{M}_T \cong_{\mathcal{G}} \mathcal{M}_S$ with shared linear drift on the interior, then $(\operatorname{spec}(A_T), G_{\delta,T}) = (\operatorname{spec}(A_S), G_{\delta,S})$ up to finite-sample estimation error $O(N^{-1/2})$.
- **Explicitly NOT Guaranteed (Non-Sufficiency & New Failure Modes):**
  1. **Reflection & Orthogonal Symmetry Ambiguity:** Both $Q$ and $-Q$ (or any $Q$ commuting with $A_S$) preserve $(\operatorname{spec}(A), G_\delta)$.
  2. **Isotropic / Rank-Deficient Systems:** If $A_S = \alpha I$ and $B = 0$, rotation $Q$ is unidentifiable; Stage 1 must check rotational Fisher rank $\operatorname{rank}(H_{\omega\omega}) = d$ and emit `ABSTAIN` if deficient.
  3. **Action-Dependent Drift $A_{T,a}$:** If target changes $A$ for only ONE action $a^*$, pooled $\hat A_T$ averages across all `5` actions and dilutes the signal by `1/5` (caught later in Stage 3 per-action tests, NOT Stage 0).
  4. **Heavy Wall-Clipping Attenuation (`state_bound = 1.05`):** Clipping shrinks $\hat A_T$ toward $0$ by `~10–20%`. Therefore Stage 0 MUST use a **conservative high-specificity threshold** (rejecting only extreme `> 4σ` mismatches) and is classified strictly as a **compute-saving necessary-condition pre-screen heuristic, NEVER a safety guarantee**.
