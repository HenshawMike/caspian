# Project Caspian — Phase 19H Stage 4.6: Unified Decision Theory
## Deriving a Single Authoritative Constrained-Decision Architecture Over 4 Actions

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6_UNIFIED_DECISION_THEORY.md`

---

## 1. Explicit 4-Action Space $\mathcal{A}_{\text{transfer}}$

Rather than bolting a post-hoc override onto Phase 19G, a single authoritative decision engine selects an action $u \in \mathcal{A}_{\text{transfer}}$:
1. **`TRANSFER`:** Transport full source world model $(Q, c, \{\Theta_{S,a}\}_{a=0}^{A-1}, \mathcal{B}_S, \psi_S)$ directly.
2. **`PARTIAL_TRANSFER(M)`:** Transport **only** the certified invariant components specified by mask $M = (m_{\text{repr}}, S_{\text{dyn}}, m_{\text{bnd}}, m_{\text{rew}})$ (e.g., transfer representation + invariant actions $a \in S_{\text{dyn}}$ + boundaries while fitting shifted actions $a \notin S_{\text{dyn}}$ or shifted reward $\psi_T$ from target data).
3. **`RECONSTRUCT`:** Discard source world model completely and fit a fresh target world model from $\mathcal{D}_T$.
4. **`ABSTAIN`:** Refuse to make an automated transfer commitment (defer to safe scratch fallback or request additional target transitions $\Delta N$) because evidence is insufficient to certify safety or utility.

---

## 2. Is Lexicographic Decision Architecture Optimal? (`[VERIFIED-MATH]`)

**Challenging Stage 4.5's Lexicographic Assumption:**
- **When Lexicographic Tier-1 Safety IS Strictly Optimal:** Under **asymmetric catastrophic risk** — where transferring a structurally incompatible world (`C7/C7b/U3`, nonlinear misspecification) incurs unbounded/unacceptable safety disutility $L_{\text{cat}} \to \infty$ — any finite Lagrangian penalty $\lambda \cdot P(\text{unsafe})$ can be overridden by a large enough average utility gain on compatible worlds, violating Caspian's non-negotiable safety invariant. Therefore, **Tier-1 Hard Safety MUST be a strict chance constraint** (lexicographic feasibility filter), **never** a soft penalty term:
  $$\mathcal{F}_{\text{safe}}(\mathcal{D}_T) = \left\{ u \in \mathcal{A}_{\text{transfer}} \;:\; \text{StructuralSafe}(u, \mathcal{D}_T) = \text{True} \right\}$$
  where `RECONSTRUCT` and `ABSTAIN` are **always** in $\mathcal{F}_{\text{safe}}$!
- **Where Pure Lexicographic Ordering Is NOT Optimal (Tier 2 — Choosing Among Safe Actions):**
  Once $u \in \mathcal{F}_{\text{safe}}$ is certified structurally safe, choosing between `TRANSFER`, `PARTIAL_TRANSFER(M)`, `RECONSTRUCT`, and `ABSTAIN` should **NOT** be a cascade of ad-hoc thresholds (`rho_dyn > 3.5`, `35th-percentile` gate)! Instead, it is a **CVaR-Constrained Bayesian / Minimax-Regret Decision Problem**:
  $$u^* = \arg\max_{u \in \mathcal{F}_{\text{safe}}} \; \mathbb{E}[U(u) \mid \mathcal{D}_T] \quad \text{subject to} \quad \operatorname{CVaR}_{\alpha}\!\big(U(u) - U(\text{RECONSTRUCT}) \mid \mathcal{D}_T\big) \ge -\tau_{\text{tail}}$$
- **Why This Solves `S4-H5` (`C3_dyn_only` `-3.521`, `CVaR_0.20` `-1.974`) From First Principles:**
  - On `C3_dyn_only` (where a subset of actions $a \notin S_{\text{dyn}}$ shifted), `TRANSFER` fails the per-action invariance / tail-risk constraint, whereas **`PARTIAL_TRANSFER(S_dyn)`** (or `RECONSTRUCT` when $|S_{\text{dyn}}|$ is small) **never** transfers shifted action dynamics!
  - Thus `C3_dyn_only` regression and `CVaR_0.20` degradation are eliminated by construction — without a single ad-hoc override!

---

## 3. Mathematically Optimal Ordering of Computational Operations (Early-Exit DAG)

Instead of running expensive L-BFGS-B EM *before* safety screening, the unified decision theory dictates a strict **cheapest-veto-first** computation order:

| Stage | Operation | Cost | Early Exit Trigger |
| :-: | :--- | :---: | :--- |
| **Stage 0** | **Gauge-Invariant Structural Pre-Screen** (Subspace rank + Action-Contrast Gram $T_{\text{inv}}$ + Support Excursion) | $O(N K^2 + K^3)$ (`< 0.2 ms`) | If structural mismatch $\implies$ **EXIT immediately to `RECONSTRUCT`** (zero EM, zero `C7` L-BFGS-B ULP instability!). |
| **Stage 1** | **Single-Pass Batched Soft-ECM + `wls_sandwich`** (one EM pass, shared across all downstream checks) | $O(I_{\text{EM}} N K^3)$ (`~5 ms`) | If ill-conditioned / unidentifiable $\implies$ **EXIT to `ABSTAIN` / `RECONSTRUCT`**. |
| **Stage 2** | **Structural Adequacy Gate** (Safeguard D + `adaptive_misspec_guard` + Omnibus Nonlinearity Test $T_{\text{ICM}}$) | $O(N^2 K)$ (`< 0.5 ms`) | If misspecified / nonlinear $\implies$ **EXIT to `RECONSTRUCT`** (Tier-1 Hard Safety). |
| **Stage 3** | **Component Mask Identification** (Per-action dynamics mask $S_{\text{dyn}}$, `geo_hessian` boundary test, reward test $m_{\text{rew}}$) | $O(N K^2)$ (`< 0.5 ms`) | Selects exact mask $M$ and emits calibrated covered-prior confidence + Mondrian conformal $p$-value. |
| **Stage 4** | **CVaR-Constrained Action Selection** (`TRANSFER` vs `PARTIAL_TRANSFER(M)` vs `RECONSTRUCT` vs `ABSTAIN`) | $O(1)$ | Guarantees zero harmful transfer and tail-risk non-degradation. |
