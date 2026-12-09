# Project Caspian — Phase 19H Stage 4.6A: Red-Team Audit of Unified 4-Action Decision Theory
## Auditing Safety Identifiability, Online CVaR Unidentifiability & `C3_dyn_only` Prevention

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6A_DECISION_SAFETY_AUDIT.md`  
**Audit Classification:** **`INSUFFICIENT INFORMATION / UNDERSPECIFIED`** (online CVaR constraint at $N=40$) & **`VERIFIED UNDER EXPLICIT ASSUMPTIONS`** (per-action `PARTIAL_TRANSFER` preventing `C3_dyn_only` regression).

---

## 1. Auditing the Proposed Safe Set $\mathcal{A}_{\text{safe}}(x)$

Stage 4.6 wrote $\mathcal{A}_{\text{safe}}(x) = \{a \in \mathcal{A} : \operatorname{Safety}(a, x) = 1\}$ with $\mathcal{A} = \{\text{TRANSFER}, \text{PARTIAL\_TRANSFER}, \text{RECONSTRUCT}, \text{ABSTAIN}\}$.

1. **Is $\mathcal{A}_{\text{safe}}(x)$ identifiable?** **NO — it is a stochastic estimate $\widehat{\mathcal{A}}_{\text{safe}}(\mathcal{D}_T)$, NEVER a deterministic oracle.** Every statistical safety gate (`Safeguard D`, `adaptive_misspec_guard`, $T_{\text{ICM}}$) has non-zero Type-II error $\beta(\mathcal{D}_T) > 0$. Writing $\operatorname{Safety}(a, x) = 1$ hides the fact that the constraint is **probabilistic**: $P(\text{unsafe}(a) \mid \mathcal{D}_T) \le \alpha_{\text{safe}}$.
2. **Can $\widehat{\mathcal{A}}_{\text{safe}}$ become empty?** **NO**, provided `RECONSTRUCT` and `ABSTAIN` are **axiomatically** members of $\widehat{\mathcal{A}}_{\text{safe}}$ regardless of test outcomes.
3. **Zero observed failures:** Must ALWAYS be quantified by exact one-sided Clopper-Pearson upper bounds ($0/150 \implies \text{CP}_{98.33} = 0.0269$; $0/450 \implies 0.0091$) — never treated as $P(\text{unsafe}) = 0$.
4. **Can the optimizer select a harmful action when its safety model is wrong?** **YES!** If an adversarial/misspecified environment passes `Safeguard D` and $T_{\text{ICM}}$ (e.g., nonlinear drift concentrated near walls outside the interior mask), `TRANSFER` enters $\widehat{\mathcal{A}}_{\text{safe}}$ and the Tier-2 optimizer will select it!

---

## 2. Critical Defect — Online `CVaR_0.20` Is Uncomputable / Unidentifiable at $N = 40$ (`INSUFFICIENT INFORMATION`)

Stage 4.6 proposed selecting:
$$u^* = \arg\max_{u \in \mathcal{F}_{\text{safe}}} \mathbb{E}[U(u) \mid \mathcal{D}_T] \quad \text{s.t.} \quad \operatorname{CVaR}_{\alpha}\!\big(U(u) - U(\text{RECONSTRUCT}) \mid \mathcal{D}_T\big) \ge -\tau_{\text{tail}}$$

- **Why This Is Currently Underspecified (`INSUFFICIENT INFORMATION`):**
  1. At decision time ($N = 40$ target transitions), the agent has **zero** closed-loop evaluation rollouts of the true target environment!
  2. Computing a distribution over $U(u) - U(\text{RECONSTRUCT})$ requires BOTH (a) a calibrated posterior over the true target dynamics $\Theta_T$ AND (b) the exact finite-sample error distribution of a scratch-reconstructed model $\hat\Theta_{\text{scratch}}(\mathcal{D}_T)$, propagated through a horizon-3 nonlinear SLA planner! Stage 4.6 **never derived** this estimator — and at $N = 40$, a plugin `CVaR_0.20` estimate from `40` transitions is wildly noisy and biased by whichever model is assumed true!
  3. **Miscalibrated Utility / Underestimated Tail Risk:** If the source model underestimates dynamics mismatch on `C3_dyn_only`, its *model-predicted* `CVaR_0.20` will falsely look safe and select `TRANSFER` even when true `CVaR_0.20` drops `-5.0` pts!

---

## 3. Does `Caspian-UCD` Theoretically Prevent `C3_dyn_only` & `CVaR` Regressions?

- **Honest Answer:** The **per-action component mask** $S_{\text{dyn}}$ inside `PARTIAL_TRANSFER(M)` (refusing to transfer any action $a$ that fails its per-action Mahalanobis dynamics test) **directly prevents** the Stage 4 `C3_dyn_only` override failure — **provided** the per-action test has sufficient power at $N = 40$ (`~8` samples/action).
- **Smallest Defensible Correction:** Replace the uncomputable online `CVaR_0.20` constraint in Stage 4 with a **computable per-action predictive-risk upper confidence bound**: for each action $a$, transfer $\Theta_{S,a}$ **iff** its 95% upper confidence bound on held-out 1-step transition MSE is strictly below the target ridge-scratch leave-one-out MSE ($\text{UCB}_{0.95}(\text{MSE}_{\text{src},a}) < \text{LOO-MSE}_{\text{scratch},a}$); otherwise reconstruct action $a$ from $\mathcal{D}_T$. (Keep closed-loop `CVaR_0.20` as an **external offline evaluation metric**, not an uncomputable online constraint!)
