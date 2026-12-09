# Project Caspian — Phase 19H Stage 4.6F
## 5. Unified Decision Theory (Constrained Epistemic-Safe Transfer)

**Objective:** Formalize the exact mathematical interaction between structural compatibility, statistical evidence, calibration validity, transfer utility, uncertainty, reconstruction, and abstention — proving that **an invalid calibration estimate can never silently become a confident transfer decision**.

---

## 1. Action Space, State-of-Nature Partition & Asymmetric Loss Matrix

Let the discrete action space be $\mathcal{A} = \{\texttt{TRANSFER},\ \texttt{PARTIAL\_TRANSFER},\ \texttt{RECONSTRUCT},\ \texttt{ABSTAIN}\}$.

Let the true environment relation $\omega \in \Omega$ be partitioned into:
- $\Omega_{\text{compat}}$: Isomorphic dynamics ($A_T \approx A_S$, $b_{T,a} \approx b_{S,a}$ up to orthogonal gauge $(Q, c)$),
- $\Omega_{\text{partial}}$: Subset of actions $\mathcal{M}^* \subsetneq \{0,\dots,A-1\}$ ($|\mathcal{M}^*| \ge \lceil A/2 \rceil$) invariant, remaining actions shifted (e.g. `C3_dyn_only`),
- $\Omega_{\text{incompat}}$: Non-isomorphic, nonlinear, sheared, or reversed-drift target ($\mathcal{M}^* = \emptyset$),
- $\Omega_{\text{unident}}$: Under-identified or low-evidence regime where data cannot separate $\Omega_{\text{compat}}$ from $\Omega_{\text{incompat}}$.

Define the **asymmetric safety-first loss** $L(a, \omega)$:
- **Catastrophic Negative Transfer Penalty:** $L(\texttt{TRANSFER}, \omega \in \Omega_{\text{incompat}}) = L_{\text{cat}} \gg L_{\text{opp}}$ (hard safety constraint: $P(a \in \{\texttt{TRANSFER}, \texttt{PARTIAL\_TRANSFER}\} \mid \omega \in \Omega_{\text{incompat}}) \le \epsilon_{\text{safe}}$).
- **Conservative Fallback Cost:** $L(\texttt{RECONSTRUCT}, \omega \in \Omega_{\text{compat}}) = L_{\text{opp}}$ (finite opportunity cost of learning from scratch, e.g., `~20` SLA points in `F3`).
- **Honest Abstention Cost:** $L(\texttt{ABSTAIN}, \omega)$ executes the safe scratch baseline while explicitly signaling `INSUFFICIENT_EVIDENCE` ($L_{\text{abstain}} \le L_{\text{opp}} \ll L_{\text{cat}}$).

---

## 2. Exact Two-Layer Constrained Decision Rule (Separation of Structural Transfer vs. Boundary Calibration)

A critical architectural clarity in `Caspian-MinUCD-D` is **decoupling the two distinct epistemic outputs** and forbidding cross-contamination:

### Layer 1: Structural Dynamics Transfer Decision $a_{\text{dyn}} \in \mathcal{A}$
Governed by a **lexicographic safety-constrained filter**:
1. **Identifiability Gate (Stage 1):**
   $$\mathcal{E}_{\text{ident}} = \Bigl\{\text{PSD}(\hat\Sigma_{\text{align}}) \;\land\; \operatorname{rank}(I_c) = K \;\land\; (\neg\text{rs} \lor \operatorname{rank}(I_\omega) = d) \;\land\; n_{\text{eff}} \ge K+d \;\land\; \text{pooled\_valid}\Bigr\}$$
   If $\neg \mathcal{E}_{\text{ident}} \implies a_{\text{dyn}} = \texttt{ABSTAIN}$ (safe set $= \{\texttt{RECONSTRUCT}, \texttt{ABSTAIN}\}$).
2. **Tier-1 Structural Adequacy Gate (Stage 2):**
   $$\mathcal{E}_{\text{struct}} = \Bigl\{\text{Safeguard\_D\_pass} \;\land\; \text{Epistemic\_ratio\_pass} \;\land\; (\text{ICM\_pass} \lor \text{ICM\_abstain\_with\_safe\_boundary})\Bigr\}$$
   - **Critical Rule on `ICM_INSUFFICIENT_INTERIOR`:** If ICM abstains because target geometry is boundary-dominated or alignment-noise-dominated ($\text{ICM\_status} \neq \texttt{ok}$), then **full `TRANSFER` is FORBIDDEN**! The safe set is restricted to $\{\texttt{RECONSTRUCT}, \texttt{ABSTAIN}\}$ unless an explicit user-authorized boundary-only mode is active. *An unverified interior can NEVER authorize confident full transfer!*
   - If $\neg \mathcal{E}_{\text{struct}} \implies a_{\text{dyn}} = \texttt{RECONSTRUCT}$.
3. **Utility-Certified Action Selection (Stage 3):**
   Compute the Holm-certified invariant action mask $\hat{\mathcal{M}} = \{a : p_{\text{worse,Holm},a} \ge \alpha \;\land\; \bar d_a \le \delta_{\text{tol}}\}$:
   - $|\hat{\mathcal{M}}| = A \implies a_{\text{dyn}} = \texttt{TRANSFER}$
   - $\lceil A/2 \rceil \le |\hat{\mathcal{M}}| < A \implies a_{\text{dyn}} = \texttt{PARTIAL\_TRANSFER}$ (transfer $\hat{\mathcal{M}}$, fit $\{0,\dots,A-1\} \setminus \hat{\mathcal{M}}$ from target)
   - $|\hat{\mathcal{M}}| < \lceil A/2 \rceil \implies a_{\text{dyn}} = \texttt{RECONSTRUCT}$.

### Layer 2: Boundary-Change Probability & Calibration Validity Contract
Let $\mathcal{V}_{\text{cal}} \in \{\texttt{VALID\_STRATUM\_PLATT},\ \texttt{MONDRIAN\_CONFORMAL\_ONLY},\ \texttt{CALIBRATION\_INVALID}\}$ be the calibration validity flag from Section 1.

### Theorem 3 (Non-Silent-Escalation Safety Invariant)
Define the **joint confidence-gated decision contract**:
1. **Strict Prohibition on Default-Probability Substitution:** In `Caspian-MinUCD-C` (`phase19h_stage4_6d_falsification.py` lines 393 & 401), the caller wrote `prob_covered or 0.5`, silently replacing `None` with `0.5`! In `Caspian-MinUCD-D`, `prob_covered = None` is a **typed non-numeric sentinel** that raises a `TypeError` if coerced to a probability in any downstream utility calculation.
2. **Calibration-Gated Boundary Adaptation:**
   - If $\mathcal{V}_{\text{cal}} = \texttt{VALID\_STRATUM\_PLATT}$: boundary adaptation may use the calibrated posterior $\hat p_{\text{cov}}(z, s)$ in Bayes risk $\hat p_{\text{cov}} L_{\text{FN}} > (1 - \hat p_{\text{cov}}) L_{\text{FP}}$.
   - If $\mathcal{V}_{\text{cal}} = \texttt{MONDRIAN\_CONFORMAL\_ONLY}$: **no posterior probability is emitted**; boundary adaptation may use ONLY the frequentist null-rejection gate $p_{\text{conf}}(z, s) \le \alpha_{\text{bnd}}$ (which controls false-change rate $\le \alpha_{\text{bnd}}$ under null exchangeability) and emits `confidence_certified = False`.
   - If $\mathcal{V}_{\text{cal}} = \texttt{CALIBRATION\_INVALID}$ (e.g. $n_{0,\text{cov}}(s) < 19$ or concept drift detected): boundary decision is forced to **`INSUFFICIENT_EVIDENCE` (`ABSTAIN`)** — and any downstream transfer decision that depends on unverified boundary invariance is **downgraded to `ABSTAIN` / `RECONSTRUCT`**!

**Proof of Invariant:** Under all three branches of $\mathcal{V}_{\text{cal}}$, an invalid or unverified calibration estimate **cannot** produce a high-confidence probability $\hat p > 1 - \epsilon$ and **cannot** authorize a confident `TRANSFER` decision.
