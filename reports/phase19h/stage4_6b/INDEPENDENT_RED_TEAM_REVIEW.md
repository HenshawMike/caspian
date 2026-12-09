# Project Caspian — Phase 19H Stage 4.6B: Independent Red-Team Review of `Caspian-MinUCD`
## Adversarial Attempt to Invalidate the Reconstructed Architecture

**Document:** `reports/phase19h/stage4_6b/INDEPENDENT_RED_TEAM_REVIEW.md`

---

## 1. Eight Adversarial Attacks on `Caspian-MinUCD`

1. **Attack 1 (Shared-Drift Assumption Violation):** If a future target environment uses action-dependent drift $A_{T,a}$ (unlike `ops_env.py`), pooled $\Phi_{\text{pool}}$ inflates `LOO-MSE_scratch`, falsely favoring `TRANSFER`. *Verdict:* Real scope boundary — must be checked via per-action residual $F$-test if deployed beyond shared-drift clusters.
2. **Attack 2 (Residual $(\hat Q, \hat c)$ Coupling in $\mathcal{I}_{\text{geo}}$ at $N = 40$):** Although $\mathcal{I}_{\text{geo}}$ never uses $r_i$ directly, $\hat u_i = \hat z_{\text{unc}}(z_i, a_i) U_{\text{box}}$ uses $(\hat Q, \hat c)$ estimated from $\mathcal{D}_T$, leaving an $O(1/N)$ boundary-indicator coupling at $N = 40$. *Verdict:* Minor finite-sample caveat; must be empirically checked on `C1–C4` Type-I error at $N = 40$.
3. **Attack 3 (Heavy Clipping Starving `ICM` at $N = 40$):** At `state_bound = 1.05` (`52%` wall hits), `40` transitions yield `~19` interior points — right near the `n_int >= 16` floor, where `T_ICM^perp` may abstain (`ICM_INSUFFICIENT_INTERIOR`) rather than test nonlinearity. *Verdict:* Honest behavior (prefer explicit abstention over false alarms!).
4. **Attack 4 (1-Step MSE vs. Horizon-3 SLA Utility Gap):** Because `ops_env.py`'s SLA has a strong nonlinear synergy term `+5.5 * s0 * s1`, small 1-step dynamics errors on `s0, s1` can cause larger closed-loop utility drops than equal MSE on `s2, s3`. *Verdict:* Known approximation; must be checked via offline `CVaR_0.20` during falsification.
5. **Attack 5 (High-Dimensional Scaling $K \gg 4$):** In $K = 20$ dimensions, `T_ICM^perp` RBF kernel suffers the curse of dimensionality and pooled $\Phi_{\text{pool}}$ needs $N \gg K + A$. *Verdict:* `Caspian-MinUCD` is mathematically scoped to low-dimensional latent spaces ($K \le 8$).
6. **Attack 6 (Unknown $\pi_T$ Single-Shot Calibration):** When $n_{\text{deploy}} = 1$ and $\pi_T$ is unknown, covered-prior Platt cannot be applied; agent must emit prior-free Mondrian $p$-values only. *Verdict:* Explicitly handled by design.
7. **Attack 7 (Computational Failure Case — `C7` Passing Conservative `4σ` Stage 0):** If a subtle `C7` world passes Stage 0's `4σ` screen, it falls through to Stage 1 EM (no safety loss, only `~5 ms` compute cost). *Verdict:* Acceptable tradeoff (prioritizes zero false rejection on `C2`).
8. **Attack 8 (Unvisited Cliff / Concept Drift):** No open-loop test on $N = 40$ can detect an unvisited failure region. *Verdict:* Fundamental information-theoretic limit, explicitly disclosed.

---

## 2. Independent Red-Team Conclusion
Unlike Stage 4.6's `Caspian-UCD` (which contained `3` analytical defects that invalidated its equations even before testing), **every attack against `Caspian-MinUCD` reduces to an explicit, documented scope boundary or an empirically falsifiable finite-sample hypothesis** — zero internal mathematical contradictions remain. A successful derivation is **not** a validated scientific result; empirical falsification on `32001–32100` is strictly required next.
