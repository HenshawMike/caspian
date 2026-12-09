# Project Caspian — Phase 19H Stage 4.6G.2
## Documented Limitations & Unresolved Empirical Questions (`Caspian-MinUCD-D`)

Repairing `F-01`–`F-05` establishes mathematical consistency and fail-closed implementation correctness — it does **NOT** remove fundamental identifiability limits or establish empirical validation.

---

## 1. Fundamental Mathematical & Statistical Limitations (Not Eliminated by Stage 4.6G.2)

1. **Concept Drift Remains Unidentifiable:** Clearing `MIN_COVERED_CLASS_N = 25`, `MAX_DELTA_Q_SE = 0.20`, `MIN_PLATT_WALD_Z = 2.0`, Hessian conditioning, and in-support checks does **not** detect concept drift ($p_{\text{tgt}}(z \mid Y, C=1, S) \neq p_{\text{cal}}(z \mid Y, C=1, S)$).
2. **Mondrian Conformal Exchangeability:** Finite-sample Type-I control $P(p_{\text{conf}} \le \alpha \mid Y=0, C=1, S=s) \le \alpha$ holds strictly under within-stratum exchangeability of covered nulls (A9) and breaks under null concept drift.
3. **Hyper-Box Marginal Support Approximation:** Cross-fitted trimmed coordinatewise quantiles do **not** identify physical target walls and can still classify empty interior holes in multimodal/disconnected supports as "interior" (Audit C Counterexamples C1–C2).
4. **First-Order Rotation Nuisance Propagation (`F-02`):** $V_{\text{rot}} = \frac{1}{n_{\text{int}}}\sum_i \operatorname{tr}(\tilde J_{\omega,i}\Sigma_\omega \tilde J_{\omega,i}^\top)$ is a first-order tangent-space approximation on $SO(K)$; under very large rotation errors ($\|\delta\omega\| \gtrsim 0.3\text{ rad}$), second-order curvature terms become non-negligible (though $\rho_{\text{nuis}} > 0.25$ already triggers `ICM_NUISANCE_DOMINATED` well before that regime).
5. **Asymptotic DWB-ICM at $n_{\text{int}} \in [20, 60]$:** Dependent Wild Bootstrap size control at $n_{\text{int}} = 20$ ($\approx 6.7$ blocks) is asymptotically motivated only, NOT an exact finite-sample theorem.
6. **Thread-Safety Note:** `_use_stage4_4_fast_estep` temporarily swaps `models.probabilistic_diagnostics.compute_mixture_responsibilities` in a `finally:` block — safe for `ProcessPoolExecutor` and single-threaded use, NOT safe for multi-threaded `ThreadPoolExecutor`.

---

## 2. Empirical Questions Strictly Deferred to Separately Authorized Stage 4.6H
- Empirical `F1`–`F10` pass/fail rates on fresh disjoint exploratory seeds (never reusing `10001–11350` or `32001–32100`).
- Empirical `C1/C2` $N=40$ transfer recall after eliminating the $\sqrt{2}$ process-noise double-counting (`F-03`).
- Empirical `F5`/`F6` ECE with $\ge 35$ fresh fit seeds satisfying non-overridable `MIN_COVERED_CLASS_N = 25` and `MAX_DELTA_Q_SE = 0.20`.
