# Project Caspian — Phase 19H Stage 4.6A: Final Red-Team Architecture Verdict
## Claim-by-Claim Verification Ledger, 5-Way Comparison & Formal Decision Gate

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6A_ARCHITECTURE_VERDICT.md`  
**Branch:** `research/phase-19h-stage4-6-first-principles`  
**Preservation Check:** All `5` prior manifests (`Stage 3.1: 14/14`, `Stage 4: 22/22`, `Stage 4.4: 13/13`, `Stage 4.5: 12/12`, `Stage 4.6: 14/14`) intact; frozen `19G` untouched; reserved seeds `32001–32100` untouched (`0` consumed).

---

## 1. Formal Decision Gate Verdict

> ### **DECISION: `B — REVISION REQUIRED`**
> **Specific mathematical and architectural defects in `Caspian-UCD` MUST be corrected before executing the preregistered 10-case falsification suite (`32001–32100`).**

`Caspian-UCD` is **NOT** fundamentally broken (its validated core — `wls_sandwich`, `geo_hessian`, `Safeguard D`, `MondrianConformal`, single-pass batched DAG — is sound and worth continuing), so **Decision C (Reject)** is not warranted. However, **Decision A (Ready for Falsification)** is **REFUSED** because four concrete mathematical defects were proven analytically in this audit:
1. **Stage 0 Raw Gram Invariant (`INVALID`):** Confounded by $\mathbb{E}[z \mid a]$ and blind to $A_T = -A_S$ (`Counterexample 1`).
2. **Selected-Interior ICM on $w_i(r_i) > 0.85$ (`INVALID`):** Conditioning on residual-dependent $w_i$ truncates nonlinear signal under $H_1$ and breaks wild-bootstrap symmetry under $H_0$ (`Counterexample 2`), while ignoring $\hat\theta$ estimation effect.
3. **Underspecified Online `CVaR_0.20` Constraint (`INSUFFICIENT INFORMATION`):** Uncomputable/unidentifiable from $N = 40$ open-loop transitions without an explicit target-vs-scratch posterior error model (`Counterexample 7`).
4. **Overstated Conformal & Safe-Set Claims (`VERIFIED UNDER EXPLICIT ASSUMPTIONS`):** $\widehat{\mathcal{A}}_{\text{safe}}$ is stochastic (not deterministic), and Mondrian `C4` guarantees group-conditional null coverage *only* under within-stratum exchangeability (`Counterexamples 4 & 5`).

---

## 2. Claim-by-Claim Verification Classification Ledger

| Major Stage 4.6 Claim | Red-Team Classification | Exact Assumptions / Required Revision |
| :--- | :---: | :--- |
| Source-only `wls_sandwich` variance decomposition | **`VERIFIED MATHEMATICALLY`** | Exact under fixed $w_i$, Gaussian interior noise, and calibrated $\Sigma_{\Theta,a}$. |
| Batched 3D Cholesky E-step & `wls_sandwich` equivalence | **`VERIFIED MATHEMATICALLY`** | `< 1.3e-14` continuous diff on well-posed worlds; verified in Stage 4.4. |
| Pre-NumPy BLAS 1-thread pinning (`4 → 1` thr/worker) | **`VERIFIED MATHEMATICALLY`** | Verified via `/proc/self/status` & `scipy_openblas_get_num_threads`. |
| Covered-population prior identity $\pi_{\text{cov}} = \frac{\pi q_1}{\pi q_1 + (1-\pi)q_0}$ | **`VERIFIED UNDER EXPLICIT ASSUMPTIONS`** | Requires pure label shift $P_T(S, C \mid Y) = P_{\text{cal}}(S, C \mid Y)$, invariant $\hat\sigma$-selection, known $\pi$, and non-sparse cells ($n \ge 25$). |
| Mondrian `C4` prior-free null coverage | **`VERIFIED UNDER EXPLICIT ASSUMPTIONS`** | Group-conditional marginal null coverage **only** under within-stratum exchangeability (fails under covariate/noise shift). |
| Per-action `PARTIAL_TRANSFER(S_dyn)` preventing `C3_dyn_only` drop | **`SUPPORTED BUT NOT PROVEN`** | Requires adequate per-action `dyn_shift` power at $N=40$ (`~8` samples/action). |
| Stage 0 early-exit speedup & `16–22 min` 880-seed runtime | **`EXPERIMENTALLY UNVERIFIED`** | Extrapolation beyond Stage 4.4's measured `1.59×` (`46.7 min`); requires Phase 20 `predict_step_latent` batching. |
| Stage 0 raw $\mathbb{E}[\Delta z \mid a]$ Gram invariant | **`INVALID`** | **Revise:** Use OLS-adjusted intercepts $\hat\delta_a = \hat b_a - \hat b_0$ + $\sigma(\hat A_0)$; classify strictly as necessary-condition heuristic. |
| Bierens ICM restricted to $w_i(r_i) > 0.85$ | **`INVALID`** | **Revise:** Use strictly $z_t$-measurable geometric interior mask $\mathcal{I}_{\text{geo}}$ + Jacobian-projected/split wild bootstrap. |
| Online `CVaR_0.20` decision constraint at $N = 40$ | **`INSUFFICIENT INFORMATION`** | **Revise:** Replace with computable per-action $\text{UCB}_{0.95}(\text{MSE}_{\text{src},a}) < \text{LOO-MSE}_{\text{scratch},a}$; keep `CVaR_0.20` as offline metric. |

---

## 3. Revised 5-Way Architecture Comparison (Adding Audited `Caspian-UCD-R`)

| Criterion | Frozen 19G | `D2_sand` (S4) | `V2` (S4.5) | `Caspian-UCD` (S4.6) | **`Caspian-UCD-R` (4.6A Revised)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mathematical Validity** | Partial (no shared-src) | High (core), weak H3/H5 | Moderate (`z^2`-only) | **3 defects found** | **Clean (all 3 defects fixed)** |
| **Identifiability Honesty** | Low | Moderate | Moderate | Overstated safe set | **Explicit stochastic $\widehat{\mathcal{A}}_{\text{safe}}$** |
| **Hard Safety (`S4-H4`)** | Weak | Proven (`0/450`) | Unverified | Unverified | **Unverified (ready after revision)** |
| **Structural Adequacy** | None | `14%` on `+0.12s^2` | Only $z^2$ | Broken by $w_i > 0.85$ | **Valid $\mathcal{I}_{\text{geo}}$ + projected ICM** |
| **Decision Rule Computability** | Computable | Computable | Computable | **CVaR uncomputable** | **Computable per-action UCB vs LOO** |
| **Failure Detectability** | Low | High | High | Moderate | **Highest (explicit assumptions)** |
| **Implementation Complexity** | Frozen | Medium | Moderate | Moderate | **Moderate (~380 LOC opt-in)** |

---

## 4. Exact Revision Checklist Required Before Re-Review & Falsification Execution
1. Update Stage 0 spec to OLS-adjusted $\hat\delta_a = \hat b_a - \hat b_0$ + $\sigma(\hat A_0)$ and label strictly as a *necessary-condition pre-screen heuristic*.
2. Update Stage 2 ICM spec to strictly $z_t$-measurable geometric mask $\mathcal{I}_{\text{geo}}$ + Jacobian-projected (or 2-fold split) wild bootstrap.
3. Replace Stage 4 online `CVaR_0.20` constraint with computable per-action $\text{UCB}_{0.95}(\text{MSE}_{\text{src},a}) < \text{LOO-MSE}_{\text{scratch},a}$ + probabilistic safety bounds + axiomatic `RECONSTRUCT`/`ABSTAIN` membership.
4. Explicitly bound Stage 3 covered-prior & Mondrian claims to their exact exchangeability/label-shift assumptions.

**STOPPED AT DECISION GATE (`B — REVISION REQUIRED`):** No implementation, no `32001–32100` execution, no merges, no Stage 5 or Phase 20. Awaiting human authorization to apply these 4 mathematical revisions to the `Caspian-UCD` specification before any falsification run.
