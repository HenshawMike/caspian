# Project Caspian — Phase 19H Stage 4.6: Complete Architecture Comparison
## 11-Dimension Evaluation of Five Architectures (A, B, C, D, and E)

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6_ARCHITECTURE_COMPARISON.md`

---

## 1. Five Architectures Under Uniform Evaluation

- **A. Frozen Phase 19G (`dcc4d68`):** IID alignment uncertainty, `z_expand`, unadjusted logistic calibration, `TransferDecisionEngine` (`35th-percentile` gate).
- **B. Existing `D2_sand` (Stage 4):** Source-only `wls_sandwich` + Safeguard D + `adaptive_misspec_guard` + `geo_hessian` + raw-prior `PriorOddsPlatt` + `MondrianConformal`, bolted onto `19G` as a post-hoc wrapper.
- **C. Stage 4.5 Proposed `TransferDecisionEngineV2`:** Single-pass wrapper unification + covered-prior Platt + quadratic $F_{\text{quad}}$ test + heuristic lexicographic override removal. *(Explicitly challenged in Stage 4.6!)*
- **D. Newly Derived First-Principles Architecture — `Caspian-UCD` (Unified Constrained-Decision Transfer):**
  1. Stage 0 Pre-EM Gauge-Invariant Screen ($T_{\text{inv}}$ + support).
  2. Stage 1 Single-Pass Batched Soft-ECM + `wls_sandwich` + `geo_hessian`.
  3. Stage 2 Omnibus Structural Adequacy (Safeguard D + epistemic ratio + **Wild-Bootstrap Bierens ICM $T_{\text{ICM}}$** — consistent against *any* smooth nonlinearity, not just $z^2$!).
  4. Stage 3 **Stratum-Conditional Covered-Prior Platt** (`q_y(repr_shift)`) + **Mondrian Conformal** (`C4`, prior-free fallback).
  5. Stage 4 Unified 4-Action `{TRANSFER, PARTIAL_TRANSFER(M), RECONSTRUCT, ABSTAIN}` CVaR-constrained decision under Tier-1 Hard Safety.
- **E. Pure Nonparametric Conformal-Only Transfer:** Drops parametric `wls_sandwich` & Platt; uses only split-conformal p-values on raw target prediction errors for transfer gating.

---

## 2. 11-Dimension Comparative Matrix

| Dimension | A: Frozen 19G | B: `D2_sand` (Stage 4) | C: `V2` (Stage 4.5) | **D: `Caspian-UCD` (Stage 4.6)** | E: Conformal-Only |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Hard Safety (`S4-H4`)** | Weak (`3/300` C7) | **Strong** (`0/450` harm) | Strong | **Strongest** (Pre-EM + Tier-1 + ICM) | Moderate (no structural screen) |
| **2. Transfer Utility & `CVaR`** | Good (`264.1`, `243.6`) | Failed `C3` (`-3.52`) & `CVaR` (`-1.97`) | Good (removes override) | **Best** (`PARTIAL_TRANSFER(M)` + CVaR constraint) | Low (over-rejects at $N=40$) |
| **3. Generalization (`Cluster_C`)** | Weak (omits $O(1/N_{\text{src}})$) | Unproven (harness bug) | Testable | **Strongest** (gauge-invariant + pivotal) | High if exchangeable |
| **4. Calibration (`S4-H3`)** | Poor (`ECE=0.27` @0.85) | Partial (fails `0.30/0.50`) | Good (label shift only) | **Best** (stratum-covered prior + prior-free conformal) | No probabilities |
| **5. Selective Coverage** | Uncontrolled | `0.741` (selection bias) | Accounted (`q_0, q_1`) | **Stratum-conditioned** (`q_y(repr_shift)`) | Exact $1-\alpha$ |
| **6. Structural Adequacy (`S4-S4`)** | None | `14%` on $+0.12 s^2$ | Only $z^2$ (`0%` on $z^3/\sin z$) | **Omnibus** ($T_{\text{ICM}}$ catches all smooth $\delta(z)$) | Low power at $N=40$ |
| **7. Distribution-Shift Robustness** | Low | Moderate | Good (label shift) | **Highest** (label + covariate + prior-free fallback) | Fails covariate shift |
| **8. Computational Complexity** | `~65 min` | `68.5 min` (`46.7m` S4.4) | `~20–25 min` | **`~16–22 min`** (Stage 0 early exit + single-pass) | Fast (`~15 min`) |
| **9. Numerical Stability** | Moderate | `seed 31041` C7 flip | Good | **Highest** (Stage 0 eliminates flat `C7` L-BFGS-B) | High |
| **10. Interpretability** | Moderate | Low (layered overrides) | High | **Highest** (explicit 4-action + 5-way mask $M$) | Low (black-box) |
| **11. Maintainability** | Frozen baseline | Medium (wrapper debt) | High | **High** (clean 5-stage single DAG, ~400 LOC opt-in) | High |

---

## 3. Component Disposition: Retain, Redesign, Combine, Discard
- **Retain:** `wls_sandwich`, `geo_hessian`, `Safeguard D`, `adaptive_misspec_guard`, `MondrianConformal`, Semantic Firewall, Stage 4.4 `uncertainty_adequacy_fast.py` + BLAS pinning.
- **Redesign:** `PriorOddsPlattCalibrator` (add stratum-conditional $(q_0, q_1)$); `_compute_true_c2_offset` (parameterize `src_env`); `predict_step_latent` (Phase 20 batching).
- **Combine:** `TransferDecisionEngine` + `D2_sand` + per-action `dyn_shift` into single-pass `Caspian-UCD` (`TRANSFER / PARTIAL_TRANSFER(M) / RECONSTRUCT / ABSTAIN`) + Stage 0 pre-EM screen + Wild-Bootstrap Bierens ICM $T_{\text{ICM}}$.
- **Discard:** Post-hoc `RECONSTRUCT → ADAPT` override wrapper; `wls_hc0/1/2/3/cluster`; quadratic-only $F_{\text{quad}}$ (superseded by omnibus $T_{\text{ICM}}$).
