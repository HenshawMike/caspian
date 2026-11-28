# Phase 19C (`CSP-P19C-E001`) — Proposed Pre-Registered 2×2 Factorial Experimental Protocol

- **Experiment ID:** `CSP-P19C-E001`
- **Status:** **LOCKED (Stage B Pre-Registration — Authorized by User)**
- **Target Branch:** `feature/application-prototype`
- **First-Principles Basis:** [docs/phase19c/FIRST_PRINCIPLES_ANALYSIS.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19c/FIRST_PRINCIPLES_ANALYSIS.md)
- **Preservation Guarantee:** Phase 19 (`CSP-P19-E001`) and Phase 19B (`CSP-P19B-E001`) logs, reports, and verdicts remain **100% untouched**.
- **Exploratory / Development Seeds:** `9701, 9702, 9703, 9704, 9705` ($n = 5$)
- **Locked Confirmatory Seeds:** `301, 302, ..., 320` ($n = 20$, strictly disjoint from all prior Phases `0–19B` `1–290`)

---

## 1. Controlled 2×2 Factorial Variants

Every variant is implemented via clean, explicit feature flags (defaulting to `False` so all prior Phase 18–19B behavior remains bit-for-bit reproducible!):

| Variant | Correction A (Boundary-Aware, Reflection-Complete Procrustes) | Correction B (Mixed-Precision Epistemic Covariance Calibration, $\kappa_{\max}=4.0$) | Role |
| :--- | :---: | :---: | :--- |
| **`V0_baseline`** | `False` | `False` | Unmodified Phase 18D/19 baseline |
| **`V1_procrustes_only`** | `True` | `False` | Independent test of Correction A |
| **`V2_cov_cal_only`** | `False` | `True` | Independent test of Correction B |
| **`V3_integrated`** | `True` | `True` | Integrated test of A + B together |

Matched external comparators: `scratch_caspian` (`full_reconstruction`), `unconditional_transfer` (`dynamics_and_boundary`), and diagnostic `oracle` (never visible to agents).

---

## 2. Four Controlled Shift Regimes ($N = 40$, 6 Overload Episodes/Seed)

| Regime | Cluster | What Changes vs Source `Cluster_A` (`N_src = 350`) | Primary Diagnostic Question |
| :--- | :--- | :--- | :--- |
| **S1** | `Cluster_B` | Telemetry rotation + offset (`+0.45`); identical physics & bound (`1.60`) | Non-regression of clean representation transfer |
| **S2** | `Cluster_C` | Telemetry rotation + offset (`-0.35`) + tighter bound (`1.15`) + mutated `a = 3` | Phase 19B continuity; tests Procrustes & `nRMSE` fidelity *(Note: exploratory smoke `9701–9705` proved exact `H=3` oracle is myopically trapped at `~124.7` on 3/6 episodes of `Cluster_C`, so raw `H=3` score is non-monotone in model accuracy)* |
| **S2b** | `Cluster_C2` *(new)* | Telemetry rotation (`seed 1906`) + offset (`-0.25`) + tighter bound (`1.15`) + mutated `a = 4` (`[-0.20, 0, 0.45, -0.60]`) | **Controllable simultaneous boundary + partial action shift** where exact `H=3` oracle solves all 6 episodes cleanly |
| **S3** | `Cluster_D` | Non-isomorphic incompatible `A_CLUSTER_D`, `B_CLUSTER_D` | Non-regression of negative-transfer rejection (`0` harmful transfer) |
| **S4** | `Cluster_E` *(new)* | Telemetry rotation (`seed 1905`) + offset (`+0.30`) + tighter bound (`1.15`), **0 mutated actions** | Isolates pure boundary-clipping robustness from action mutation |

---

## 3. Locked Pre-Registered Hypotheses (`P19C-H1`–`P19C-H6`)

All statistical tests use paired two-sided permutation tests ($B = 10{,}000$), paired 95% bootstrap CIs ($B = 5{,}000$), Cohen's $d_z$, seed-level $\text{CVaR}_{20\%}$ ($k = 4$ worst of $20$ seeds), and Holm-Bonferroni correction ($\alpha = 0.05$) within each hypothesis family.

| ID | Research Claim | Primary Metric(s) | Pre-Registered Acceptance Criterion ($n = 20$, seeds `301–320`) |
| :--- | :--- | :--- | :--- |
| **`P19C-H1`** *(Correction A Mechanism)* | Interior-aware + reflection-complete Procrustes (`V1`) eliminates alignment failures on S2 and S4 | (a) Mean Procrustes error $\|\hat{Q} - Q_{\text{true}}\|_F$ vs `V0` on S2 & S4; (b) False `RECONSTRUCT` rate on unchanged actions `{0,1,2,4}` in S2 | `V1` reduces $\|\hat{Q} - Q_{\text{true}}\|_F$ by $\ge 50\%$ on S2 (95% CI $> 0$, Holm $p < 0.05$), achieves `0/20` reflection flips on S2 & S4, and reduces unchanged-action false `RECONSTRUCT` rate on S2 by $\ge 50\%$ vs `V0` |
| **`P19C-H2`** *(Correction B Mechanism)* | Mixed-precision covariance calibration (`V2`) improves S2 operational score & tail risk independently of Procrustes | Mean operational score & seed-level $\text{CVaR}_{20\%}$ of `V2` vs `V0` on S2 | `V2` improves mean S2 score over `V0` (95% CI $> 0$, $p < 0.05$) AND achieves $\text{CVaR}_{20\%}(\text{V2}) \ge \text{CVaR}_{20\%}(\text{V0})$ on S2 without degrading S1 or S3 by $> 2.0$ pts |
| **`P19C-H3`** *(Integrated Resolution of Boundary + Partial Action Shift)* | Integrated `V3` (A + B) resolves simultaneous boundary + partial action shifts on both **S2** (model fidelity `nRMSE`) and **S2b** (controllable operational score, `nRMSE`, and $\text{CVaR}_{20\%}$) | S2 telemetry `nRMSE` vs `V0` & `scratch`; S2b operational score vs `scratch` & `unconditional`, S2b `nRMSE` vs `scratch`, and S2b $\text{CVaR}_{20\%}$ | `V3` beats `V0` and `scratch_caspian` on S2 telemetry `nRMSE`, beats `scratch_caspian` and `unconditional_transfer` on S2b score & `nRMSE` (all 5 paired 95% CIs $> 0$, Holm $p < 0.05$), and achieves $\text{CVaR}_{20\%}(\text{V3}) \ge \text{CVaR}_{20\%}(\text{V0})$ and $> \text{CVaR}_{20\%}(\text{scratch})$ on S2b |
| **`P19C-H4`** *(Boundary-Only Robustness S4)* | Integrated `V3` dominates `V0`, `scratch_caspian`, and `unconditional_transfer` on pure boundary tightening (S4, `N = 40`) | Mean operational score, telemetry `nRMSE`, and $\text{CVaR}_{20\%}$ on S4 | `V3` beats `scratch_caspian` and `unconditional_transfer` on S4 operational score and `nRMSE` (all 95% CIs $> 0$, Holm $p < 0.05$), and achieves $\text{CVaR}_{20\%}(\text{V3}) \ge \text{CVaR}_{20\%}(\text{V0})$ |
| **`P19C-H5`** *(Zero Regression on S1 & S3)* | Integrated `V3` preserves full Phase 19B performance on S1 (representation shift) and S3 (incompatible rejection) | S1 score & `nRMSE` non-inferiority vs `V0` ($\delta_{\text{NI}} = -5.0$ pts); S3 rejection vs `unconditional_transfer` & zero harmful transfer vs `scratch_caspian` | On S1: `V3` beats `scratch_caspian` (Holm $p < 0.05$) and is non-inferior to `V0` (95% CI lower bound $> -5.0$); On S3: `V3` beats `unconditional_transfer` (Holm $p < 0.05$) and stays within `10.0` pts of `scratch_caspian` ($\Delta \ge -10.0$) |
| **`P19C-H6`** *(Integrity, Compute & Determinism)* | Backward compatibility, zero leakage, bounded compute, determinism | Existing `204` unit tests pass unmodified; `determinism_diff == 0.0`; inference `< 15 ms/step`; target adapt `< 2000 ms`; `0` AST violations | All `204+` tests pass (`0` failures), `determinism_diff == 0.0`, inference `< 15 ms/step`, target adapt `< 2000 ms`, `0` AST firewall violations |
