# Phase 19F (`CSP-P19F-E001`) — Stage E Locked Pre-Registered Confirmatory Protocol

- **Experiment ID:** `CSP-P19F-E001`
- **Status:** **LOCKED (Stage E Pre-Registration — Code & Protocol Frozen Before Confirmatory Execution)**
- **Target Branch:** `feature/application-prototype`
- **New Standalone Module:** [models/constraint_inference.py](file:///home/henshawmike/Projects/Project_Caspian/models/constraint_inference.py) (`ConstraintInferenceModule`, feature-flagged via `use_constraint_inference=False` default in `models/transfer_decision.py`)
- **Exploratory Seeds (Stage B/C/D ONLY):** `9951–9965` ($n = 15$)
- **Locked Confirmatory Seeds (Stage E ONLY):** `391–410` ($n = 20$, strictly disjoint from all prior Phases `0–19E` `1–380` and exploratory seeds `9001–9965`)
- **Confirmatory Baselines Retained:** `M0_current_19e`, `M1_direct_contact`, `M2_transition_residual`, `M3_reachability_support` *(failed baseline retained)*, `M4_action_contrast_truncation`, and **`M5_constraint_inference`** (new combined module).

---

## Locked Confirmatory Hypotheses (`P19F-H1`–`P19F-H6`)

All paired statistical tests use two-sided paired permutation tests ($B = 10{,}000$), paired 95% bootstrap CIs ($B = 5{,}000$), Cohen's $d_z$, and Holm-Bonferroni correction ($\alpha = 0.05$) within each hypothesis family.

| ID | Research Dimension | Locked Acceptance Criterion ($n = 20$, seeds `391–410`) |
| :--- | :--- | :--- |
| **`P19F-H1`** | **Boundary Detection & Recall Under Identifiable Contacts** | Across Stage C 2×2 suite (`C00, C10, C01, C11_same, C11_repr`, `100` trials): `M5_constraint_inference` achieves **`F1 >= 0.85`**, **`Recall >= 0.85`**, and strictly beats `M0_current_19e` on per-seed F1/accuracy (paired 95% CI $> 0$, Holm $p < 0.05$) with mean detection latency `< 20.0` steps |
| **`P19F-H2`** | **Dynamics vs. Constraint Discrimination (Low False Alarms)** | Across Stage C negative trials (`C00_neither` + `C01_dyn_only`, `40` trials): `M5_constraint_inference` achieves **`FPR <= 0.15`** (strictly beating failed baseline `M3_reachability_support`) AND on `C01_dyn_only` specifically achieves `FPR <= 0.20` (no systematic confusion of dynamics change with boundary change) |
| **`P19F-H3`** | **Zero-Contact Abstention & Observability Calibration** | Across Stage B observability suite (`B1_high`, `B2_low`, `B3_zero`, `120` trials): `M5_constraint_inference` achieves **`>= 95.0%` `INSUFFICIENT_EVIDENCE`** on `B3_zero_contact` (`40` trials, vs `0%` for `M0` and `M3`), **`F1 >= 0.88`** on `B1+B2`, and **`Brier <= 0.10`**, **`5-bin ECE <= 0.12`** |
| **`P19F-H4`** | **Calibration & Probability Reliability (Stage C)** | Across Stage C 2×2 trials (`100` trials): `M5_constraint_inference` achieves **`Brier <= 0.10`** (strictly lower than `M0_current_19e` and `M3_reachability_support`) and **`5-bin ECE <= 0.12`** |
| **`P19F-H5`** | **Downstream Transfer Performance & Safety** | Integrating `use_constraint_inference=True` into `TransferDecisionEngine(decoupled_tr_adapt=True, identity_first_align=True)`: (a) raises Phase 19E's `bnd_shift` F1 on `C1–C7` from `0.2692` to **`>= 0.80`** and Macro-F1 across all 4 axes to **`>= 0.88`**; (b) maintains or improves combined operational score vs `use_constraint_inference=False` (non-inferior within `-5.0` pts) and beats `always_scratch` (Holm $p < 0.05$); (c) preserves **`0.0` negative transfer** on `C7_non_isomorphic` (within `-5.0` pts of `scratch`) |
| **`P19F-H6`** | **Safety, Compute Cost, Determinism & Backward Compatibility** | All existing + new unit tests pass (`0` failures), `determinism_diff == 0.0`, `0` AST firewall violations, `M5` diagnosis overhead `< 50.0 ms`, and total decision+adapt `< 3000.0 ms` |
