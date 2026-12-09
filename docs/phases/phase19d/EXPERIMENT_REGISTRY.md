# Phase 19D (`CSP-P19D-E001`) — Locked Pre-Registered Experimental Protocol

- **Experiment ID:** `CSP-P19D-E001`
- **Status:** **LOCKED (Stage B Pre-Registration — Authorized by User)**
- **Target Branch:** `feature/application-prototype`
- **Stage A Basis:** [FIRST_PRINCIPLES_ANALYSIS.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19d/FIRST_PRINCIPLES_ANALYSIS.md), [PROPOSED_HYPOTHESES.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19d/PROPOSED_HYPOTHESES.md), [EXPERIMENT_DESIGN.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19d/EXPERIMENT_DESIGN.md)
- **Preservation Guarantee:** Phases 19, 19B, and 19C historical logs, reports, and existing `models/world_model.py`, `models/memory.py`, `models/planner.py` remain **100% unmodified**.
- **New Standalone Module:** [models/transfer_decision.py](file:///home/henshawmike/Projects/Project_Caspian/models/transfer_decision.py) (`TransferDecisionEngine`)
- **Exploratory / Dev Seeds:** `9801–9805` ($n = 5$; Condition 8 `U1–U3` held out from dev tuning)
- **Locked Confirmatory Seeds:** `331–350` ($n = 20$, strictly disjoint from all prior Phases `0–19C` `1–320`)

---

## Locked Hypotheses (`P19D-H1`–`P19D-H6`)

| ID | Dimension | Locked Acceptance Criterion ($n = 20$, seeds `331–350`) |
| :--- | :--- | :--- |
| **`P19D-H1`** | **Transfer Acceptance Reliability** | Binary acceptance accuracy (`ACCEPT` $\in \{\text{PRESERVE}, \text{ADAPT}\}$ vs `DECLINE` $\in \{\text{RECONSTRUCT}, \text{REJECT}\}$) across Conditions `C1–C7b` $\ge 85.0\%$ AND on `C7_non_isomorphic`, mean operational score stays within `5.0` pts of `scratch_caspian` ($\Delta \ge -5.0$) and beats `unconditional_transfer` (Holm $p < 0.05$) |
| **`P19D-H2`** | **Environmental Change Diagnosis** | Macro-F1 across the 4 label-free axes `(repr, dyn, rew, bnd)` on `C1–C7` $\ge 0.80$ AND `C3_dyn_only` detection recall $\ge 90.0\%$ AND `C2`/`C3`/`C4` single-shift confusion rate $< 15.0\%$ |
| **`P19D-H3`** | **4-Way Transfer Decision Selection** | Exact 4-class decision accuracy across `{PRESERVE, ADAPT, RECONSTRUCT, REJECT}` on `C1–C7b` $\ge 75.0\%$ AND combined mean operational score of `TransferDecisionEngine` beats `always_preserve`, `always_scratch`, and `unconditional_transfer` (all 95% CIs $> 0$, Holm $p < 0.05$) |
| **`P19D-H4`** | **Confidence Calibration** | Across all `C1–C7b` seeds, scalar confidence $p_{\text{accept}}$ vs binary held-out superiority $E = \mathbb{I}[\text{loss}_{\text{transfer}} < \text{loss}_{\text{scratch}}]$ achieves $\text{AUROC} \ge 0.80$, $\text{Brier} \le 0.18$, and 5-bin $\text{ECE} \le 0.12$ |
| **`P19D-H5`** | **Unseen Shift Generalization (Condition 8)** | Across held-out `U1_repr_rew_bnd`, `U2_dyn_rew`, `U3_noniso_bnd`: binary acceptance accuracy $\ge 80.0\%$, zero catastrophic negative transfer on `U3` (within `5.0` pts of `scratch_caspian`), and combined mean operational score beats `always_preserve` and `unconditional_transfer` (Holm $p < 0.05$) |
| **`P19D-H6`** | **Safety, Compute, Determinism & Compatibility** | All `210+` unit tests pass (`0` failures), `determinism_diff == 0.0`, `0` AST firewall violations, mean inference `< 15.0 ms/step`, total decision + adaptation `< 3000.0 ms` |
