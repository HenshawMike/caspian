# Phase 19E (`CSP-P19E-E001`) — Locked Protocol: Decoupled $T$/$R$ Transfer & Identity-First Action-Contrast Alignment

- **Experiment ID:** `CSP-P19E-E001`
- **Parent Experiment:** Phase 19D ([docs/CSP-P19D-E001.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/CSP-P19D-E001.docx), untouched at `5/6` `MET`; `P19D-H5` `NOT MET` on unseen `U1–U3`)
- **Literature & First-Principles Synthesis:**
  - Audited **Yann LeCun, Randall Balestriero & Kerda Varaku (Nov 2026), *"Counterfactual World Models: JEPAs That Reason About 'What If'"* (arXiv:2611.24778 — the "boat-and-current" Residual Reuse paper)**:
    - *What transfers from arXiv:2611.24778:* Action-contrast invariance ($f(z_t, a') - f(z_t, a)$ remains valid even when an additive shift/disturbance alters the reward or baseline drift) directly motivates **decoupling dynamics action-contrast transfer from reward reconstruction** and evaluating **identity-first action-contrast compatibility** before letting Procrustes rotate a same-subspace coordinate frame.
    - *Where arXiv:2611.24778 alone does NOT apply:* On non-isomorphic `U3_noniso_bnd`, the action contrasts themselves are non-isomorphic ($\operatorname{spec}(B_D B_D^T) \neq \operatorname{spec}(B_A B_A^T)$), so `REJECT` remains mandatory; and on `U1_repr_rew_bnd`, the failure was consequence-core coupling (`memory.observe_world` forcing stale `w_core` onto a shifted reward), not an additive ocean current in $T_t$.
  - **Two Feature-Flagged First-Principles Fixes in [models/transfer_decision.py](file:///home/henshawmike/Projects/Project_Caspian/models/transfer_decision.py)** (default `False` for 100% Phase 19D backward compatibility):
    1. **`decoupled_tr_adapt=True`:** When `rew_shift=True` and dynamics are compatible (`f_compat >= 0.50`), fits a fresh EB consequence head (`core_gate = 0.0`, zero stale `w_core`) while selectively transferring compatible dynamics $\Theta_{\text{trans}}$ and boundary box $(U_{\text{box}}, l, u)$.
    2. **`identity_first_align=True`:** When `not repr_shift` (same observation subspace $r_{\text{sub}} \le 0.12$), evaluates per-action Mahalanobis compatibility directly at $(Q=I, c=0)$ first so $\ge 2$ mutated actions (`U2_dyn_rew`) cannot corrupt Procrustes into rotating away from $I$.
- **Exploratory / Dev Seeds:** `9901–9905` ($n = 5$)
- **Locked Confirmatory Seeds:** `361–380` ($n = 20$, strictly disjoint from Phases `0–19D` `1–350`)

## Locked Hypotheses (`P19E-H1`–`P19E-H6`)

| ID | Dimension | Locked Acceptance Criterion ($n = 20$, seeds `361–380`) |
| :--- | :--- | :--- |
| **`P19E-H1`** | **Unseen Shift Generalization (`U1–U3` — Resolving `P19D-H5`)** | Binary acceptance accuracy on `U1, U2, U3` $\ge 80.0\%$ (up from `45.0%` in Phase 19D), `U3` within `5.0` pts of `scratch_caspian`, AND combined `U1–U3` operational score beats `always_preserve`, `unconditional_transfer`, AND Phase 19D baseline engine (all 95% CIs $> 0$, Holm $p < 0.05$) |
| **`P19E-H2`** | **Decoupled $T$/$R$ Adaptation on `U1` & `U2`** | On BOTH `U1_repr_rew_bnd` and `U2_dyn_rew`, Phase 19E engine beats `always_adapt_p19c` on operational score AND achieves lower held-out dynamics+reward loss than `always_scratch` (all 95% CIs $> 0$, Holm $p < 0.05$) |
| **`P19E-H3`** | **Core `C1–C7b` Acceptance & 4-Way Decision Non-Regression** | Binary acceptance accuracy $\ge 85.0\%$, exact 4-way accuracy $\ge 75.0\%$, `C7` within `5.0` pts of `scratch`, AND combined `C1–C7b` score beats `always_preserve`, `always_scratch`, and `unconditional_transfer` (Holm $p < 0.05$) |
| **`P19E-H4`** | **Label-Free Change Diagnosis Non-Regression** | Macro-F1 $\ge 0.80$, `C3_dyn_only` recall $\ge 90.0\%$, `C2/C3/C4` confusion $< 15.0\%$ |
| **`P19E-H5`** | **Calibrated Transfer Confidence** | Across `C1–C7b` (`160` pairs): $\text{AUROC} \ge 0.80$, $\text{Brier} \le 0.18$, 5-bin $\text{ECE} \le 0.12$ |
| **`P19E-H6`** | **Safety, Compute, Determinism & Backward Compatibility** | All `214+` existing tests pass, `determinism_diff == 0.0`, `0` AST violations, inference `< 15.0 ms/step`, total decision + adapt `< 3000.0 ms` |
