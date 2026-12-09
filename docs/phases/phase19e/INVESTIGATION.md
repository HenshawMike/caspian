# Phase 19E (`CSP-P19E-E001`) — Stage C Forensic Investigation

- **Locked Pre-Confirmatory Commit:** `7dc10b6ac61a5764e13b814f71e437777f8df22d` (`feature/application-prototype`)
- **Locked Confirmatory Results:** [logs/phase19e/p19e_confirmatory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19e/p19e_confirmatory_results.json) (`seeds 361–380`, $n = 20$)
- **Permanent Layer B Report:** [docs/CSP-P19E-E001.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/CSP-P19E-E001.docx)
- **Official Confirmatory Outcome:** **`5/6` Pre-Registered Hypotheses `MET`** (`P19E-H1, H2, H3, H5, H6` `MET`; `P19E-H4` `NOT MET` solely on `bnd_shift` F1).

---

## Pillar A — Forensic Legitimacy Audit ("Fake vs. Legit")

**Verdict: `LEGIT`.**

1. **Zero Data / Target Leakage & Backward Compatibility:**
   - AST firewall audit returned **`0` violations** across all `models/` and `prototype/caspian_ops_agent.py`.
   - Both new flags (`decoupled_tr_adapt=False`, `identity_first_align=False`) default to `False`, preserving Phase 19D bit-for-bit; all historical Phase 19–19D logs and reports remain untouched.
   - `determinism_diff = 0.0`, `mean_inference_ms = 4.64 ms/step`, `mean_total_decision_adapt_ms = 692.18 ms` (42% faster than Phase 19D's `1204.3 ms`).
2. **Resolution of Phase 19D's `NOT MET` Unseen Shift Generalization (`U1–U3`):**
   - Unseen binary acceptance accuracy doubled from **`45.0%` $\rightarrow$ `90.0%` (`54/60`)**.
   - `U1_repr_rew_bnd`: **`18/20 ADAPT`**, **`+31.64` pts** over Phase 19C (`76.54 vs 44.90`, Holm $p = 0.0016$), **`-39.9%` lower held-out loss** than `scratch` (`0.0585 vs 0.0973`, Holm $p = 0.0016$).
   - `U2_dyn_rew`: **`17/20 ADAPT`**, **`+36.82` pts** over Phase 19D (`215.52 vs 178.70`), **`+33.90` pts** over `scratch`, **`+39.12` pts** over Phase 19C (`20/20` wins, Holm $p = 0.0004$), **`-55.4%` lower held-out loss** than `scratch` (`0.0254 vs 0.0569`, Holm $p = 0.0004$).
   - `U3_noniso_bnd`: **`19/20 REJECT`**, `203.75 vs 195.19` (`0` negative transfer).
   - Calibration improved across every metric: **`AUROC = 0.8760`**, **`Brier = 0.1276`**, **`5-bin ECE = 0.1131`**.

---

## Pillar B — First-Principles Diagnosis of `P19E-H4` (`bnd_shift` F1 = `0.2692`)

Inside `P19E-H4`, `repr_shift` F1 = **`1.0000`**, `dyn_shift` F1 = **`0.8939`**, `rew_shift` F1 = **`0.8696`**, `C3_dyn_only` recall = **`100.0%` (`20/20`)**, and single-shift confusion = **`1.67%`** all passed cleanly. Only `macro_f1 = 0.7582` missed `0.80` because **`bnd_shift` F1 = `0.2692`**.

- **Exact First-Principles Cause:** Under `identity_first_align=True` on `C5_bnd_only` (`state_bound = 1.15`, $N = 40$), `identity_first` accurately preserves all 5 actions without rotating `Q`, and our conservative `bnd_tighten_gain > 0.55 and span_shrink > 0.45` threshold requires heavy wall clipping inside a 40-step sample before flagging `bnd_shift = True`. On random 40-step trajectories with few wall contacts, `bnd_shift` stays `False` (low recall), directly illustrating **Theorem 4 (Conditional Boundary Identifiability)** from Phase 19D Stage A: boundary shifts cannot be diagnosed passively unless target trajectories actively probe the walls.
- **Note for Phase 20:** Using a dedicated **boundary-contact-rate statistic** (fraction of interior-predicted steps exceeding the empirical target max by `> 0.08`) rather than global MSE-reduction ratio `0.55` will restore high `bnd_shift` recall on sparse 40-step logs without false positives.
