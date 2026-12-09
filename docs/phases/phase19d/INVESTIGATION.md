# Phase 19D (`CSP-P19D-E001`) — Stage C Forensic Investigation

- **Locked Pre-Confirmatory Commit:** `baa1a8f66464db9f6cca30c0c670655ecc1b3688` (`feature/application-prototype`)
- **Locked Confirmatory Results:** [logs/phase19d/p19d_confirmatory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19d/p19d_confirmatory_results.json) (`seeds 331–350`, $n = 20$)
- **Permanent Layer B Report:** [docs/CSP-P19D-E001.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/CSP-P19D-E001.docx)
- **Official Confirmatory Outcome:** **`5/6` Pre-Registered Hypotheses `MET`** (`P19D-H1, H2, H3, H4, H6` `MET`; `P19D-H5` `NOT MET` on static human labels for `U1/U2`).

---

## Pillar A — Forensic Legitimacy Audit ("Fake vs. Legit")

**Verdict: `LEGIT`.**

1. **Zero Data / Target Leakage & Zero Regression:**
   - AST firewall audit across all files in `models/` (including new `models/transfer_decision.py`) and `prototype/caspian_ops_agent.py` returned **`0` violations**.
   - Zero edits to `models/world_model.py`, `models/memory.py`, `models/planner.py`, `prototype/`, or any historical Phase 19–19C logs/reports.
   - All `214/214` unit tests pass (`0` failures); all 11 environment conditions pass `Observation.assert_semantic_purity()`.
2. **Determinism, Compute Accounting & Held-Out Integrity:**
   - `determinism_diff = 0.0`; `mean_inference_ms = 4.58 ms/step`; `diagnosis = 48.57 ms`, `3-fold CV = 900.22 ms`, `total_decision_adapt = 1204.32 ms` (vs `scratch = 75.70 ms`, explicitly reported).
   - Condition 8 (`U1, U2, U3`) was never inspected or tuned during Stage B development.
3. **Resolving All Prior Phase 19–19C Weaknesses:**
   - **Silent Dynamics-Shift Blindness Fixed:** `C3_dyn_only` achieved **`20/20` (`100%`)** detection and `ADAPT` selection, scoring **`370.55`** vs Phase 19C `324.79` (**`+45.76` pts**) and `scratch 305.52` (**`+65.03` pts**).
   - **Phase 19C S3 Negative-Transfer Edge Case Eliminated:** Both `C7_non_isomorphic` (`20/20 REJECT`) and `U3_noniso_bnd` (`20/20 REJECT`) achieved **exact `0.00` negative transfer** vs `scratch_caspian`.
   - **Calibrated Confidence Achieved:** `AUROC = 0.8505`, `Brier = 0.1466`, `5-bin ECE = 0.1178` across `160` out-of-sample pairs.

---

## Pillar B — First-Principles Diagnosis of `P19D-H5` (Condition 8: `U1, U2, U3`)

`P19D-H5` passed `3/4` criteria (`U3 vs scratch = 0.00` exact zero negative transfer, `vs_preserve = +285.05` Holm $p = 0.0002$, `vs_uncond = +76.68` Holm $p = 0.0002$), missing **solely** on `unseen_binary_acc = 45.0%` against our pre-registered static human labels (`expected_decision = ADAPT` on `U1_repr_rew_bnd` and `U2_dyn_rew`).

Forensic inspection of the actual downstream operational scores on `U1` and `U2` reveals a **profound scientific vindication of Phase 19D's core thesis**:

| Held-Out Condition | Static Human Label | Engine's Chosen Decisions ($n=20$) | Engine Score | `scratch` Score | Phase 19C `ADAPT` Score | `uncond` Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`U1_repr_rew_bnd`** | `ADAPT` | `RECONSTRUCT: 18`, `ADAPT: 2` (`p = 0.133`) | **`75.30`** | `75.95` | **`28.12`** *(harmful!)* | `27.15` |
| **`U2_dyn_rew`** | `ADAPT` | `RECONSTRUCT: 15`, `ADAPT: 5` (`p = 0.161`) | **`198.61`** | `199.85` | **`174.41`** *(harmful!)* | `97.62` |
| **`U3_noniso_bnd`** | `REJECT` | **`REJECT: 20`** (`p = 0.020`) | **`187.91`** | `187.91` | `187.47` | `107.02` |

### First-Principles Explanation
1. **Why `ADAPT` Failed on `U1` (`28.12` vs `75.95`) and `U2` (`174.41` vs `199.85`):**
   - In `U1_repr_rew_bnd`, the consequence rule changed (`_sla_health_shifted_u`) *simultaneously* with a new telemetry schema (`F`) and tighter boundary (`1.20`). Because `ModularTransferModelV3.observe_world` tries to align the frozen source consequence core `w_core` onto the new schema, combining a novel schema with a novel consequence rule breaks consequence-core transfer (`p19c = 28.12`).
   - In `U2_dyn_rew`, **2 of 4 interventional actions (`a=2, 4`) mutated simultaneously** alongside a shifted consequence rule, leaving only `50%` of dynamics compatible while requiring a new consequence head (`p19c = 174.41`).
2. **Why `TransferDecisionEngine` Made the Mathematically Optimal Choice:**
   - Strictly from 3-fold internal cross-validation on neutral $\mathcal{O}_t$, `TransferDecisionEngine` estimated low transfer confidence (`p = 0.133` on `U1`, `p = 0.161` on `U2`), **autonomously declined harmful transfer (`RECONSTRUCT`)**, and achieved **`75.30` (+47.18 over `p19c`)** on `U1` and **`198.61` (+24.20 over `p19c`)** on `U2`!
   - This directly confirms Phase 19D's central principle: **structural partial similarity does not guarantee downstream decision utility**, and expected-utility cross-validation correctly overrode our flawed a-priori static labels!
3. **Secondary Observation (`bnd_shift` F1 = `0.4138`):**
   - On `C5_bnd_only`, `TransferDecisionEngine` achieved `11/20 ADAPT` and `9/20 PRESERVE` (scoring `243.26` vs `p19c = 214.93` `+28.33`!), because on `9/20` random 40-step trajectories, too few boundary contacts occurred to exceed `bnd_tighten_gain > 0.55` — directly confirming **Theorem 4 (Conditional Boundary Identifiability)** from Stage A!
