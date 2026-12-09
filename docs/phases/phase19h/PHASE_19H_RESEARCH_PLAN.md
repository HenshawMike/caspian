# Phase 19H — Research Plan
## Uncertainty Model Adequacy & Statistical Robustness Investigation

**Branch:** `feature/phase-19h-uncertainty-adequacy` (created from `2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee`)
**Status:** Stage 1: research design only. No experiments run, no model code changed.
**Companion documents:**
- [PHASE_19H_MATHEMATICAL_ANALYSIS.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_MATHEMATICAL_ANALYSIS.md)
- [PHASE_19H_EXPERIMENT_REGISTRY.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_EXPERIMENT_REGISTRY.md)
- Predecessor audit: [PHASE_19G_FORENSIC_AUDIT.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19g/PHASE_19G_FORENSIC_AUDIT.md)

---

## 1. Provenance and Preservation Governance

### 1.1 Verified baseline (checked 2026-12-01 before branching)

| Item | Expected | Observed |
| :--- | :--- | :--- |
| Source branch | `feature/phase-19g-foundational-consolidation` | matched |
| Phase 19G Stage D commit | `2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee` | matched (still pinned after branching) |
| Frozen model base | `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` | matched (`HEAD~1`) |
| Stage D raw JSON SHA-256 | `091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4` | matched |
| Tracked-file diff | empty | empty |

The four Phase 19G forensic-audit files are still **untracked** in the working tree (`reports/phase19g/PHASE_19G_FORENSIC_AUDIT.md`, `experiments/audit_phase19g.py`, `logs/phase19g/p19g_forensic_audit_results.json`, `docs/phase19g/PHASE_19G_AUDIT_SUMMARY.docx`). Phase 19H does not commit them. Where and how to commit them is a separate decision for the Phase 19G merge review.

### 1.2 Preservation rules for all Phase 19H stages

1. **Frozen code.** `models/probabilistic_diagnostics.py`, `models/transfer_decision.py` and `models/world_model.py` at `dcc4d68` are not edited. Any candidate correction goes in a **new module** (proposed: `models/uncertainty_adequacy.py`) or behind an opt-in flag whose default reproduces Phase 19G bit-for-bit. A regression test (Stage 2) will assert that the default path still reproduces the Stage D seed-451 determinism record.
2. **Historical artifacts.** Nothing under `logs/phase19*/`, `docs/CSP-P19*.docx`, `docs/phase19g/EXPERIMENT_REGISTRY.md` or `reports/phase19g/` is modified.
3. **Seeds 451–470.** These are spent confirmatory seeds. Phase 19H may use them only for **diagnostic replay of already-reported Phase 19G behaviour**, labelled as such. They are never used for tuning and never counted as independent confirmatory evidence for any Phase 19H hypothesis.
4. **Registered thresholds and hypotheses.** `P19G-H1…H8` and their verdicts stand. Phase 19H does not re-score them. It registers new, separately numbered hypotheses (`P19H-H*`).
5. **Governance.** No merge to `main` and no Phase 20 work until the Phase 19H confirmatory stage and its own investigation are complete and reviewed.

---

## 2. Research Questions

**Primary question.** Does the Phase 19G probabilistic transfer framework know what it claims to know about uncertainty? In particular, does it get more confident with more target data even when its model is systematically wrong?

The forensic audit found five limitations. Each maps to one investigation:

| Inv. | Audit finding | Core research question |
| :---: | :--- | :--- |
| **A** | `C2` offset error is underestimated by 1.18× at N=40 and 1.90× at N=120 | Does the alignment information matrix count shared source-model information N times? If so, what is the correct uncertainty for a target estimate that depends on one shared, estimated source model? |
| **B** | Inward bias on verified source faces is 9.39× the reported `src_sigma_bnd`; 10/10 non-`repr_shift` false positives are `z_expand` alarms | What causes the inward bias: estimator bias, limited source exploration, geometric misspecification, orientation error, or an interaction? Is the `z_expand` statistic valid under the null? |
| **C** | Covered ECE rises 0.0176 → 0.0722 → 0.0917 from N=40 to 120 | Is `prob_bnd` a probability at all? Which part of the pipeline causes calibration to get worse as N grows? |
| **D** | `P19G-H5` NOT MET; 9 covered `C6` FNs; `C5` abstentions on seeds 454 and 466 | Is the abstention policy too conservative, or is it correctly flagging missing evidence? Can a decision-theoretic rule increase useful transfer without increasing harmful transfer? |
| **E** | `0/20` cited as evidence for H2; H7 Monte Carlo test used an idealized model | What do H2 and H7 actually support, and what sample sizes and stress conditions would support stronger claims? |

---

## 3. Investigation Designs (summary; full protocols in the registry)

### Investigation A: Shared source-parameter epistemic uncertainty
- **Analytical work:** Write down the joint covariance of target residuals when they share one estimated source model. Show which off-diagonal terms the current `I_joint = Σ_i w_i J_iᵀ C_i⁻¹ J_i` (`models/probabilistic_diagnostics.py:431–450`) leaves out. Derive three candidate formulations (WLS sandwich with a shared-source term, marginal/Schur-complement Fisher, and an empirical variance-component check). None is assumed correct in advance.
- **Empirical work:** A nested design with **independent source datasets × independent target datasets per source** at N ∈ {40, 80, 120} and source budget N_src ∈ {150, 350, 1000}. Ground-truth offsets come from the known simulator embedding, the same construction used in Audit B. Measure empirical RMSE against predicted σ, 68/95/99.7% interval coverage, and the between-source vs within-source variance split.

### Investigation B: Source geometry and boundary bias
- **Analytical work:** A support-function analysis of a hypercube viewed along a tilted, learned frame `U_box`, plus an audit of `_fit_orthogonal_box_boundary` (`models/world_model.py:295–401`) and the contact metadata (`world_model.py:1073–1092`). Derive the null distribution of the `z_expand` statistic (`probabilistic_diagnostics.py:815–832`).
- **Empirical work:** A controlled synthetic factorial with known geometry: tilt angle, source budget, exploration policy, and an oracle-vs-learned `U_box`. This separates the five candidate causes. Then measure false expansion alarms across N with the frozen rule and with alternative null-calibrated rules. Inflating `src_sigma_bnd` is **not** an admissible fix.

### Investigation C: Probability calibration
- **Analytical work:** Classify each output as a test statistic, a compatibility score, or a calibrated probability. Explain from first principles why the fixed logistic map `σ(0.85·(z−3.2))` (`experiments/phase19g_stage_d.py:100–104`) cannot stay calibrated as the null distribution of `max_z` moves with N. Explain why imputing `0.50` for abstentions distorts all-trial metrics.
- **Empirical work:** Reliability diagrams, Brier score with its Murphy decomposition, ECE with bootstrap CIs, and calibration under shift (`U1–U3`). Calibrators are fit **only** on exploratory data and evaluated on confirmatory data.

### Investigation D: Abstention and transfer utility
- **Analytical work:** Trace `C5` seeds 454 and 466 through the 35th-percentile compatibility statistic (`probabilistic_diagnostics.py:651–657`) and show how heavy wall clipping can push that quantile past the χ² threshold. Trace why `z_span` never fires on the 9 covered `C6` FNs. Characterise which conditions in `TransferDecisionEngine` are structurally insensitive to `boundary_status` (`models/transfer_decision.py:421–466`).
- **Empirical work:** Compare the frozen gate with alternative gates (for example, interior-responsibility-weighted compatibility) on selective risk, `C5`/`C6` recall, **harmful transfer** (hard constraint: no increase on `C7`/`C7b`/`U3`) and paired utility on a **fixed, full denominator**. Abstention is scored at its actual executed outcome, never imputed.

### Investigation E: External validity
- **Analytical work:** Exact Wilson and Clopper–Pearson bounds for `0/n` and the required sample sizes. List each idealization in `_check_scale_invariance_and_mc` (`phase19g_stage_d.py:342–357`).
- **Empirical work:** (i) A powered non-isomorphic false-positive study (n = 75 independent seeds); (ii) a stepwise stress test that removes one H7 idealization at a time.

---

## 4. Epistemic Classification Standard

Every claim in every Phase 19H document carries one of these tags:

| Tag | Meaning | Evidence required |
| :--- | :--- | :--- |
| **[VERIFIED-MATH]** | Follows from the equations or the code as written | Derivation plus a line reference; a unit test where practical |
| **[EXP-SUPPORTED]** | Supported by data that already exists (Phase 19G Stage D / forensic audit) or by future Phase 19H runs | Data path, sample size, CI |
| **[HYPOTHESIS]** | A plausible mechanism not yet tested | Must have a registered test in the registry |
| **[PROPOSED-CORRECTION]** | A candidate architectural change | Must not be implemented before review; must be compared against the frozen baseline |

Findings from the Phase 19G forensic audit that relied on **replay of seeds 451–470** are tagged [EXP-SUPPORTED, diagnostic replay] and are not treated as independent confirmation.

---

## 5. Staged Execution and Review Gates

```mermaid
flowchart LR
    S1["Stage 1: Plan, math, registry"] --> G1{"User review"}
    G1 -->|approved| S2["Stage 2: Exploratory scripts, tests, candidate corrections on exploratory seeds"]
    S2 --> G2{"User review and registry lock"}
    G2 -->|approved| S3["Stage 3: Locked confirmatory run on disjoint seeds"]
    S3 --> S4["Stage 4: Investigation, forensic report, DOCX, curriculum"]
    S4 --> G3{"Merge review"}
```

| Stage | Contents | Seeds | Gate |
| :--- | :--- | :--- | :--- |
| **1 (this stage)** | Research plan, mathematical analysis, experiment registry | none | **Stop for user review** |
| **2** | `experiments/phase19h_investigations.py` (one entry point per investigation), `tests/test_phase19h.py`, candidate modules behind flags, exploratory results in `logs/phase19h/` | `7101–7150`, `7201–7220 × 7301–7310`; diagnostic replay of 451–470 allowed | Review of exploratory results; registry thresholds locked by commit **before** any Stage 3 seed is touched |
| **3** | Locked confirmatory execution | `501–530`, `551–625`, `641–655 × 661–670` | Results committed with SHA-256 hashes |
| **4** | `experiments/analyze_phase19h.py`, `experiments/investigation.py` update, `docs/phase19h/INVESTIGATION.md`, `PHASE_19H_FORENSIC_REPORT.md`, `docs/CSP-P19H-E001.docx`, curriculum update | n/a | Merge review |

The commit discipline follows `AGENTS.md`: a Stage A commit (registry + code + tests) before confirmatory seeds; a Stage B commit (results + analysis + report); a Stage C commit (investigation + curriculum).

---

## 6. Deliverables Checklist

| # | Deliverable | Stage | Status |
| :-: | :--- | :-: | :--- |
| 1 | `docs/phase19h/PHASE_19H_RESEARCH_PLAN.md` | 1 | this document |
| 2 | `docs/phase19h/PHASE_19H_MATHEMATICAL_ANALYSIS.md` | 1 | drafted |
| 3 | `docs/phase19h/PHASE_19H_EXPERIMENT_REGISTRY.md` | 1 | drafted (thresholds provisional until the Stage 2 lock) |
| 4 | Investigation scripts (`experiments/phase19h_*.py`) | 2–3 | not started |
| 5 | Unit tests (`tests/test_phase19h.py`) | 2 | not started |
| 6 | Machine-readable results (`logs/phase19h/*.json`) | 2–3 | not started |
| 7 | `reports/phase19h/PHASE_19H_FORENSIC_REPORT.md` | 4 | not started |
| 8 | `docs/CSP-P19H-E001.docx` | 4 | not started |

---

## 7. Risk Register

| Risk | Consequence | Mitigation |
| :--- | :--- | :--- |
| A correction is "validated" because it suppresses false positives, not because it is correct | Repeats the threshold-tuning failure mode | Corrections are judged first on **uncertainty coverage against ground truth** (Inv. A/B). Benchmark FPR is secondary. |
| Ground-truth offset/boundary construction is itself wrong | Wrong conclusions in A and B | Stage 2 unit test: the ground-truth map must reproduce the noiseless simulator to < 1e-10 before it is used. |
| Exploratory/confirmatory leakage | Inflated confirmatory evidence | Disjoint seed ranges (verified against all 20 prior logs); thresholds locked by commit before Stage 3. |
| Shared-source correction causes C7 compatibility inflation | Harmful transfer | Safeguard C is kept: no target residuals in alignment covariance. C7/C7b/U3 harmful transfer is a hard constraint. |
| Correct uncertainty makes the system abstain much more | Lower coverage, more `NOT MET` results | Reported honestly. More abstention under genuine uncertainty is an acceptable outcome. |
| Compute cost of nested designs | Long runs | Budget estimated in the registry; nested grids run in parallel with deterministic seeding. |
| Only a 4D linear simulator is used | Limited external validity | Stated as a scope limit; nothing generalizes beyond the tested family without new evidence. |
