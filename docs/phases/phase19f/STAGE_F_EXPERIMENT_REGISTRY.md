# Phase 19F Stage F (`CSP-P19F-E002`) — Pre-Registered Experiment Registry

## 1. Research Objective & First-Principles Question

**Research Question:** *Can Caspian establish when two internal world representations are sufficiently compatible to permit meaningful constraint comparison, and abstain (`INSUFFICIENT_EVIDENCE`) when that comparison is unjustified?*

In Phase 19F Stage E (`CSP-P19F-E001`), `M5_constraint_inference` passed 5/6 pre-registered hypotheses (`F1 = 0.9508`, `100%` zero-contact abstention), but failed `P19F-H5` (`bnd_shift F1 = 0.7238 < 0.80`) solely because ungated `M5` executed comparative constraint inference on `C7_non_isomorphic` (`18/20` false positives), where no orthogonal alignment $Q \in O(K)$ maps source dynamics to target dynamics (`f_compat < 0.50`).

**Stage F1 Architectural Correction (`M6_compat_gated_constraint_inference`):**
- Precondition: If `f_compat < min_compat_frac` (`0.50`), comparative constraint inference is structurally unidentifiable and MUST NOT be executed.
- Return `INSUFFICIENT_EVIDENCE` (`prob_changed = 0.50`, `confidence = 0.50`, `reason = "incompatible_representation"`). Do NOT silently convert `INSUFFICIENT_EVIDENCE` into `UNCHANGED`.
- Downstream transfer fallback: When `f_compat < min_compat_frac`, `TransferDecisionEngine` executes `REJECT` / `RECONSTRUCT` (zero negative transfer). When `f_compat >= min_compat_frac` and zero boundary contact occurs (`reason = "insufficient_boundary_contact"`), `TransferDecisionEngine` preserves/adapts interior dynamics without spurious boundary-triggered reconstruction while surfacing `boundary_status == "INSUFFICIENT_EVIDENCE"`.

---

## 2. Mechanisms & Ablations Compared (Stage F2)

All mechanisms operate strictly on neutral transitions $(X_t, A_t, X_{t+1}, \Delta E_t)$ with zero semantic labels or oracle access:

| ID | Mechanism | Compatibility Gate | Purpose |
| :--- | :--- | :---: | :--- |
| **`M0`** | Phase 19E legacy heuristic (`use_constraint_inference=False`) | Legacy fallback | Historical reference baseline |
| **`M2`** | Face-level one-sided transition residual (`mechanism="m2"`, ungated) | Off | Isolated & integrated M2 comparison |
| **`M4`** | Wall-directed action-contrast truncation (`mechanism="m4"`, ungated) | Off | Isolated & integrated M4 comparison |
| **`M5`** | Asymmetric M2+M4 constraint inference (`mechanism="m5"`, ungated) | Off | Stage D/E baseline (reproduces C7 FP failure) |
| **`M6`** | **Compatibility-gated constraint inference (`mechanism="m5"`, gated)** | **On (`f_compat >= 0.50`)** | **Primary Stage F confirmatory mechanism** |
| **`M6_m2`** | Compatibility-gated M2 transition residual (`mechanism="m2"`, gated) | On (`f_compat >= 0.50`) | Pre-registered ablation (M2 vs M5 under gate) |

Plus `always_scratch` as the zero-transfer reference for downstream transfer utility and negative-transfer evaluation.

---

## 3. Seed Allocation (Strictly Disjoint)

- **Exploratory Smoke Seeds:** `9971–9975` ($n = 5$) — disjoint from all prior exploratory seeds (`9001–9965`).
- **Locked Confirmatory Seeds:** **`421–440`** ($n = 20$) — strictly disjoint from all prior confirmatory seeds (`1–410`) and smoke seeds (`9001–9975`).
- **No Confirmatory Tuning:** Zero threshold, hyperparameter, or architectural changes are permitted after the Stage A pre-registration commit lock.

---

## 4. Pre-Registered Hypotheses & Acceptance Thresholds (`M6` Primary)

| ID | Hypothesis | Primary Test Statistic $T$ | Confirmatory Acceptance Threshold |
| :--- | :--- | :--- | :--- |
| **`P19F-F-H1`** | **Integrated Boundary Diagnosis & Non-Isomorphic Abstention (`H5` Resolution)** | Downstream 7-condition (`C1–C7`) `bnd_shift` F1, `C7` FPR, and `C7` `INSUFFICIENT_EVIDENCE` abstention rate for `M6` | `bnd_shift F1 >= 0.80` AND `C7_non_isomorphic FPR <= 0.05` AND `C7 INSUFFICIENT_EVIDENCE >= 0.90` AND `Macro-F1 >= 0.85` |
| **`P19F-F-H2`** | **Isolated Dynamics vs. Constraint Separation (Stage C 2×2 + Non-Isomorphic)** | Stage C 2×2 (`C00, C10, C01, C11_same, C11_repr`) F1, FPR, and `C01_dyn_only` FPR for `M6` | `Stage C F1 >= 0.85` AND `Stage C FPR <= 0.15` AND `C01_dyn_only FPR <= 0.15` |
| **`P19F-F-H3`** | **Observability & Zero-Contact Abstention (Stage B)** | `B1+B2` F1 and `B3_zero_contact` `INSUFFICIENT_EVIDENCE` abstention rate for `M6` | `B1+B2 F1 >= 0.85` AND `B3 INSUFFICIENT_EVIDENCE >= 0.90` |
| **`P19F-F-H4`** | **Calibration & Detection Latency** | Stage C Brier score, 5-bin ECE, and mean detection latency (steps) for `M6` | `Brier <= 0.12` AND `ECE <= 0.12` AND `Mean Latency <= 20.0` steps |
| **`P19F-F-H5`** | **Downstream Transfer Utility & Zero Negative Transfer** | Paired mean score gain vs `always_scratch` (Holm-Bonferroni corrected two-sided Wilcoxon $p$), delta vs `M0` / `M5`, and `C7` negative-transfer frequency | `Gain vs scratch >= +20.0` with `Holm p < 0.01`, `Delta vs M0 >= -1.0`, `Delta vs M5 >= -1.0`, AND `C7 negative transfer == 0.0%` |
| **`P19F-F-H6`** | **Computational Overhead, Determinism & Semantic Integrity** | `M6` constraint diagnosis overhead (ms), total adapt latency (ms), inference latency (ms/step), determinism diff, AST semantic firewall violations | `M6 diag <= 5.0 ms`, `total adapt <= 2000 ms`, `inference <= 15 ms/step`, `determinism_diff == 0.0`, `AST violations == 0` |

### Statistical Reporting Protocol
- Report point estimates, 95% percentile bootstrap CIs (`B = 2000` resamples), Cohen's $d$, paired Wilcoxon signed-rank $p$-values with Holm-Bonferroni family-wise error correction across primary comparisons (`M6 vs scratch`, `M6 vs M0`, `M6 vs M5`, `M6 vs M6_m2`).
- Report full confusion matrices (`TP / FP / FN / TN` and 3-way `CHANGED / UNCHANGED / INSUFFICIENT_EVIDENCE` counts) for every mechanism (`M0, M2, M4, M5, M6, M6_m2`) across both isolated and integrated benchmarks.
