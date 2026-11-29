# Phase 19F — Stage D: Constraint Inference Implementation & Exploratory Verification

- **Module Implemented:** [models/constraint_inference.py](file:///home/henshawmike/Projects/Project_Caspian/models/constraint_inference.py) (`ConstraintInferenceModule`)
- **Feature Flag Integration:** `use_constraint_inference: bool = False` in [models/transfer_decision.py](file:///home/henshawmike/Projects/Project_Caspian/models/transfer_decision.py) (default `False` for 100% Phase 19D/19E backward compatibility)
- **Exploratory Verification Script:** [experiments/phase19f_stage_d.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase19f_stage_d.py) (`seeds 9951–9965`, $n = 15$; confirmatory seeds `391–410` untouched)
- **Unit Test Suite:** [tests/test_phase19f.py](file:///home/henshawmike/Projects/Project_Caspian/tests/test_phase19f.py) (`4/4` test suites covering all 12 required dimensions, `0` AST violations)

---

## 1. Two-Stage Decoupled Architecture

1. **Stage 1 — Per-Face Constraint Inference (`align_to_source_box_frame` + `diagnose_from_box_frame`):**
   - Projects neutral transitions into the source orthogonal box-normal frame $V = Z U_{\text{box},s}$ (`r_sub <= 0.12` identity encoding; `r_sub > 0.12` neutral PCA + boundary-aware Procrustes).
   - Filters mutated actions strictly from neutral data via 25th-percentile interior squared residual (`< 0.04`), preventing dynamics shifts (`C01_dyn_only`) from corrupting constraint inference.
   - Infers per-face bounds $(\hat{l}_k, \hat{u}_k)$, interior residual scale $\hat{\sigma}_{\text{int},k}$, outer-region probe count $n_{\text{probes},k}$, and distinct probing action count $n_{\text{acts},k}$.
2. **Stage 2 — Comparative Boundary-Shift Diagnosis (`{CHANGED, UNCHANGED, INSUFFICIENT_EVIDENCE}`):**
   - **Empirical Dependence Audit (`seeds 9951–9965`):** `M2` (face-level one-sided residual $z$-score) and `M4` (wall-directed vs interior action-contrast truncation) exhibit strong positive correlation (**`Pearson r = 0.8854`**, **`85.33%` decision agreement**). Blindly averaging or multiplying probabilities would double-count correlated noise.
   - **Justified Asymmetric Corroboration Fusion Rule (per face $k$):**
     - Declares face $k$ `CHANGED` iff `(z_m2 >= 3.2 AND c_m4 >= 1.55)` OR `(z_m2 >= 5.0 AND c_m4 >= 1.15)` where `M4` requires **physical wall-pileup consistency** (`Vt` terminating within `0.06` of the empirical face while `Vu` crosses it directionally by `> 0.05` on `>= 2` transitions).
     - Calibrated probability shrinks toward `0.50` whenever `M2` and `M4` disagree in sign (epistemic disagreement shrinkage).
   - **Evidence Quality & Abstention Gate:**
     - Declares `UNCHANGED` only when no face is `CHANGED` AND `total_probes >= 4`, `n_faces_probed >= 2` (spatial coverage), AND `n_distinct_probing_actions >= 2` (action diversity). Otherwise emits **`INSUFFICIENT_EVIDENCE`** with `prob_changed = 0.50, confidence = 0.50`.

---

## 2. Stage D Exploratory Verification (`seeds 9951–9965`, $n = 15$)

- **Stage C 2×2 Separation (`M5_constraint_inference`):** `TP = 42, FP = 2, FN = 3, TN = 28` $\implies$ **Precision = `95.45%`**, **Recall = `93.33%`**, **F1 = `0.9438`**, **FPR = `6.67%`**, **Brier = `0.0536`**, **5-bin ECE = `0.0625`**.
- **Zero-Contact Abstention:** **`30/30` (`100.0%` `INSUFFICIENT_EVIDENCE`)**.
- **Unit Tests:** All 12 dimensions verified in [tests/test_phase19f.py](file:///home/henshawmike/Projects/Project_Caspian/tests/test_phase19f.py) (`4 passed in 6.13s`, `0` AST violations).
