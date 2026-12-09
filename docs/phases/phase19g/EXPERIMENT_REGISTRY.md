# Phase 19G — Pre-Registered Experiment Registry (`CSP-P19G-E001`)

**Branch:** `feature/phase-19g-foundational-consolidation`  
**Status:** Pre-registered in Stage C strictly prior to Stage D independent confirmatory validation.

---

## 1. Disjoint Seed Allocation

| Split | Seed Range | Count | Purpose |
| :--- | :--- | :---: | :--- |
| **Unit / Mathematical Verification** | `8801–8840` | `40` | Stage B & Stage C unit tests (`tests/test_phase19g.py`) |
| **Stage C Development / Validation** | `8851–8860` | `10` | Stage C A/B/C/D ablation & iteration sweep (`experiments/phase19g_stage_c.py`) |
| **Historical Reference (Read-Only)** | `421–440` | `20` | Phase 19F-F locked confirmatory logs (never used for tuning) |
| **Stage D Independent Confirmatory** | **`451–470`** | **`20`** | **Locked Stage D confirmatory evaluation (strictly untouched until Stage D)** |

---

## 2. Ablation Configurations & Experimental Matrix

| Config | Description | Feature Flags |
| :---: | :--- | :--- |
| **A** | Original Phase 19F-F `M6` baseline | `compatibility_gated_constraint_inference=True, use_probabilistic_diagnostics=False` |
| **B** | Stage B uncertainty propagation only | `use_probabilistic_diagnostics=True, prob_iterative_em=False, prob_propagate_uncertainty=True` |
| **C** | Stage C iterative inference only (baseline uncertainty) | `use_probabilistic_diagnostics=True, prob_iterative_em=True, prob_propagate_uncertainty=False, prob_em_max_iters=2, prob_dirichlet_alpha=1.02` |
| **D** | **Combined Stage B + Stage C.2b architecture (Frozen for Stage D)** | **`use_probabilistic_diagnostics=True, prob_iterative_em=True, prob_propagate_uncertainty=True, prob_em_max_iters=2, prob_constraint_mode="combined", fix_inner_align_cov=True, prob_dirichlet_alpha=1.02`** |

**Frozen Mixture-Prior Rationale (Stage C.2b):** Symmetric Dirichlet-MAP prior $\alpha = 1.02$ ($\alpha_j - 1 = 0.02$ pseudocount per class, `0.15%` of $N = 40$) is frozen on statistical grounds — NOT benchmark optimization (dev metrics across $\alpha \in \{1.00, 1.02, 1.05\}$ were 100% identical): $\alpha = 1.00$ permits empty-class collapse ($\pi_j \to 0, \log\pi_j \to -\infty$), $\alpha = 1.05$ incurs an $8\times$ larger raw-likelihood prior pull, whereas $\alpha = 1.02$ guarantees strict simplex interiority ($\pi_j \ge 0.00050$), exact float64 ECM $\mathcal{L}_{\text{MAP}}$ monotonicity (`0/240` violations, `max_simplex_err = 2.22e-16`), negligible raw-likelihood pull (`-1.3e-5`), and `10/10` degeneracy detection on `C7` and `C7b`.

**Experimental Matrix:** All 8 core conditions (`C1_unchanged`, `C2_repr_only`, `C3_dyn_only` [`C01`], `C4_rew_only`, `C5_bnd_only`, `C6_combined`, `C7_non_isomorphic`, `C7b_reconstruct`), plus iteration sweep `max_iters in {1, 2, 3, 5, conv}` and Stage D sample-budget sweep `N in {40, 80, 120}`.

---

## 3. Pre-Registered Hypotheses & Numerical Acceptance Criteria (Locked for Stage D)

| ID | Hypothesis | Pre-Registered Numerical Acceptance Criterion (Config D Primary) |
| :--- | :--- | :--- |
| **`P19G-H1`** | **Scale Invariance** | Max absolute difference in Mahalanobis $D^2$ and compatibility decisions across `0.1×, 1.0×, 10.0×` coordinate rescaling `< 1e-4` (raw $D^2 < 10^{-10}$). |
| **`P19G-H2`** | **Non-Isomorphic Rejection** | On `C7_non_isomorphic` and `C7b_reconstruct`: `FPR <= 0.05` AND `compatibility rejection rate >= 0.95` AND `0.0%` C7 negative transfer (zero false compatibility inflation). |
| **`P19G-H3`** | **Representation Uncertainty (`C2_repr_only`)** | On `C2_repr_only`: boundary `FPR <= 0.15` (strictly reducing Phase 19F-F's `0.55` FPR), reported alongside coverage and abstention reasons. |
| **`P19G-H4`** | **Mutation Robustness (`C01` / `C3_dyn_only`)** | On `C3_dyn_only`: boundary `FPR <= 0.10` (strictly reducing Phase 19F-F's `0.25` Stage C FPR). |
| **`P19G-H5`** | **Constraint Accuracy & Interior Compatibility** | Across `C1–C7b` (selective & full): `bnd_shift F1 >= 0.80` on covered trials (or `>= 0.78` overall with `selective risk <= 0.10`) AND `C5_bnd_only recall >= 0.90` AND `C1/C4 interior compatibility >= 0.95`. |
| **`P19G-H6`** | **Sample-Budget Behavior ($N \in \{40, 80, 120\}$)** | Monotonic or non-degrading improvement in alignment error, selective F1, or coverage from `N = 40` to `N = 120` (with `N = 120` strictly better than `N = 40` on alignment offset error or coverage). |
| **`P19G-H7`** | **Uncertainty & Covariance Calibration** | Analytical-to-Monte-Carlo offset covariance diagonal ratio within `[0.75, 1.30]` AND empirical Brier score `<= 0.15` on independent confirmatory data. |
| **`P19G-H8`** | **Iterative Stability** | Across all compatible conditions (`C1–C6`): `divergence rate == 0.0%`, `oscillation rate <= 0.05`, and every non-converged or degenerate case (`C7`/`C7b`) is explicitly flagged without silent acceptance. |

A hypothesis that misses its pre-registered threshold in Stage D will be reported honestly as `NOT MET`.

---

## 4. Stage D Confirmatory Execution Record (Appended Post-Execution; Thresholds Unchanged)

- **Frozen Model Base Commit:** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` (`0` lines modified in `models/`)
- **Confirmatory Results File:** `logs/phase19g/p19g_stage_d_confirmatory_results.json`
- **Confirmatory Output SHA-256:** `091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4`
- **Official Verdicts (`7/8` `MET`):** `P19G-H1: MET`, `P19G-H2: MET`, `P19G-H3: MET`, `P19G-H4: MET`, `P19G-H5: NOT MET`, `P19G-H6: MET`, `P19G-H7: MET`, `P19G-H8: MET`.
- **Reports:** `reports/phase19g/PHASE_19G_FINAL_REPORT.md`, `docs/CSP-P19G-E001.docx`.
