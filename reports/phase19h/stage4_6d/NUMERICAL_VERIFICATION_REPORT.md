# Project Caspian — Phase 19H Stage 4.6D: Independent Numerical Verification Report
## Machine-Precision Verification of Generalized Ridge-PRESS, Fast-Kernel Equivalence & Determinism

**Document:** `reports/phase19h/stage4_6d/NUMERICAL_VERIFICATION_REPORT.md`

---

| Verification Check | Target Tolerance | Observed Result | Status |
| :--- | :---: | :---: | :---: |
| **Generalized Ridge-PRESS vs. Brute-Force $N$-Fold LOO** ($\Lambda = \operatorname{diag}(10^{-2} I_K, 10^{-8} I_A)$, unpenalized action intercepts) | `< 1e-12` | **`3.247e-15`** (`max_hii = 0.4212`) | **PASS** |
| **`CaspianMinUCDC` Fast E-Step vs. Original Scalar E-Step** (`C2_repr_only`, $N=80$) | `< 1e-10` on `max_z_stat`, `100%` action & boundary match | Exact action/boundary match, `< 1e-10` z-stat diff | **PASS** |
| **Holm-Bonferroni Step-Down Multiplicity** (`[0.005, 0.02, 0.04, 0.50, 0.80]`) | `< 1e-12` vs analytical (`0.025, 0.08, ...`) | Exact `< 1e-12` + monotonicity verified | **PASS** |
| **Deterministic Cross-Run Reproducibility** (`C1_unchanged`, $N=80$, 2 independent calls) | Exact `0.0` diff | `action`, `action_mask`, `icm_report` `100%` identical | **PASS** |
| **AST Semantic Firewall** (`models/*.py` + `experiments/*phase19h*.py`) | `0` violations | **`0` violations** | **PASS** |
