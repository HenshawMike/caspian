# Project Caspian — Phase 19H Stage 4.6D: Performance Report
## Single-Pass Runtime Characteristics & Dry-Run Audit

**Document:** `reports/phase19h/stage4_6d/PERFORMANCE_REPORT.md`

---

## 1. Observed Implementation Performance (`test_caspian_min_ucd.py`, Synthetic Non-Reserved Seeds `9901–9909`)

- **Full 26-Test Suite (8 adversarial `Caspian-MinUCD-C` + 18 Phase 19H/4.3/4.4 tests):** **`17.35s`** total wall-clock time.
- **Stage 0 Pooled-Drift Fit (`fit_pooled_target_sufficient_stats`, $N=80, K=4, A=5$):** `< 0.1 ms` (single `9×9` linear solve yielding $\hat A_T, G_\delta$, generalized ridge-PRESS, and $\hat\Sigma_{\varepsilon,T}$ simultaneously).
- **Single-Pass `CaspianMinUCDC.diagnose(...)` (`N = 80`, `icm_n_boot = 200`, fast Stage 4.4 kernels):** Well under `< 2.0s` per full trial (dominated by L-BFGS-B M-step when `repr_shift=True`; `< 1 ms` when Stage 0 screens out gross non-isomorphic worlds!).
- **No Unmeasured Full-Suite Extrapolations Claimed:** Actual full-scale performance on the 10-case falsification suite (`32001–32100`) will be measured directly once falsification execution is authorized.
