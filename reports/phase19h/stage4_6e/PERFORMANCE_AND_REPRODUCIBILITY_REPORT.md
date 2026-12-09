# Project Caspian — Phase 19H Stage 4.6E: Performance & Reproducibility Report

**Runner:** [phase19h_stage4_6d_falsification.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase19h_stage4_6d_falsification.py)  
**Model Under Test:** [caspian_min_ucd.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd.py) *(strictly opt-in)*  
**Raw Results:** [p19h_stage4_6e_falsification_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_6e_falsification_results.json)  
**Raw Results SHA-256:** `c1c8d1fd0eff8a31e8e77a9adfe82495350b007d69decda072d3af56765dd07a`

---

## 1. End-to-End Runtime & Computational Efficiency

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Total Wall-Clock Runtime** | **`113.61 s`** (`1.89 min`) | All 10 falsification cases (`100` reserved seeds `32001–32100`) + repeatability check |
| **Parallelism** | `ProcessPoolExecutor(max_workers=4)` | Pre-NumPy BLAS 1-thread pinning (`OPENBLAS/OMP/MKL/BLIS/VECLIB/NUMEXPR = 1`) |
| **Kernel Backend** | Stage 4.4 fast kernels (`models/uncertainty_adequacy_fast.py`) | Batched 3D Cholesky E-step + batched `wls_sandwich` |
| **Mean Cost per Seed** | **`1.14 s / seed`** | Compare Stage 4 original (`4,112.48s / 880 seeds = 4.67 s / seed`) — **`4.1×` faster per seed** |
| **Numerical Stability** | `100%` finite (`0` NaN, `0` Inf, `0` crashes) | Verified across all 10 cases including heavy clipping `F9` (`state_bound = 1.05`) |

---

## 2. Reproducibility & Determinism Verification

1. **Bit-for-Bit Repeatability Check:** Embedded directly in the locked runner (`_w_f2(32021)` executed twice independently):
   - `repeatability_exact_match = true` (identical action, reason, stage0 flag, and numerical outputs).
2. **Deterministic Seeding:** Every worker derives explicit deterministic seeds from its assigned integer seed (`seed * 100 + offset`), with deterministic Rademacher bootstrap RNG (`np.random.default_rng(seed)`) and deterministic bootstrap ECE seeds (`32900 + n_pos`, `32950`).
3. **Seed Isolation & Overwrite Protection:**
   - Consumed seeds: **`32001–32100`** (`100` fresh exploratory seeds).
   - Overlap with Stage 4 confirmatory seeds (`10001–11350`): **`0`**.
   - Guarded execution: requires `--execute-falsification --confirm-token STAGE4_6D_FALSIFY`; refuses overwrite if `logs/phase19h/p19h_stage4_6e_falsification_results.json` already exists.

---

## 3. Exact Reproduction Command (Read-Only Dry-Run)

```bash
.venv/bin/python -m experiments.phase19h_stage4_6d_falsification --dry-run-audit
```

*(Re-executing `--execute-falsification` is intentionally blocked by overwrite protection to preserve the locked Stage 4.6E raw output artifact.)*
