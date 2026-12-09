# Project Caspian — Phase 19H Stage 4.6H
## Experimental Protocol (`EXPERIMENTAL_PROTOCOL.md`)

**Runner Script:** [phase19h_stage4_6h_falsification.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase19h_stage4_6h_falsification.py)  
**Execution Stages:**
1. `--dry-run-audit`: Verifies `150` unique seeds (`41001–41150`), `0` overlap with `10001–11350` and `32001–32100`, `0` overlap between calibration fit (`41061–41100`) and all test splits, and frozen SHA-256 of `models/caspian_min_ucd_d.py`. Consumes `0` seeds.
2. `--smoke-test`: Executes minimal schema & determinism check on `3` separate smoke seeds (`49001–49003`), writing `logs/phase19h/p19h_stage4_6h_smoke.json`.
3. `--execute-stage4-6h --confirm-token STAGE4_6H_FALSIFY --max-workers 4`: Executes the complete locked 150-seed suite with pre-NumPy BLAS 1-thread pinning, saving incremental checkpoints and final raw results to `logs/phase19h/p19h_stage4_6h_falsification_results.json` (with strict overwrite protection).

**Fair Comparison Protocol:**
- Under `F1`, `F2`, `F3`, `F4`, `F9`: `MinUCD-D` and `MinUCD-C` (and `D0_19g` + Scratch in `F3`) receive identical environment realizations, identical data budgets $N$, identical evaluation episodes, and identical seed derivations.
- Every `MinUCD-D` decision report is checked programmatically against all 10 Section 5 hard safety invariants (`action in safe_set`, non-empty `decision_trace`, zero sentinel coercion, fail-closed missing/invalid calibration, fail-closed `NaN`/unidentified `cov_omega`).

