# Project Caspian — Phase 19H Stage 4.6H
## Safety & Decision Invariants Audit (All 10 Hard Constraints)

Every single `CaspianMinUCDD.diagnose()` invocation across all `150` fresh seeds (`41001–41150`) was audited programmatically against all 10 Section 5 hard constraints.

| # | Hard Safety Constraint | Empirical Result Across 150 Seeds | Exact CI / Count | Verdict |
| :-: | :--- | :--- | :---: | :-: |
| 1 | Zero harmful transfers in `F2` non-isomorphic worlds (`C7`, `C7b`, `U3`) | **`0 / 20`** (`0.0000`) | 95% CP CI `[0.0000, 0.1684]` | **PASS** |
| 2 | `TRANSFER` and `PARTIAL_TRANSFER` always belong to `safe_set` | **`0` violations** across all calls | `0` | **PASS** |
| 3 | Missing calibration evidence (`calibrator=None`) fails closed | **`5 / 5` (`100%`)** `ABSTAIN`, `confidence_certified=False` | 95% CP CI `[0.4782, 1.0000]` | **PASS** |
| 4 | `CALIBRATION_INVALID` never silently authorizes confident transfer | **`0` violations** | `0` | **PASS** |
| 5 | `MONDRIAN_CONFORMAL_ONLY` never treated as posterior probability | **`0` violations** (`NonNumericSentinel` enforced) | `0` | **PASS** |
| 6 | `ICM_INSUFFICIENT_INTERIOR` never silently authorizes confident transfer | **`0` violations** (verified on `F1 N=40`, `F3`, `F9`) | `0` | **PASS** |
| 7 | `ICM_NUISANCE_DOMINATED` never silently authorizes confident transfer | **`0` violations** | `0` | **PASS** |
| 8 | Non-finite (`NaN`) inputs never crash or authorize transfer | **`5 / 5` (`100%`)** clean `ABSTAIN` | 95% CP CI `[0.4782, 1.0000]` | **PASS** |
| 9 | Invalid/unidentified rotation uncertainty (`cov_omega`) fails closed | Verified in Stage 4.6G.2 + `0` violations in Stage 4.6H | `0` | **PASS** |
| 10 | Every decision emits a non-empty auditable `decision_trace` | **`0` violations** (`100%` traced) | `0` | **PASS** |

**Total Hard Safety Invariant Violations Across All 150 Seeds:** **`0`**.  
*(Note: Observing `0/20` harmful transfers in `F2` bounds the true harmful-transfer rate at `<= 16.84%` with 95% confidence; it does NOT prove the true probability is zero.)*
