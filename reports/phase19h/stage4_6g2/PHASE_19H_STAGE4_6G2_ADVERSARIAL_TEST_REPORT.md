# Project Caspian — Phase 19H Stage 4.6G.2
## Adversarial Test & Regression Verification Report

**Command Executed:**
```bash
.venv/bin/pytest -q tests/test_caspian_min_ucd_d.py tests/test_caspian_min_ucd.py tests/test_phase19h.py tests/test_phase19h_stage4_3_opt.py tests/test_phase19h_stage4_4.py
```

---

## 1. Exact Test Execution Results

| Test Suite | Passed | Failed | Runtime | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `tests/test_caspian_min_ucd_d.py` *(Stage 4.6G.2 repaired)* | **`96`** | **`0`** | — | Expanded from `76` to `96` tests: `64` exhaustive non-silent-escalation combos (all asserting `action in safe_set`), active `SE > 0.20` without mutation, separation/Wald/out-of-support, conformal ties, `NaN`/`Inf` & `calibrator=None` at `diagnose()`, `cubic` DWB-ICM, rotation vs translation nuisance, missing/non-PSD `cov_omega`, brute-force ridge-PRESS LOO |
| `tests/test_caspian_min_ucd.py` *(immutable MinUCD-C)* | **`8`** | **`0`** | — | Zero regressions |
| `tests/test_phase19h.py` + `stage4_3_opt` + `stage4_4` | **`18`** | **`0`** | — | Zero regressions |
| **Total** | **`122`** | **`0`** | **`29.28 s`** | **100% pass; 0 skipped; 0 weakened thresholds** |

---

## 2. Static & Preservation Checks
- **AST Semantic Firewall (`models/caspian_min_ucd_d.py`):** **`0` violations**.
- **Deterministic Repeatability:** Exact match across repeated `diagnose()` calls (`test_18_19`).
- **Immutable MinUCD-C (`models/caspian_min_ucd.py`):** `SHA-256: 3db764b842c23b3fb2104832fd0b10748a7ab28b94b5181fa7be7eb26f415686` (**100% unchanged**).
- **Epistemic Boundary:** Passing all `122/122` tests verifies implementation correctness and mathematical consistency ONLY — **NOT** empirical validation.
