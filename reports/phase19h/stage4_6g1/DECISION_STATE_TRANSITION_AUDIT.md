# Project Caspian — Phase 19H Stage 4.6G.1
## Audits F & H: Unified Decision State-Transition & Architecture Isolation Audit

**Inspected Components:** `CaspianMinUCDD.diagnose`, `apply_non_silent_escalation_guard`, full call graph ([caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_d.py#L667-L845))  
**Verdict on Decision Engine:** **`REVISION REQUIRED (MAJOR Defect F-01)`** — three directly verified control-flow / fail-open defects discovered across the full call graph.

---

## 1. Complete State-Transition Table (Full Call Graph)

| Input / Intermediate State | Resulting `action` | `safe_set` | `confidence_certified` | `action in safe_set`? | Escalated & Traced? | Audit Verdict |
| :--- | :--- | :--- | :-: | :-: | :-: | :-: |
| `Z_t` or `Z_next` contains `NaN`/`Inf` | **CRASH (`LinAlgError`)** in `matrix_rank` | N/A | N/A | **NO** | **NO** | **FAIL (`F-01c`)** |
| Stage 0 gauge violation | `RECONSTRUCT` | `(RECONSTRUCT, ABSTAIN)` | `False` | YES | YES | **PASS** |
| Stage 1 unidentifiable / non-PSD / `n_eff < K+d` | `ABSTAIN` | `(RECONSTRUCT, ABSTAIN)` | `False` | YES | YES | **PASS** |
| Stage 2 Safeguard D fail or ICM reject (`p < alpha/3`) | `RECONSTRUCT` | `(RECONSTRUCT, ABSTAIN)` | `False` | YES | YES | **PASS** |
| `ICM_INSUFFICIENT_INTERIOR` or `ICM_NUISANCE_DOMINATED` + `TRANSFER` or `PARTIAL_TRANSFER` | `ABSTAIN` | `(RECONSTRUCT, ABSTAIN)` | `False` | YES | YES | **PASS** |
| `CALIBRATION_INVALID` + `TRANSFER` | `ABSTAIN` (`bnd=INSUFFICIENT_EVIDENCE`) | `(RECONSTRUCT, ABSTAIN)` | `False` | YES | YES | **PASS** |
| **`CALIBRATION_INVALID` + `PARTIAL_TRANSFER`** | **`PARTIAL_TRANSFER`** | **`(RECONSTRUCT, ABSTAIN)`** | `False` | **NO (CONTRADICTION!)** | **NO** | **FAIL (`F-01a`)** |
| `MONDRIAN_CONFORMAL_ONLY` + `TRANSFER` | `ABSTAIN` | `(RECONSTRUCT, ABSTAIN)` | `False` | YES | YES | **PASS** |
| **`MONDRIAN_CONFORMAL_ONLY` + `PARTIAL_TRANSFER`** | **`PARTIAL_TRANSFER`** | **`(RECONSTRUCT, ABSTAIN)`** | `False` | **NO (CONTRADICTION!)** | **NO** | **FAIL (`F-01a`)** |
| **`calibrator=None` (default) + all Stage 0–3 pass** | **`TRANSFER`** | `(TRANSFER, PARTIAL_TRANSFER, RECONSTRUCT, ABSTAIN)` | **`True`** | YES | **Fail-open (uncalibrated!)** | **FAIL (`F-01b`)** |
| `VALID_STRATUM_PLATT` + `icm="ok"` + `n_ok == A` | `TRANSFER` | All 4 | `True` | YES | YES | **PASS** |

---

## 2. Directly Verified Control-Flow Defects (`F-01`)

1. **`F-01a` (Contradictory State — Directly Verified):** In `apply_non_silent_escalation_guard` (`L708–L720`), `CALIBRATION_INVALID` and `MONDRIAN_CONFORMAL_ONLY` check `if action == "TRANSFER":`, ignoring `PARTIAL_TRANSFER` while simultaneously setting `safe_set = ("RECONSTRUCT", "ABSTAIN")`. Reproduced read-only:
   `{'action': 'PARTIAL_TRANSFER', 'safe_set': ('RECONSTRUCT', 'ABSTAIN'), 'action_in_safe_set': False, 'cert': False}`.
2. **`F-01b` (Fail-Open Default Calibration):** `CaspianMinUCDD.diagnose` defaults to `calibrator=None`, which leaves `cal_res=None`, causing `apply_non_silent_escalation_guard` to return `confidence_certified = True` and `action = "TRANSFER"` with **zero calibration verification**. Fix: when `calibrator is None`, set `confidence_certified = False` (or require explicit `require_calibration: bool = True` default that downgrades uncalibrated `TRANSFER` to `ABSTAIN`).
3. **`F-01c` (Unhandled Exception on NaN/Inf):** Passing `NaN` in `Z_t` raises `np.linalg.LinAlgError: SVD did not converge` at `L137` (`np.linalg.matrix_rank(Phi)`) before reaching any abstention guard. Fix: explicit `np.all(np.isfinite(...))` input validation at entry of `fit_pooled_target_sufficient_stats_d` and `CaspianMinUCDD.diagnose`.

---

## 3. Audit H: Architecture, Isolation & Coupling Review

- **Strict Isolation (`Directly verified`):** Repository scan confirmed `Non-test references to caspian_min_ucd_d: ['models/caspian_min_ucd_d.py']`. No default path in `models/`, `prototype/`, or `experiments/` imports or invokes `caspian_min_ucd_d`.
- **No Modifications to Protected Components (`Directly verified`):** Frozen Phase 19G (`dcc4d68`) and immutable MinUCD-C (`models/caspian_min_ucd.py`) are untouched.
- **Shared-Helper Coupling Check:** `models/caspian_min_ucd_d.py` uses `_use_stage4_4_fast_estep` to monkey-patch `models.probabilistic_diagnostics.compute_mixture_responsibilities` temporarily during Stage 1 (`L36–L45`). While restored in a `finally:` block, this global module monkey-patch is **not thread-safe** (safe only under `ProcessPoolExecutor`, not `ThreadPoolExecutor`). Worth documenting as a `MINOR` architectural note.
- **Decision Authority Coherence:** Status vocabulary (`TRANSFER`, `PARTIAL_TRANSFER`, `RECONSTRUCT`, `ABSTAIN`) is clean and consistent with Stage 4.6F, once `F-01a/b` are resolved.
