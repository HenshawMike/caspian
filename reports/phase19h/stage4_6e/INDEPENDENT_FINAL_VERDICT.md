# Project Caspian — Phase 19H Stage 4.6E: Independent Final Verdict
## Empirical Falsification Outcome for `Caspian-MinUCD-C`

**Date:** 2026-12-04  
**Branch:** `research/phase-19h-stage4-6-first-principles`  
**Raw Results:** [p19h_stage4_6e_falsification_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_6e_falsification_results.json) (`SHA-256: c1c8d1fd0eff8a31e8e77a9adfe82495350b007d69decda072d3af56765dd07a`)  
**Epistemic Status:** Exploratory empirical falsification (`100` seeds `32001–32100`). **Strictly separated from confirmatory evidence.**

---

## 1. Explicit Final Verdict

> ### **VERDICT: `C — REVISION REQUIRED`**
>
> `Caspian-MinUCD-C` **PASSED `7/10`** preregistered falsification cases (`F1`, `F2`, `F3`, `F4`, `F7`, `F8`, `F10`) — demonstrating major, genuine breakthroughs on Stage 4's hardest prior failures (`C3_dyn_only` utility drop eliminated to `0.000`, nonlinear detection raised from `14%` to `100%` with `0%` FP, `Cluster_C_alt` uncertainty ratio `0.88–1.09`, `0/20` harmful transfers, `113.61s` total runtime).
>
> However, it **FAILED `3/10`** preregistered cases (`F5`, `F6`, `F9`) under locked thresholds, exposing **two genuine mathematical/architectural defects** and **one finite-sample guard mismatch**. Under Caspian's zero-threshold-weakening governance, **`C — REVISION REQUIRED`** is the only scientifically honest verdict.

---

## 2. Decision Matrix Justification (Why C, Not A, B, or D)

| Verdict Option | Assessment |
| :---: | :--- |
| **A — Pass** | **Ruled out:** `3/10` locked preregistered cases failed (`F5`, `F6`, `F9`). |
| **B — Conditional Pass** | **Ruled out:** `F6` (`ECE = 0.1234` vs `<= 0.07`) and `F9` (`ICM FP = 0.20` vs `<= 0.10`) exposed genuine mathematical flaws in the model implementation (stratum-pooled Platt calibration and source-box-only ICM interior mask), not minor cosmetic caveats. |
| **C — Revision Required** | **SELECTED:** The core single-pass architecture (`F1`, `F2`, `F3`, `F4`, `F7`, `F8`, `F10`) is sound, fast (`113.61s`), deterministic, and resolves Stage 4's `S4-H5`, `S4-S4`, and `S4-S1` failures. The three failures (`F5`, `F6`, `F9`) have exact, localized, first-principles mathematical fixes. |
| **D — Reject** | **Ruled out:** Hard safety (`0/20` harmful transfers in `F2`, `0/5` in `F8`, `5/5` reject in `F10`), utility preservation (`0.000` delta in `F3`), and nonlinear detection (`100%` in `F4`) are all strongly validated. |

---

## 3. Exact Mandatory Revisions Before Any Future Re-Falsification (Stage 4.6F)

1. **Fix #1 (Resolves `F6` & `F5`):** Replace the single pooled `PriorOddsPlattCalibrator` inside `StratumCoveredPriorCalibrator` with **per-stratum Platt models** `(a_s, b_s)` fitted separately for `repr_shift = False` and `repr_shift = True` using each stratum's own covered calibration prior $\pi_{\text{cal,cov}}(s)$.
2. **Fix #2 (Resolves `F5`):** Restore and enforce `min_cell_n = 25` (no runner override to `10`), and in the F5 evaluation harness resample from the **unconditional** `(y=1, y=0)` pool at base rate $\pi_t$ before conditioning on `covered=True` so the covered test base rate matches the theoretical $\pi_{\text{cov}}(\pi_t)$.
3. **Fix #3 (Resolves `F9`):** In `compute_projected_geo_interior_icm`, intersect the source box `[z_min_src, z_max_src]` with the strictly $z_t$-measurable **empirical target $Z_t$ support box** (`min(Z_t @ U_box)`, `max(Z_t @ U_box)`) so tighter target walls (e.g. `1.05 < 1.60`) cannot leak wall-clipped transitions into the ICM interior.

---

## 4. Governance & Preservation Boundaries (Strictly Observed)

- **Frozen Phase 19G (`dcc4d68`):** Untouched.
- **Stage 3.1 through Stage 4.6D historical artifacts & manifests:** Preserved intact.
- **No default promotion, no branch merges, no production deployment, no Phase 20 advancement.**
- **Next Step:** Await explicit human authorization for a targeted **Stage 4.6F** revision and fresh-seed re-falsification of `F5`, `F6`, and `F9` (on new disjoint exploratory seeds, never reusing `32001–32100`).
