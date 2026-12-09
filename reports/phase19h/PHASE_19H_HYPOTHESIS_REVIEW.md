# Phase 19H Stage 1 — Preregistered Hypothesis & Governance Review

**Document:** `reports/phase19h/PHASE_19H_HYPOTHESIS_REVIEW.md`  
**Target Under Review:** [PHASE_19H_EXPERIMENT_REGISTRY.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_EXPERIMENT_REGISTRY.md)  
**Policy:** Read-only audit. No registered hypothesis, threshold, or seed allocation was modified.  
**Classification Vocabulary:** `VERIFIED` · `SUPPORTED` · `REQUIRES_CLARIFICATION` · `MATHEMATICAL_ERROR` · `METHODOLOGICAL_ERROR` · `UNTESTED_ASSUMPTION`

---

## 1. Hypothesis-by-Hypothesis Audit (`P19H-H1` through `P19H-H8`)

### `P19H-H1` — Shared-Source Error Floor Exists (Investigation A)
- **Overall Classification:** `SUPPORTED` *(with `REQUIRES_CLARIFICATION` on estimator & multi-face aggregation)*
- **Mathematical Correctness & Falsifiability:** `VERIFIED`. Testing $\hat{\tau}_{\text{src}}^2 > 0$ via nested source × target ANOVA (`15 × 10 = 150` pairs) plus checking whether `A0_19g_frozen`'s `emp_RMSE / pred_RMS > 1.50×` at $N = 120$ is cleanly falsifiable.
- **Gaps / Confounders:**
  - `[REQUIRES_CLARIFICATION]` Does not specify whether $\hat{\tau}_{\text{src}}^2$ is computed via REML or Method-of-Moments ANOVA, nor how the `4` correlated box faces within each source are aggregated (treating `4 × 15 = 60` faces as independent inflates permutation-F significance; must permute at the **source-seed cluster level**).
  - `[REQUIRES_CLARIFICATION]` Does not separate zero-mean random source variance ($\tau_{\text{src}}^2$) from systematic source bias ($\mathbb{E}[\beta_s] \neq 0$) inside the hypothesis acceptance rule (though Exp-A mentions reporting $\mathbb{E}[\beta_s]$).

### `P19H-H2` — Shared-Source Uncertainty Correction Calibrates Across $N$ (Investigation A)
- **Overall Classification:** `REQUIRES_CLARIFICATION` *(underpowered cluster count $S = 15$ for `[0.80, 1.25]`)*
- **Mathematical Correctness & Falsifiability:** `VERIFIED`. Tests `emp_RMSE / pred_RMS ∈ [0.80, 1.25]`, 95% coverage `∈ [0.90, 0.99]`, and `0/75` `C7` compatibility inflation across $N \in \{40, 80, 120\}$.
- **Sample-Size & Power Issue:**
  - `[METHODOLOGICAL_ERROR]` With only `S = 15` independent confirmatory sources (`641–655`), even a **perfectly calibrated** estimator (`true ratio = 1.00`) has a **`23.1%` probability** of failing `[0.80, 1.25]` on a single axis purely from $\chi^2_{15}$ cluster-level sampling noise (`P(in [0.80, 1.25]) = 0.7688`). Increasing to `S = 25–30` independent sources reduces single-axis sampling failure risk to `9.0–12.2%`.
  - `[METHODOLOGICAL_ERROR]` Its Safeguard C sub-criterion (`0/75` `C7` inflation) shares `conf_h2` (`551–625`), which contains `seed 555` (used in historical Phase 7–8 logs) and is redundant with `P19H-H7`.

### `P19H-H3` — Geometric Tilt + Exploration Explains Source Inward Bias (Investigation B)
- **Overall Classification:** `METHODOLOGICAL_ERROR` *(exploratory/unit-test seed reuse in confirmatory criterion)*
- **Mathematical Correctness & Falsifiability:** `VERIFIED` on the physical claim (synthetic bias scaling linearly with $b(\|Ru_k\|_1 - \cos\phi_k)$, $R^2 \ge 0.85$; $> 70\%$ variance attribution on real `Cluster_A`).
- **Critical Governance Defect:**
  - `[METHODOLOGICAL_ERROR]` `P19H-H3` evaluates its confirmatory synthetic acceptance criterion on **`7101–7150`**, which Section 1 designates as the **unit-test / exploratory synthetic split**! Using development/unit-test seeds for a confirmatory verdict violates exploratory-vs-confirmatory separation. Fix: reserve a disjoint confirmatory synthetic range (e.g., `681–730`, `n = 50`) or evaluate real `Cluster_A` attribution strictly on `501–530`.
  - `[REQUIRES_CLARIFICATION]` Does not specify the exact ANOVA / Shapley $R^2$ decomposition formula for the "> 70% variance explained" criterion on real `Cluster_A`.

### `P19H-H4` — Principled Expansion Test Eliminates $N = 120$ `C1/C3/C4` Drift (Investigation B)
- **Overall Classification:** `REQUIRES_CLARIFICATION` *(omitted `C4`, underspecified synthetic expansion env, 9 simultaneous cells)*
- **Mathematical Correctness & Falsifiability:** `VERIFIED` in intent (`C3 <= 0.10`, `C1 <= 0.05`, `C2 <= 0.10` across $N \in \{40, 80, 120\}$ + expansion recall `>= 0.85`).
- **Gaps / Confounders:**
  - `[METHODOLOGICAL_ERROR]` **Omits `C4_rew_only`** from the numerical threshold table even though `C4` produced the single highest-confidence FP in Phase 19G Stage D (`seed 466`, `z = 4.46`, persistent at `N = 40, 80, 120`).
  - `[REQUIRES_CLARIFICATION]` At `n = 30`, `C1 <= 0.05` allows at most `1/30 (0.033)` (`2/30 = 0.067 > 0.05`). Testing `9` simultaneous FPR cells (`3 conditions × 3 budgets`) without multiplicity awareness has elevated chance of a random cell exceedance even at `3%` true FPR.
  - `[REQUIRES_CLARIFICATION]` The true synthetic expansion environment (`state_bound = 2.05`) is not formally specified (same schema as `C1`, or rotated as `C2`, or mutated as `C3`?).

### `P19H-H5` — Validated Calibration Remains Stable Across $N$ (Investigation C)
- **Overall Classification:** `METHODOLOGICAL_ERROR` *(missing Log Loss, missing coverage floor, no shift criterion)*
- **Mathematical Correctness & Falsifiability:** `SUPPORTED` on ECE stability (`<= 0.06`, CI upper `<= 0.11`) and Brier (`<= 0.12`) across $N \in \{40, 80, 120\}$.
- **Gaps / Confounders:**
  - `[METHODOLOGICAL_ERROR]` **Omits Log Loss (NLL)**, a strictly proper scoring rule essential for penalizing extreme confident errors (`p = 0.066` FN or `p = 0.99` FP).
  - `[METHODOLOGICAL_ERROR]` **Omits a minimum coverage floor** alongside covered ECE — without a floor (e.g., `coverage >= 0.60`), a trivial policy that abstains on all difficult trials can artificially pass `ECE <= 0.06`.
  - `[REQUIRES_CLARIFICATION]` Unseen-shift calibration (`U1–U3`) has no pre-registered diagnostic threshold or prior-shift adjustment specification.

### `P19H-H6` — Clip-Aware Compatibility Fixes `C5` Without Harmful Transfer (Investigation D)
- **Overall Classification:** `METHODOLOGICAL_ERROR` *(aggregate utility masks per-condition regressions)*
- **Mathematical Correctness & Falsifiability:** `SUPPORTED` on `C5 >= 0.95` and `0/30` harmful transfer on `C7` and `U3`.
- **Gaps / Confounders:**
  - `[METHODOLOGICAL_ERROR]` **Aggregate utility masks per-condition regressions:** Because `5/8` conditions have identically `0.0000` utility sensitivity to `boundary_status`, checking only aggregate `lower 95% CI >= -2.0` pts can conceal severe regressions in `C5`, `C6`, or `C1` (or heavy single-seed tail losses like Stage D's `-100.07`). Must add a **per-condition non-regression guard** and **worst-20% CVaR / worst-seed tail check**.
  - `[REQUIRES_CLARIFICATION]` `0/30` on `C7` (`CI [0.000, 0.114]`) duplicates `P19H-H7`'s `C7` endpoint with lower power (`U3` is unique and should be kept).
  - `[REQUIRES_CLARIFICATION]` `C5` restart artifact (`s ~ U[-1.2, 1.2]^4` vs `b = 1.15` in `ops_env.py`) is not separated in the hypothesis wording.

### `P19H-H7` — High-Power Non-Isomorphic Safety (`n = 75`) (Investigation E)
- **Overall Classification:** `MATHEMATICAL_ERROR` + `METHODOLOGICAL_ERROR`
- **Defects Identified:**
  1. **`[MATHEMATICAL_ERROR]` Internal Threshold Contradiction:** Claims "`0/75` (or `<= 1/75`) false boundary positives with 95% Wilson upper bound `< 0.05`." Exact calculation proves `1/75` yields 95% Wilson upper bound **`0.07173 > 0.05`** (Clopper-Pearson `0.07114 > 0.05`). Only `0/75` (`0.04872`) meets `< 0.05`.
  2. **`[METHODOLOGICAL_ERROR]` Low Statistical Power:** Requiring `0/75` has only **`47.1%` power** if true FPR is `1%` (`22.0%` if `2%`; `80%+` power only for true FPR `<= 0.003`). Achieving `>= 80%` power at `1%` true FPR requires **`n = 150`** (`k <= 2`, Wilson upper `0.0472`, power `80.9%`).
  3. **`[METHODOLOGICAL_ERROR]` Cross-Repo Seed Collision:** Reserved range `551–625` contains **`seed 555`**, already used in `logs/phase7_e004_results.json`, `phase7_e005_results.json`, and `phase8_e002_results.json`.
  4. **`[METHODOLOGICAL_ERROR]` Uncorrected Multiplicity & Shared Source Engrams:** `C7`, `C7b`, and `U3` share the same 75 source engrams (dependent trials across conditions) without family-wise $\alpha$-adjustment (at Bonferroni $\alpha/2$, `0/75` exact upper bound is `0.0568 > 0.05`).

### `P19H-H8` — Realistic `H7` Stress-Ladder Transparency (Investigation E)
- **Overall Classification:** `REQUIRES_CLARIFICATION`
- **Mathematical Correctness & Falsifiability:** `SUPPORTED`. Stepwise relaxation of Stage D's 5 synthetic idealizations is scientifically strong.
- **Gaps / Confounders:**
  - `[REQUIRES_CLARIFICATION]` Does not specify Monte Carlo replicate count $M$ (needed to bound MC variance-ratio SE: $M \ge 2000$ gives relative SE `3.2%` vs `6.3%` at $M = 500$, whereas `641–655` provides only `15` sources!).
  - `[REQUIRES_CLARIFICATION]` Does not specify target sample budget $N = 120$ at Step 1 where `A0_19g_frozen` is expected to fail `[0.75, 1.30]` (at $N = 40$, `A0` may still barely sit inside `[0.75, 1.30]`).

---

## 2. Cross-Hypothesis & Seed Governance Audit

### 2.1 Multiple-Comparison Control Across `P19H-H1..H8`
- `[METHODOLOGICAL_ERROR]` The registry applies Holm-Bonferroni **only** to paired utility tests in Exp-D, with **no family-wise error control or primary-vs-secondary hierarchy** across the 8 simultaneous hypotheses (`P19H-H1..H8`) or across multi-budget (`N = 40, 80, 120`) and multi-condition (`C1–C4, C7, C7b, U3`) sub-criteria. Stage 1.1 should explicitly separate **Primary Confirmatory Endpoints** (`H1, H2, H4, H5, H7`) from **Diagnostic / Secondary Endpoints** (`H3, H6, H8`) and specify multiplicity adjustments within each family.

### 2.2 Full-Repository Seed Allocation Audit (`40` JSON Logs Across `logs/**/*.json`)

| Split | Proposed Range | Count | Overlap (`logs/phase19*`) | Overlap (Full Repo `logs/**`) | Classification |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Synthetic & Unit Tests | `7101–7150` | `50` | `0` | `0` | `VERIFIED` *(but remove from confirmatory `H3`!)* |
| Exploratory Sources | `7201–7220` | `20` | `0` | `0` | `VERIFIED` |
| Exploratory Targets | `7301–7310` | `10` | `0` | `0` | `VERIFIED` |
| Confirmatory Primary | `501–530` | `30` | `0` | `0` | `VERIFIED` |
| Confirmatory High-Power `H2` | `551–625` | `75` | `0` | **`1` (`seed 555` in Phase 7–8)** | **`METHODOLOGICAL_ERROR`** *(shift range!)* |
| Confirmatory Nested Sources | `641–655` | `15` | `0` | `0` | `VERIFIED` *(underpowered for `H2`; suggest `25–30`)* |
| Confirmatory Nested Targets | `661–670` | `10` | `0` | `0` | `VERIFIED` |

- `[VERIFIED]` No confirmatory seed (`501–670`) is exposed during Stage 2 exploratory development, and spent Phase 19G seeds (`451–470`) are strictly barred from confirmatory evidence.
- `[METHODOLOGICAL_ERROR]` Stage 1's seed-disjointness scan only checked `logs/phase19*/*.json` (`20` files) instead of `logs/**/*.json` (`40` files), missing `seed 555` in Phase 7–8 logs.
