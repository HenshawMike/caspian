# Project Caspian — Phase 19H Stage 4 Independent Failure Analysis
## Honest Root-Cause Diagnosis of Every Unmet Primary & Secondary Criterion

**Document:** `reports/phase19h/PHASE_19H_STAGE4_FAILURE_ANALYSIS.md`  
**Raw Dataset:** `logs/phase19h/p19h_stage4_confirmatory_results.json` *(strictly unmodified; zero re-runs or exclusions)*

---

## 1. Hypothesis-by-Hypothesis Audit Table (All Primary & Secondary Criteria)

| ID | Registered Criterion | Observed Result | Pass/Fail Margin | Status | Inconclusive? |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`S4-H1`** | `ratio ∈ [0.80,1.25]`, `cov95 ∈ [0.90,0.99]`, PSD all $N$, REML Holm-5 $p<0.05$ | `1.144/1.150/1.133`, `0.926/0.909/0.912`, `100%` PSD, Holm-5 $p=0.0404$ | `+0.10` ratio, `+0.009` cov | **`MET`** | No |
| **`S4-H2`** | McNemar Holm-5 $p<0.05$, `C1–C4` caps all $N$, `C5>=0.95`, `C_exp>=0.85`, `C2_exp>=0.75` | `23` vs `0` ($p=1.19\text{e-}7$), `0/400` @80/120, `C5=0.99–1.00`, `C_exp=1.00`, `C2_exp=0.89` | `+0.14` on `C2_exp` | **`MET`** | No |
| **`S4-H3`** | `ECE <= 0.06` at **all 5** shifts + Holm-5 $p<0.05$ + core metrics + Mondrian `>=0.90` | Core & Mondrian (`0.9628`) & Holm-5 (`0.0404`) passed; **`pi=0.30` (`0.0634`) & `pi=0.50` (`0.0700`) missed `0.06`** | **`-0.0034` & `-0.0100`** | **`NOT MET`** | No (genuine finite-sample intercept drift) |
| **`S4-H4`** | `k<=1/150` per arm, `k<=1/300` agg, `>=98%` rej, `0/150` harmful transfer | `1/150` (`C7` @120), `0/150` (`C7b`), `0/150` (`U3`), `1/300` agg, **`0/450` harmful** | `0` spare on `C7` @120 | **`MET`** | No (note `1/150` boundary FP below) |
| **`S4-H5`** | Agg NI `>= -2.0`, scratch Holm-5 $p<0.01$, no cond `< -3.0`, `CVaR_0.20 >= -1.0` | Agg `-0.268`, scratch $p=0.0006$; **`C3_dyn_only = -3.521`** (`<-3.0`), **`CVaR_0.20 = -1.974`** (`<-1.0`) | **`-0.521` & `-0.974`** | **`NOT MET`** | No (genuine `C3` rescue regression) |
| **`S4-S1`** | `Cluster_C_alt` `ratio ∈ [0.80,1.25]`, `cov95 ∈ [0.90,0.99]` | `emp_rmse = 1.865` constant all $N$, `ratio = 38.5–61.6×`, `cov95 = 0.049` | `N/A` (corrupted ground-truth ref) | **`NOT MET`** | **YES (Instrumentation Defect)** |
| **`S4-S4`** | Nonlinear `+0.12*s^2` misspecification detection `>= 80%` | **`14.0%`** (`7/50` seeds rejected) | **`-66.0%`** | **`NOT MET`** | No (genuine architectural limit) |

---

## 2. First-Principles Root-Cause Diagnosis of Each Failure

### 2.1 `S4-H5` (`NOT MET`): Why `C3_dyn_only` Dropped `-3.521` pts and `CVaR_0.20` Dropped `-1.974` pts (`[EXP-SUPPORTED]`)
- **Exact Mechanism:** In `experiments/phase19h_stage4_confirmatory.py` (inheriting the Stage 3/3.1 decision wrapper), when frozen `D0_19g` chose `RECONSTRUCT` (`rep_0.decision == "RECONSTRUCT"`) on `C3_dyn_only`, `D2_sand` overrode `RECONSTRUCT` to `ADAPT` whenever `c_compat.compatible and not repr_s` was true.
- On `C3_dyn_only` (where true dynamics shifted but representation and boundaries did not), `D2_sand`'s wider shared-source compatibility envelope admitted a small tail of dynamics-shifted seeds that `D0_19g` had safely reconstructed from scratch. Adapting source dynamics on those shifted seeds caused a `-3.521` mean drop on `C3_dyn_only` and pulled the worst-20% tail (`CVaR_0.20`) down by `-1.974` pts (even though `C5_bnd_only` gained `+1.376` and all other 6 conditions were `0.000`).
- **`[PROPOSED-CORRECTION]` (Not applied to Stage 4):** Remove the `RECONSTRUCT → ADAPT` override when `rep_0.diagnosis["dyn_shift"]` is True; use `D2_sand`'s `c_compat` strictly to **veto** unsafe transfers and to **rescue** false-positive boundary rejections, never to override a genuine dynamics-shift reconstruction.

### 2.2 `S4-H3` (`NOT MET`): Why `pi = 0.30` (`0.0634`) and `pi = 0.50` (`0.0700`) Slightly Exceeded `0.06` (`[VERIFIED-MATH]` & `[EXP-SUPPORTED]`)
- **Exact Mechanism:** On the core held-out test split, `PriorOddsPlattCalibrator` had a mild positive calibration intercept (`+0.1906`) and slope (`1.1079`). Because `C2a_prior_adj` adds $\operatorname{logit}(\pi_{\text{tgt}}) - \operatorname{logit}(\pi_{\text{cal}})$ to the logit, any finite-sample discrepancy between the covered fit-split base rate $\pi_{\text{cal}}$ and the covered test-split base rate (due to `INSUFFICIENT_EVIDENCE` abstentions removing `~25%` of hard negatives) shifts the effective intercept by `~+0.3–0.7` logits near intermediate prevalences (`pi = 0.30, 0.50`), pushing `ECE` marginally above `0.06` (`0.0634` and `0.0700`), even while cutting extreme-shift `ECE` by `2.5×` (`pi=0.15`), `5.2×` (`pi=0.70`), and `8.0×` (`pi=0.85`).
- **`[PROPOSED-CORRECTION]`:** Compute $\pi_{\text{cal}}$ and $\pi_{\text{tgt}}$ strictly on the **covered** (`!= INSUFFICIENT_EVIDENCE`) subpopulation rather than the raw pre-abstention mixture, eliminating selection-induced prior mismatch.

### 2.3 `S4-S1` (`NOT MET — INCONCLUSIVE INSTRUMENTATION DEFECT`): `Cluster_C_alt` Constant `1.865` RMSE (`[VERIFIED-MATH]`)
- **Exact Line-Level Root Cause:** In `experiments/phase19h_investigations.py:104–105`, `_compute_true_c2_offset(src_wm, eid, env, lt)` hardcodes `CLUSTER_A_NOMINAL.telemetry_matrix` and `CLUSTER_A_NOMINAL.telemetry_offset` as the source encoder reference:
  ```python
  X0_src = np.zeros((1, 4)) @ CLUSTER_A_NOMINAL.telemetry_matrix + CLUSTER_A_NOMINAL.telemetry_offset
  Xe_src = E4 @ CLUSTER_A_NOMINAL.telemetry_matrix + CLUSTER_A_NOMINAL.telemetry_offset
  ```
- When `Arm 1` evaluated `CLUSTER_C_ALT_SOURCE` (`_telemetry_projection(1903)`, offset `+0.25`), `_compute_true_c2_offset` computed a mismatched reference `c_true` against `CLUSTER_A_NOMINAL`, injecting a constant `1.865` offset error into `dc_box` across all $N$ (`1.86503 / 1.86519 / 1.86512`). Meanwhile `wls_sandwich`'s predicted uncertainty scaled cleanly as $O(1/\sqrt{N})$ (`0.0485 → 0.0357 → 0.0303`, shared-source fraction `18.7% → 25.7% → 32.5%`, `100%` PSD).
- **Honest Scientific Classification:** Because Stage 4 confirmatory data cannot be altered post-hoc, **`S4-S1` remains `NOT MET` (unproven generalization beyond `Cluster_A`)** until re-evaluated on fresh seeds with a parameterized `src_env` reference (`[PROPOSED-CORRECTION]`).

### 2.4 `S4-S4` (`NOT MET`): Nonlinear `+0.12 * s^2` Misspecification Detection (`14%` vs `>= 80%`) (`[EXP-SUPPORTED]`)
- **Exact Mechanism:** `adaptive_misspec_guard` (`max_epistemic_ratio = 2.5`) was designed to reject severe non-isomorphic structural mismatches (`C7/C7b/U3`, achieving `100%` rejection across `450/450` trials). A smooth `+0.12 * s^2` quadratic drift within `[-1.2, 1.2]^4` perturbs single-step transitions by `~0.04–0.12` (comparable to `noise_s = 0.03` + linear approximation residual), so `86%` of trials stay below the `2.5×` epistemic-ratio threshold.
- **Architectural Implication:** `D2_sand` does **not** currently provide a general-purpose nonlinearity detector; detecting mild smooth nonlinear drift requires a dedicated residual-nonlinearity / quadratic-feature likelihood-ratio test (`[PROPOSED-CORRECTION]`).

### 2.5 `S4-H4` Forensic Note: Single `1 / 150` `C7` Boundary FP at $N = 120$ (`0 / 450` Harmful Transfer)
- Although `1/150` on `C7_non_isomorphic` at $N=120$ satisfies the pre-registered hard safety gate (`<= 1/150`, Bonf-3 `98.33%` CP upper `0.03964 < 0.05`; aggregate `1/300` CP `0.01999 < 0.02`; `0/150` harmful transfer because `rep_0` rejected transfer with `100.0%` rejection rate), it demonstrates that `D2_sand` has a non-zero residual boundary-FP rate (~`0.22%` across `450` non-isomorphic trials, upper-bounded at `1.34%`).
