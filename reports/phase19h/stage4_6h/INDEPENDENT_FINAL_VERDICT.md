# Project Caspian — Phase 19H Stage 4.6H
## Independent Final Verdict (`Caspian-MinUCD-D` Empirical Decision Gate)

**Date:** 2026-12-04  
**Branch:** `research/phase-19h-stage4-6h-empirical-falsification`  
**Frozen Implementation Audited:** [caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_d.py) (`SHA-256: 3a3f6264b7d1849bc40c2c8a6568a1f8b4e620327f9d92c35f77ed76b90639b1`)  
**Raw Results:** [p19h_stage4_6h_falsification_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_6h_falsification_results.json) (`SHA-256: cd29d480428f434546dcf9944bebfc06f6a8eba80332e36f0689c78da30e5b37`)

---

## 1. Explicit Final Decision Gate Verdict

> ### **VERDICT: `C — REVISION REQUIRED`**
>
> `Caspian-MinUCD-D` **PASSED `7/10`** locked preregistered cases (`F1` thresholds, `F2`, `F4`, `F7`, `F8`, `F9`, `F10`) with **`0` hard safety violations** across all `150` fresh seeds and completely eliminated `MinUCD-C`'s `50%` heavy-clipping ICM false-positive rate (`F9: 5/10 -> 0/10`).
>
> However, it **FAILED `3/10`** critical preregistered cases — **`F3` (`C3_dyn_only` utility collapsed `-22.709` vs `D0_19g` due to `100%` `N=40` `ICM_INSUFFICIENT_INTERIOR` abstention)**, **`F5` (`4/5` base-rate shifts `> 0.06`: `0.0602–0.0943`)**, and **`F6` (`rs_True ECE = 0.2235 > 0.07` due to a non-monotonic `z = 0` point mass in `C2_exp_205`)** — while `F1` also revealed `0%` compatible recall at `N=40` and `35%` on `C2_N80`. Under Stage 4.6H's zero-threshold-weakening governance, **`C — REVISION REQUIRED`** is the only scientifically honest verdict.

---

## 2. Direct Answers to All 10 Section 11 Executive Questions

1. **Did MinUCD-D pass empirical validation?** **NO (`7/10` PASS, `3/10` FAIL: `F3`, `F5`, `F6`).**
2. **Did it resolve F5?** **NO.** Only `pi=0.15` passed (`0.0299`); `pi=0.30/0.50/0.70/0.85` failed (`0.0602, 0.0813, 0.0943, 0.0874 > 0.06`), dragged up by the `rs_True` non-monotonic `z=0` mass.
3. **Did it resolve F6?** **NO (stratum-split discovery).** `rs_False` achieved near-perfect **`ECE = 0.0154`** (Brier `0.0008`), proving per-stratum Platt works when scores are monotonic, **but** `rs_True` collapsed to **`ECE = 0.2235`** (combined `0.1765 > 0.07`) because `z = 0.0` has `emp_y = 0.4054` while `z ∈ [0.2, 0.8)` has `emp_y = 0.0000`.
4. **Did it resolve F9?** **YES — DECISIVELY.** Heavy wall clipping (`state_bound = 1.05`) ICM FP dropped from `MinUCD-C`'s **`5/10` (`50%`, CI `[0.1871, 0.8129]`)** to **`0/10` (`0.0%`, CI `[0.0000, 0.3085]`)**, with `10/10` clean `ICM_INSUFFICIENT_INTERIOR` and `100%` finiteness — **at the cost of `100%` abstention on compatible worlds at `N=40`**.
5. **How does it compare with MinUCD-C and Phase 19G?** Strictly safer than `MinUCD-C` (`F9: 0% vs 50%` FP; `0` hard safety violations; fail-closed `cal=None` & `NaN`), **but** severely worse in utility/recall at `N=40` (`F3`: `MinUCD-D 351.059` vs `D0_19g 373.768` & `MinUCD-C 373.107`; `F1 N=40`: `0%` vs `90–95%`).
6. **Were any harmful transfers observed?** **`0/20` (`0.0%`, exact 95% Clopper-Pearson CI `[0.0000, 0.1684]`)** in `F2`, `0/5` in `F8`, and **`0` hard safety invariant violations** across all `150` seeds.
7. **What are its remaining limitations?** (i) 4D cross-fitted interior + `n_int >= 20` makes transfer impossible at `N=40` (`100%` abstain); (ii) monotonic Platt fails on bimodal/U-shaped `rs_True` scores with `z=0` point mass; (iii) finite-sample CIs on $n=5\text{–}20$ remain wide.
8. **What is the final verdict?** **`C — REVISION REQUIRED`**.
9. **Is the architecture ready for broader research integration?** **NO.** Do not promote, merge, or advance to Phase 20.
10. **What is the single most important next decision?** Decide whether to authorize a targeted, human-approved **two-point redesign** addressing (a) decoupling `ICM_INSUFFICIENT_INTERIOR` at small `N=40` from blocking full-support `Safeguard D + paired PRESS` `PARTIAL_TRANSFER` (or using a 1D/radial or sample-size-adaptive interior rule), and (b) excluding `z = 0.0` unprobed/aborted boundary scores from the `covered` Platt pool (or switching `rs_True` to isotonic/histogram/conformal-only calibration) — OR whether to keep frozen Phase 19G as the baseline for Phase 19 completion.

---

## 3. Stopping Rule Honored
**STOPPED.** No automatic Stage 4.6I created, no implementation modifications, no additional seeds consumed, no branch merges, no default promotion, and no Phase 20 advancement.
