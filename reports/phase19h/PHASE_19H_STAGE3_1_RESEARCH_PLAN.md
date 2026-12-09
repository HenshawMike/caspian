# Phase 19H Stage 3.1 — Targeted Statistical Resolution & Robustness Research Plan

**Status:** `EXPLORATORY STATISTICAL RESOLUTION — DOES NOT MODIFY STAGE 3 CONFIRMATORY VERDICTS`  
**Branch / HEAD:** `feature/phase-19h-uncertainty-adequacy` @ `b4d485e1b564b1ffe28f3cff7530b2e89b898528`  
**Frozen Phase 19G Base:** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` (untouched)  
**Stage 3 Confirmatory Integrity:** All `14/14` Stage 3 & frozen 19G SHA-256 hashes verified intact (`PHASE_19H_STAGE3_SHA256_MANIFEST.json`).

---

## 1. Mission & Non-Retroactivity Covenant

Phase 19H Stage 3 yielded `CONDITIONAL PASS — PARTIAL VALIDATION` (`3/7 MET`: `H4`, `H6`, `H7` at `0/300`; `4/7 NOT MET`: `H1`, `H2`, `H3`, `H5`). **Stage 3.1 preserves all original Stage 3 verdicts verbatim** and conducts four targeted, purely exploratory investigations on fresh, collision-free seeds (`8001–8499`) to resolve the exact statistical and mathematical mechanisms behind `H1`, `H2`, `H3`, and `H5`:

1. **Investigation A — HC1 vs. Source-Only WLS Sandwich (`H1` / `H2` Mechanism):** Quantify finite-sample HC0/HC1/HC2/HC3 leverage inflation under soft ECM responsibilities ($N_{\mathrm{Kish}} = (\sum w_i)^2 / \sum w_i^2$), decompose source-only vs. target-transition covariance, and compare empirical vs. predicted covariance across `90` fresh nested pairs (`15` source clusters).
2. **Investigation B — Geometric Power & Sample-Size Resolution (`H3` Mechanism):** Derive exact statistical power curves for `C1–C4` FP reduction from low baselines (`2.5% → 0.0%`), and evaluate `C1`, `C2`, `C3`, `C4` individually plus `C5`, `C2_exp_205`, `C7`, `C7b`, FN rate, coverage, and selective risk across `50` fresh seeds comparing `wls_sandwich + geo_hessian` vs. `wls_hc1 + geo_hessian`.
3. **Investigation C — Prior-Odds Platt Calibration Under Base-Rate Shifts (`H5` Mechanism):** Enforce a strict 3-way split (**fit** `8201–8240`, **validation** `8251–8275`, **test** `8301–8340`) and evaluate prior-odds-adjusted Platt calibration across **5 independently generated base-rate regimes** ($\pi_{\mathrm{tgt}} \in \{0.15, 0.30, 0.50, 0.70, 0.85\}$), measuring Brier, Log Loss, ECE + 95% CI, calibration slope/intercept, precision, recall, selective risk, and coverage.
4. **Investigation D — Integrated Safety & Candidate Comparison:** Compare `D0_19g` (frozen), `D1_hc1` (Stage 3 locked), and `D2_sand` (`wls_sandwich` + Safeguard D + `geo_hessian` + `PriorOddsPlattCalibrator`) on `40` fresh utility seeds + `60` independent `C7`/`C7b` safety stress seeds — verifying zero safety regression while testing `H1–H5` improvements.

---

## 2. Fresh Exploratory Seed Allocations (`0` Collisions Across All 340 Repo JSON Logs)

| Block | Seed Range | Count | Role |
|---|---:|---:|---|
| `s31_inv_a_src` × `s31_inv_a_tgt` | `8001–8015` × `8051–8056` | `90` pairs | Inv A: HC0/HC1/HC2/HC3 vs `wls_sandwich` (15 source clusters) |
| `s31_inv_b_d_eval` | `8101–8150` | `50` seeds | Inv B (`C1–C7b`, `C2_exp_205` at $N=40,80,120$) & Inv D (`8101–8140` utility) |
| `s31_inv_c_fit` | `8201–8240` | `40` seeds | Inv C: Strict calibration-fit split ONLY |
| `s31_inv_c_val` | `8251–8275` | `25` seeds | Inv C: Strict calibration-validation split ONLY |
| `s31_inv_c_test` | `8301–8340` | `40` seeds | Inv C: Strict held-out test split across 5 base-rate regimes |
| `s31_inv_d_safety` | `8401–8460` | `60` seeds | Inv D: Independent `C7` (`30`) + `C7b` (`30`) safety stress at $N=40,120$ |

**Evidence Tagging Standard:** Every claim in Stage 3.1 is tagged `[VERIFIED-MATH]` (proved analytically / verified to numerical tolerance), `[EXP-SUPPORTED]` (empirically measured on fresh exploratory seeds), or `[HYPOTHESIS]` (new exploratory hypothesis proposed for future confirmatory testing — never modifying Stage 3 verdicts).
