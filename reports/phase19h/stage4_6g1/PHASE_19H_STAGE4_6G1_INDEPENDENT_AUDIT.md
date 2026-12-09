# Project Caspian — Phase 19H Stage 4.6G.1
## Independent Mathematical & Implementation Red-Team Audit of `Caspian-MinUCD-D`

**Audit ID:** `CSP-P19H-S4_6G1-A001`  
**Date:** 2026-12-04  
**Scope:** Audit-only independent red-team review of Stage 4.6G (`models/caspian_min_ucd_d.py`, `tests/test_caspian_min_ucd_d.py`, and Stage 4.6G reports/manifests) against Stage 4.6F mathematical specifications and Phase 19H governance.  
**Operational Constraints Honored:** `0` source modifications, `0` test modifications, `0` seeds consumed, `0` empirical experiments run.

---

## 1. Executive Verdict

> ### **PRIMARY VERDICT: `C — REVISION REQUIRED`**
>
> `Caspian-MinUCD-D` is **NOT** ready to proceed to Stage 4.6H empirical falsification. Although all `102/102` tests pass and artifact isolation/preservation are verified intact, independent red-team inspection uncovered **four directly verified `MAJOR` mathematical and control-flow defects** in `models/caspian_min_ucd_d.py` (contradictory `PARTIAL_TRANSFER ∉ safe_set` state + fail-open `calibrator=None`, wrong nuisance quantity in the DWB-ICM gate, double-counting process noise in `sigma_tot`, and an unreachable dead `MAX_DELTA_Q_SE = 0.30` gate + omitted Wald/extrapolation checks from Stage 4.6F).
>
> The core architecture is **not rejected** (`D` not warranted): every defect has a localized, mathematically exact repair. Proceed to a targeted **Stage 4.6G.2** revision and re-audit (still `0` seeds consumed) before authorizing Stage 4.6H.

---

## 2. Repository Revision, Environment & Inspected Artifacts

- **Branch / Commit:** `research/phase-19h-stage4-6-first-principles` @ `b4d485e1b564b1ffe28f3cff7530b2e89b898528` (frozen Phase 19G `dcc4d68` verified present).
- **Runtime Environment:** Python `3.14.7`, NumPy `2.5.2`, SciPy `1.18.1`, Pytest `9.2.0`, `Linux-6.12.108-1-MANJARO-x86_64`.
- **Primary Files Independently Inspected:**
  - [caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_d.py)
  - [test_caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/tests/test_caspian_min_ucd_d.py)
  - [PHASE_19H_STAGE4_6G_IMPLEMENTATION_CONTRACT.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6g/PHASE_19H_STAGE4_6G_IMPLEMENTATION_CONTRACT.md)
  - [PHASE_19H_STAGE4_6G_IMPLEMENTATION_REPORT.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6g/PHASE_19H_STAGE4_6G_IMPLEMENTATION_REPORT.md)
  - [PHASE_19H_STAGE4_6G_TEST_REPORT.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6g/PHASE_19H_STAGE4_6G_TEST_REPORT.md)
  - [PHASE_19H_STAGE4_6G_LIMITATIONS.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6g/PHASE_19H_STAGE4_6G_LIMITATIONS.md)
  - [PHASE_19H_STAGE4_6G_SHA256_MANIFEST.txt](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6g/PHASE_19H_STAGE4_6G_SHA256_MANIFEST.txt)
  - Stage 4.6F reports (`reports/phase19h/stage4_6f/`), Stage 4.6E raw results ([p19h_stage4_6e_falsification_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_6e_falsification_results.json)), immutable MinUCD-C ([caspian_min_ucd.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd.py)), and all 13 SHA-256 manifests in `logs/phase19h/`.
- **Read-Only Verification Commands Executed:**
  1. Manifest-chain & isolation audit script (`exit 0`; `Non-test references to caspian_min_ucd_d: ['models/caspian_min_ucd_d.py']`).
  2. Read-only counterexample reproduction script (`exit 0`; directly verified `MAJOR-1a`, `MAJOR-1b`, `MAJOR-4a`).

---

## 3. Master Findings Register (Severity-Ranked)

| ID | Severity | Audit | Affected Component | Directly Verified Defect & Consequence | Smallest Necessary Resolution |
| :-: | :-: | :-: | :--- | :--- | :--- |
| **F-01** | **MAJOR** | F | `apply_non_silent_escalation_guard`, `CaspianMinUCDD.diagnose` | **(a) Contradictory state:** Under `CALIBRATION_INVALID` or `MONDRIAN_CONFORMAL_ONLY` with `proposed_action="PARTIAL_TRANSFER"`, guard returns `action="PARTIAL_TRANSFER"` while setting `safe_set=("RECONSTRUCT", "ABSTAIN")` (`action not in safe_set`!). **(b) Fail-open default:** `diagnose(calibrator=None)` sets `confidence_certified=True` and allows `TRANSFER` with zero calibration. **(c) Unhandled NaN/Inf:** `Z_t` containing `NaN` raises `LinAlgError: SVD did not converge` in `fit_pooled_target_sufficient_stats_d` instead of escalating to `ABSTAIN`. | Downgrade BOTH `TRANSFER` and `PARTIAL_TRANSFER` whenever `safe_set=("RECONSTRUCT", "ABSTAIN")`; set `confidence_certified=False` when `calibrator is None`; add finite-input guard at top of `diagnose()` and `fit_pooled_target_sufficient_stats_d()`. |
| **F-02** | **MAJOR** | D | `compute_dwb_geo_interior_icm` (`L409–L411`) | **Wrong nuisance quantity gated:** Computes `nuisance_ratio` from **translation** uncertainty `sigma_pos_box_diag`, which mean-centering `R_perp = R_int - mean(R_int)` already eliminates, instead of **rotation** alignment uncertainty $\sigma_\omega$ (which actually leaks linear $\Delta A \cdot Z_t$ into mean-centered ICM!). | Pass rotation/linear-drift alignment variance $\operatorname{tr}(\Sigma_{\delta Q \cdot Z})$ from Stage 1's `wls_sandwich` (`cov_omega`) into `compute_dwb_geo_interior_icm` for the $\tau_{\text{nuis}}$ gate. |
| **F-03** | **MAJOR** | C | `estimate_cross_fitted_target_interior` (`L275, L299`) | **Double-counting process noise in `sigma_tot`:** `sig_meas = sqrt(diag(U_box.T @ pooled.sigma_eps_hat @ U_box))` already includes process noise $\sigma_{\text{trans}}^2$; summing `sig_trans^2 + sig_align^2 + sig_meas^2` inflates non-alignment margin by $\approx \sqrt{2} = 1.414\times$ on linear compatible worlds, needlessly worsening finite-sample interior shrinkage. | Define excess measurement-noise variance $\sigma_{\text{meas,excess}}^2 = \max(0, \operatorname{diag}(U_{\text{box}}^\top \hat\Sigma_{\varepsilon,T} U_{\text{box}}) - \sigma_{\text{trans}}^2)$ OR use $\max(\sigma_{\text{trans}}^2, \sigma_{\varepsilon,T}^2) + \sigma_{\text{align}}^2$. |
| **F-04** | **MAJOR** | B | `StratumPlattConformalCalibrator` (`L470, L497–L503`) | **(a) Dead/unreachable gate:** Whenever `MIN_COVERED_CLASS_N = 25` passes, $\sup \operatorname{SE}(\hat\delta_q) = \sqrt{2/26} = 0.2774 < 0.30$, so `MAX_DELTA_Q_SE = 0.30` is mathematically unreachable. **(b) Omitted Stage 4.6F checks:** Wald significance $z(\hat\beta_s) > 2.0$, Hessian invertibility/conditioning, and out-of-support $z$ extrapolation checks from Stage 4.6F Section 5 were omitted. | Either tighten `MAX_DELTA_Q_SE` (e.g. `0.20`) or document it explicitly as a defense-in-depth invariant; implement Hessian-based Wald $z(\hat\beta_s) > 2.0$, singularity check, and out-of-support $z$ flag. |
| **F-05** | **MODERATE** | G | `tests/test_caspian_min_ucd_d.py` | `test_17` never asserted `act in safe_set` (missing `F-01a`); `test_04` mutated `st.delta_q_se = 0.35` to bypass dead gate `F-04a`; `test_14` is a single-seed smoke test omitting `cubic`; missing adversarial tests for separation, singular Hessian, conformal ties, and `NaN` in `diagnose()`. | Expand adversarial test suite in Stage 4.6G.2 to assert `act in safe_set`, test separation/ties/NaN/cubic, and remove manual state-mutation workarounds. |
| **F-06** | **MODERATE** | I | Historical manifests (`Stage 3`, `4.3`, `4.6D`) | Three older intermediate manifests report `1` superseded file each (`models/uncertainty_adequacy.py` updated in Stage 3.1; `uncertainty_adequacy_fast.py` fixed in Stage 4.4; `phase19h_stage4_6d_falsification.py` completed in Stage 4.6E). All terminal manifests (`Stage 3.1`, `4`, `4.4`, `4.5`, `4.6`, `4.6A–C`, `4.6E–G`) are `100%` intact. | Document superseded-file lineage explicitly in the preservation ledger (done in `ARTIFACT_PRESERVATION_LEDGER.md`); no retroactive rewriting. |

---

## 4. Direct Answers to All 10 Section 16 Questions

1. **Is MinUCD-D mathematically faithful to Stage 4.6F?** **Partially — NO on 3 points (`F-02`, `F-03`, `F-04b`).** Per-stratum Platt, ridge-PRESS, cross-fitting, and Bartlett DWB matrix match Stage 4.6F, but the nuisance gate uses translation instead of rotation uncertainty, `sigma_tot` double-counts process noise, and Wald $z(\hat\beta_s)>2.0$ + out-of-support checks were omitted.
2. **Is its calibration logic defensible under its stated assumptions?** **Mostly, pending `F-04`.** Separate per-stratum Bayes prior-odds algebra is exact under A7 (no concept drift), but omitting Wald $z(\hat\beta_s) > 2.0$ and Hessian conditioning allows noisy near-zero slopes to pass as `VALID_STRATUM_PLATT`.
3. **Does its geometry estimator support the claims being made?** **Mostly, pending `F-03`.** It preserves strict $(Z_t, A_t)$-measurability and zero self-influence, and honestly disclaims physical-wall identification, but double-counting $\sigma_{\text{trans}}^2$ distorts the margin by $\sqrt{2}$.
4. **Is the DWB/ICM procedure theoretically justified, or merely implemented correctly?** **Implemented cleanly (Bartlett PSD matrix is exact), asymptotically motivated under mixing, NOT finite-sample justified at `n_int=20`, and currently gating on the wrong nuisance parameter (`F-02`).**
5. **Are its conformal guarantees accurately represented?** **Yes, with one caveat:** finite-sample marginal/stratum-conditional Type-I control holds strictly under within-stratum exchangeability of covered nulls (A9), `n0_cov >= 19` gives minimum granularity `0.05` (exact tie-inclusive p-value), and prediction sets are never coerced to posteriors — **but** `PARTIAL_TRANSFER` can still escape `safe_set` under `MONDRIAN_CONFORMAL_ONLY` (`F-01a`).
6. **Can invalid states ever authorize confident transfer?** **YES in two paths (`F-01a`, `F-01b`):** `diagnose(calibrator=None)` authorizes `TRANSFER` with `confidence_certified=True` without calibration, and `CALIBRATION_INVALID` / `MONDRIAN_CONFORMAL_ONLY` leaves `PARTIAL_TRANSFER` active outside `safe_set=("RECONSTRUCT", "ABSTAIN")`.
7. **Do the tests meaningfully support the reported implementation claims?** **Partially (`F-05`).** Algebraic reference checks (`1.388e-16`, `0.0`, `1.110e-16`) are strong, but `test_17` missed `action in safe_set`, `test_04` masked a dead gate, and `test_14` is a single-seed smoke check.
8. **Is the artifact-preservation chain complete?** **Yes for all terminal stage manifests (`Stage 3.1`, `4`, `4.4`, `4.5`, `4.6`, `4.6A–C`, `4.6E–G`, frozen `19G`, immutable `MinUCD-C`),** with 3 documented superseded files in intermediate manifests (`Stage 3`, `4.3`, `4.6D`).
9. **Should Stage 4.6H proceed?** **NO.**
10. **What is the smallest scientifically defensible next step?** Authorize a bounded **Stage 4.6G.2** revision fixing `F-01` through `F-05` in `models/caspian_min_ucd_d.py` and `tests/test_caspian_min_ucd_d.py` (`0` seeds consumed), followed by a quick verification audit before preregistering Stage 4.6H.
