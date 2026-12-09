# Project Caspian — Phase 19H Stage 4 Research Plan
## Independent Confirmatory Validation of Unified Candidate `D2_sand`

**Document:** `reports/phase19h/PHASE_19H_STAGE4_RESEARCH_PLAN.md`  
**Branch:** `feature/phase-19h-stage4-confirmatory` *(branched cleanly from `feature/phase-19h-uncertainty-adequacy` @ `b4d485e1b564b1ffe28f3cff7530b2e89b898528`)*  
**Frozen Phase 19G Baseline:** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` *(preserved bit-for-bit; `D2_sand` remains strictly opt-in)*  
**Prior Stage 3 Confirmatory Record:** `logs/phase19h/p19h_stage3_confirmatory_results.json` (`SHA-256: 30d767fe...`, `CONDITIONAL PASS: 3/7 MET, 4/7 NOT MET` — **permanently preserved untouched**)  
**Authorization Scope:** **Stage 4.1 Design & Preregistration + Stage 4.2 Independent Design Review ONLY. Zero confirmatory execution.**

---

## 1. Scientific Purpose & Non-Negotiable Governance Principles

The objective of Phase 19H Stage 4 is **not** to prove that `D2_sand` works. Its objective is to determine, under a strictly pre-registered, independently reviewed, collision-free confirmatory protocol, whether the unified candidate `D2_sand` identified in Stage 3.1 provides statistically defensible improvements over the frozen Phase 19G baseline across:
1. Shared-source epistemic uncertainty adequacy (both on `Cluster_A` and on an unseen non-`Cluster_A` source environment).
2. Geometric uncertainty quantification and false-positive control without suppressing legitimate positive detections.
3. Out-of-sample probability calibration under unseen base-rate and distribution shifts.
4. Hard non-isomorphic transfer safety (which can never be traded off against aggregate utility or accuracy).
5. Integrated downstream decision utility, tail-risk (`CVaR_0.20`), and negative-transfer prevention.
6. Explicit stress testing of known Stage 3 / Stage 3.1 limitations (`C2_exp_205` low-$N$ recall, `C6_combined` recall, extreme base rates, non-`Cluster_A` generalization, nonlinear misspecification, and heavy wall clipping).

**Strict Scientific Invariants:**
- **No Weakening of Acceptance Criteria:** Every primary threshold retains or tightens prior Phase 19H standards. If `D2_sand` fails any primary hypothesis on locked confirmatory seeds, it is scored `NOT MET` or `REFUTED` honestly.
- **Zero Confirmatory Leakage:** All `880` Stage 4 seeds (`10001–11350`) are verified `0`-overlap against `368` historical repository JSONs and all experiment/test scripts (`2,491` unique prior seeds).
- **Strict 3-Way Calibration Firewall:** Calibration fitting (`10401–10450`), diagnostic validation (`10451–10480`), and confirmatory evaluation (`10501–10560`) use completely disjoint seed blocks; calibrators are frozen before touching any test seed.
- **Evidence Tagging Discipline:** Every claim is tagged `[VERIFIED-MATH]`, `[EXP-SUPPORTED]`, `[HYPOTHESIS]`, or `[PROPOSED-CORRECTION]`.

---

## 2. Locked Candidate Architecture (`D2_sand`, Strictly Opt-In)

`D2_sand` freezes the unified configuration selected in Stage 3.1 ([PHASE_19H_STAGE3_1_FINAL_RECOMMENDATION.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/PHASE_19H_STAGE3_1_FINAL_RECOMMENDATION.md)) without any post-hoc tuning:
1. **Shared-Source Dynamics & Alignment Covariance:** Source-only `wls_sandwich` (`models/uncertainty_adequacy.py`, consistent soft-ECM weights $w_i = r_{i,0}$, zero target-residual HC1/HC2/HC3 scaling).
2. **Non-Isomorphic & Misspecification Guards:** Safeguard D (`enable_support_guard=True`, `max_support_excursion=2.0`) + `adaptive_misspec_guard=True` (`max_epistemic_ratio=2.5`).
3. **Geometric Boundary Uncertainty:** Oracle-free Lie-algebra Gauss-Newton `geo_hessian` ($\hat\sigma_{\text{geo},k}$).
4. **Probability Calibration & Conformal Control:** `PriorOddsPlattCalibrator` (`C2a`) + `MondrianConformalBoundaryDetector` (`C4`, stratified by `repr_shift ∈ {False, True}`), fit strictly on `s4_h3_cal_fit` (`10401–10450`).

**Locked Comparator:** Frozen Phase 19G (`dcc4d68`: IID `19g_iid` uncertainty, `z_expand` boundary test, `C0_19g` unadjusted logistic calibration, `D0_19g` 35th-percentile gate) plus `always_scratch` for downstream utility.

---

## 3. Experimental Arms & Addressal of Known Limitations

| Arm | Target Question | Seed Block (Count) | Environments / Conditions |
| :--- | :--- | :---: | :--- |
| **Arm 1 (`H1`, `S1`)** | Shared-source uncertainty adequacy & generalization beyond `Cluster_A` | `10001–10030 × 10051–10060` (`Cluster_A`, `300` pairs/N)<br>`10101–10130 × 10151–10160` (`Cluster_C_alt`, `300` pairs/N) | `Cluster_A_nominal` AND unseen `Cluster_C_alt` (fresh orthogonal schema `1903`, distinct coupled `A_dyn_C`/`B_act_C`, `state_bound=1.85`, `noise_s=0.045`), $N \in \{40, 80, 120\}$. |
| **Arm 2 (`H2`, `S2`)** | Geometric FP control (`C1–C4`) & positive-control recall (`C5`, `C_exp_205`, `C2_exp_205`, `C6`) | `10201–10300` (`n = 100`) | `C1–C4` (`400` trials/N), `C5_bnd_only`, `C_exp_205`, `C2_exp_205`, `C6_combined`, `C7`, `C7b` at $N \in \{40, 80, 120\}$. |
| **Arm 3 (`H3`)** | Out-of-sample calibration under unseen base-rate & distribution shifts | Fit: `10401–10450` (`50`)<br>Val: `10451–10480` (`30`)<br>Test: `10501–10560` (`60`) | 5 unseen base-rate shifts $\pi \in \{0.15, 0.30, 0.50, 0.70, 0.85\}$ (`n=240`/shift) + distribution shifts `U1–U3`. |
| **Arm 4 (`H4` Hard Safety)** | Non-isomorphic transfer safety across 3 independent arms | `C7: 10601–10750` (`150`)<br>`C7b: 10801–10950` (`150`)<br>`U3: 11001–11150` (`150`) | Three completely independent `n = 150` arms (`450` total, zero shared source engrams across arms), evaluated at $N = 120$ (worst-case FP pressure) + $N = 40$ audit. |
| **Arm 5 (`H5`)** | Integrated decision utility, tail risk & negative transfer | `11201–11260` (`n = 60`) | All `8` core conditions (`480` trials at $N = 40$): mean utility, per-condition delta, `CVaR_0.20`, FP/FN transfer rates, abstention & negative-transfer frequency. |
| **Arm 6 (`S3–S5` Stress)** | Known-limitation & adversarial stress tests | `11301–11350` (`n = 50`) | (i) Heavy wall-clipping rescue (`state_bound = 1.05`, `>35%` wall hits); (ii) Nonlinear model-misspecification detection (`+0.12 * s^2` quadratic drift); (iii) Explicit low-$N$ `C2_exp_205` & `C6_combined` recall profiling. |

---

## 4. Pre-Registered Failure-Analysis Procedure

Regardless of whether Stage 4 yields `PASS`, `CONDITIONAL PASS`, or `FAIL`, the post-execution analysis MUST execute the following pre-registered failure-analysis protocol before any verdict is finalized:
1. **Zero-Masking Rule:** Report every failing seed, condition, and budget verbatim. Never aggregate away a single-arm failure (especially in `H4` safety or `H5` per-condition non-regression).
2. **Decomposition of Any `H1`/`S1` Failure:** Separate empirical/predicted variance discrepancy into (a) between-source REML variance $\hat\tau_{\text{src}}^2$, (b) within-source variance $\hat\sigma_{\text{tgt}}^2(N)$, (c) squared finite-sample bias $\|\mathbb{E}[\hat\Delta c - \Delta c]\|^2$, and (d) wall-clipping fraction.
3. **Forensic Reconstruction of Any `H4` Safety Failure:** If *even 1* false positive occurs on `C7`, `C7b`, or `U3`, reconstruct the exact seed's source/target telemetry, alignment $\hat R$, support excursion, epistemic ratio, conformal p-value, and counterfactual transfer utility.
4. **Calibration & Utility Tail Audit:** Inspect worst-20% utility episodes (`CVaR_0.20`), high-confidence calibration errors ($p > 0.85$ wrong), and extreme-shift ($\pi = 0.15, 0.85$) reliability diagrams.
5. **Strict Non-Retroactivity:** Any proposed fix discovered during failure analysis is tagged `[PROPOSED-CORRECTION]` and prohibited from being re-tested on Stage 4 confirmatory seeds.
