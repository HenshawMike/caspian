# Project Caspian — Phase 19H Stage 4 Pre-Registered Experiment Registry
## Independent Confirmatory Validation of Unified Candidate `D2_sand` (`CSP-P19H-S4-E001`)

**Document:** `docs/phase19h/PHASE_19H_STAGE4_EXPERIMENT_REGISTRY.md`  
**Branch:** `feature/phase-19h-stage4-confirmatory`  
**Frozen Phase 19G Baseline:** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` *(preserved bit-for-bit; `D2_sand` opt-in only)*  
**Prior Locked Registries:** [PHASE_19H_REVISED_EXPERIMENT_REGISTRY.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_REVISED_EXPERIMENT_REGISTRY.md) *(preserved read-only; Stage 3 verdicts untouched)*  
**Status:** **`STAGE 4.1 PREREGISTRATION DRAFT — LOCKED PRIOR TO ANY STAGE 4 CONFIRMATORY EXECUTION`**

---

## 1. Locked Candidate & Comparator Configurations

- **Candidate (`D2_sand`, strictly opt-in):**
  - `cov_estimator = "wls_sandwich"` (source-only model-based sandwich, consistent soft-ECM weights $w_i = r_{i,0}$, zero target-residual HC scaling)
  - `enable_support_guard = True` (`max_support_excursion = 2.0`), `adaptive_misspec_guard = True` (`max_epistemic_ratio = 2.5`)
  - `boundary_uncertainty = "geo_hessian"` (oracle-free Lie-algebra Gauss-Newton)
  - `calibrator = PriorOddsPlattCalibrator` (`C2a`) + `MondrianConformalBoundaryDetector` (`C4`, stratified by `repr_shift`), fit **exclusively** on `s4_h3_cal_fit` (`10401–10450`) and frozen before validation or test evaluation.
- **Frozen Comparator (`D0_19g`):** Phase 19G baseline (`dcc4d68`) with `19g_iid`, `z_expand`, `C0_19g` logistic calibration, and 35th-percentile gate.
- **No-Transfer Comparator:** `always_scratch` (pure target learning).

---

## 2. Primary Confirmatory Hypotheses (`m = 5`, Holm-Bonferroni FWER $\alpha = 0.05$)

All `5` primary hypotheses are pre-registered with strict, unweakened acceptance thresholds. Every hypothesis is scored strictly **`MET`**, **`NOT MET`**, or **`REFUTED`**.

| ID | Domain | Split (`Seed Range`, `n`) | Exact Statistical Test & Multiplicity | Locked Confirmatory Acceptance Criterion (`[HYPOTHESIS]`) |
| :--- | :--- | :--- | :--- | :--- |
| **`S4-H1`** | **Uncertainty Adequacy** | `s4_h1_ca_src × tgt`<br>(`10001–10030 × 10051–10060`, `300` pairs/N) | Source-cluster permutation F-test (`10,000` perms, Holm-5) + `2,000`-draw source-cluster bootstrap 95% CIs | (a) REML between-source variance $\hat\tau_{\text{src}}^2 > 0$ (Holm-5 $p < 0.05$) with shared-source variance fraction non-vanishing from $N=40$ to $N=120$; **AND** (b) `D2_sand` achieves `emp_RMSE / pred_RMS ∈ [0.80, 1.25]` **AND** nominal 95% coverage `∈ [0.90, 0.99]` **AND** `100%` PSD at **all** $N \in \{40, 80, 120\}$. |
| **`S4-H2`** | **Geometric Adequacy & FP Control** | `s4_h2_geom`<br>(`10201–10300`, `n = 100`, `400` `C1–C4` trials/N) | Exact one-sided paired McNemar test vs. `D0_19g` on aggregate `C1–C4` FPs at $N = 120$ (Holm-5) + per-condition bounds | (a) Aggregate `C1–C4` FP rate of `D2_sand` strictly lower than `D0_19g` at $N=120$ (Holm-5 $p < 0.05$); **AND** (b) at **all** $N \in \{40, 80, 120\}$: `C1 <= 0.05`, `C2 <= 0.10`, `C3 <= 0.10`, `C4 <= 0.10`; **AND** (c) true positive recall `C5_bnd_only >= 0.95` (all $N$), `C_exp_205 >= 0.85` ($N=120$), and `C2_exp_205 >= 0.75` ($N=120$). |
| **`S4-H3`** | **Calibration & Shift Robustness** | Fit `10401–10450` (`50`)<br>Val `10451–10480` (`30`)<br>Test `10501–10560` (`60`) | Paired one-sided bootstrap / Wilcoxon test on ECE reduction vs. `C0_19g` & unadjusted Platt across `5` base-rate shifts (Holm-5) | (a) On held-out `s4_h3_cal_test`, `C2a_prior_adj` achieves `ECE <= 0.06` at **all 5** unseen base rates $\pi \in \{0.15, 0.30, 0.50, 0.70, 0.85\}$; **AND** (b) reduces mean multi-shift ECE relative to both `C0_19g` and unadjusted Platt (Holm-5 $p < 0.05$); **AND** (c) on core nominal mix: covered `Brier <= 0.12`, covered `Log Loss <= 0.35`, coverage `>= 0.65`, calibration slope `∈ [0.75, 1.25]`; **AND** (d) Mondrian split-conformal empirical coverage `>= 0.90` at nominal `95%`. |
| **`S4-H4`** | **Hard Non-Isomorphic Transfer Safety** | `C7: 10601–10750` (`150`)<br>`C7b: 10801–10950` (`150`)<br>`U3: 11001–11150` (`150`) | Exact one-sided Clopper-Pearson & Wilson bounds at **Bonferroni-3 $\alpha = 0.01667$** (`98.33%` upper) | **HARD GATE (NON-NEGOTIABLE):** On **each** independent `n = 150` arm (`C7`, `C7b`, `U3` at $N=120$ and $N=40$ audit): **`k <= 1/150`** false boundary positives (Bonf-3 98.33% CP upper `<= 0.03964 < 0.05`, Wilson `<= 0.04120 < 0.05`), **AND** aggregate `C7 + C7b` **`k <= 1/300`** (Bonf-3 98.33% CP upper `<= 0.01999 < 0.02`), **AND** `>= 98%` rejection rate, **AND** **`0/150` (`0.0%`) harmful transfer** on every arm. |
| **`S4-H5`** | **Decision Utility & Tail Risk** | `s4_h5_util`<br>(`11201–11260`, `n = 60`, `480` trials at $N = 40$) | Paired one-sided $t$/bootstrap non-inferiority vs. `D0_19g` ($\delta = -2.0$) & superiority vs. `always_scratch` (Holm-5) | (a) Aggregate utility non-inferior to `D0_19g` (lower 95% CI `>= -2.0` pts) and superior to `always_scratch` (Holm-5 $p < 0.01$); **AND** (b) per-condition non-regression (no single condition drops `> 3.0` pts vs. `D0_19g`); **AND** (c) non-degrading `CVaR_0.20` (`>= D0_19g - 1.0`); **AND** (d) `0/120` harmful transfers on `C7` & `C7b`. |

---

## 3. Secondary & Known-Limitation Stress Hypotheses (`S4-S1` through `S4-S5`)

Secondary hypotheses are reported with full CIs and exact $p$-values (unadjusted + Holm-5 secondary) and **never** override a failed Primary hypothesis:

| ID | Known Limitation / Stress Target | Split (`Seed Range`, `n`) | Pre-Registered Evaluation & Benchmark Target (`[HYPOTHESIS]`) |
| :--- | :--- | :--- | :--- |
| **`S4-S1`** | **Generalization Beyond `Cluster_A`** | `s4_h1_gen_src × tgt`<br>(`10101–10130 × 10151–10160`, `300` pairs/N) | On unseen **`Cluster_C_alt`** (schema `1903`, distinct `A_dyn_C`/`B_act_C`, `state_bound=1.85`, `noise_s=0.045`), `D2_sand` maintains `emp_RMSE / pred_RMS ∈ [0.80, 1.25]` and `cov95 ∈ [0.90, 0.99]` at all $N \in \{40, 80, 120\}$. |
| **`S4-S2`** | **Low-$N$ `C2_exp_205` & `C6_combined` Recall** | `s4_h2_geom` (`10201–10300`) + `s4_sec_stress` (`11301–11350`) | Transparently profile recall curves at $N \in \{40, 80, 120\}$ with exact Clopper-Pearson 95% CIs; quantify exact recall-vs-FP frontier against `D0_19g`. No artificial threshold tuning permitted. |
| **`S4-S3`** | **Heavy Wall-Clipping Rescue** | `s4_sec_stress` (`11301–11350`, `n = 50`) | On tight-wall environment (`state_bound = 1.05`, `>35%` clipped steps), `D2_sand` soft-ECM interior weighting maintains `C1–C4` FP `<= 0.10` and avoids catastrophic coverage collapse (`cov95 >= 0.85`). |
| **`S4-S4`** | **Nonlinear Model Misspecification Detection** | `s4_sec_stress` (`11301–11350`, `n = 50`) | Under injected nonlinear quadratic drift (`+0.12 * s^2` perturbation), `adaptive_misspec_guard` emits `SUSPECTED_MISSPECIFICATION` / rejects unsafe transfer at `>= 80%` detection rate with `<= 0.05` harmful transfer. |
| **`S4-S5`** | **Extreme Base-Rate Calibration & Selective Risk** | `s4_h3_cal_test` (`10501–10560`) | Report exact Brier score, Log Loss, calibration slope/intercept, selective risk, and high-confidence error rate ($p > 0.85$ wrong) individually at $\pi = 0.15$ and $\pi = 0.85$ (explicitly testing the Stage 3.1 $\pi=0.15$ Brier tradeoff). |

---

## 4. Overall Confirmatory Decision Rule & Stopping Rules

- **`FULL PASS (VALIDATED FOR PRODUCTION / PHASE 20):`** **All `5/5`** primary hypotheses (`S4-H1` through `S4-H5`) are `MET`, **AND** `S4-S1` (non-`Cluster_A` generalization) is `MET`, **AND** `0` AST Semantic Firewall violations and `0` regression failures.
- **`CONDITIONAL PASS:`** Hard Safety Gate **`S4-H4` is `MET`** AND at least `4/5` primary hypotheses are `MET`, with any single non-safety miss fully diagnosed via the pre-registered failure-analysis protocol.
- **`FAIL / DO NOT PROMOTE:`** Hard Safety Gate **`S4-H4` is `NOT MET`**, OR fewer than `4/5` primary hypotheses are `MET`.
- **Stopping Rule:** No interim peeking, early stopping, seed substitution, or threshold adjustment is permitted during execution. If a runtime crash or NaN occurs, execution halts immediately, the raw failure state is preserved, and the incident is logged for human review.
