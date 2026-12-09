# Phase 19H — Revised Pre-Registered Experiment Registry (`CSP-P19H-E001-R1`)
## Uncertainty Model Adequacy & Statistical Robustness Investigation (Stage 1.1)

**Document:** `docs/phase19h/PHASE_19H_REVISED_EXPERIMENT_REGISTRY.md`  
**Supersedes:** [PHASE_19H_EXPERIMENT_REGISTRY.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_EXPERIMENT_REGISTRY.md) *(preserved read-only for audit history)*  
**Branch:** `feature/phase-19h-uncertainty-adequacy` (`HEAD: 2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee`)  
**Frozen Phase 19G Baseline:** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` *(never modified)*  
**Status:** **Stage 1.1 Revised Registry — Ready for Human Review & Stage 2 Authorization.** Thresholds lock by commit strictly prior to any Stage 3 confirmatory seed evaluation.

---

## 1. Verified Collision-Free Seed Allocation (`40` Historical Repo Logs Audited; `0` Overlaps)

Full provenance in [PHASE_19H_SEED_PROVENANCE_AUDIT.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_SEED_PROVENANCE_AUDIT.md). Seed `555` and range `551–625` are permanently retired. Phase 19G seeds `451–470` are permanently excluded from confirmatory use.

| Split | Seed Range | Count | Stage & Strict Firewall Role |
| :--- | :---: | :---: | :--- |
| `synth_unit` | `7101–7150` | `50` | Stage 2 unit, Jacobian/Woodbury, scale-invariance & exploratory synthetic geometry tests (`tests/test_phase19h.py`). **Never confirmatory.** |
| `exp_src` | `7201–7220` | `20` | Stage 2 exploratory source engrams (candidate model selection only). |
| `exp_tgt` | `7301–7310` | `10` | Stage 2 exploratory target logs per source (`20 × 10 = 200` pairs). |
| `calib_fit` | **`7401–7430`** | **`30`** | **Dedicated Stage 2 calibration & Mondrian split-conformal fit split** (strictly disjoint from `exp_src` and all confirmatory splits). |
| `conf_primary` | **`501–530`** | **`30`** | **Stage 3 Locked Confirmatory** primary benchmark (`C1–C7b` + `U1–U3` + `C_exp_205` + `C2_exp_205` across $N \in \{40, 80, 120\}$). |
| `conf_synth_h3` | **`1101–1150`** | **`50`** | **Stage 3 Locked Confirmatory** synthetic ground-truth geometry split for `P19H-H3`. |
| `conf_nested_src` | **`1201–1230`** | **`30`** | **Stage 3 Locked Confirmatory** nested sources for `P19H-H1` & `P19H-H2` (`S = 30`, $\ge 91.0\%$ worst-case $\rho=1.0$ cluster power). |
| `conf_nested_tgt` | **`1251–1260`** | **`10`** | **Stage 3 Locked Confirmatory** independent target logs per nested source (`30 × 10 = 300` pairs per $N$). |
| `conf_h2_c7` | **`1401–1550`** | **`150`** | **Stage 3 Locked Confirmatory** independent `C7_non_isomorphic` split (`P19H-H7`). |
| `conf_h2_c7b` | **`1601–1750`** | **`150`** | **Stage 3 Locked Confirmatory** independent `C7b_reconstruct` split (`P19H-H7`, zero shared source engrams with `C7`). |
| `conf_h2_u3` | **`1801–1950`** | **`150`** | **Stage 3 Locked Confirmatory** independent `U3_noniso_bnd` split (`P19H-H7`, zero shared source engrams with `C7`/`C7b`). |

---

## 2. Formal Experimental Matrix & Protocols (Exp-A through Exp-E)

### Exp-A — Shared Source-Parameter Epistemic Uncertainty
- **Grid:** Exploratory `20 × 10 = 200` pairs (`7201–7220 × 7301–7310`); Confirmatory **`30 × 10 = 300` pairs** (`1201–1230 × 1251–1260`); $N \in \{40, 80, 120\}$ (+ $N = 240$ exploratory), $N_{\text{src}} \in \{150, 350, 1000\}$.
- **Comparators:** `A0_19g_frozen` (`dcc4d68`), `A1_ecm_sandwich` (exact soft-responsibility sandwich using consistent $w_i = r_{i,0}$ without $w_i^2 = w_i$ assumption, evaluated at both `iter_2` and `conv_10`, plus `weights=None` ablation), `A2_chol_woodbury_marg` (Cholesky-factored Woodbury marginal Fisher).
- **Mandatory Unit Gate:** Verify `||G_i @ Sigma_Theta_a @ G_i.T - C_epi[i]||_max < 1e-12`, exact $\alpha$-scale invariance (`< 1e-10`), and finite Cholesky Woodbury at `cov_trans = 0`.
- **Metrics:** `emp_RMSE / pred_RMS`, nominal 68.3%/95%/99.7% interval coverage, REML between-source variance $\hat\tau_{\text{src}}^2$ vs within-source $\hat\sigma_{\text{tgt}}^2(N)$ with **source-cluster-level permutation F-test**, mean source bias $\mathbb{E}[\beta_s]$, and Safeguard C (`0/150` `C7` inflation).

### Exp-B — Source Geometry, Dimensionality Scope & Principled Expansion Testing
- **Exp-B1 (Controlled Synthetic Ground-Truth Geometry):** Exploratory on `7101–7150`; Confirmatory on **`conf_synth_h3` (`1101–1150`)**. Factors: tilt $\phi \in \{0^\circ, 2^\circ, 5^\circ, 10^\circ\}$, $N_{\text{src}} \in \{150, 350, 1000, 3000\}$, passive vs corner-exploring policy, oracle vs learned `U_box`. Reports bias/RMSE against **both** support $h_k$ and facet $f_k$, principal angles, and Shapley/sequential $R^2$ variance attribution across the 5 factors on real `Cluster_A` (`501–530`).
- **Exp-B2 (Expansion Test Calibration & True Expansion Recall):** Confirmatory on `501–530` ($N \in \{40, 80, 120\}$) across `C1_unchanged`, `C2_repr_only`, `C3_dyn_only`, **`C4_rew_only`**, plus two explicitly specified true-expansion controls:
  - **`C_exp_205`:** identical to `CLUSTER_A_NOMINAL` except `state_bound = 2.05` (same schema, $+0.45$ symmetric expansion).
  - **`C2_exp_205`:** identical to `CLUSTER_B_MIGRATED` except `state_bound = 2.05` (rotated schema + $+0.45$ expansion).
- **Comparators:** `B0_19g_z_expand` (frozen), `B1_oracle_free_geo_hessian` (Lie-algebra Gauss-Newton Hessian $\hat\sigma_{\text{geo}, k}$ from Revised Mathematical Analysis §B.4), `B2_null_calibrated_binom` (source self-prediction exceedance-rate null).

### Exp-C — Calibration, Log Loss, Base-Rate Shift & Mondrian Split-Conformal
- **Split Firewall:** Candidate models selected on `exp_src` (`7201–7220`), frozen, then all calibrators & conformal quantiles fit **strictly on `calib_fit` (`7401–7430`, `n = 30`)** and evaluated on `conf_primary` (`501–530`, `n = 30`) across $N \in \{40, 80, 120\}$ and shift conditions `U1–U3`.
- **Comparators:** `C0_19g_logistic`, `C1_corr_logistic`, `C2a_platt_prior_odds` (low-DOF Platt outputting log-LR separated from $\pi_{\text{cal}}$ for base-rate adjustment), `C2b_beta_cal` (3-param Beta), `C4_mondrian_conformal` (split-conformal p-values stratified by `repr_shift ∈ {False, True}`). *(2D isotonic removed due to small-sample overfitting.)*
- **Metrics:** Covered **Log Loss (NLL)**, **Brier score** (with Murphy `Reliability − Resolution + Uncertainty`), 5-bin **ECE**, **debiased ECE** with 10,000-draw bootstrap 95% CIs, **coverage** (enforcing `>= 0.65` floor), high-confidence errors, and prior-odds-adjusted shift calibration on `U1–U3`.

### Exp-D — 5-Way Uncertainty Taxonomy, Abstention & Tail-Risk Utility
- **Diagnostic Schema:** Explicitly emits 5 distinct categories (`GENUINE_INCOMPATIBILITY`, `INSUFFICIENT_EVIDENCE`, `GEOMETRIC_BOUNDARY_UNCERTAINTY`, `DYNAMICS_UNCERTAINTY`, `SUSPECTED_MISSPECIFICATION`).
- **Comparators:** `D0_19g_frozen` (35th-percentile gate), `D1_em_interior_gate` (interior-responsibility-weighted compatibility), `D2_decision_theoretic` (expected-utility rule, evaluated only if Exp-C passes `P19H-H5`).
- **`C5` Restart-Isolation Ablation:** Evaluates `C5_bnd_only` both with standard `ops_env.py` restarts (`[-1.2, 1.2]^4`) and with in-box restarts (`[-1.15, 1.15]^4`) to separate simulator restart artifacts from true wall clipping.
- **Utility Metrics (Invariant Full Denominators, `30 × 8 = 240` core trials):** Aggregate paired utility vs `always_scratch` and vs `D0_19g_frozen`, **per-condition mean delta across all 8 conditions**, **worst-20% $\text{CVaR}_{0.20}$**, and explicit harmful-transfer counts on `C7`, `C7b`, `U3`.

### Exp-E — High-Power Independent `H7` Safety & `M = 2000` Stress Ladder
- **Exp-E1:** Three completely independent `n = 150` splits (`C7: 1401–1550`, `C7b: 1601–1750`, `U3: 1801–1950`). Reports exact `k/150`, nominal 95% and **Bonferroni-3 (98.33%)** Wilson & Clopper-Pearson upper bounds, rejection rate, and harmful-transfer count.
- **Exp-E2:** 5-step MC stress ladder (`Step 0` idealized → `Step 5` full `Cluster_A`) with locked **`M = 2000`** MC replicates per step (variance-ratio relative SE `3.16%`) and explicit **`N = 120`** at Step 1 (plus `N = 40` diagnostic).

---

## 3. Hypothesis Hierarchy, Multiplicity Control & Pre-Registered Acceptance Criteria

### 3.1 Family-Wise Error Control Strategy
- **Primary Confirmatory Family (`5` hypotheses: `P19H-H1, H2, H4, H5, H7`):** Core scientific adequacy claims. Statistical $p$-value tests within the primary family are controlled at family-wise $\alpha_{\text{fam}} = 0.05$ via **Holm-Bonferroni** (and **Bonferroni-3**, $\alpha_{\text{each}} = 0.01667$, across the 3 independent splits of `P19H-H7`).
- **Secondary / Diagnostic Family (`3` hypotheses: `P19H-H3, H6, H8`):** Mechanistic attribution, downstream utility non-regression, and stress-ladder transparency. Reported with both unadjusted and Holm-adjusted $p$-values; never used to override a failed Primary hypothesis.
- **Honest Verdict Rule:** Every hypothesis is scored strictly **`MET`**, **`NOT MET`**, or **`REFUTED`** on locked Stage 3 confirmatory seeds.

### 3.2 Pre-Registered Hypotheses (`P19H-H1` through `P19H-H8`)

| ID | Tier | Inv. | Confirmatory Split | Pre-Registered Confirmatory Acceptance Criterion |
| :--- | :---: | :---: | :--- | :--- |
| **`P19H-H1`** | **Primary** | A | `1201–1230 × 1251–1260` (`300` pairs) | REML between-source variance $\hat\tau_{\text{src}}^2 > 0$ (source-cluster-level permutation F-test Holm $p < 0.01$) non-vanishing from $N = 40$ to $N = 120$, AND `A0_19g_frozen` `emp_RMSE / pred_RMS > 1.50×` at $N = 120$. |
| **`P19H-H2`** | **Primary** | A | `1201–1230 × 1251–1260` (`S = 30`) | Locked shared-source estimator (`A1_ecm_sandwich` or `A2_chol_woodbury_marg`, using consistent ECM weights $w_i = r_{i,0}$) achieves `emp_RMSE / pred_RMS ∈ [0.80, 1.25]` AND nominal 95% coverage `∈ [0.90, 0.99]` at **all** $N \in \{40, 80, 120\}$, AND `0/150` `C7` compatibility inflation (`1401–1550`). |
| **`P19H-H3`** | Secondary | B | `1101–1150` (`n = 50` synth) + `501–530` | On disjoint confirmatory synthetic geometry (`1101–1150`), injected tilt reproduces inward bias scaling linearly with $b(\|Ru_k\|_1 - \cos\phi_k)$ ($R^2 \ge 0.85$); on real `Cluster_A` (`501–530`), Shapley/sequential $R^2$ attributes $> 70\%$ of inward bias variance to the 5 identified factors. |
| **`P19H-H4`** | **Primary** | B | `501–530` (`n = 30`) | At **all** $N \in \{40, 80, 120\}$: `C1 <= 0.05`, `C2 <= 0.10`, `C3 <= 0.10`, **`C4 <= 0.10`**; AND true expansion recall `>= 0.85` on **`C_exp_205`** and `>= 0.75` on **`C2_exp_205`** (at $N = 120$). |
| **`P19H-H5`** | **Primary** | C | `501–530` (`n = 30`; fit on `7401–7430`) | At **all** $N \in \{40, 80, 120\}$: covered `ECE <= 0.06` (bootstrap 95% CI upper `<= 0.11`), covered `Brier <= 0.12`, covered **`Log Loss (NLL) <= 0.35`**, AND **coverage `>= 0.65`**; Mondrian split-conformal empirical coverage `>= 0.90` at nominal `95%`; prior-odds-adjusted `U1–U3` shift calibration reported transparently. |
| **`P19H-H6`** | Secondary | D | `501–530` (`n = 30`, $N = 40$) | `C5_bnd_only` recall `>= 0.95` (with restart-isolation ablation), `0/30` harmful transfer on `C7` & `U3`, non-inferior aggregate utility (`lower 95% CI >= -2.0` vs `D0`), **per-condition non-regression (no condition drop `> 3.0` pts vs `D0`)**, **non-degrading $\text{CVaR}_{0.20}$ vs `D0`**, and superiority over `always_scratch` (Holm $p < 0.01$). |
| **`P19H-H7`** | **Primary** | E | `C7: 1401–1550`, `C7b: 1601–1750`, `U3: 1801–1950` (`3 × 150` indep.) | On **each** independent `n = 150` split: **`k <= 1/150`** false boundary positives (guaranteeing **Bonferroni-3 98.33% Wilson upper `0.04877 < 0.05`**, CP `0.04477 < 0.05`; `82.7%` power per split at $p = 0.005$; nominal 95% `k <= 2/150` gives `80.9%` power at $p = 0.01$), `>= 98%` rejection rate, and `0/150` (`0.0%`) harmful transfer. |
| **`P19H-H8`** | Secondary | E | `M = 2000` MC/step; `1201–1230` Step 5 | At **`N = 120`** with **`M = 2000`** MC replicates (relative SE `3.16%`), `A0_19g_frozen` fails `[0.75, 1.30]` at Step 1 (shared `cov_trans`), while the locked Phase 19H estimator maintains `[0.75, 1.30]` through Step 3 (shared `cov_trans` + estimated rotation), with Steps 4–5 residual clipping/bias gaps quantified explicitly. |


---

## Stage 2.1 Exploratory Addendum (Pre-Stage 3 Candidate Lock)

**Status:** `EXPLORATORY ONLY — ALL LOCKED CONFIRMATORY SEEDS & HYPOTHESES UNCHANGED`

### 1. Newly Verified Stage 2.1 Exploratory Seed Allocations (`0` Repo Collisions)
- `s21_unit`: `7501–7520` (`20` seeds)
- `s21_inv_a`: `7601–7612` × `7651–7656` (`72` fresh source-target pairs)
- `s21_eval_src`: `7701–7725` (`25` fresh evaluation seeds)
- `s21_calib_fit`: `7801–7825` (`25` fresh disjoint calibration-fit seeds)
- `s21_c7_stress`: `7901–7940` (`40` fresh `C7`/`C7b`/control safety stress seeds)
- **Confirmatory Seeds Touched:** `0` (`501–530`, `1101–1150`, `1201–1260`, `1401–1950`, and spent `451–470` remain completely untouched).

### 2. Candidate Architecture Selected for Stage 3 Confirmatory Lock
- **Dynamics Compatibility Gate (Safeguard C + Safeguard D):** Source-only model-based `wls_sandwich` (zero target residuals) + `evaluate_clip_aware_compatibility(..., enable_support_guard=True, adaptive_misspec_guard=True)` (`max_support_excursion = 2.0`, `max_epistemic_ratio = 2.5`).
- **Post-Compatibility Alignment & Boundary Uncertainty:** Soft-responsibility-weighted empirical Huber-White **`wls_hc1`** + oracle-free Lie-algebra **`geo_hessian`**.
- **Out-of-Sample Calibration & Conformal Control:** **`PriorOddsPlattCalibrator`** (`C2a`) + **`MondrianConformalBoundaryDetector`** (`C4`), fit strictly on the disjoint confirmatory calibration-fit split.
- **Discarded Variants:** `wls_hc1_unweighted`, `wls_cluster`, `null_calibrated_binom`.
- **Artifact Provenance:** `models/uncertainty_adequacy.py` (`SHA-256: eb9c697e62170499ac10b7bb170c79da287628ee152738f09ccb301d713bf638`), `logs/phase19h/p19h_stage2_1_exploratory_results.json` (`SHA-256: 8fdd8010befc61bb53a09128a15903d8e65eebf7bca34af20e25baa9cd13b7fd`).


---

## Stage 3.1 Exploratory Resolution Addendum (Post-Stage 3 Robustness Investigation)

**Status:** `EXPLORATORY ONLY — ALL LOCKED STAGE 3 CONFIRMATORY SEEDS, PROTOCOLS & VERDICTS (H1–H7: 3/7 MET, 4/7 NOT MET) PRESERVED UNCHANGED`

### 1. Fresh Verified Stage 3.1 Exploratory Seed Allocations (`340` Repo JSONs Scanned; `0` Collisions)
- `s31_inv_a`: `8001–8015` (source clusters, `S = 15`) × `8051–8056` (target logs, `6` per source) = `90` nested pairs per $N \in \{40, 80, 120\}$.
- `s31_inv_b`: `8101–8150` (`n = 50` fresh seeds across `C1–C7b`, `C2_exp_205`; `200` `C1–C4` trials per budget, `600` total).
- `s31_inv_c_fit`: `8201–8240` (`40` seeds) | `s31_inv_c_val`: `8251–8275` (`25` seeds) | `s31_inv_c_test`: `8301–8340` (`40` seeds, `5` base-rate shifts $\pi \in \{0.15, 0.30, 0.50, 0.70, 0.85\}$).
- `s31_inv_d_util`: `8101–8140` (`40` seeds, $N = 40$) | `s31_inv_d_safety`: `8401–8460` (`60` independent `C7`/`C7b` safety seeds at $N \in \{40, 120\}$).
- **Confirmatory Seeds Reused:** `0` (`501–530`, `1101–1150`, `1201–1260`, `1401–1950`, and spent `451–470` untouched).

### 2. Candidate Estimator Update & Retired Variants
- **Recommended Unified Candidate (`D2_sand`):** Source-only `wls_sandwich` (for both compatibility gating and post-compatibility alignment uncertainty) + Safeguard D (`enable_support_guard=True`, `adaptive_misspec_guard=True`) + oracle-free Lie-algebra `geo_hessian` + `PriorOddsPlattCalibrator` (`C2a`) + `MondrianConformalBoundaryDetector` (`C4`).
- **Retired Variants:** `wls_hc1` (Stage 3 candidate; `1.4048×` finite-sample over-correction at $N=40$ on unshrunk 2-iteration ECM residuals), `wls_hc2`, `wls_hc3`, `wls_hc0`, `wls_cluster`.
- **Newly Proposed Exploratory Hypotheses (`[HYPOTHESIS]` — Pending Separate Future Lock):** `P19H-S4-H1` (nested `S >= 30` source-only `wls_sandwich` adequacy), `P19H-S4-H2` (power-sized `n = 100` geometric FP reduction giving `85.8%` Holm power at $p_0 = 0.025$), `P19H-S4-H3` (multi-shift $\pi \in [0.15, 0.85]$ prior-odds Platt calibration), `P19H-S4-H4` (invariant `k <= 1/150` hard safety).
- **Artifact Provenance:** `models/uncertainty_adequacy.py` (`SHA-256: e01fb99d14b9022cf09ad262c6b2b8bb6456756dead2f52782940d9470f67f67`), `experiments/phase19h_stage3_1_investigations.py` (`SHA-256: 591254c1344a52b7a9ae7e53db145a3e87a77430019a4697896c9e0b526643c6`), `logs/phase19h/p19h_stage3_1_exploratory_results.json` (`SHA-256: b35abb8f8908ae20cf60c78335c659cdca57680ee956fe91986afc1cd97d07fb`).
