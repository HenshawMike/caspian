# Project Caspian — Phase 19G Final Forensic Audit (`CSP-P19G-FORENSIC-AUDIT-001`)

**Audit Date:** 2026-12-01  
**Audit Type:** Independent Read-Only Forensic Audit (Prerequisite to Merge Review)  
**Target Branch:** `feature/phase-19g-foundational-consolidation`  
**Stage D Artifact Commit (`HEAD`):** `2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee`  
**Frozen Model Base Commit (`HEAD~1`):** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6`  
**Input Raw Data:** [logs/phase19g/p19g_stage_d_confirmatory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19g/p19g_stage_d_confirmatory_results.json)  
**Input Raw Data SHA-256:** `091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4` *(Verified Exact Match)*  
**Audit Script:** [experiments/audit_phase19g.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/audit_phase19g.py) (`SHA-256: 6d5fbaf25cac923496c0a417fcdef98652e7393cd88876d74283998bf7d9a0cf`)  
**Machine-Readable Audit Output:** [logs/phase19g/p19g_forensic_audit_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19g/p19g_forensic_audit_results.json)  
**Concise Formal Summary:** [docs/phase19g/PHASE_19G_AUDIT_SUMMARY.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19g/PHASE_19G_AUDIT_SUMMARY.docx)

---

## Executive Verdict

> ### **CONDITIONAL PASS — REVIEW REQUIRED**
>
> All reported Stage D aggregate statistics (**125/125 numerical metrics reconciled, 0 discrepancies**), hypothesis verdicts (**8/8 matched**, `7/8 MET`, `P19G-H5 NOT MET`), and experiment integrity claims (**12/12 verified**, including 0 seed contamination, 0 model edits during Stage D, `0/800` MAP monotonicity violations, `0` AST semantic firewall violations, and `50/50` passing tests) are independently reproducible from the frozen raw JSON.
>
> However, deep forensic auditing uncovered **five material methodological and modeling limitations** — most critically two **systematic uncertainty-model misspecification mechanisms** that explain the `N = 120` `C2`/`C3` false-positive increase (`1.90×` offset-error underestimation from treating shared source-dynamics error as i.i.d. across target transitions; `9.39×` unmodeled source box-normal inward bias amplified by `z_expand` conditional-tail selection), a **`5.2×` degradation in covered ECE as `N` increases from `40` to `120`** (`0.0176 → 0.0917`), an idealized-vs-empirical scope gap in `P19G-H7`'s Monte Carlo validation, and structural downstream utility insensitivity in `C2/C3/C4/C7/C7b`. These limitations require explicit review prior to any merge or Phase 20 authorization.

---

## 0. Audit Methodology & Immutable Constraint Verification

Before running any calculations, all five immutable audit constraints were verified read-only against Git and SHA-256 checksums:

| Constraint | Expected Value | Observed Value | Status |
| :--- | :--- | :--- | :---: |
| Active branch | `feature/phase-19g-foundational-consolidation` | `feature/phase-19g-foundational-consolidation` | **PASS** |
| Stage D artifact commit (`HEAD`) | `2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee` | `2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee` | **PASS** |
| Frozen model base commit (`HEAD~1`) | `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` | `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` | **PASS** |
| Raw Stage D results SHA-256 | `091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4` | `091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4` | **PASS** |
| Working-tree diff on tracked files | `0` lines modified | `0` lines modified (`models/`, `logs/phase19*`, `docs/phase19g/EXPERIMENT_REGISTRY.md` untouched) | **PASS** |

**Methodology:** A standalone deterministic script ([experiments/audit_phase19g.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/audit_phase19g.py)) independently parsed raw `per_seed` records in [p19g_stage_d_confirmatory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19g/p19g_stage_d_confirmatory_results.json) without rounding intermediate float64 quantities, re-implemented Wilson intervals, 5-bin ECE, Brier scores, paired bootstrap CIs, two-sided sign-flip permutation tests with Holm-Bonferroni correction, exact Wilcoxon signed-rank tests, and paired t-tests, and performed read-only deterministic replays through the frozen model at `dcc4d68` to extract latent face-level diagnostics for Audits B, C, and D.

---

## 1. Audit A — Independent Reconstruction of Confirmatory Statistics

### 1.1 Denominator Audit
Every metric denominator reported in [PHASE_19G_FINAL_REPORT.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19g/PHASE_19G_FINAL_REPORT.md) was checked directly against the raw `per_seed` array (`20` confirmatory seeds `451–470` × `8` conditions `C1–C7b` = `160` trials per configuration):

| Metric Family | Exact Denominator Definition | Value for Config D (`N = 40`) |
| :--- | :--- | :--- |
| `TP, FP, FN, TN` | All trials (`n = 160`), with `INSUFFICIENT_EVIDENCE` mapped to predicted negative (`p = 0`) | `21 / 3 / 19 / 117` (`sum = 160`) |
| `Precision` | Predicted positive trials (`TP + FP`) | `21 / 24 = 0.875000` |
| `Recall` | True boundary-shifted trials (`C5` + `C6`, `TP + FN = 40`) | `21 / 40 = 0.525000` |
| `F1` | Harmonic mean of full-trial Precision and Recall (`n = 160`) | `42 / 64 = 0.656250` |
| `FPR` | True unchanged/non-isomorphic negative trials (`C1–C4, C7, C7b`, `FP + TN = 120`) | `3 / 120 = 0.025000` |
| `Coverage` | Non-abstained (`status != INSUFFICIENT_EVIDENCE`) trials over all `160` trials | `110 / 160 = 0.687500` |
| `Covered F1` | Harmonic mean of Precision and Recall restricted to covered trials (`n = 110`: `TP=21, FP=3, FN=9, TN=77`) | `42 / 54 = 0.777778` |
| `Selective Risk` | Incorrect covered decisions (`cov_FP + cov_FN`) over covered trials (`n = 110`) | `12 / 110 = 0.109091` |
| `Brier (cov)` / `ECE (cov)` | Covered trials only (`n = 110`), using Stage D's logistic score `prob_bnd` | `0.069240` / `0.017572` |
| `Brier (all)` / `ECE (all)` | All `160` trials (assigning `prob_bnd = 0.50` to all `50` abstained trials) | `0.125727` / `0.103125` |
| Per-condition rates | `n = 20` seeds per condition (`C1–C7b` individually) | `1/20 = 0.05` (`C2, C3, C4`), `0/20` (`C1, C7, C7b`) |
| Paired utility | `n = 20` seed-level averages, each averaged equally over all `8` conditions (`160` episodes sets/model) | `D = 267.2670`, `A = 267.7149`, `Scratch = 230.0287` |

*(Important Denominator Note: In the Stage D report table, `Brier` and `ECE` are explicitly labeled `Brier (cov) / ECE (cov)` (`n = 110` for Configs B/C/D; `n = 125` for Config A), whereas `brier_all` (`0.1257`) and `ece_all` (`0.1031`) are stored in the raw JSON but not printed in the main executive table. Both are audited in Audit D.)*

### 1.2 Full Reconciliation Table (125 Metrics Reconciled; Key Subset Below, Complete 125 Rows in JSON)

All **125** reconciled metrics in [p19g_forensic_audit_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19g/p19g_forensic_audit_results.json) matched reported values within 4-decimal report rounding (`<= 5.0e-5`, `0.0` exact for all counts and exact binary/decimal ratios). **Discrepancies found: `0`.**

| Metric | Reported value | Independently reconstructed value | Difference | Verdict |
| :--- | ---: | ---: | ---: | :---: |
| `A_baseline_19ff` TP / FP / FN / TN | `34 / 20 / 6 / 100` | `34 / 20 / 6 / 100` | `0` | **MATCH** |
| `A_baseline_19ff.precision` | `0.6296` | `0.6296296296` | `2.96e-05` | **MATCH** |
| `A_baseline_19ff.recall` | `0.8500` | `0.8500000000` | `0.00e+00` | **MATCH** |
| `A_baseline_19ff.f1` | `0.7234` | `0.7234042553` | `4.26e-06` | **MATCH** |
| `A_baseline_19ff.covered_f1` | `0.7473` | `0.7472527473` | `4.73e-05` | **MATCH** |
| `A_baseline_19ff.fpr` | `0.1667` | `0.1666666667` | `3.33e-05` | **MATCH** |
| `A_baseline_19ff.coverage` | `0.7812` | `0.7812500000` | `5.00e-05` | **MATCH** |
| `A_baseline_19ff.selective_risk` | `0.1840` | `0.1840000000` | `0.00e+00` | **MATCH** |
| `A_baseline_19ff.brier_covered` | `0.1800` | `0.1799830912` | `1.69e-05` | **MATCH** |
| `A_baseline_19ff.ece_covered` | `0.2322` | `0.2322496000` | `4.96e-05` | **MATCH** |
| `B_uncertainty_only` TP / FP / FN / TN | `25 / 9 / 15 / 111` | `25 / 9 / 15 / 111` | `0` | **MATCH** |
| `B_uncertainty_only.f1` / `covered_f1` | `0.6757` / `0.7812` | `0.6756756757` / `0.7812500000` | `2.43e-05` / `5.00e-05` | **MATCH** |
| `B_uncertainty_only.fpr` / `selective_risk` | `0.0750` / `0.1273` | `0.0750000000` / `0.1272727273` | `0.0` / `2.73e-05` | **MATCH** |
| `B_uncertainty_only.brier_cov` / `ece_cov` | `0.0806` / `0.0780` | `0.0806261122` / `0.0779685455` | `2.61e-05` / `3.15e-05` | **MATCH** |
| `C_iterative_only` TP / FP / FN / TN | `29 / 16 / 11 / 104` | `29 / 16 / 11 / 104` | `0` | **MATCH** |
| `C_iterative_only.f1` / `covered_f1` | `0.6824` / `0.7733` | `0.6823529412` / `0.7733333333` | `4.71e-05` / `3.33e-05` | **MATCH** |
| `C_iterative_only.fpr` / `selective_risk` | `0.1333` / `0.1545` | `0.1333333333` / `0.1545454545` | `3.33e-05` / `4.55e-05` | **MATCH** |
| `C_iterative_only.brier_cov` / `ece_cov` | `0.1192` / `0.1621` | `0.1191819614` / `0.1621072727` | `1.80e-05` / `7.27e-06` | **MATCH** |
| `D_combined` TP / FP / FN / TN | `21 / 3 / 19 / 117` | `21 / 3 / 19 / 117` | `0` | **MATCH** |
| `D_combined.precision` | `0.8750` | `0.8750000000` | `0.00e+00` | **MATCH** |
| `D_combined.recall` | `0.5250` | `0.5250000000` | `0.00e+00` | **MATCH** |
| `D_combined.f1` | `0.6563` | `0.6562500000` | `5.00e-05` | **MATCH** |
| `D_combined.covered_f1` | `0.7778` | `0.7777777778` | `2.22e-05` | **MATCH** |
| `D_combined.fpr` | `0.0250` | `0.0250000000` | `0.00e+00` | **MATCH** |
| `D_combined.coverage` | `0.6875` *(table: `0.688`)* | `0.6875000000` | `0.00e+00` | **MATCH** |
| `D_combined.selective_risk` | `0.1091` | `0.1090909091` | `9.09e-06` | **MATCH** |
| `D_combined.brier_covered` | `0.0692` | `0.0692395787` | `3.96e-05` | **MATCH** |
| `D_combined.ece_covered` | `0.0176` | `0.0175723636` | `2.76e-05` | **MATCH** |
| `D_combined.brier_all` / `ece_all` | `0.1257` / `0.1031` | `0.1257272104` / `0.1031246250` | `2.72e-05` / `2.46e-05` | **MATCH** |
| `D_combined.seed_f1_mean` / `seed_f1_sd` | `0.6317` / `0.2441` | `0.6316666667` / `0.2441059592` | `3.33e-05` / `5.96e-06` | **MATCH** |
| `TaskB.N_40` F1 / covF1 / DecAcc | `0.6563` / `0.7778` / `0.9000` | `0.656250` / `0.777778` / `0.900000` | `<= 5.00e-05` | **MATCH** |
| `TaskB.N_80` F1 / covF1 / DecAcc | `0.7838` / `0.8657` / `0.9563` | `0.783784` / `0.865672` / `0.956250` | `<= 5.00e-05` | **MATCH** |
| `TaskB.N_120` F1 / covF1 / DecAcc | `0.8434` / `0.8642` / `0.9750` | `0.843373` / `0.864198` / `0.975000` | `<= 2.65e-05` | **MATCH** |
| `TaskB` `C2_repr_only` FPR (`N=40/80/120`) | `0.05` / `0.10` / `0.15` | `0.0500` / `0.1000` / `0.1500` | `0.00e+00` | **MATCH** |
| `TaskB` `C3_dyn_only` FPR (`N=40/80/120`) | `0.05` / `0.10` / `0.15` | `0.0500` / `0.1000` / `0.1500` | `0.00e+00` | **MATCH** |
| `TaskB` `C6_combined` Recall (`N=40/80/120`) | `0.15` / `0.45` / `0.75` | `0.1500` / `0.4500` / `0.7500` | `0.00e+00` | **MATCH** |
| `TaskB` `mean_sigma_pos_C2` (`N=40/80/120`) | `0.13359` / `0.09340` / `0.07564` | `0.133590` / `0.093395` / `0.075639` | `<= 5.00e-06` | **MATCH** |
| `TaskB` `mean_align_rmse_C2` (`N=40/80/120`) | `0.03131` / `0.03179` / `0.03210` | `0.031308` / `0.031786` / `0.032098` | `<= 4.00e-06` | **MATCH** |
| `TaskC` MAP violations (all 5 settings, 800 runs) | `0 / 800` | `0 / 800` | `0` | **MATCH** |
| `TaskC` `worst_delta_obs_ll` (`iter_5`) | `-2.0233e-05` | `-2.0232667566e-05` | `0.00e+00` | **MATCH** |
| `TaskC` `max_simplex_err` (all 5 settings) | `2.2204e-16` | `2.2204460493e-16` | `0.00e+00` | **MATCH** |
| `Utility.always_scratch_mean` | `230.0287` | `230.0287106250` | `1.06e-05` | **MATCH** |
| `Utility.ConfigA_mean` / `ConfigD_mean` | `267.7149` / `267.2670` | `267.7149125` / `267.2669681` | `<= 3.19e-05` | **MATCH** |
| `Utility.D_minus_scratch` (`dz`) | `+37.2383` (`+1.6962`) | `+37.2382575` (`+1.696240`) | `4.25e-05` | **MATCH** |
| `Utility.D_minus_A` (`dz`) | `-0.4480` (`-0.1528`) | `-0.4479444` (`-0.152752`) | `5.56e-05` | **MATCH** |

---

## 2. Audit B — Forensic Investigation of the `N = 120` False-Positive Increase (Priority)

Across `N = 40 → 80 → 120`, total Config D false positives rise monotonically from **`3 → 5 → 8`**:
- `C2_repr_only`: `1/20 (5%) → 2/20 (10%) → 3/20 (15%)`, with strictly nested seed sets **`[460] ⊂ [460, 469] ⊂ [458, 460, 469]`**.
- `C3_dyn_only`: `1/20 (5%) → 2/20 (10%) → 3/20 (15%)`, with strictly nested seed sets **`[462] ⊂ [462, 466] ⊂ [462, 465, 466]`** *(crossing H4's `<= 0.10` threshold at `N = 120`!)*.
- `C1_unchanged`: `0/20 (0%) → 0/20 (0%) → 1/20 (5%)`, adding seed **`[470]`** at `N = 120`.
- `C4_rew_only`: constant `1/20 (5%)` on seed **`[466]`** across all three budgets.

### 2.1 Causal Proof: Two Distinct Systematic Uncertainty-Model Misspecification Mechanisms

Read-only deterministic replay of all 20 confirmatory seeds across `N ∈ {40, 80, 120}` against the exact noiseless simulator geometry established **two independent, systematic mathematical causes**:

#### Root Cause 1 (`C2_repr_only`): Fisher Information Violates I.I.D. Assumption on Correlated Source-Model Parameter Error
In `models/probabilistic_diagnostics.py:448`, `estimate_alignment_uncertainty` forms the joint Fisher information matrix by summing over all $N$ target transitions:
$$\mathcal{I}_{\text{joint}} = \sum_{i=1}^{N} w_i J_i^\top C_{\text{pred},i}^{-1} J_i \propto N \implies \Sigma_c^{\text{Fisher}} = [\mathcal{I}_{\text{joint}}^{-1}]_{cc} \propto \frac{1}{N}.$$
Even though $C_{\text{pred},i} = \Sigma_{\varepsilon,a_i} + Q_{\text{epi}}^\top \operatorname{diag}(\psi_i^\top \Sigma_{a_i,k} \psi_i) Q_{\text{epi}}$ contains the source epistemic variance $\Sigma_{\theta_{\text{src}}}$, summing $N$ terms treats the source dynamics estimation error $\delta\theta_{\text{src}}$ (fixed once from the $N_{\text{src}} = 350$ source log, plus boundary-clipping shrinkage bias) as if it were **independent fresh random noise on every target transition $i$**. In reality, $\delta\theta_{\text{src}}$ is **100% correlated across all $N$ target transitions**, creating an irreducible $O(1/\sqrt{N_{\text{src}}})$ floor on empirical alignment offset error $|\delta c_{\text{box}}|$ that **does not shrink with target sample size $N$**:

| Sample Budget (`C2_repr_only`, `80` face-seed pairs) | Empirical Offset RMSE $\|\delta c_{\text{box}}\|$ | Analytical Fisher RMS $\sigma_{\text{pos}}$ | Ratio (Empirical / Predicted) | Mean Rotation Error $\|Q - Q_{\text{true}}\|_F$ | $P(|\delta c|/\sigma > 2)$ | $P(|\delta c|/\sigma > 3)$ | Max $|\delta c|/\sigma$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`N = 40`** | `0.1604` | `0.1364` | **`1.176×`** | `0.0413` | `10.0%` | `5.0%` | `3.43` |
| **`N = 80`** | `0.1415` | `0.0954` | **`1.482×`** | `0.0347` | `17.5%` | `7.5%` | `3.74` |
| **`N = 120`** | **`0.1468`** | **`0.0773`** | **`1.900×`** | `0.0312` | **`22.5%`** | **`13.8%`** | **`5.71`** |

While the analytical Fisher standard error shrinks faithfully at the $1/\sqrt{N}$ rate (`0.1364 → 0.0773`, ratio `1.76× ≈ √3`), the actual empirical offset RMSE stalls at **`0.141–0.160`**, causing the model to underestimate offset standard deviation by **`1.90×` (`3.61×` variance underestimation)** at `N = 120` and inflating $3\sigma$ tail exceedances to **`13.8%`** (versus `0.27%` for a calibrated Gaussian). On seed `458` at `N = 120`, an offset error of `0.34–0.46` across all 4 faces collides with `σ_pos = 0.067–0.088` (`|δc|/σ = 4.96–5.71`), triggering false positives on **all four faces simultaneously**.

#### Root Cause 2 (`C3_dyn_only`, `C1_unchanged`, `C4_rew_only`): `9.39×` Unmodeled Source-Bound Inward Bias + Conditional-Tail `z_expand` Amplification
**100% (`10/10`) of all non-representation-shift false positives across `C1`, `C3`, and `C4` at every budget `N ∈ {40, 80, 120}` are `z_expand` (`z_el` or `z_eh`) false positives — zero `z_tight`, zero `z_span`.** Three compounding mechanisms drive the `N = 40 → 80 → 120` increase:
1. **Unmodeled source box-normal tilt & corner inward bias (`9.39×` larger than `src_sigma_bnd`):** Because `src_dyn.U_box` is learned from noisy 350-step source rollouts, its basis normals are slightly tilted relative to the true `[-1.6, 1.6]^4` hypercube axes. Along a tilted unit normal $u_k$, the true extreme box extent is $1.6 \sum_j |A_{jk}| > 1.6$ (reaching `1.67–1.80` on failing seeds). Finite passive source trajectories rarely visit 4D hypercube corners, biasing `l_src` / `u_src` inward relative to the true box projection. Across all **`87` verified source face-sides** in seeds `451–470`:
   - Mean inward bias = **`+0.0698`**, RMSE inward bias = **`0.0836`**, max inward bias = **`+0.2634`**.
   - Mean estimated `src_sigma_bnd` = **`0.00841`** → **`RMSE(bias) / RMS(src_sigma_bnd) = 9.39×`** (up to **`36×`** on seed `466` face `2`!).
2. **Shrinking `sigma_eff` with $N$ when `repr_shift = False`:** Because `sig_al = 0.0`, `models/probabilistic_diagnostics.py:810` sets $\sigma_{\text{eff}} = \sqrt{\sigma_{\text{proj}}^2 / \max(n_{\text{contact}}, 1) + \sigma_{\text{bnd,src}}^2}$. As $N$ grows from `40 → 120`, wall contact counts grow, shrinking $\sigma_{\text{eff}}$ down toward the `~0.010–0.018` floor.
3. **Growing tail-exceedance count & conditional-tail conditioning bias in `z_expand` (`lines 815–818`):** The expansion test filters `exp_lo_m = Vt[:, k] < l_src[k] - 2*sig_eff` requiring `>= 3` points, then divides `l_src[k] - mean(Vt[exp_lo_m, k])` by `sig_eff`. As $N$ triples, more valid target states visit the true box corner strictly outside the inward-biased `l_src` (crossing `>= 3` points on seeds `466`, `465`, and `470`), while conditioning on exceeding `2*sig_eff` inflates the numerator against the shrinking `1/sqrt(n_lo)` denominator.

### 2.2 Complete Trial-Level Forensic Table (Every FP in `C2`, `C3`, `C1`, `C4` across `N = 40, 80, 120`)

| Cond | Seed | `N` | Triggered Face(s) & Test | `max_z` | `sig_eff` (active) | Key Causal Quantity (Offset Error `dc_box` OR Source Inward Bias) | Error / Modeled σ | Exceeding Pts (`n_exp`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **`C2`** | `460` | `40` | `f2: z_expand_lo = 3.31` | `3.307` | `0.1340` | `dc_box[2] = +0.435` vs `σ_pos = 0.1326` (`rot_err = 0.0735`) | **`3.28×`** | — |
| **`C2`** | `460` | `80` | `f2: z_expand_lo = 3.45` | `3.454` | `0.0949` | `dc_box[2] = +0.321` vs `σ_pos = 0.0938` (`rot_err = 0.0444`) | **`3.42×`** | — |
| **`C2`** | `460` | `120` | `f2: z_expand_lo = 3.79` | `3.785` | `0.0770` | `dc_box[2] = +0.306` vs `σ_pos = 0.0757` (`rot_err = 0.0257`) | **`4.04×`** | — |
| **`C2`** | `469` | `80` | `f1: z_tight_hi = 3.24` | `3.235` | `0.0931` | `dc_box[1] = +0.309` vs `σ_pos = 0.0911` (`rot_err = 0.0391`) | **`3.39×`** | — |
| **`C2`** | `469` | `120` | `f3: z_expand_lo = 3.44` | `3.441` | `0.0773` | `dc_box[3] = +0.270` vs `σ_pos = 0.0765` (`rot_err = 0.0469`) | **`3.54×`** | — |
| **`C2`** | `458` | `120` | `f0: z_el=4.39, f1: z_el=4.32, f2: z_tl=4.74, f3: z_el=4.14` | `4.743` | `0.0686–0.0899` | `dc_box = [+0.455, +0.342, -0.357, +0.442]` (`‖dc‖=0.804`) vs `σ_pos = 0.067–0.088` | **`4.96–5.71×`** | — |
| **`C3`** | `462` | `40` | `f0: z_expand_lo = 3.48` | `3.484` | `0.0245` | `l_src=-1.551` vs `true_lo=-1.755` (`bias=+0.204`, `σ_bnd=0.00816`); `emp_min=-1.658` | **`25.0×`** | `4 / 34` |
| **`C3`** | `462` | `80` | `f0: z_el=4.02, f2: z_eh=3.52` | `4.020` | `0.0216 / 0.0172` | `f0 bias=+0.204 (σ_bnd=0.0082)`; `f2 bias=+0.109 (σ_bnd=0.0114)` | **`25.0× / 9.6×`** | `7 / 65`, `15 / 65` |
| **`C3`** | `462` | `120` | `f0: z_el=4.62, f2: z_eh=3.59` | `4.616` | `0.0183 / 0.0161` | `f0 bias=+0.204`; `f2 bias=+0.109` (`emp` strictly inside true box!) | **`25.0× / 9.6×`** | `9 / 100`, `18 / 100` |
| **`C3`** | `466` | `80` | `f2: z_expand_hi = 3.39` | `3.387` | `0.0148` | `u_src=+1.538` vs `true_hi=+1.801` (`bias=+0.263`, `σ_bnd=0.00725`); `emp_max=+1.613` | **`36.3×`** | `5 / 60` |
| **`C3`** | `466` | `120` | `f2: z_expand_hi = 3.24` | `3.235` | `0.0140` | `u_src=+1.538` vs `true_hi=+1.801` (`bias=+0.263`, `σ_bnd=0.00725`); `emp_max=+1.613` | **`36.3×`** | `7 / 94` |
| **`C3`** | `465` | `120` | `f1: z_expand_lo = 3.36` | `3.360` | `0.0098` | `l_src=-1.586` vs `true_lo=-1.676` (`bias=+0.089`, `σ_bnd=0.00655`); `emp_min=-1.630` | **`13.6×`** | `10 / 95` |
| **`C1`** | `470` | `120` | `f1: z_expand_lo = 3.43` | `3.434` | `0.0110` | `l_src=-1.577` vs `true_lo=-1.670` (`bias=+0.093`, `σ_bnd=0.00578`); `emp_min=-1.627` | **`16.0×`** | `6 / 120` |
| **`C4`** | `466` | `40/80/120` | `f1: z_expand_hi = 4.46` | `4.458` | `0.0203` | `u_src=+1.585` vs `true_hi=+1.739` (`bias=+0.154`, `σ_bnd=0.00784`); `emp_max=+1.684` | **`19.7×`** | `3 / 31..120` |

### 2.3 Direct Answers to All Seven Audit B Questions
1. **Concentrated in particular seeds?** **Yes — strictly nested across `N`.** Once a seed triggers (`460` in `C2`, `462` in `C3`, `466` in `C4`), it remains a false positive at every higher budget, joined by seeds with large fixed source-model bias (`469, 458` in `C2`; `466, 465` in `C3`; `470` in `C1`).
2. **Caused by improved alignment exposing source-dynamics bias?** **Partially — more precisely, alignment error *stops* shrinking due to source-dynamics bias while the variance estimator keeps shrinking.** In `C2`, rotation error improves (`0.0413 → 0.0312`), but offset error stalls at `~0.147` due to fixed source-model error while analytical $\sigma_{\text{pos}}$ shrinks by $1/\sqrt{N}$.
3. **Does covariance contraction make the system increasingly confident in an incorrect decision?** **Yes — directly proved.** In `C2`, `emp_RMSE / pred_RMS` increases `1.176× → 1.482× → 1.900×`; in `C3`, `sig_eff` shrinks toward `0.010–0.018` against `0.089–0.263` source-bound bias, pushing `z` higher (`462 f0`: `3.48 → 4.02 → 4.62`). *(Note: the dynamics compatibility decision itself remained `100%` correct on `C2` (`f_compat = 1.0`) and `C3` (`f_compat = 0.75`); the overconfident error is in the downstream **boundary constraint** test.)*
4. **Associated with particular latent geometries, rotations, offsets, or boundary configurations?** **Yes.** In `C2`, FPs track seeds with large empirical offset bias `||dc_box|| = 0.44–0.80` (induced by source dynamics bias projected through the `D^{-1}` alignment Jacobian). In `C1/C3/C4`, FPs track source engrams whose learned `U_box` axes are tilted off the true hypercube normals (`true_hi` / `|true_lo| = 1.67–1.80` vs `1.60`), creating `+0.089` to `+0.263` inward bias on verified source faces.
5. **Does the uncertainty estimator adequately represent model misspecification?** **No.** It omits both (a) cross-sample correlation of shared source-parameter epistemic error $\delta\theta_{\text{src}}$ in $\mathcal{I}_{\text{joint}}$, and (b) geometric orientation/corner bias of `U_box` in `estimate_source_boundary_uncertainty`.
6. **Caused by the model, decision rule, or data-generation process?** **Jointly the uncertainty model and the `z_expand` decision rule** (not an artifact of invalid data generation: every `emp_min`/`emp_max` in `C1/C3/C4` lies strictly inside the true `[-1.6, 1.6]^4` state box!).
7. **Systematic failure mode or finite-sample variation?** **A 100% systematic failure mode** (`1.90×` offset variance collapse + `9.39×` source-bound bias + monotone nested FPs + `5.2×` ECE degradation with `N`).

---

## 3. Audit C — Forensic Investigation of the `P19G-H5` Failure

### 3.1 Exact 6-Category Decomposition (`Config D`, `N = 40`, All `160` Trials)

| Category | Count | Share of `160` | Exact Condition Breakdown |
| :--- | :---: | :---: | :--- |
| **Correct covered positive (`cov_TP`)** | `21` | `13.1%` | `C5_bnd_only: 18`, `C6_combined: 3` |
| **Correct covered negative (`cov_TN`)** | `77` | `48.1%` | `C1: 20`, `C2: 19`, `C3: 19`, `C4: 19` |
| **Incorrect covered positive (`cov_FP`)** | **`3`** | `1.9%` | `C2: 1` (`s460`), `C3: 1` (`s462`), `C4: 1` (`s466`) |
| **Incorrect covered negative (`cov_FN`)** | **`9`** | `5.6%` | **`C6_combined: 9`** (`s451, 454, 455, 456, 459, 461, 464, 469, 470`) |
| **Abstained true positive (`abs_pos`)** | **`10`** | `6.3%` | `C5_bnd_only: 2` (`s454, 466`), `C6_combined: 8` (`s452, 453, 458, 460, 465, 466, 467, 468`) |
| **Abstained true negative (`abs_neg`)** | `40` | `25.0%` | `C7_non_isomorphic: 20`, `C7b_reconstruct: 20` *(100% desirable rejection)* |

**Exact Pre-Registered H5 Arithmetic (`docs/phase19g/EXPERIMENT_REGISTRY.md`):**
- `covered_f1 = 2*21 / (2*21 + 3 + 9) = 42 / 54 = 0.77778` — **FAILED `>= 0.80`** by `0.02222` (converting just `2` covered `C6` FNs to TPs would reach `46 / 56 = 0.8214`).
- `overall F1 = 42 / (42 + 3 + 19) = 42 / 64 = 0.65625` — **FAILED `>= 0.78`** by `0.12375`.
- `selective_risk = (3 + 9) / 110 = 12 / 110 = 0.10909` — **FAILED `<= 0.10`** by **exactly 1 covered error** (`11 / 110 = 0.10000`).
- `C5_bnd_only recall = 18 / 20 = 0.9000` — **PASSED** (exact boundary).
- `C1 / C4 interior compatibility = 1.00 / 1.00` — **PASSED `>= 0.95`**.

### 3.2 Trial-Level Failure Diagnostics

1. **All 3 Covered False Positives (`3/12` of selective-risk errors):**
   - `seed 460 C2_repr_only`: `z = 3.307`, `prob_bnd = 0.5227` *(low/borderline confidence; offset error `0.435` vs `σ_pos = 0.133`)*.
   - `seed 462 C3_dyn_only`: `z = 3.484`, `prob_bnd = 0.5600` *(low/borderline confidence; source inward bias `+0.204`)*.
   - `seed 466 C4_rew_only`: `z = 4.458`, **`prob_bnd = 0.7445`** *(moderately high confidence; source inward bias `+0.154`)*.
2. **All 9 Covered False Negatives (`9/12 = 75%` of selective-risk errors — 100% in `C6_combined`):**
   - **Zero (`0/9`) activated the translation-invariant span diagnostic (`max_z_span = 0.0` on all 9)**: passive 350-step `Cluster_A` telemetry verified both sides (`lo` and `hi`) on `0` faces in `5/9` seeds (`451, 454, 455, 464, 470`) and only `1` face in `4/9` seeds (`456, 459, 461, 469`), leaving `C6` exposed to full translation uncertainty `mean_sig_pos = 0.104–0.165` (~`23–37%` of the `0.45` wall shift).
   - **4 near-threshold misses** (`0.37 <= prob_bnd <= 0.45`): `s451 (z=2.98)`, `s454 (z=2.85)`, `s464 (z=2.77)`, `s459 (z=2.59)`.
   - **5 apparently high-confidence false negatives** (`prob_bnd <= 0.14`, all with `f_compat = 0.50`, leaving only ~`16–24` compatible transitions): `s455 (z=0.33, p=0.080)`, `s456 (z=0.39, p=0.084)`, `s461 (z=1.06, p=0.140)`, `s469 (z=0.09, p=0.066)`, `s470 (z=0.89, p=0.123)`.
3. **All 10 Abstained True Positives (Unnecessary Abstentions on Compatible Worlds):**
   - **`C5_bnd_only` (`2/20`: seeds `454, 466`):** Both had `f_compat = 0.25 < 0.50` (`non_isomorphic_dynamics`) because actions `1, 2, 4` had 35th-percentile `D^2/K` of `[5.38, 9.42, 6.61]` (`s454`) and `[8.13, 9.90, 5.18]` (`s466`), exceeding `chi2_crit/K = 4.617`. Because the tightened `±1.15` wall clips `>= 65%` of transitions for those actions at `N = 40`, even the 35th-percentile transition is wall-clipped, fooling the compatibility gate into falling back to `RECONSTRUCT` (costing `-100.07` utility points on `s454`).
   - **`C6_combined` (`8/20`):** `5` abstained via `non_isomorphic_dynamics` (`f_compat <= 0.25`: `s452, 460, 466, 467, 468`) and `3` via `degenerate_responsibilities` (`s453, 458, 465`, where combined rotation + mutated action + tightened wall dropped interior responsibility weight `sum(r_int) < K + 2 = 6`).

### 3.3 Direct Answers to All Seven Audit C Questions
1. **Missed recall trials (`19` total FNs):** `100%` occur in `C6_combined` (`17/20`: `9` covered FNs + `8` abstentions) and `C5_bnd_only` (`2/20`: `2` abstentions).
2. **Selective-risk excess (`12/110 = 10.91%`, 1 error over `10%`):** `9` covered FNs (all `C6_combined`) + `3` covered FPs (`1` each in `C2, C3, C4`).
3. **Concentration:** Overwhelmingly concentrated in **`C6_combined`** (`17/19` of all FNs, `9/12` of covered errors, `8/10` of unnecessary abstentions).
4. **Confidence of incorrect positives:** `2/3` covered FPs have low/borderline confidence (`p = 0.523, 0.560`); `1/3` (`s466 C4`) has moderately high confidence (`p = 0.744`). By contrast, `5/9` covered FNs in `C6` appear falsely confident (`p <= 0.14`).
5. **Correct decisions unnecessarily abstained on?** **Yes — `10/40` (`25%`) of true boundary-shifted trials** (`2` in `C5` where Config A succeeded with `+5.48` higher mean utility, and `8` in `C6`).
6. **Excessive conservatism tradeoff?** **Yes.** Compared to Baseline A (`Prec=0.630, Rec=0.850, FPR=0.167`), Config D trades `-32.5` pts of overall recall (`0.850 → 0.525`) to gain `+24.5` pts of precision (`0.630 → 0.875`) and a `6.7×` reduction in FPR (`0.167 → 0.025`).
7. **Architectural, sample-size, or decision-policy cause?** **All three jointly:** (i) *Sample-size limitation* is proved by `N = 80` immediately lifting `covered_f1` to `0.8657` (`SelRisk = 0.0796`, `C5 = 1.00`); (ii) *Architectural limitation* explains the 35th-percentile clipping failure on `C5` and the unverified two-sided source faces disabling `z_span` on `C6`; (iii) *Decision-policy tradeoff* (`z_crit = 3.2` + `min_compat_frac = 0.50`) prioritizes precision over low-`N` `C6` recall.

---

## 4. Audit D — Abstention and Uncertainty Calibration

### 4.1 Crucial Code Finding on `prob_bnd`
Inspection of [experiments/phase19g_stage_d.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase19g_stage_d.py#L100-L104) confirms that **`prob_bnd` for Configs B, C, and D is NOT a native Bayesian posterior probability from `models/probabilistic_diagnostics.py`** — it is a fixed post-hoc logistic transform evaluated in the experiment runner:
$$\text{prob\_bnd} = \begin{cases} 0.50 & \text{if } \text{status} = \text{INSUFFICIENT\_EVIDENCE}, \\ \sigma\big(0.85 \cdot (\max_k z_k - 3.2)\big) & \text{otherwise.} \end{cases}$$
Baseline A (`Config A`) uses `ConstraintInferenceModule.prob_changed`, which itself applies `_sigmoid(0.85 * (z_m2 - 3.2))` fused with `M4`. Neither system outputs a true marginal posterior $P(\text{boundary changed} \mid \mathcal{D})$.

### 4.2 Reliability Bins (`N = 40`): Config A vs Config D (Covered vs All)

| Confidence Bin | Config A Covered (`n=125`) `mean_p / emp / gap` | Config D Covered (`n=110`) `mean_p / emp / gap` | Config D All (`n=160`) `mean_p / emp / gap` |
| :---: | :---: | :---: | :---: |
| **`[0.0, 0.2]`** | `n=53`: `0.094 / 0.000 / 0.094` | `n=78`: `0.079 / 0.064 / 0.015` | `n=78`: `0.079 / 0.064 / 0.015` |
| **`[0.2, 0.4]`** | `n=2`:  `0.298 / 0.500 / 0.202` | `n=4`:  `0.305 / 0.250 / 0.055` | `n=4`:  `0.305 / 0.250 / 0.055` |
| **`[0.4, 0.6]`** | `n=16`: `0.480 / 0.125 / 0.355` | `n=6`:  `0.464 / 0.500 / 0.036` | **`n=56`: `0.496 / 0.232 / 0.264`** |
| **`[0.6, 0.8]`** | `n=1`:  `0.733 / 0.000 / 0.733` | `n=3`:  `0.752 / 0.667 / 0.085` | `n=3`:  `0.752 / 0.667 / 0.085` |
| **`[0.8, 1.0]`** | `n=53`: `0.966 / 0.642 / 0.325` | `n=19`: `0.996 / 1.000 / 0.004` | `n=19`: `0.996 / 1.000 / 0.004` |
| **Summary** | **Brier `0.1800` / ECE `0.2322`** | **Brier `0.0692` / ECE `0.0176`** | **Brier `0.1257` / ECE `0.1031`** |

### 4.3 Coverage-Risk Curve, Confident Errors, and Per-Condition Consistency (`N = 40`)
- **Coverage-Risk Relationship (Config D, `N = 40`):** Tightening the confidence margin $|p - 0.5|$ reduces risk monotonically on covered trials:
  - `>= 0.00`: `110/160` (`68.8%` cov), `12` errors, risk = **`0.1091`**
  - `>= 0.10`: `104/160` (`65.0%` cov), `7` errors, risk = **`0.0673`**
  - `>= 0.20`: `102/160` (`63.8%` cov), `6` errors, risk = **`0.0588`**
  - `>= 0.30`: `97/160` (`60.6%` cov), `5` errors, risk = **`0.0515`**
  - `>= 0.40`: `82/160` (`51.3%` cov), `3` errors, risk = **`0.0366`**
- **Confidently Incorrect Decisions DO Exist:** At `N = 40`, Config D commits **`1` high-confidence FP** (`prob_bnd >= 0.70`: `s466 C4`, `p = 0.7445`) and **`5` high-confidence FNs** (`prob_bnd <= 0.30`: `s455, 456, 461, 469, 470` in `C6`, `p = 0.066–0.140`; `3` of these have `p < 0.10`).
- **Abstention Concentration:** `40/50` (`80%`) of abstentions fall cleanly on genuinely non-isomorphic worlds (`20/20 C7`, `20/20 C7b`), `8/50` (`16%`) on the hardest ambiguous condition (`C6_combined`), and `2/50` (`4%`) on `C5_bnd_only` (the only undesirable abstentions).
- **Inconsistency Across `C1–C7b`:** Uncertainty behaves reliably on `C1` (`mean_p=0.071, err=0%`), `C5` covered (`mean_p=1.000, err=0%`), and `C7/C7b` (`100%` abstained), moderately well on `C2/C3/C4` (`mean_p=0.104–0.134, err=5%`), and **poorly on `C6_combined`** (`mean_p_cov = 0.382`, `covered_error_rate = 75%`!).

### 4.4 Critical Finding: Increasing `N` **Degrades** Calibration (`ECE` Worsens `5.2×`)
Replaying Config D deterministically across `N ∈ {40, 80, 120}` reveals that while aggregate accuracy improves (`F1: 0.6563 → 0.8434`), **calibration deteriorates monotonically**:

| Sample Budget | Covered `n` | Covered Brier | Covered ECE | All-Trial Brier | All-Trial ECE | Bin `[0.4, 0.6]` (cov) `mean_p / emp` | Bin `[0.6, 0.8]` (cov) `mean_p / emp` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`N = 40`** | `110` | `0.0692` | **`0.0176`** | `0.1257` | `0.1031` | `n=6: 0.464 / 0.500` | `n=3: 0.752 / 0.667` |
| **`N = 80`** | `113` | `0.0515` | **`0.0722`** | `0.1098` | `0.1541` | `n=9: 0.475 / 0.333` | `n=5: 0.701 / 0.600` |
| **`N = 120`** | `118` | `0.0647` | **`0.0917`** | `0.1133` | `0.1864` | **`n=11: 0.493 / 0.182`** | **`n=7: 0.722 / 0.429`** |

As `N` increases, covariance contraction (Audit B) pushes `C1–C4` negatives upward into `[0.2, 0.8]` (e.g., at `N=120`, `0/6` in `[0.2, 0.4]` and only `2/11` in `[0.4, 0.6]` are true positives), demonstrating that the headline `ECE = 0.0176` at `N = 40` does **not** hold across larger sample budgets.

### 4.5 Honest Audit of the Four Uncertainty Categories

| Uncertainty Category | Measured by Current Code? | Code & Empirical Evidence |
| :--- | :---: | :--- |
| **1. Statistical uncertainty** *(insufficient observations)* | **PARTIALLY YES** | Measured via per-transition predictive variance `Sigma_pred`, target contact `σ_proj^2 / n_contact`, source contact `σ_bnd`, and `1/N` Fisher scaling. *Limitation:* omits cross-sample correlation of shared source-parameter error and tail-selection correction in `z_expand`. |
| **2. Representation uncertainty** *(ambiguity in inferred structure)* | **PARTIALLY YES** | Measured via joint `(c, ω)` Fisher covariance (`estimate_alignment_uncertainty`), rank/conditioning identifiability gates, Davis-Kahan PCA subspace variance (`estimate_pca_subspace_variance`), and unverified-face `σ_bnd = ∞`. *Limitation:* assumes exact linear orthogonal embedding and known `U_box` orientation. |
| **3. Model uncertainty** *(epistemic limitations of learned dynamics)* | **PARTIALLY YES (WITH BUG)** | Source Bayesian regression posterior covariance `cov_trans` enters `compute_predictive_covariance` (`ψ^T Σ_{a,k} ψ`). *Critical Bug:* summing `J^T C_pred^{-1} J` across $N$ target samples erroneously treats this shared source epistemic variance as independent per sample, dividing it by $N_{\text{target}}$. |
| **4. Model misspecification** *(confidently wrong under invalid assumptions)* | **NO** | **Not measured.** Safeguard C deliberately excludes target residuals from alignment covariance (preventing `C7` inflation), and no bias floor accounts for unmodeled source-dynamics bias, `U_box` axis tilt (`9.39×` bias), or non-Gaussian clipping residuals. Consequently, misspecification produces confident errors at `N = 120` (`|δc|/σ = 5.71`, `z_expand = 4.62`). |

---

## 5. Audit E — Utility and Statistical Comparison

### 5.1 Independently Reconstructed Utility & Paired Inference (`n = 20` Seeds, `160` Trials/Model)

| Comparison | Reported (`PHASE_19G_FINAL_REPORT.md`) | Independently Reconstructed (`audit_phase19g.py`) | Verdict |
| :--- | :--- | :--- | :---: |
| **Always-scratch mean** | `230.03` (`230.0287`) | `230.028711` | **MATCH** |
| **Config A (19F-F) mean** | `267.71` (`267.7149`) | `267.714913` | **MATCH** |
| **Config D (19G) mean** | `267.27` (`267.2670`) | `267.266968` | **MATCH** |
| **Config D − Always-scratch** | `+37.24`, CI `[+28.18, +47.13]`, $d_z = +1.696$, Holm $p = 0.00020$ | `+37.2383` (`SD = 21.9534`), boot CI `[+28.020, +46.891]`, $d_z = +1.6962$, perm Holm $p = 0.00010$ (`20k` perms), exact Wilcoxon $p = 1.91\times 10^{-6}$, paired $t$-test $p = 3.66\times 10^{-7}$, **`20/20` seeds win** | **MATCH** *(minor Monte Carlo CI/p floor delta from `20k` vs `10k` draws)* |
| **Config D − Config A** | `-0.45`, CI `[-1.89, +0.46]`, $d_z = -0.153$, Holm $p = 0.873$ | `-0.4479` (`SD = 2.9325`), boot CI `[-1.869, +0.450]`, $d_z = -0.1528$, perm Holm $p = 0.8729$, Wilcoxon $p = 0.6875$, paired $t$-test $p = 0.5028$, only **`7/20` seeds non-zero** | **MATCH** |

### 5.2 Per-Condition Utility Breakdown & Downstream Execution Code Audit

| Condition | Scratch Mean | Config A Mean | Config D Mean | `D − Scratch` | `D − A` | Why `D − A` Behaves This Way (`models/transfer_decision.py`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`C1_unchanged`** | `281.301` | `389.063` | `389.947` | **`+108.646`** | **`+0.883`** | `D` avoids A's `3` `C1` FPs (`s451:+15.33, s465:+0.09, s470:+2.25`), cleanly preserving source. |
| **`C2_repr_only`** | `318.574` | `385.048` | `385.048` | **`+66.474`** | `0.000` | `repr_shift=True` already routes to `ADAPT` → `observe_transitions` (ignores `bnd_shift`). |
| **`C3_dyn_only`** | `285.313` | `362.185` | `362.185` | **`+76.872`** | `0.000` | `dyn_shift=True` already triggers `(dyn_shift or bnd_shift)` branch identically. |
| **`C4_rew_only`** | `111.624` | `135.756` | `135.756` | **`+24.132`** | `0.000` | `rew_shift=True` already triggers decoupled `R`-refit branch identically. |
| **`C5_bnd_only`** | `224.450` | `244.190` | `238.707` | `+14.258` | **`-5.483`** | `D` abstained (`RECONSTRUCT`) on `s454 (-100.07)` & `s466 (-9.59)` vs A's `ADAPT`. |
| **`C6_combined`** | `229.379` | `235.887` | `236.903` | `+7.524` | **`+1.016`** | `D` executed `ADAPT` where A `REJECT`ed on `s461 (+19.16)` & `s464 (+1.17)`. |
| **`C7_non_isomorphic`** | `200.128` | `200.128` | `200.128` | `0.000` | `0.000` | Both `REJECT` → `full_reconstruction` (`0/20` negative transfer in both A and D!). |
| **`C7b_reconstruct`** | `189.461` | `189.461` | `189.461` | `0.000` | `0.000` | Both `RECONSTRUCT` → identical fresh scratch model. |

**Utility Calculation Integrity Audit (`models/transfer_decision.py` & `experiments/phase19g_stage_d.py`):**
1. **Does it accidentally reward abstention?** **No.** Abstaining (`RECONSTRUCT`/`REJECT`) executes a fresh `full_reconstruction` model yielding exact `always_scratch` utility; on `C5` (`s454`, `s466`), unnecessary abstention *penalized* Config D by `-109.66` combined points (`-5.48` mean).
2. **Does it ignore negative transfer?** **No.** Every trial is evaluated by live 20-step MPC rollouts across 6 overload initializations (`_eval_cluster_episodes`), so any harmful transfer directly lowers episode return. `C7` negative transfer was `0/20` for both A and D.
3. **Are trial denominators consistent?** **Yes.** Every model is evaluated on the exact same `20 × 8 = 160` trials with identical episode seeds (`seed * 100 + ep_mult`).
4. **Qualified Interpretation:** The utility data **strongly support** that Config D beats `always_scratch` (`+37.24` pts, `20/20` seeds, $d_z = +1.70$) and is **statistically indistinguishable** from Baseline A (`-0.45` pts, Holm $p = 0.873$). **However, reviewers must note a critical structural caveat:** `5` of the `8` conditions (`C2, C3, C4, C7, C7b`) have *identically zero* (`0.0000`) downstream utility sensitivity to `boundary_status` in `TransferDecisionEngine`, because `repr_shift`/`dyn_shift`/`rew_shift` already force `ADAPT` and global incompatibility already gates `C7/C7b`. Thus, Phase 19G's diagnostic gains (`6.7×` lower FPR) did **not** translate into higher downstream planning reward in this benchmark, while `C5` over-abstention introduced a single-seed `-100.07` downside outlier (`seed 454`).

---

## 6. Audit F — Hypothesis-by-Hypothesis Verdict Verification

Every pre-registered acceptance criterion was cross-checked word-for-word against [docs/phase19g/EXPERIMENT_REGISTRY.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19g/EXPERIMENT_REGISTRY.md) and independently recalculated from raw data:

| ID | Pre-Registered Criterion (`EXPERIMENT_REGISTRY.md`) | Reconstructed Statistic & 95% CI | Reported / Audit Verdict | Discrepancies & Scientific Caveats |
| :--- | :--- | :--- | :---: | :--- |
| **`P19G-H1`** | Raw $D^2$ diff `< 1e-10`, compat diff `< 1e-4` across `0.1×, 1×, 10×` scaling | Raw $D^2$: `8.53e-14` (`0.1×`), `2.84e-14` (`10×`); compat diff: `0.0` | `MET` / **`MET`** | *Scope caveat:* Stage D's automated check tested `repr_shift=False` on seed 451 (`repr_shift=True` was tested in Stage B unit tests `test_phase19g.py`). |
| **`P19G-H2`** | `C7` & `C7b`: `FPR <= 0.05`, rejection `>= 0.95`, `0.0%` `C7` negative transfer | `C7` FPR: **`0/20` (`0.000`, Wilson CI `[0.000, 0.161]`)**; `C7b` FPR: **`0/20` (`[0.000, 0.161]`)**; rejection: **`20/20` (`[0.839, 1.000]`)** on both; `C7` neg transfer: `0/20` | `MET` / **`MET`** | **Finite-sample caveat:** `0/20` gives a 95% Wilson upper bound of **`0.1611`** (`> 0.05`) and does **not** prove true population `FPR == 0`. |
| **`P19G-H3`** | `C2_repr_only`: boundary `FPR <= 0.15`, with coverage & abstentions | Primary `N=40`: **`1/20` (`0.050`, CI `[0.009, 0.236]`)**, coverage `20/20 (100%)`, `0` abstentions | `MET` / **`MET`** | At `N = 120`, `C2` FPR rises to `3/20` (`0.150`, CI `[0.052, 0.360]`), hitting the exact `0.15` ceiling (Audit B). |
| **`P19G-H4`** | `C3_dyn_only` (`C01`): boundary `FPR <= 0.10` | Primary `N=40`: **`1/20` (`0.050`, CI `[0.009, 0.236]`)** (`N=80`: `2/20 = 0.100`) | `MET` / **`MET`** | **Critical budget caveat:** At `N = 120`, `C3` FPR reaches **`3/20` (`0.150`, CI `[0.052, 0.360]`)**, **exceeding** the `0.10` threshold due to `9.39×` source-bound inward bias (Audit B). |
| **`P19G-H5`** | `covered_f1 >= 0.80` (or `F1 >= 0.78` & `SelRisk <= 0.10`), `C5 >= 0.90`, `C1/C4 compat >= 0.95` | `covered_f1 = 0.7778`, `F1 = 0.6563`, `SelRisk = 0.1091 [0.064, 0.181]`, `C5 = 0.90 [0.699, 0.972]`, `C1/C4 = 1.00 / 1.00` | `NOT MET` / **`NOT MET`** | Properly reported as `NOT MET` with zero post-hoc redefinition. |
| **`P19G-H6`** | Non-degrading improvement in alignment error, selective F1, or coverage `N=40→120` (strictly better on alignment offset error or coverage) | `coverage: 0.6875 → 0.7063 → 0.7375` (strictly monotonic); `F1: 0.6563 → 0.7838 → 0.8434`; `covered_f1: 0.7778 → 0.8657 → 0.8642` (`-0.0015` dip at `N=120`) | `MET` / **`MET`** | **Metric nuance:** Stage D's automated check used analytical `mean_sigma_pos_C2` (`0.1336 → 0.0756`), whereas actual `mean_align_rmse_C2` stayed flat (`0.0313 → 0.0321`) and empirical offset RMSE stalled (`0.160 → 0.147`). H6 still genuinely passes via strictly monotonic **coverage** (`0.6875 → 0.7375`) and **full F1**. |
| **`P19G-H7`** | Analytical/MC offset covariance diagonal ratio in `[0.75, 1.30]` AND Brier `<= 0.15` | Synthetic MC ratios: `[0.9428, 0.9185, 0.9656, 0.9264]`; `brier_covered = 0.0692 <= 0.15`; `brier_all = 0.1257 <= 0.15` | `MET` / **`MET`** | **Major scope caveat:** The MC ratio tests an *idealized well-specified synthetic model* (`cov_trans = 0`, zero source bias, `use_joint_fisher = False`) — NOT empirical `C2_repr_only` offset errors (where empirical/predicted ratio reaches **`1.90×`** at `N = 120`, i.e., variance ratio **`0.277`**, far outside `[0.75, 1.30]`). Also `prob_bnd` is a post-hoc logistic score. |
| **`P19G-H8`** | `C1–C6`: `div == 0.0%`, `osc <= 0.05`, degenerate `C7/C7b` explicitly flagged | `div = 0/800`, `osc = 0/800`, `sing = 0/800`, `MAP viol = 0/800`, `40/40` `C7/C7b` explicitly flagged `degenerate_responsibilities` | `MET` / **`MET`** | On `conv_10`, `102/120` (`85%`) of `C1–C6` runs converged within 10 iters (`C1: 20/20, C2: 16/20, C3: 19/20, C4: 18/20, C5: 15/20, C6: 14/20` + `3/20` deg); `iter_2` stops at 2 iters (`0%` converged). |

---

## 7. Audit G — Experiment Integrity and Reproducibility Checklist

| # | Integrity Claim | Evidence Path / Verification Method | Observed Result | Verdict |
| :-: | :--- | :--- | :--- | :---: |
| 1 | Seeds `451–470` never previously evaluated | Cross-scanned all `18` prior `logs/phase19*/*.json` files in `audit_phase19g.py` | `0` overlaps (`prior_seed_overlaps = []`) | **VERIFIED** |
| 2 | No confirmatory seed substituted | Sorted seed list in `p19g_stage_d_confirmatory_results.json["per_seed"]` | Exact `[451..470]`, `n = 20`, `0` missing/substituted | **VERIFIED** |
| 3 | Frozen model base (`dcc4d68`) used | `git rev-parse HEAD~1` + `git_commit_locked` field in raw JSON + file SHA-256 hashes | Exact match `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6`; all 3 `models/*.py` SHA-256 hashes identical | **VERIFIED** |
| 4 | Zero `models/` edits during Stage D | `git diff dcc4d68..2fc42b4 -- models/` | `0` lines modified | **VERIFIED** |
| 5 | Zero historical Phase 19–19F artifacts changed | `git diff main -- logs/phase19* docs/CSP-P19*.docx` (excluding 19G) | `0` lines modified | **VERIFIED** |
| 6 | No post-hoc threshold tuning | Diff of `docs/phase19g/EXPERIMENT_REGISTRY.md` + frozen `models/` + `H5 NOT MET` preserved | Pre-registered thresholds untouched (`H5` honestly failed) | **VERIFIED** |
| 7 | Raw results SHA-256 matches recorded hash | `hashlib.sha256` on `logs/phase19g/p19g_stage_d_confirmatory_results.json` | `091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4` | **VERIFIED** |
| 8 | All `800` MAP monotonicity checks accounted for | Iterated `20 seeds × 8 conditions × 5 settings` in `per_seed[*]["task_c"]` | **`800/800`** runs accounted for; **`0/800` MAP violations** (`worst_dMAP = 0.0`) | **VERIFIED** |
| 9 | MAP vs observed log-likelihood properly separated | Independently extracted `worst_delta_map_ll` vs `worst_delta_obs_ll` across all `800` runs | `worst_dMAP = 0.0` vs **`worst_dOBS = -2.023267e-05`** (sole occurrence: `seed 457`, `C5_bnd_only`, `iter_5`, where `dMAP = +2.581e-06 > 0`; `conv_10` stopped at iter 3 with `dOBS = +1.229e-04`) | **VERIFIED** |
| 10 | Max simplex error consistent with `2.22e-16` | Max `max_simplex_err` across all `800` Task C runs | `2.220446049250313e-16` (1 float64 ULP) | **VERIFIED** |
| 11 | Determinism max diff `== 0.0` & AST firewall `0` violations | `max(determinism_diff)` across 20 seeds + live `ast_leakage_audit_phase19()` | `determinism_max_diff = 0.0`; `ast_passed = True` (`0` violations across `models/*.py`) | **VERIFIED** |
| 12 | Full Phase 19–19G regression suite `50/50` passing | Live execution of `.venv/bin/pytest -q tests/test_phase19*.py` | **`50 passed in 107.02s`** (`0` failures, `0` skips) | **VERIFIED** |

---

## 8. Audit H — Limitations and Scientific Interpretation

### 8.1 Explicit Evidentiary Boundaries

- **What WAS Demonstrated:**
  - Within the 4D linear-Gaussian box-clipped `Cluster_A` benchmark (`N = 40`, `20` disjoint seeds), combining iterative ECM alignment with source-derived Fisher uncertainty (`Config D`) substantially lowers false-positive boundary alarms (`FPR: 0.1667 → 0.0250`, `C2: 40% → 5%`, `C7/C7b: 25%/5% → 0%/0%`), reduces selective risk (`0.184 → 0.109`), achieves exact float64 ECM Dirichlet-MAP monotonicity (`0/800` violations), preserves scale invariance (`< 1e-13`), and maintains strong downstream planning gain over `always_scratch` (`+37.24` pts, `20/20` seeds).
  - Ablation confirms genuine synergy at `N = 40`: neither uncertainty propagation alone (`Config B`, `C2` FPR `35%`) nor iterative alignment alone (`Config C`, `C2` FPR `70%`) controls `C2_repr_only` false positives; only their combination (`Config D`, `5%`) does.
- **What Was Demonstrated ONLY Under Current Experimental Conditions:**
  - Low covered ECE (`0.0176`) holds **only at `N = 40`** on the post-hoc logistic score and degrades `5.2×` by `N = 120` (`0.0917`).
  - `H3`/`H4` FPR bounds (`<= 0.15` / `<= 0.10`) hold at `N = 40`, whereas `C3` breaches `0.10` at `N = 120` (`0.15`).
  - Analytical-to-MC covariance calibration (`[0.919, 0.966]`) was demonstrated **only on a well-specified synthetic linear model**, not on learned finite-sample `Cluster_A` engrams.
  - Downstream utility parity with Baseline A (`-0.45` pts) reflects `TransferDecisionEngine`'s current branching, where `5/8` conditions are insensitive to `boundary_status`.
- **What Remains Uncertain:**
  - True population `C7`/`C7b` FPR (`0/20` has 95% Wilson CI `[0.000, 0.161]`) and `C2`/`C3`/`C4` FPR (`1/20` has CI `[0.009, 0.236]`).
  - Asymptotic `C2`/`C3` FPR behavior for `N > 120` (likely to keep rising toward the `13.8%+` `3σ` tail rate unless the shared source-parameter variance floor and `U_box` bias are modeled).
  - Performance when `N_src` varies, when `state_bound` expands rather than tightens, or when passive telemetry actively probes both sides of every face.
- **What Was NOT Tested in Stage D:**
  - Unseen shift combinations (`U1_repr_rew_bnd`, `U2_dyn_rew`, `U3_noniso_bnd` from Phase 19D/19E were omitted from Stage D).
  - Nonlinear dynamics, non-orthogonal / non-isometric sensor warps, partially observable (POMDP) environments, high-dimensional latent spaces (`K > 4`), non-Gaussian noise, or real-world deployment telemetry.
  - True Bayesian posterior calibration (as opposed to post-hoc logistic scoring of `max_z_stat`).
- **What Should NOT Be Claimed:**
  - Do **not** claim Phase 19G proves general intelligence, autonomous world understanding, or broad real-world transfer.
  - Do **not** claim `0/20` establishes zero population FPR on non-isomorphic worlds.
  - Do **not** claim Phase 19G resolved all three foundational weaknesses without qualification (Audit B proves unmodeled source-model bias and `U_box` inward bias remain unresolved at larger `N`, and Audit C confirms `P19G-H5` failed at primary `N = 40`).
  - Do **not** conflate transfer-compatibility testing in a 4D linear-box environment with general environmental understanding.

### 8.2 Eight Mandatory Risk Points Summary
1. **Limited confirmatory seeds (`n = 20`):** Wide Wilson CIs (`0/20 → [0.000, 0.161]`, `1/20 → [0.009, 0.236]`, `3/20 → [0.052, 0.360]`) limit statistical power to separate modest rate differences.
2. **Restricted environment:** All 8 conditions share a 4D linear-drift, additive-action, axis-aligned box-clipped simulator with 8D linear Gaussian telemetry.
3. **Transfer compatibility ≠ general understanding:** Passing a Mahalanobis transition compatibility check only tests local affine transition congruence under a fixed 5-action repertoire, not semantic or causal world understanding.
4. **Precision-recall tradeoff:** High precision (`0.875`) at `N = 40` is bought with steep recall loss (`0.525`, `C6 = 15%`), causing `P19G-H5` to fail.
5. **`N = 120` `C2`/`C3` FPR increase:** Proved systematic (Audit B: `1.90×` offset variance collapse + `9.39×` source-bound inward bias), breaching H4 (`0.15 > 0.10`) at `N = 120`.
6. **`P19G-H5` failure:** Real and structural at `N = 40` (`covered_f1 = 0.7778`, `SelRisk = 0.1091`), driven by `C6_combined` (`9` covered FNs + `8` abstentions) and `C5` clipping abstentions (`2` seeds).
7. **Inability to detect model misspecification:** Confirmed in Audits B and D; the estimator neither models correlated source-parameter bias nor `U_box` orientation bias, producing confident errors as $N$ grows.
8. **Generalization beyond tested configurations:** Unverified; neither `U1–U3` unseen combinations nor non-affine/higher-dimensional environments were evaluated in Stage D.

---

## 9. Final Audit Verdict & Merge-Review Conditions

### **CONDITIONAL PASS — REVIEW REQUIRED**

**Rationale:** Phase 19G's confirmatory execution is **forensically clean and 100% reproducible** (`125/125` numerical metrics reconciled with `0` discrepancies, `8/8` hypothesis verdicts verified, `12/12` integrity checks passed, `50/50` tests passing, zero seed contamination, zero model edits). It represents a genuine, rigorously tested improvement over Phase 19F-F on non-isomorphic safety (`C7/C7b` FPR `0/20`), `C2_repr_only` FPR at `N = 40` (`5%` vs `40%`), and optimization soundness (`0/800` MAP violations).

However, a merge review **must explicitly weigh and document disposition** on the following five findings before authorizing merge to `main` or proceeding to Phase 20:
1. **Unmodeled Correlated Source-Parameter Error (`C2` at `N = 120`):** Fisher information sums shared source epistemic error as i.i.d. across target transitions (`emp_RMSE / pred_RMS = 1.90×` at `N = 120`).
2. **Unmodeled Source Box-Normal Inward Bias & `z_expand` Tail Bias (`C1/C3/C4` at `N = 120`):** `9.39×` inward bias vs `src_sigma_bnd` drives `C3` FPR to `15%` (`> 10%` H4 ceiling) at `N = 120`.
3. **Calibration Degradation with Sample Size:** Covered ECE worsens `5.2×` (`0.0176 → 0.0917`) from `N = 40` to `N = 120` on the post-hoc logistic score.
4. **`P19G-H5` Failure & `C5` Clipping Abstention:** `H5` remains `NOT MET` at primary `N = 40` (`covered_f1 = 0.7778`, `SelRisk = 0.1091`), and `C5` 35th-percentile clipping abstention caused a `-100.07` single-seed utility drop (`seed 454`).
5. **Report Qualification:** [PHASE_19G_FINAL_REPORT.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19g/PHASE_19G_FINAL_REPORT.md)'s unconditional *"READY FOR PHASE 20"* statement should be reviewed against the above open limitations (e.g., whether to merge Phase 19G as a documented partial consolidation with tracked follow-up items vs. addressing the shared source-error floor and `U_box` inward bias first).

*(Per audit governance, this verdict does NOT authorize merge, modify `models/`, or initiate Phase 20.)*
