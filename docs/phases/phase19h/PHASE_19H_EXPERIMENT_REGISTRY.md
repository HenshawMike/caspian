# Phase 19H — Pre-Registered Experiment Registry (`CSP-P19H-E001`)
## Uncertainty Model Adequacy & Statistical Robustness Investigation

**Branch:** `feature/phase-19h-uncertainty-adequacy` (branched from `2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee`)  
**Frozen Phase 19G Reference Commit:** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` *(read-only baseline; never modified)*  
**Status:** **Stage 1 Draft — Proposed for User Review.** Thresholds and protocols become **locked** only after Stage 1 review approval and Stage 2 exploratory verification commit, strictly *before* any confirmatory seed (`501–670`) is evaluated.  
**Companion Documents:**
- [PHASE_19H_RESEARCH_PLAN.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_RESEARCH_PLAN.md)
- [PHASE_19H_MATHEMATICAL_ANALYSIS.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_MATHEMATICAL_ANALYSIS.md)

---

## 1. Strictly Disjoint Seed Allocation

Verified programmatically against all `20` prior JSON logs in `logs/phase19*/*.json` (`0` overlaps across every historical exploratory/confirmatory split `251–470` and `8801–9975`, and `0` mutual overlaps across Phase 19H splits).

| Split | Seed Range | Count | Role & Access Rule |
| :--- | :--- | :---: | :--- |
| **Synthetic & Unit Verification** | `7101–7150` | `50` | Ground-truth geometry checks, scale-invariance tests, analytical vs MC unit checks (`tests/test_phase19h.py`). |
| **Exploratory Source Datasets** | `7201–7220` | `20` | Stage 2 exploratory source engrams (Investigations A–E, calibrator fitting, candidate comparison). |
| **Exploratory Target Datasets** | `7301–7310` | `10` | Independent target logs per exploratory source (`20 × 10 = 200` source-target pairs per $N$). |
| **Historical Diagnostic Replay (Spent)** | `451–470` | `20` | Read-only diagnostic replay of Phase 19G Stage D failures (e.g., `C5` seeds `454, 466`) ONLY. **Never used for tuning or counted as confirmatory evidence.** |
| **Confirmatory Primary Benchmark** | **`501–530`** | **`30`** | **Locked Stage 3** full `C1–C7b` + `U1–U3` evaluation across $N \in \{40, 80, 120\}$ (240 core trials + 90 unseen-shift trials per budget). |
| **Confirmatory High-Power `H2` Safety** | **`551–625`** | **`75`** | **Locked Stage 3** non-isomorphic rejection test (`C7`, `C7b`, `U3`); sized so `0/75` achieves 95% Wilson upper bound `0.0487 < 0.05` (Clopper-Pearson `0.0480`). |
| **Confirmatory Nested Source × Target** | **`641–655` × `661–670`** | **`15 × 10`** | **Locked Stage 3** hierarchical variance-component & coverage test (`150` independent source-target pairs per $N \in \{40, 80, 120\}$). |

**Anti-Contamination Rule:** Confirmatory seeds (`501–530`, `551–625`, `641–655`, `661–670`) are **strictly untouched** until the Stage 2 exploratory commit is recorded and approved. No threshold, calibrator parameter, or model selection decision may ever depend on confirmatory seeds.

---

## 2. Experimental Protocols (Investigations A–E)

All experiments enforce `Observation.assert_semantic_purity()`, AST zero-oracle leakage verification across `models/*.py`, and bit-exact determinism (`determinism_max_diff == 0.0`). Every candidate correction lives in a separate opt-in Phase 19H module/flag so frozen Phase 19G (`dcc4d68`) remains bit-for-bit reproducible as the control arm.

### Exp-A — Shared Source-Parameter Epistemic Uncertainty
- **Design:** Nested multi-source × multi-target factorial:
  - Exploratory: `20` sources (`7201–7220`) × `10` targets (`7301–7310`) = `200` pairs.
  - Confirmatory: `15` sources (`641–655`) × `10` targets (`661–670`) = `150` pairs.
  - Target sample budgets: $N \in \{40, 80, 120\}$ (plus $N = 240$ exploratory asymptotic check).
  - Source sample budgets: $N_{\text{src}} \in \{150, 350, 1000\}$ (testing whether the empirical floor scales as $1/\sqrt{N_{\text{src}}}$).
  - Environments: `C2_repr_only` (primary), plus `C6_combined` and `C7_non_isomorphic` (Safeguard C check).
- **Comparators:**
  1. `A0_19g_frozen`: Phase 19G i.i.d. joint Fisher (`models/probabilistic_diagnostics.py` at `dcc4d68`).
  2. `A1_wls_sandwich`: Exact WLS sandwich covariance with coherent per-action shared-source term $\mathbf{H}^{-1}\sum_a \mathbf{B}_a \Sigma_{\Theta_a} \mathbf{B}_a^\top \mathbf{H}^{-1}$ (Mathematical Analysis §A.3).
  3. `A2_marg_schur`: Marginal / nuisance-integrated Schur-complement Fisher $\mathcal{I}_{\text{marg}}^{-1}$ (§A.4).
- **Primary Metrics:**
  - Empirical offset RMSE $\|\hat{c}_{\text{box}} - c_{\text{true,box}}\|$ vs predicted RMS $\sigma_{\text{pos}}$ and their ratio `emp_RMSE / pred_RMS` at each $N$ and $N_{\text{src}}$.
  - Empirical coverage of nominal `68.3%` ($1\sigma$), `95.0%` ($1.96\sigma$), and `99.7%` ($3\sigma$) intervals across all face-seed-target pairs.
  - One-way random-effects ANOVA decomposition: between-source variance $\hat{\tau}_{\text{src}}^2$ vs within-source target variance $\hat{\sigma}_{\text{tgt}}^2(N)$, plus mean bias $\mathbb{E}[\beta_s]$ and `iter_2` vs `conv_10` sensitivity check (§A.6).
  - Safeguard C check: `C7_non_isomorphic` compatibility rejection rate must remain `100%` (zero target-residual inflation).

### Exp-B — Source Geometry, `U_box` Orientation & Boundary Inward Bias
- **Part B1 — Controlled Synthetic Ground-Truth Geometry Factorial (`7101–7150`):**
  - Known true hypercube $[-1.6, 1.6]^4$ with known orthogonal observation embedding.
  - Factors:
    - Injected `U_box` tilt angle $\phi \in \{0^\circ, 2^\circ, 5^\circ, 10^\circ\}$ (1-axis and 3-axis skew) vs learned `_fit_orthogonal_box_boundary`.
    - Source sample size $N_{\text{src}} \in \{150, 350, 1000, 3000\}$.
    - Exploration policy: passive `Cluster_A` restarts (`[-1.2, 1.2]^4`) vs corner-exploring policy (uniform over `[-1.6, 1.6]^4`).
    - Estimator ablation: oracle interior drift vs IRLS; oracle init vs 1st/99th percentile + 180-step Adam; $L_4$ init vs oracle $U$.
  - Metrics: Principal angles between learned `U_box` and true face normals; boundary bias & RMSE against **both** support value $h_k = b\|M'u_k\|_1$ and facet offset $f_k = \alpha b\cos\phi_k$; face-wise coverage; variance explained by each of the 5 causal factors (§B.4).
- **Part B2 — Expansion Test Null Calibration (`C1, C3, C4` across $N \in \{40, 80, 120\}$):**
  - Compare `B0_19g_z_expand` (frozen `z_expand`) against principled non-inflating candidates (§B.5):
    - `B1_geo_aware`: propagates derived orientation-tilt support spread into face comparison (NOT arbitrary `src_sigma_bnd` inflation).
    - `B2_null_calibrated`: compares target exceedance count against source self-prediction empirical null rate (binomial/extreme-value test).
  - Metrics: False expansion alarm rate at $N \in \{40, 80, 120\}$ (`C1, C2, C3, C4`), true expansion recall on a synthetic expanded-bound control (`state_bound = 2.05`), and true tightening recall on `C5`/`C6`.

### Exp-C — Probability Calibration & Proper Scoring
- **Design:** Train any post-hoc calibrator strictly on exploratory seeds (`7201–7220`), freeze it, and evaluate on locked confirmatory seeds (`501–530`, `n = 30`) across $N \in \{40, 80, 120\}$ and under unseen distribution shift (`U1_repr_rew_bnd`, `U2_dyn_rew`, `U3_noniso_bnd`).
- **Comparators:**
  1. `C0_19g_logistic`: Frozen Phase 19G `_prob_from_z` on frozen `max_z_stat`.
  2. `C1_corr_logistic`: Same fixed logistic map applied to uncertainty-corrected `max_z_stat` (isolates how much ECE degradation comes from uncertainty misspecification vs logistic mapping).
  3. `C2_oof_calibrated`: Out-of-fold Platt / Beta / isotonic calibrator conditioned on `(max_z_stat, N)` (fit strictly on exploratory split).
  4. `C3_lr_posterior` / `C4_conformal_p`: Exploratory-estimated likelihood-ratio posterior (with explicit prior $\pi_1$) and split-conformal p-values for unchanged-boundary null.
- **Primary Metrics:**
  - Covered Brier score + exact Murphy decomposition (`Reliability`, `Resolution`, `Uncertainty`).
  - Covered 5-bin ECE AND debiased ECE with `10,000`-draw bootstrap 95% CIs across $N \in \{40, 80, 120\}$.
  - Reliability diagrams (per-bin counts, mean predicted prob, empirical rate, gap) and high-confidence error counts (`FP` with $p \ge 0.70$, `FN` with $p \le 0.30$).
  - Explicit separation of covered probability evaluation from abstention rate (no fake `0.50` imputation in primary calibration metrics; imputed all-trial metrics reported only as a diagnostic comparison to Stage D).
  - Shift-robustness table on `U1–U3`.

### Exp-D — Abstention Policy, `P19G-H5` Root Cause & Decision-Theoretic Utility
- **Part D1 — Diagnostic Trace of `C5` & `C6`:**
  - On diagnostic replay of `451–470` (explicitly labelled diagnostic) and exploratory seeds `7201–7220`, measure exact per-action clipping fraction $p_a$ on `C5` seeds (`454, 466`, etc.), restart out-of-box rate (§0 fact 4), and `C6` dual-sided verified face counts.
- **Part D2 — Candidate Compatibility & Abstention Policies (Exploratory → Confirmatory `501–530`):**
  - `D0_19g_frozen`: Frozen 35th-percentile compatibility gate + Phase 19G `Config D`.
  - `D1_em_interior_gate`: Interior-responsibility-weighted compatibility gate decoupling wall-clipped transitions from dynamics mismatch (§D.1), subject to the **hard constraint** of `0` increase in harmful transfer on `C7`/`C7b`/`U3`.
  - `D2_decision_theoretic`: Expected-utility decision rule using validated calibrated probabilities from Exp-C (only evaluated if Exp-C yields a genuinely calibrated probability!).
- **Primary Metrics (Invariant Full Denominators — `n = 30 × 8 = 240` core trials + `90` unseen trials):**
  - Full-trial and covered `Precision`, `Recall`, `F1`, `Covered F1`, `Coverage`, `Selective Risk`, `C5` recall, `C6` recall, `C1–C4` FPRs across $N \in \{40, 80, 120\}$.
  - **Explicit harmful-transfer count** on `C7`, `C7b`, and `U3` (reported individually with 95% Wilson CIs).
  - Full paired downstream MPC utility (every trial scored by live 20-step episode rollouts of the executed policy; abstention = actual `RECONSTRUCT` scratch return, never rewarded/imputed) vs `always_scratch` and vs `D0_19g_frozen`.

### Exp-E — External Validity & Stress-Testing (`H2` & `H7`)
- **Part E1 — High-Power Non-Isomorphic Rejection (`551–625`, `n = 75`):**
  - Evaluate `D0_19g_frozen` and any approved Phase 19H candidate on `75` independent seeds across `C7_non_isomorphic`, `C7b_reconstruct`, and `U3_noniso_bnd`.
  - Report exact counts, Wilson 95% CIs, Clopper-Pearson 95% CIs, and harmful-transfer rate.
- **Part E2 — Stepwise `H7` Monte Carlo Stress Ladder (`7101–7150` exploratory; `641–655` confirmatory):**
  - Step 0: Phase 19G idealized baseline (`cov_trans=0`, known $D$, $Q=I$, i.i.d. unclipped).
  - Step 1: Add non-zero `cov_trans` & shared source error $\delta\Theta$.
  - Step 2: Add non-zero source estimation bias (clipped source IRLS/EB fit).
  - Step 3: Add estimated rotation $Q$ + joint Fisher (`use_joint_fisher=True`).
  - Step 4: Add dependent Markov rollouts + `±1.6` box clipping.
  - Step 5: Add learned `U_box` orientation error (full realistic `Cluster_A` regime).
  - Measure MC-to-analytical variance ratio and nominal 95% interval coverage at every step for `A0_19g_frozen` vs `A1_wls_sandwich` / `A2_marg_schur`.

---

## 3. Pre-Registered Hypotheses & Numerical Acceptance Criteria

Every hypothesis is scored strictly as **`MET`**, **`NOT MET`**, or **`REFUTED`** on the locked confirmatory split. **Negative results are first-class scientific outcomes** — if a proposed correction fails to improve empirical calibration or degrades `C6` recall honestly under true uncertainty, that outcome will be reported verbatim.

| ID | Investigation | Hypothesis | Pre-Registered Confirmatory Acceptance Criterion |
| :--- | :---: | :--- | :--- |
| **`P19H-H1`** | **A** | **Shared-Source Error Floor Exists** | In the nested confirmatory grid (`15 × 10 = 150` pairs), one-way ANOVA confirms non-zero between-source variance $\hat{\tau}_{\text{src}}^2 > 0$ ($p < 0.01$ via permutation F-test) that remains non-vanishing from $N = 40$ to $N = 120$, while `A0_19g_frozen`'s `emp_RMSE / pred_RMS` degrades monotonically ($> 1.50\times$ at $N = 120$). |
| **`P19H-H2`** | **A** | **Shared-Source Uncertainty Correction Calibrates Across $N$** | On `150` confirmatory pairs across **all** $N \in \{40, 80, 120\}$, the selected shared-source estimator (`A1_wls_sandwich` or `A2_marg_schur`, locked in Stage 2) achieves `emp_RMSE / pred_RMS` $\in [0.80, 1.25]$ AND nominal 95% interval coverage $\in [0.90, 0.99]$ AND `0/75` `C7` compatibility inflation (Safeguard C preserved). |
| **`P19H-H3`** | **B** | **Geometric Tilt + Exploration Explains Source Inward Bias** | On controlled synthetic ground-truth geometry (`7101–7150`), injecting known `U_box` tilt reproduces inward bias scaling linearly with $b(\|Ru_k\|_1 - \cos\phi_k)$ ($R^2 \ge 0.85$), and separating the 5 factors attributes $> 70\%$ of real `Cluster_A` inward bias variance cleanly to identified causes (not unexplained noise). |
| **`P19H-H4`** | **B** | **Principled Expansion Test Eliminates $N = 120$ `C1/C3/C4` Drift** | On confirmatory seeds `501–530` (`n = 30`) at **all** $N \in \{40, 80, 120\}$, the locked Stage-2 expansion test achieves `C3_dyn_only` FPR $\le 0.10$, `C1_unchanged` FPR $\le 0.05$, `C2_repr_only` FPR $\le 0.10$, AND retains $\ge 0.85$ recall on true synthetic boundary expansion (`state_bound = 2.05`). |
| **`P19H-H5`** | **C** | **Validated Calibration Remains Stable Across $N$** | On confirmatory seeds `501–530` (`n = 30`), the locked out-of-sample calibrated score achieves covered `ECE <= 0.06` (with bootstrap 95% CI upper bound $\le 0.11$) and covered `Brier <= 0.12` at **every** $N \in \{40, 80, 120\}$ (eliminating Phase 19G's $5.2\times$ ECE drift), AND reports shift calibration honestly on `U1–U3`. |
| **`P19H-H6`** | **D** | **Clip-Aware Compatibility Fixes `C5` Without Harmful Transfer** | On confirmatory seeds `501–530` (`n = 30`) at $N = 40$, the locked compatibility/abstention policy achieves `C5_bnd_only` recall $\ge 0.95$ (eliminating clipping abstentions), `0/30` (`0.0%`) harmful transfer on `C7` and `U3`, AND non-inferior full-denominator paired utility vs `D0_19g_frozen` (lower 95% CI $\ge -2.0$ pts) while remaining superior to `always_scratch` (Holm $p < 0.01$). *(Note: `C6` recall at $N = 40..120$ is reported transparently without forcing artificial thresholds if honest uncertainty lowers it.)* |
| **`P19H-H7`** | **E** | **High-Power Non-Isomorphic Safety (`n = 75`)** | On confirmatory seeds `551–625` (`n = 75`), `C7_non_isomorphic` and `C7b_reconstruct` each achieve `0/75` (or $\le 1/75$) false boundary positives with 95% Wilson upper bound $< 0.05$ (for `0/75`: `0.0487`), $\ge 98\%$ rejection rate, and `0/75` (`0.0%`) harmful transfer. |
| **`P19H-H8`** | **E** | **Realistic `H7` Stress-Ladder Transparency** | Across the 5-step stress ladder (Step 0 idealized → Step 5 full `Cluster_A`), `A0_19g_frozen` fails `[0.75, 1.30]` variance agreement once shared `cov_trans` / source bias is introduced, whereas the locked Phase 19H estimator maintains `[0.75, 1.30]` variance agreement at least through Step 3 (shared `cov_trans` + estimated rotation), with any remaining gap at Steps 4–5 (clipping/bias) quantified explicitly. |

---

## 4. Statistical Standards, Compute Budget & Reproducibility

1. **Statistical Reporting:** Every rate reports `k/n` plus 95% Wilson CI (and Clopper-Pearson CI for `0/n` safety endpoints). Every paired comparison reports mean difference, SD, 10,000-draw bootstrap 95% CI, Cohen's $d_z$, exact Wilcoxon signed-rank $p$, and 20,000-draw sign-flip permutation $p$ with Holm-Bonferroni family-wise correction. Calibration reports Brier (with Reliability/Resolution/Uncertainty), 5-bin ECE, debiased ECE, and bootstrap 95% CIs.
2. **Failure & Negative-Result Mandate:** Every failing seed, every high-confidence error, every negative result (including any recall reduction caused by honest uncertainty), and every step where a candidate correction breaks down on the Exp-E stress ladder must be recorded in the machine-readable JSON and reported verbatim.
3. **Estimated Compute Budget (4-core Linux workstation, deterministic `ProcessPoolExecutor`):**
   - Stage 2 exploratory runs (`Exp-A` 200 pairs, `Exp-B` synthetic factorial, `Exp-C/D/E` dev): ~`4–6 min` wall-clock.
   - Stage 3 locked confirmatory runs (`501–530` primary + `551–625` H2 + `641–655 × 661–670` nested A): ~`8–12 min` wall-clock.
   - Per-call diagnosis latency (ms) reported for every comparator vs `D0_19g_frozen`.
4. **Reproducibility & Safety Invariants:**
   - Pure-NumPy/SciPy analytical implementations; finite-difference gradient/Jacobian checks in `tests/test_phase19h.py`.
   - Zero semantic labels (`assert_semantic_purity()` on every environment) and `0` AST violations in `models/*.py`.
   - SHA-256 hashes recorded for all frozen inputs, experiment scripts, and raw JSON logs in `docs/phase19h/OPERATIONAL_RECORD.md`.
   - Default Phase 19G regression test (`tests/test_phase19*.py`, `50/50`) must remain `50/50` passing throughout Phase 19H.
