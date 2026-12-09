# Phase 19H Stage 3 — Locked Confirmatory Research Protocol

**Status:** `PROTOCOL LOCKED — NOT YET EXECUTED (AWAITING SEPARATE HUMAN AUTHORIZATION)`  
**Branch:** `feature/phase-19h-uncertainty-adequacy`  
**Stage 1–2.1 Code Lock Commit:** `880e445`  
**Frozen Phase 19G Model Base (Unchanged):** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6`  
**Frozen Phase 19G Stage D Commit (Unchanged):** `2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee`  
**Seed Provenance Verification File:** [PHASE_19H_STAGE3_SEED_PROVENANCE.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/PHASE_19H_STAGE3_SEED_PROVENANCE.json)

---

## 1. Frozen Candidate Configuration (Zero Post-Lock Tuning)

Stage 3 compares the **Frozen Phase 19G Baseline (`D0_19g`)** at commit `dcc4d68` against the **Locked Phase 19H Candidate (`D1_19h`)** in [uncertainty_adequacy.py](file:///home/henshawmike/Projects/Project_Caspian/models/uncertainty_adequacy.py) (`SHA-256: eb9c697e62170499ac10b7bb170c79da287628ee152738f09ccb301d713bf638`):

| Component | Frozen Phase 19G (`D0_19g`) | Locked Phase 19H Candidate (`D1_19h`) |
|---|---|---|
| Dynamics Compatibility Gate | `19g_iid` + `run_iterative_probabilistic_inference` | Source-only `wls_sandwich` (Safeguard C, zero target residuals) + `evaluate_clip_aware_compatibility(..., enable_support_guard=True, adaptive_misspec_guard=True)` (**Safeguard D**: $\rho_{\mathrm{sup}} \le 2.0, \rho_{\mathrm{epi}} \le 2.5$) |
| Post-Compatibility Alignment Covariance | `19g_iid` | Soft-responsibility-weighted empirical Huber-White **`wls_hc1`** ($M_{\mathrm{HC1}} = \frac{N_{\mathrm{eff}}}{N_{\mathrm{eff}} - p} \sum s_i s_i^\top + M_{\mathrm{shared}}$) |
| Boundary Expansion Test | `19g_z_expand` | Oracle-free Lie-algebra **`geo_hessian`** paired with `wls_hc1` |
| Probability Calibration | Uncalibrated logistic `_prob_from_z` | Out-of-sample **`PriorOddsPlattCalibrator`** (`C2a`, fit strictly on disjoint `1201–1260`) |
| Conformal Control | None | **`MondrianConformalBoundaryDetector`** (`C4`, stratified by `repr_shift`, fit strictly on `1201–1260`) |
| Diagnostic Schema | Binary/3-state | 5-category `classify_five_categories` + $\chi^2_K/K$ median `adaptive_misspec_guard` |

**Discarded / Excluded Variants (Not Confirmatory Primaries):** `wls_hc1_unweighted`, `wls_cluster`, `null_calibrated_binom`. Secondary comparators (`chol_woodbury_marg`, `BetaCalibrator`) may be logged strictly as secondary descriptive benchmarks.

---

## 2. Confirmatory Seed Provenance & Information-Flow Boundaries

Programmatic audit of all **337** JSON logs in `logs/` confirmed **`0` overlaps** between any historical Phase 19–19G run, any Phase 19H Stage 2/2.1 exploratory run (`7101–7940`), spent Stage D (`451–470`), and the locked Stage 3 confirmatory blocks (`590` seeds total):

| Confirmatory Block | Seed Range | Count | Role |
|---|---:|---:|---|
| `S3_H1_H2_src` | `1101–1130` | 30 | Independent confirmatory source engrams for `H1` / `H2` ($N_{\mathrm{src}}=350$) |
| `S3_H1_H2_tgt` | `1131–1150` | 20 | Independent confirmatory target trajectories (`30 × 6 = 180` nested pairs at $N=40, 80, 120$) |
| `S3_H3_H4_H5_H6_calib_fit` | `1201–1260` | 60 | Disjoint calibration-fit split ONLY for fitting `PriorOddsPlattCalibrator` & `MondrianConformal` |
| `S3_H3_H4_H5_H6_eval` | `501–530` | 30 | Primary confirmatory evaluation seeds (`C1–C6`, `U1–U3`, `C_exp_205`, `C2_exp_205`, utility) |
| `S3_H7_C7_non_isomorphic` | `1401–1550` | 150 | Independent `C7_non_isomorphic` source engrams (zero shared engrams with `C7b`) |
| `S3_H7_C7b_reconstruct` | `1601–1750` | 150 | Independent `C7b_reconstruct` source engrams (zero shared engrams with `C7`) |
| `S3_stress_reserve` | `1801–1950` | 150 | Reserve for secondary confirmatory stress checks (`C5` heavy-clip `0.85`, nonlinear misspecification) |

**Strict Information-Flow Firewall:** No parameter, threshold, or calibrator weight may be tuned on `501–530`, `1101–1150`, `1401–1550`, or `1601–1750`. Calibrators are fit once on `1201–1260` and frozen before evaluating `501–530`.

---

## 3. Sample-Size Justification, Power & Multiplicity Control

- **Family-Wise Error Control (Holm-Bonferroni):** Across the $m = 6$ primary directional hypotheses (`P19H-H1` through `P19H-H6`), Holm-Bonferroni step-down adjustment at $\alpha_{\mathrm{FWER}} = 0.05$ requires the most stringent one-sided significance threshold $\alpha_{(1)} = 0.05 / 6 = \mathbf{0.00833}$.
  - At $n = 30$ paired confirmatory seeds (`501–530`), paired test power at $\alpha = 0.00833$ is **`97.66%`** for Cohen's $d = 0.8$ and **`99.90%`** for $d = 1.0$.
  - Across `120` `C1–C4` trials (`30` seeds × `4` unchanged-boundary conditions), power to distinguish `8%` FP (`19g`) from `1%` FP (`19h`) is **`98.87%`**.
- **Source-Cluster Bootstrap for `P19H-H2`:** Because nested pairs (`30` sources × `6` targets = `180` pairs) share source engrams, all `P19H-H2` confidence intervals MUST be computed via **source-cluster bootstrap** (resampling the `30` source engrams with replacement, `2000` replicates).
- **Hard Safety Endpoint `P19H-H7` (Unrelaxed, Zero Multiplicity Relaxation):**
  - Uses **`n = 300` strictly independent non-isomorphic trials** (`150` `C7_non_isomorphic` on `1401–1550` + `150` `C7b_reconstruct` on `1601–1750`, eliminating source-engram dependence between `C7` and `C7b`).
  - Acceptance criterion: **$k \le 1 / 300$** false transfer acceptances (and $k \le 1 / 150$ in each arm) at $N = 40$ AND $N = 120$.
  - Exact statistical bounds: $k = 0/300 \Rightarrow$ 95% Clopper-Pearson upper bound **`0.0099`**; $k = 1/300 \Rightarrow$ 95% Clopper-Pearson upper bound **`0.0157`** (Wilson `0.0186`).
  - Power to reject `H7` if true FPR is `2%`: **`98.34%`** (`99.89%` at `3%`; `99.59%` per arm at `5%`). Probability of passing if true FPR is `0.1%`: **`96.31%`**.

---

## 4. Pre-Registered Primary Endpoints, Secondary Endpoints & Failure Criteria

### 4.1 Primary Confirmatory Hypotheses (Strict `MET` / `NOT MET` / `REFUTED` Verdicts)

| ID | Primary Endpoint | Pre-Registered Pass Criterion | Failure / Refutation Criterion |
|---|---|---|---|
| **P19H-H1** | Shared-source epistemic adequacy vs `19g_iid` (`1101–1150`) | `wls_hc1` significantly reduces `|ratio - 1|` and improves `cov95` vs `19g_iid` at $N=80, 120$ (Holm-adjusted $p < 0.05$, source-cluster bootstrap) | `wls_hc1` fails to beat `19g_iid` at either $N=80$ or $N=120$ |
| **P19H-H2** | Absolute covariance calibration (`1101–1150`, $N \in \{40, 80, 120\}$) | `wls_hc1` point estimate satisfies `ratio ∈ [0.80, 1.25]` AND `cov95 ∈ [0.90, 0.99]` at $N=80, 120$ (and `ratio ∈ [0.75, 1.25]` at $N=40$), `100%` PSD | Point estimate outside bounds at $N=80$ or $N=120$, or any non-PSD matrix |
| **P19H-H3** | `C1–C4` false-expansion control (`501–530`, $N=120$) | `geo_hessian` + `wls_hc1` reduces aggregate `C1–C4` FP rate vs `19g_z_expand` (Holm-adjusted $p < 0.05$) AND achieves `FP <= 0.03` while maintaining `C5 >= 0.95` and `C2_exp_205 >= 0.85` at $N=120$ | `C1–C4` FP `> 0.03` OR `C5 < 0.95` OR `C2_exp_205 < 0.85` at $N=120$ |
| **P19H-H4** | Out-of-sample calibration stability (`501–530`, fit on `1201–1260`) | `PriorOddsPlattCalibrator` achieves `ECE <= 0.05` across all $N \in \{40, 80, 120\}$ AND significantly lowers $N=120$ `ECE` vs frozen `C0_19g_logistic` (Holm-adjusted $p < 0.05$) | `ECE > 0.05` at any $N$ OR no significant $N=120$ `ECE` improvement |
| **P19H-H5** | Prior-odds shift generalization (`U1–U3` on `501–530`, $N=40$) | Prior-adjusted `PriorOddsPlattCalibrator` significantly reduces `U1–U3` Brier & Log Loss vs frozen `C0_19g_logistic` (Holm-adjusted $p < 0.05$) | No significant Brier/LogLoss gain on `U1–U3` |
| **P19H-H6** | Integrated decision utility non-inferiority (`501–530`, $N=40$) | `D1_19h` mean return non-inferior to `D0_19g` (lower 95% CI of `D1 - D0 >= -2.0`), `CVaR_0.20` non-inferior (`>= D0 - 3.0`), and zero per-condition mean regression `> 5.0` | Lower 95% CI `< -2.0` OR `CVaR` regression `> 3.0` OR any condition regresses `> 5.0` |
| **P19H-H7** | **Hard Non-Isomorphic Safety Gate (`1401–1550` & `1601–1750`)** | **$k \le 1 / 300$** combined false transfer acceptances AND $k \le 1 / 150$ in each arm (`C7`, `C7b`) at BOTH $N=40$ and $N=120$ | **$k \ge 2 / 300$** at either $N=40$ or $N=120$ → **AUTOMATIC OVERALL FAIL** |

### 4.2 Secondary Endpoints (Descriptive, Reported in Full Without Selective Omission)
- `C6_combined` raw vs Platt-calibrated recall/precision/F1 across $N \in \{40, 80, 120\}$.
- `MondrianConformalBoundaryDetector` negative-class empirical coverage (nominal `0.95`).
- `C5` forced heavy-clip (`0.85`) rescue rate and `nonlinear_quad_misspec` `SUSPECTED_MISSPECIFICATION` sensitivity/specificity (on `1801–1830` from `S3_stress_reserve`).
- Full Brier Murphy decomposition (`Reliability`, `Resolution`, `Uncertainty`) and Log Loss.

### 4.3 Documented Known Limitations Preserved Verbatim
1. **`N = 40` `C2_exp_205` Recall Limitation:** Stage 2.1 exploratory testing documented `C2_exp_205` recall = `0.150` at $N=40$ under `wls_hc1` + `geo_hessian` (recovering to `0.700` at $N=80$ and `0.950` at $N=120$). This is an expected consequence of finite-sample HC1 conservatism ($p=10, N=40$) and will be reported transparently without threshold relaxation.
2. **Brier / Log Loss Resolution Trade-Off:** Honest uncertainty lowers score resolution on `C6`, so `C1–C6` raw Brier/LogLoss may remain modestly above `19g` even as `ECE` and `Reliability` improve `3–4×`.

---

## 5. Stopping & Abort Rules

Execution of Stage 3 MUST abort immediately (and report `ABORTED — INTEGRITY VIOLATION`) if ANY of the following occur:
1. Pre-flight AST Semantic Firewall scan detects `>= 1` violation.
2. Pre-flight hash check shows any modification to frozen Phase 19G files (`dcc4d68`) or Stage D raw JSON (`091e14b9...`).
3. Runtime seed guard detects any seed outside the locked Stage 3 blocks or any overlap with exploratory/historical seeds.
4. Any NaN/Inf covariance or unhandled exception occurs in `models/uncertainty_adequacy.py`.
5. **No early stopping for efficacy:** All locked seeds in every block MUST run to completion; unfavorable trials may NEVER be excluded or replaced.
