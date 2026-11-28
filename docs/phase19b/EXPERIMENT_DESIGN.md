# Phase 19B (`CSP-P19B-E001`) — Proposed Experimental Design

- **Experiment ID:** `CSP-P19B-E001`
- **Status:** **PROPOSED (Stage A — Pending User Approval Before Implementation or Confirmatory Execution)**
- **Target Branch:** `feature/application-prototype`
- **Parent Investigation:** [docs/phase19b/INVESTIGATION.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19b/INVESTIGATION.md)
- **Proposed Hypotheses:** [docs/phase19b/PROPOSED_HYPOTHESES.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19b/PROPOSED_HYPOTHESES.md)

---

## 1. Seed Allocation & Strict Separation Protocol

No seed from Phases `0–19` (`1–265`, or prior smoke seeds `9001–9503`) is reused.

| Split | Seed Range | Count ($n$) | Purpose & Governance Rule |
| :--- | :--- | :---: | :--- |
| **Exploratory / Development** | `9601–9605` | `5` | Pipeline verification, smoke testing, runtime profiling, and (if approved) diagnosing mixed-precision covariance calibration before locking code. |
| **Locked Confirmatory** | `271–290` | `20` | Single-shot locked confirmatory evaluation after Stage A/B pre-registration commit. Zero hyperparameter tuning or architectural changes permitted after execution. |

**Statistical Power Justification ($n = 20$):**
For a two-sided paired test at $\alpha = 0.05$ (and Holm-Bonferroni $\alpha/4 = 0.0125$), $n = 20$ provides `~89%` power to detect a paired effect size $d_z = 0.75$ at $\alpha = 0.05$ (`~73%` at $\alpha = 0.0125$), compared to `~77%` at $n = 15$, while doubling the precision of tail-risk estimates ($\text{CVaR}_{20\%}$ averages the worst `4` seeds instead of `3`).

---

## 2. Controlled Multi-Cluster Environment Suite (Strict Semantic Firewall)

All environments extend `OperationalClusterEnv` ([prototype/ops_env.py](file:///home/henshawmike/Projects/Project_Caspian/prototype/ops_env.py)) with 4 hidden physical states, 8 neutral telemetry channels (`Observation.assert_semantic_purity()`), 5 permitted discrete actions (`{0, 1, 2, 3, 4}`), and zero `cluster_id` exposure:

| Cluster | Relationship to Source `Cluster_A` | What Changes | Expected Optimal Transfer Behavior |
| :--- | :--- | :--- | :--- |
| **`Cluster_A`** *(Source)* | Nominal baseline (`TELEMETRY_SCHEMA_A`, `offset=0`, `A_CLUSTER_NOMINAL`, `B_CLUSTER_NOMINAL`, `bound=1.6`) | — | Learn source engram (`N_src = 350`) |
| **`Cluster_B`** *(Shift S1 — Representation Shift)* | New orthonormal telemetry schema (`TELEMETRY_SCHEMA_B`) + constant offset (`+0.45`); identical physics & bounds | Telemetry representation only | **Transfer** all 5 actions + boundary box (`U_box, l_box, u_box`) |
| **`Cluster_C`** *(Shift S2 — Boundary + Partial Action Shift)* | New orthonormal schema (`TELEMETRY_SCHEMA_C`, seed `1903`) + offset (`-0.35`); tighter physical state bound (`1.15` vs `1.60`); **1 action mutated** (`a = 3` cooling efficiency halved & cross-coupled) | Representation + boundary + 1 of 5 actions | **Transfer** 4 unchanged actions, **Adapt/Reconstruct** mutated `a = 3`, **Adapt** boundary limits |
| **`Cluster_D`** *(Shift S3 — Incompatible Structural Shift)* | New orthonormal schema (`TELEMETRY_SCHEMA_D`, seed `1904`) + non-isomorphic drift matrix `A_CLUSTER_INCOMPAT` + distinct action-effect matrix `B_CLUSTER_INCOMPAT` (verified non-conjugate under $O(4)$) | Full physical dynamics incompatible | **Reject** source dynamics & **Reconstruct** from target (avoid negative transfer) |

---

## 3. Matched Comparators & Fair Budget Controls

Every comparator receives the **exact same** target transition logs (`log_tgt[:N]`), held-out test telemetry (`te_tgt`, $N_{\text{test}} = 100$), and closed-loop evaluation episodes (`6` diverse overload initial states × `20` steps = `120` control ticks per seed per condition).

| Comparator | Description | Source `Cluster_A` Data | Target `Cluster_*` Data | Role in Study |
| :--- | :--- | :---: | :---: | :--- |
| **`transferred_caspian`** | `CaspianOpsAgent(transfer_mode="uncertainty_guided")` | `350` | `N` | Primary treatment (selective component transfer) |
| **`scratch_caspian`** | `CaspianOpsAgent(transfer_mode="full_reconstruction")` | `0` | `N` | Primary matched ablation (identical model/planner, zero transfer) |
| **`unconditional_transfer`** | `CaspianOpsAgent(transfer_mode="dynamics_and_boundary")` | `350` | `N` | Ablation testing whether *selectivity* matters on S2/S3 |
| **`fair_mlp`** | `MLPWorldModelBaseline` (H=3 MPC planner) | `0` | `N` | Conventional neural world-model baseline |
| **`threshold_autoscaler`** | `ThresholdAutoscalerBaseline` (1-step ridge rule) | `0` | `N` | Conventional operational heuristic baseline |
| **`oracle`** *(diagnostic only)* | Exact ground-truth H=3 planner (never visible to agents) | N/A | N/A | Upper-bound normalizer for $N_{90}$ and $\text{AULC}$ |

### Optional Controlled Ablation (For User Decision Before Stage B)
In Stage A, we discovered that `seed 257`'s collapse was caused by **mixed-precision covariance asymmetry** when 1 action is reconstructed from `~12` samples (`cov_trace = 0.060`) while 4 actions are transferred from `350` source samples (`cov_trace = 0.0008`). Before Stage B implementation, we propose deciding between:
- **Option 1 (Pure Measurement of Existing Architecture — Recommended Default):** Evaluate the *unmodified* Phase 18D/19 `CaspianWorldModel` first so Phase 19B cleanly isolates the true learning-curve, sample-efficiency, and stability profile of the existing system without conflating measurement with model changes.
- **Option 2 (Paired Architectural Ablation):** Include an additional pre-registered variant `transferred_caspian_balanced_cov` (which caps/normalizes inter-action epistemic variance ratios during mixed-precision planning or applies a softer Bayesian `ADAPT` bridge before hard `RECONSTRUCT`) evaluated alongside the unmodified `transferred_caspian` so we directly test whether fixing the `seed 257` mechanism improves $\text{CVaR}_{20\%}$ on both S1 and S2.

---

## 4. Experimental Protocols (Four Coordinated Trials)

### Trial 1 — Learning-Curve & Sample-Efficiency Sweep (`P19B-H1`, `P19B-H2`, `P19B-H3`)
- **Environment:** Source `Cluster_A` ($N_{\text{src}} = 350$) $\rightarrow$ Target `Cluster_B` (Shift S1).
- **Nested Target Budgets:** $N \in \{15, 25, 40, 60, 100\}$ drawn as prefixes `log_b[:N]` of a single `100`-transition target log per seed (nested prefix design eliminates cross-budget sampling noise and mimics genuine online log accumulation).
- **Evaluation at Each $N$:**
  - Held-out 1-step telemetry prediction `nRMSE` on `te_b` ($N_{\text{test}} = 100$).
  - Closed-loop operational score & SLA breach rate averaged over `6` overload initial states (`OVERLOAD_INITS_6`, 20 steps each).
  - Exact wall-clock adaptation time (`ms`) and per-step inference latency (`ms/step`).
- **Derived Learning-Curve Metrics (per seed):**
  - **$\text{AULC}$:** Trapezoidal area under `score(N) / oracle_score` over $N \in [15, 100]$, normalized by $(100 - 15) = 85$.
  - **$N_{90}$:** Linearly interpolated smallest budget $N \in [15, 100]$ at which `score(N) >= 0.90 * oracle_score` (right-censored at `120` if never reached by $N = 100$; reported with both median ratio and paired permutation test).

### Trial 2 — Multi-Shift Stability & Tail-Risk Suite (`P19B-H4`)
- **Budget:** Fixed few-shot budget $N = 40$ across **S1** (`Cluster_B`), **S2** (`Cluster_C`), and **S3** (`Cluster_D`).
- **Metrics:**
  - Per-seed operational score, telemetry `nRMSE`, and SLA breach rate across `6` overload episodes.
  - Distribution stability: mean, median, SD, IQR, and **$\text{CVaR}_{20\%}$** (mean of the worst 4/20 seeds) for every comparator.
  - Component transfer decision audit (`TRANSFER` / `ADAPT` / `RECONSTRUCT` rates on S1, S2, S3).

### Trial 3 — 4-Cluster Sequential Retention & Privacy Audit (`P19B-H5`)
- **Sequence:** Single persistent `CaspianOpsAgent` sequentially adapts `Cluster_A` ($350$) $\rightarrow$ `Cluster_B` ($40$) $\rightarrow$ `Cluster_C` ($40$) $\rightarrow$ `Cluster_D` ($40$).
- **Metrics:**
  - `Cluster_A` prediction forgetting $\max(0, \text{nRMSE}_{\text{post}} - \text{nRMSE}_{\text{pre}})$ and operational score retention ratio (`score_post / score_pre`).
  - Zero-`cluster_id` autonomous retrieval accuracy across all 4 clusters (8-step neutral probes per cluster).
  - Privacy & footprint audit (`raw_observations_stored_bytes == 0`, serialized engram bytes).

### Trial 4 — Compute Accounting, Determinism & Semantic Firewall (`P19B-H6`)
- **Metrics:**
  - Wall-clock training/adaptation time (`ms`) for `transferred_caspian` vs `scratch_caspian` at every $N \in \{15, 25, 40, 60, 100\}$ (explicitly reporting the compute ratio and break-even analysis).
  - Mean per-decision inference latency (`ms/step`).
  - Bit-exact determinism check (`determinism_diff` on seed `271` re-run).
  - AST Semantic Firewall audit across all files in `models/` and `prototype/`.

---

## 5. Statistical Analysis & Reporting Plan

1. **Primary Hypothesis Testing:** Paired two-sided permutation test ($B = 10{,}000$) + paired 95% percentile bootstrap CI ($B = 5{,}000$) + Cohen's $d_z$.
2. **Heavy-Tail Sensitivity Check:** Report Wilcoxon signed-rank $p$-value, median $\pm$ IQR, and $\text{CVaR}_{20\%}$ alongside mean-based statistics for every operational score comparison (never replacing the pre-registered primary test, always illuminating distributional skew).
3. **Multiple-Comparison Control:** Holm-Bonferroni family-wise error correction ($\alpha = 0.05$) applied strictly within each hypothesis family (`H1` through `H4`).
4. **Overwrite & Integrity Guards:**
   - All Phase 19B outputs written strictly to `logs/phase19b/` and `docs/phase19b/` + `docs/CSP-P19B-E001.docx`.
   - Zero modifications to `logs/phase19/` or `docs/CSP-P19-E001.docx`.
   - Two-stage commit discipline on `feature/application-prototype`: Stage A/B pre-registration + unit tests commit *before* running locked confirmatory seeds `271–290`.
