# Phase 19B (`CSP-P19B-E001`) — Locked Pre-Registered Experimental Protocol

- **Experiment ID:** `CSP-P19B-E001`
- **Parent Experiment:** `CSP-P19-E001` ([docs/phase19/EXPERIMENT_REGISTRY.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19/EXPERIMENT_REGISTRY.md), untouched & locked at `5/6` `MET`)
- **Stage A Forensic Basis:** [docs/phase19b/INVESTIGATION.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19b/INVESTIGATION.md)
- **Target Branch:** `feature/application-prototype`
- **Primary Architecture (Option 1 — UNMODIFIED):** Exact Phase 17C/18D/19 `CaspianWorldModel` (`models/world_model.py`), `AutonomousPlanner` (`models/planner.py`), and `CaspianOpsAgent` (`prototype/caspian_ops_agent.py`) with **zero** modifications to model architecture, uncertainty calculations, planner, or transfer mechanism.
- **Separate Architectural Ablation (Option 2 — ISOLATED):** `BalancedCovAblationAgent` (`P19B-ABL1`) implemented strictly outside `models/` and `prototype/` with its own hypothesis, results section, and verdict; never replaces `transferred_caspian` and excluded from the `P19B-H1`–`P19B-H6` primary verdict count.
- **Exploratory / Dev Seeds:** `9601, 9602, 9603, 9604, 9605` ($n = 5$)
- **Locked Confirmatory Seeds:** `271, 272, ..., 290` ($n = 20$, strictly disjoint from all prior Phases `0–19` `1–265`)

---

## 1. Locked Statistical & Tail-Risk Definitions

1. **Primary Hypothesis Test:** Paired two-sided permutation test ($B = 10{,}000$ permutations, fixed RNG seed per comparison), paired 95% percentile bootstrap CI ($B = 5{,}000$), and paired Cohen's $d_z = \bar{\Delta} / s_{\Delta}$.
2. **Multiple-Comparison Correction:** Holm-Bonferroni family-wise error control ($\alpha = 0.05$) applied within each hypothesis family (`P19B-H1` through `P19B-H4`).
3. **Exploratory Sensitivity Diagnostics (Non-Decisive):** Wilcoxon signed-rank $p$-value, median $\pm$ IQR, and 1-trimmed mean are reported strictly as secondary distributional diagnostics and **never** override pre-registered primary verdicts.
4. **Locked $\text{CVaR}_{20\%}$ Definition (Tail Risk):**
   - **Primary Observation Unit (Seed-Level):** For each seed $i \in \{1, \dots, n\}$, let $Y_i = \frac{1}{6}\sum_{e=0}^{5} R_{i,e}$ be the mean operational score across the 6 fixed overload initial states (`OVERLOAD_INITS_6`, 20 steps each).
   - **Quantile & Aggregation:** With $\alpha = 0.20$ and ascending order statistics $Y_{(1)} \le \dots \le Y_{(n)}$,
     $$\text{CVaR}_{20\%}^{\text{seed}}(Y) = \frac{1}{k}\sum_{j=1}^{k} Y_{(j)}, \qquad k = \max(1, \lfloor 0.20 \cdot n \rfloor)$$
     ($k = 4$ worst seeds for confirmatory $n = 20$; $k = 1$ for smoke $n = 5$).
   - **Secondary Observation Unit (Episode-Level):** Across all $6n$ individual episodes ($120$ episodes for $n = 20$), $\text{CVaR}_{20\%}^{\text{ep}}$ averages the worst $k_{\text{ep}} = \lfloor 0.20 \cdot 6n \rfloor = 24$ episodes. Both seed-level and episode-level raw scores are persisted in `logs/phase19b/`.
5. **Locked Computational Accounting:**
   - Every comparator reports `source_fit_ms`, `target_adapt_ms`, `total_train_ms` (`source_fit_ms + target_adapt_ms`), and `mean_inference_ms` (ms/step) separately.
   - **Equal-Target-Data Comparison (Primary):** All comparators receive the exact same nested prefix `log_tgt[:N]`.
   - **Equal-Compute Comparison (Mandatory Secondary):** `scratch_equal_compute` receives the exact same `log_tgt[:N]` and is allowed bootstrap-bagged multi-restart `scratch_caspian` fits whose target wall-clock time matches `transferred_caspian`'s `target_adapt_ms` on that seed/budget (bounded to `5–12` restarts).

---

## 2. Locked Primary Hypotheses (`P19B-H1`–`P19B-H6` — Unmodified Primary Architecture)

| ID | Research Dimension | Primary Metric(s) | Pre-Registered Acceptance Criterion ($n = 20$, seeds `271–290`) |
| :--- | :--- | :--- | :--- |
| **`P19B-H1`** | **Initial Operational Competence** | Operational score & 1-step telemetry `nRMSE` at $N \in \{15, 25\}$ on `Cluster_B` (S1) | At **both** $N = 15$ and $N = 25$: `transferred_caspian` beats `scratch_caspian` AND `fair_mlp` on operational score AND telemetry `nRMSE` (all 8 paired 95% CIs strictly $> 0$, all Holm $p < 0.05$, and mean score gain over `scratch_caspian` at $N = 15$ is $\ge +15.0$) |
| **`P19B-H2`** | **Adaptation Speed & Sample Efficiency** | (a) Normalized $\text{AULC}$ of `score(N) / oracle_score` over $N \in \{15, 25, 40, 60, 100\}$ on `Cluster_B`; (b) $N_{90}$ (linearly interpolated transitions to reach $\ge 90\%$ of oracle; right-censored at `120` if unreached) | `transferred_caspian` achieves strictly higher $\text{AULC}$ than `scratch_caspian` (95% CI $> 0$, Holm $p < 0.05$, Cohen's $d_z \ge 0.60$) AND median $N_{90,\text{transfer}} \le 0.65 \cdot \text{median}(N_{90,\text{scratch}})$ with paired permutation $p < 0.05$ |
| **`P19B-H3`** | **Final / Asymptotic Performance & Prediction Accuracy** | At $N \in \{60, 100\}$ on `Cluster_B`: telemetry `nRMSE` vs `scratch_caspian`; operational score non-inferiority vs `scratch_caspian` ($\delta_{\text{NI}} = -5.0$) and superiority vs `fair_mlp` & `threshold_autoscaler` | At both $N = 60$ and $N = 100$: (a) strictly lower telemetry `nRMSE` than `scratch_caspian` (95% CI $> 0$, Holm $p < 0.05$); (b) operational score lower 95% CI vs `scratch_caspian` $> -5.0$ (non-inferior) AND strictly beats `fair_mlp` & `threshold_autoscaler` (all 95% CIs $> 0$, Holm $p < 0.05$) |
| **`P19B-H4`** | **Stability & Tail Robustness Across Shifts** | At $N = 40$ across **S1** (`Cluster_B`), **S2** (`Cluster_C`, tighter bound `1.15` + mutated `a=3`), **S3** (`Cluster_D`, non-isomorphic incompatible dynamics): mean score & seed-level $\text{CVaR}_{20\%}$ | (a) On **S1** & **S2**, `transferred_caspian` beats `scratch_caspian` and `unconditional_transfer` on mean score (Holm $p < 0.05$) AND achieves strictly higher seed-level $\text{CVaR}_{20\%}$ than both; (b) On **S3**, beats `unconditional_transfer` (Holm $p < 0.05$) and stays within `10.0` points of `scratch_caspian` (mean $\Delta \ge -10.0$, no harmful transfer) |
| **`P19B-H5`** | **Knowledge Retention & Privacy** | Sequential chain `Cluster_A (350) -> Cluster_B (40) -> Cluster_C (40) -> Cluster_D (40)`: `Cluster_A` forgetting, score retention, 4-cluster zero-`cluster_id` retrieval, raw telemetry bytes | `Cluster_A` prediction forgetting $< 10^{-6}$, `Cluster_A` operational score retention $\ge 99.0\%$, 4-cluster retrieval accuracy $\ge 95.0\%$, `raw_observations_stored_bytes == 0` |
| **`P19B-H6`** | **Compute Accounting, Determinism & Integrity** | Wall-clock source/target/total train times, inference latency, determinism diff, AST firewall audit | Mean inference latency $< 15.0\text{ ms/step}$, target adaptation wall time $< 2000.0\text{ ms}$, `determinism_diff == 0.0`, `0` AST violations across `models/` and `prototype/` |

---

## 3. Separate Architectural Ablation Hypothesis (`P19B-ABL1` — Non-Contaminating)

| ID | Subject | Primary Metric(s) | Pre-Registered Ablation Criterion ($n = 20$, seeds `271–290`) |
| :--- | :--- | :--- | :--- |
| **`P19B-ABL1`** | `BalancedCovAblationAgent` (isolated wrapper capping reconstructed-action epistemic covariance trace at $\le 4\times$ median transferred-action trace) vs unmodified `transferred_caspian` | Seed-level $\text{CVaR}_{20\%}$ and mean operational score on **S1** (`Cluster_B`, $N = 40$) and **S2** (`Cluster_C`, $N = 40$, partial action mutation where mixed-precision posteriors occur by construction) | Improves or matches seed-level $\text{CVaR}_{20\%}$ on **both** S1 and S2 ($\Delta\text{CVaR}_{20\%} \ge 0$) without degrading mean operational score on S1, S2, or S3 by more than `2.0` points (95% CI lower bound $> -2.0$) |
