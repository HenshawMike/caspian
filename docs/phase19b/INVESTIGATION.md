# Phase 19B (`CSP-P19B-E001`) — Stage A Forensic Investigation of Phase 19 (`P19-H2`)

- **Parent Experiment:** `CSP-P19-E001` ([docs/phase19/EXPERIMENT_REGISTRY.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19/EXPERIMENT_REGISTRY.md), [docs/phase19/OPERATIONAL_RECORD.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19/OPERATIONAL_RECORD.md), [docs/phase19/INVESTIGATION.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19/INVESTIGATION.md))
- **Locked Confirmatory Evidence Audited:** [logs/phase19/p19_confirmatory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19/p19_confirmatory_results.json) (`seeds 251–265`, $n = 15$, unmodified)
- **Code Audited:** [prototype/ops_env.py](file:///home/henshawmike/Projects/Project_Caspian/prototype/ops_env.py), [prototype/caspian_ops_agent.py](file:///home/henshawmike/Projects/Project_Caspian/prototype/caspian_ops_agent.py), [experiments/phase19_experiments.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase19_experiments.py), [models/world_model.py](file:///home/henshawmike/Projects/Project_Caspian/models/world_model.py), [models/planner.py](file:///home/henshawmike/Projects/Project_Caspian/models/planner.py)
- **Stage A Status:** Investigation ONLY. No Phase 19 results were altered and no Phase 19B experimental code has been executed.

---

## 1. Executive Summary

Phase 19 (`CSP-P19-E001`) met `5/6` pre-registered hypotheses (`P19-H1, H3, H4, H5, H6`). Inside `P19-H2` (*Telemetry / Cluster Migration Transfer* on `Cluster_B`, $N = 60$ target transitions), `CaspianOpsAgent(transfer_mode="uncertainty_guided")` passed `4/5` sub-checks with large, statistically significant margins:

- Telemetry 1-step `nRMSE` vs `fair_mlp`: `0.05203` vs `0.15706` (`3.02x` lower, `15/15` wins, Holm $p = 0.0005$)
- Telemetry 1-step `nRMSE` vs `scratch_caspian`: `0.05203` vs `0.13629` (`2.62x` lower, `15/15` wins, Holm $p = 0.0005$)
- Operational score vs `fair_mlp`: `375.66` vs `329.43` (`+46.23`, `14/15` wins, Holm $p = 0.0009$)
- Operational score vs `threshold_autoscaler`: `375.66` vs `267.49` (`+108.17`, `13/15` wins, Holm $p = 0.0050$)

However, `P19-H2` **failed its 5th sub-check**: operational score vs `scratch_caspian` (`375.66` vs `371.07`, mean $\Delta = +4.60$, 95% CI `[-13.45, +19.86]`, Cohen's $d_z = 0.1368$, Holm $p = 0.6024$), despite winning `12/15` seeds (`80.0%`).

Forensic reconstruction of the code paths and all 15 confirmatory seeds reveals **three distinct causes**:

1. **Single-Episode Outlier Collapse from Asymmetric Posterior Uncertainty (`seed 257`, `ep 0`):** Across all 75 action-seed pairs (`15 seeds × 5 actions`), `uncertainty_guided` committed **exactly one** false action rejection: on `seed 257`, action `a = 3` (`Boost Cooling & Rebalance`) crossed the Mahalanobis threshold ($m_3^2 = 16.6691 > 14.0 \rightarrow \text{RECONSTRUCT}$). Reconstructing `a = 3` from only $n_3 = 12$ noisy target samples inflated its epistemic covariance trace to **`0.06024`** — **`60x–77x` higher** than the transferred actions `a in {0, 1, 2, 4}` (`0.00078–0.00142`). Under the planner's risk-averse objective $J(\mathbf{a}) = \sum_h \gamma^h (\hat{\Delta e}_h - \beta \sigma_h)$ with $\beta = 0.5$, this massive covariance asymmetry selectively penalized `a = 3` (an essential recovery action), collapsing `ep 0` to `75.17` vs `scratch = 371.38` (`-296.21` points). That single episode shifted the 15-seed mean by `-6.58` points and inflated `sd_delta` to `33.60`.
2. **Severe Ceiling Compression at the Single Tested Budget (`N = 60`):** Because Caspian's 4D latent world model is inherently sample-efficient, `scratch_caspian` already attains `371.07` (`94.8%` of the `~391.3` oracle upper bound) at $N = 60$. Testing transfer only at a saturated budget compresses the maximum achievable operational gain to `~5%` (`~20` points), making the mean-difference test underpowered and hyper-sensitive to a single tail event.
3. **Unmeasured Transfer Dimensions & Undisclosed Compute Asymmetry:** Phase 19 evaluated only one static sample budget ($N = 60$), one mild shift type (pure representation rotation + offset with identical physics), zero learning curves or transitions-to-threshold metrics, and omitted training/adaptation wall-clock cost (`uncertainty_guided` took `973.5 ± 273.7 ms` to adapt on `Cluster_B` vs `88.0 ± 29.7 ms` for `scratch_caspian` — **`11.1x` slower** adaptation compute).

**Bottom Line:** The Phase 19 experiment **does** establish `2.62x` lower telemetry prediction error over `scratch_caspian` and decisive control superiority over conventional baselines, but **does not** validly support general claims of operational-control transfer superiority over `scratch_caspian`, nor does it measure initial competence, adaptation speed, sample efficiency, shift stability, or compute-normalized trade-offs.

---

## 2. Exact Reconstruction: `uncertainty_guided` vs `scratch_caspian`

Tracing [experiments/phase19_experiments.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase19_experiments.py#L113-L199), [prototype/caspian_ops_agent.py](file:///home/henshawmike/Projects/Project_Caspian/prototype/caspian_ops_agent.py#L23-L84), and [models/world_model.py](file:///home/henshawmike/Projects/Project_Caspian/models/world_model.py#L601-L820):

| Dimension | `CaspianOpsAgent` (`uncertainty_guided`) | `scratch_caspian` (`full_reconstruction`) | Matched? |
| :--- | :--- | :--- | :--- |
| **World Model Class** | `CaspianWorldModel(in_dim=8, n_latent=4, n_actions=5, boundary_aware=True, basis_sync=True)` | Identical class & architecture | **Yes** |
| **Planner & Hyperparameters** | `AutonomousPlanner(horizon=3, gamma=0.95, beta_uncertainty=0.5)` | Identical planner & hyperparameters | **Yes** |
| **RNG Seed** | `seed` (shared per trial) | Identical `seed` | **Yes** |
| **Source Experience (`Cluster_A`)** | `350` transitions (`seed * 100 + 1`) fitted into engram `eid_a` | `0` source transitions (empty memory) | **No** *(by design of transfer)* |
| **Target Experience (`Cluster_B`)** | Exact same `log_b` (`N = 60` transitions, `seed * 100 + 10`) | Exact same `log_b` (`N = 60` transitions, `seed * 100 + 10`) | **Yes** |
| **Adapter & Consequence Core** | Transfers frozen source `w_core` via `transfer_v3` orthogonal adapter alignment onto `log_b` | Fits fresh PCA adapter + fresh `w_core` from scratch on `log_b` | **No** *(transfer mechanism)* |
| **Transition Dynamics (`theta_trans`)** | Leave-one-action-out Procrustes alignment + 35th-percentile Bayesian Mahalanobis gate ($m_a^2 \le 4.5 \rightarrow \text{TRANSFER}$, $\le 14.0 \rightarrow \text{ADAPT}$, $> 14.0 \rightarrow \text{RECONSTRUCT}$) | Empirical Bayes ridge regression per action from scratch on `log_b` (~12 transitions/action) | **No** *(transfer mechanism)* |
| **Boundary Box (`U_box, z_min, z_max`)** | Transferred `U_box` + violation/tightening test (`TRANSFER` or `ADAPT`) | Full IRLS + $\ell_4$ orthogonal box discovery on `N = 60` | **No** *(transfer mechanism)* |
| **Evaluation Episodes (`Cluster_B`)** | `OVERLOAD_INITS[:3]`, 20 steps each, seeds `seed * 3000 + {0,1,2}` | Identical 3 initial states, horizon, and episode RNG seeds | **Yes** |
| **Telemetry Prediction Eval** | Same held-out `te_b` (`N = 100`, `seed * 100 + 11`), normalized by `std(te_b["X_t"])` | Identical `te_b` | **Yes** |
| **Target Adaptation Wall Time (15-seed mean)** | **`973.5 ± 273.7 ms`** (plus `~728 ms` source `Cluster_A` fit) | **`88.0 ± 29.7 ms`** (`0 ms` source fit) | **No (`11.1x` higher target compute for transfer)** |
| **Per-Step Inference Latency** | `~4.23 ms/step` | `~4.23 ms/step` (identical rollout structure) | **Yes** |

### Key Implementation Observations
- **Target data and evaluation fairness were strict:** Both agents received bit-identical `log_b`, `te_b`, `OVERLOAD_INITS[:3]`, and episode RNG streams. There was **zero** data leakage or evaluation favoritism.
- **Hidden compute asymmetry:** Because `uncertainty_guided` runs Leave-One-Action-Out Procrustes + 80-step Adam manifold refinement + `transfer_v3` alignment on `log_b`, its `Cluster_B` adaptation wall time (`973.5 ms`) is **`11.1x` slower** than `scratch_caspian` (`88.0 ms`). Phase 19 never reported training/adaptation wall time alongside inference latency.
- **Boundary `ADAPT` over-triggering:** On `14/15` seeds (`251–263, 265`), `uncertainty_guided` selected `boundary_decision = 'ADAPT'` even though `Cluster_B` has the exact same physical state bound (`1.6`) as `Cluster_A`, because finite-sample clamping of $N = 60$ points met `mse_adapt_bnd < 0.72 * mse_xfer_bnd`.

---

## 3. Complete Per-Seed Forensic Analysis (`seeds 251–265`, $n = 15$)

Data extracted directly from [logs/phase19/p19_confirmatory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19/p19_confirmatory_results.json):

| Seed | `caspian` Score | `scratch` Score | $\Delta$ (`casp - scr`) | `fair_mlp` Score | `threshold` Score | `casp` nRMSE | `scr` nRMSE | Action Decisions (`uncertainty_guided`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `251` | `387.74` | `357.86` | **`+29.88`** | `352.97` | `350.16` | `0.0428` | `0.1334` | `5/5 TRANSFER` |
| `252` | `379.41` | `370.55` | **`+8.86`** | `365.37` | `372.84` | `0.0617` | `0.3176` | `5/5 TRANSFER` |
| `253` | `379.78` | `377.87` | **`+1.91`** | `332.78` | `289.41` | `0.0455` | `0.1264` | `5/5 TRANSFER` |
| `254` | `377.67` | `383.82` | `-6.15` | `341.13` | `224.56` | `0.0488` | `0.0893` | `5/5 TRANSFER` |
| `255` | `385.56` | `386.57` | `-1.01` | `351.78` | `233.09` | `0.0510` | `0.1002` | `5/5 TRANSFER` |
| `256` | `391.23` | `385.20` | **`+6.03`** | `321.60` | `345.36` | `0.0641` | `0.1068` | `5/5 TRANSFER` |
| **`257`** | **`276.03`** | **`374.16`** | **`-98.13`** | `-1.25` | `336.79` | `0.0744` | `0.1398` | **`4/5 TRANSFER`, `a=3 RECONSTRUCT` ($m_3^2=16.67$)** |
| `258` | `374.63` | `369.97` | **`+4.66`** | `375.98` | `320.29` | `0.0428` | `0.0917` | `5/5 TRANSFER` |
| `259` | `391.36` | `372.11` | **`+19.25`** | `374.39` | `279.20` | `0.0558` | `0.1015` | `5/5 TRANSFER` |
| `260` | `371.78` | `370.31` | **`+1.47`** | `367.45` | `179.82` | `0.0468` | `0.1968` | `5/5 TRANSFER` |
| `261` | `391.16` | `377.52` | **`+13.64`** | `376.79` | `369.13` | `0.0417` | `0.1216` | `5/5 TRANSFER` |
| `262` | `389.41` | `375.33` | **`+14.09`** | `368.78` | `-40.15` | `0.0673` | `0.1832` | `5/5 TRANSFER` |
| `263` | `381.41` | `381.09` | **`+0.33`** | `336.56` | `382.89` | `0.0496` | `0.1075` | `5/5 TRANSFER` |
| `264` | `379.11` | `373.00` | **`+6.11`** | `310.47` | `348.95` | `0.0460` | `0.0894` | `5/5 TRANSFER` |
| `265` | `378.67` | `310.66` | **`+68.01`** | `366.71` | `20.06` | `0.0419` | `0.1393` | `5/5 TRANSFER` |
| **Mean** | **`375.66`** | **`371.07`** | **`+4.60`** | `329.43` | `267.49` | **`0.0520`** | **`0.1363`** | **`74/75` (`98.7%`) `TRANSFER`** |

### Variance, Distributional Skew & Effect-Size Analysis

| Statistic on $\Delta_i = \text{score}_{\text{caspian},i} - \text{score}_{\text{scratch},i}$ | Value | Interpretation |
| :--- | :---: | :--- |
| Sample size ($n$) | `15` | Low power for heavy-tailed distributions |
| Win rate ($\Delta_i > 0$) | **`12 / 15` (`80.0%`)** | Consistent positive direction on `4/5` of seeds |
| Mean $\pm$ SD ($s$) | `+4.60 ± 33.60` | SD is `7.3x` the mean due to heavy tails (`-98.13`, `+68.01`) |
| Paired Cohen's $d_z$ (untrimmed) | `0.1368` | Tiny standardized mean effect because of `seed 257` |
| Two-sided paired permutation $p$ (mean) | `0.6024` | Non-significant (`95% CI: [-13.45, +19.86]`) |
| **Median $\pm$ IQR** | **`+6.03` (IQR `12.96`)** | Tight positive bulk shift (`Q1 = +0.90`, `Q3 = +13.86`) |
| **Wilcoxon signed-rank test (exploratory sensitivity)** | **`W = 25.0, p = 0.0479`** | Significant rank-order advantage even with `seed 257` included |
| **1-Trimmed Mean $\pm$ SD** *(drops both `-98.13` & `+68.01`)* | **`+7.62 ± 9.62` ($d_z = 0.7919$)** | Large effect size in the symmetric central 87% of seeds |
| Excluding only `seed 257` *(post-hoc diagnostic only)* | `+11.93 ± 18.60` ($d_z = 0.6416$) | Confirms single-seed dominance of variance |

*Scientific caution:* Post-hoc trimmed or outlier-excluded statistics **never** override the pre-registered `NOT MET` verdict on `P19-H2`. They serve strictly as diagnostic evidence explaining *why* variance exploded and what structural flaw must be investigated in Phase 19B.

---

## 4. First-Principles Root-Cause Proof of Outlier `seed 257`

A read-only trace of `seed 257` on `Cluster_B` (`N = 60`, action counts `[8, 15, 12, 12, 13]`) exposes the exact failure chain:

1. **False Partial Rejection:** In `_evaluate_selective_transfer()` ([models/world_model.py](file:///home/henshawmike/Projects/Project_Caspian/models/world_model.py#L664-L705)), `action_stats` for `seed 257` were `[0.9322, 0.8284, 0.8036, 16.6691, 1.5627]`. Action `a = 3` (`Boost Cooling & Rebalance`, $n_3 = 12$) crossed the hard `RECONSTRUCT` threshold ($16.67 > 14.0$), while `a in {0, 1, 2, 4}` were `TRANSFER`ed.
2. **Severe Epistemic Covariance Asymmetry:**
   - Transferred actions `0, 1, 2, 4` inherited low-variance posteriors fitted on `350` source transitions (`~70/action`):
     $$\sum_{k=0}^{3} \operatorname{tr}(\Sigma_{a,k}) = [0.00078,\; 0.00094,\; 0.00142,\; \mathbf{0.06024},\; 0.00081]$$
   - Reconstructed action `a = 3` was refitted from only `12` target transitions, giving it **`60x–77x` larger epistemic covariance** (`0.06024`) and **`~8x` larger residual noise variance** (`mean(sigma2_trans[3]) = 0.00721` vs `0.00080–0.00121`).
   - By contrast, `scratch_caspian` had **balanced** covariance traces across all 5 actions: `[0.02691, 0.03575, 0.03950, 0.03863, 0.04445]` (`1.0x–1.6x` ratio).
3. **Planner Penalty Distortion (`beta_uncertainty = 0.5`):**
   In `AutonomousPlanner.plan_action()` ([models/planner.py](file:///home/henshawmike/Projects/Project_Caspian/models/planner.py#L55-L60)):
   $$J(\mathbf{a}) = \sum_{h=0}^{H-1} \gamma^h \Big(\hat{\Delta e}_h(\mathbf{a}) - \beta \, \sigma_{\text{total}, h}(\mathbf{a})\Big)$$
   Because `a = 3` is one of the two essential recovery actions needed to escape the overloaded initial state `s_0 = [-0.65, -0.65, 0.0, 0.0]` (`ep 0`), its `60x` inflated covariance triggered a selective uncertainty penalty that pushed the planner into low-variance non-cooling sequences on `ep 0`:
   - `ep 0`: `caspian = 75.17` vs `scratch = 371.38` vs `oracle = 395.61` (`-296.21`)
   - `ep 1`: `caspian = 374.25` vs `scratch = 375.42` vs `oracle = 386.30` (`-1.17`)
   - `ep 2`: `caspian = 378.67` vs `scratch = 375.67` vs `oracle = 394.45` (`+3.00`)

**Architectural Insight:** Selective component transfer creates a **mixed-precision posterior** whenever some actions are `TRANSFER`ed (high precision, $N_{\text{src}} \approx 70$/action) and others are `RECONSTRUCT`ed (low precision, $N_{\text{tgt}} \approx 12$/action). Under risk-averse planning ($\beta > 0$), this precision mismatch systematically biases the planner *away* from genuinely reconstructed actions — an authentic failure mode that any selective-transfer world model must account for and test under partial-shift regimes.

---

## 5. Methodological Weaknesses of Phase 19's `P19-H2` Evaluation

Phase 19's `P19-H2` design cannot answer whether transfer learning provides genuine operational advantages over `scratch_caspian` for five concrete methodological reasons:

1. **Single Saturated Data Budget (`N = 60`):** `scratch_caspian` already reaches `94.8%` of oracle performance at $N = 60$. Transfer learning's primary theoretical benefit — **initial competence and low-data sample efficiency** ($N \in \{10, 15, 25, 40\}$) — was never measured.
2. **No Adaptation-Speed / Learning-Curve Metrics:** Evaluating a single snapshot at $N = 60$ cannot measure transitions-to-threshold ($N_{90}$, the sample budget required to reach $\ge 90\%$ of oracle operational score) or Area Under the Learning Curve ($\text{AULC}$).
3. **Single Shift Regime (`Cluster_B` = Pure Representation Shift):** `Cluster_B` changed only the telemetry projection and offset (`TELEMETRY_SCHEMA_B`, `MIGRATION_OFFSET_B`) while keeping `A_CLUSTER_NOMINAL`, `B_CLUSTER_NOMINAL`, `state_bound`, and `_sla_health_nominal` identical. It never tested operational stability across **boundary shifts**, **partial action-effect shifts**, or **incompatible structural shifts** (where transfer *should* abstain rather than cause negative transfer).
4. **Underpowered for Heavy-Tailed Control Returns (`n = 15`, 3 Episodes/Seed):** With only 3 episodes per seed and $n = 15$ seeds, a single episode collapse (`-296.21`) swings the entire study from $p < 0.05$ to $p = 0.60$. Increasing to $n = 20$ disjoint seeds and `6` diverse overload initial states per seed reduces per-seed episode variance and exposes true tail risk (CVaR-20%).
5. **Unreported Compute & Adaptation Cost Trade-Off:** Phase 19 compared `uncertainty_guided` (`973.5 ms` target adaptation + `728 ms` source training) against `scratch_caspian` (`88.0 ms`) without reporting adaptation wall time or evaluating whether transfer remains advantageous when compute budgets are explicitly tracked.

---

## 6. Conclusion for Phase 19B

Phase 19's `P19-H2` result is **legitimate and scientifically informative**, not a bug or a statistical fluke:
- It proves that at $N = 60$ on a mild representation shift, `scratch_caspian` is already strong enough (`94.8%` of oracle) that `uncertainty_guided` transfer's `2.62x` prediction-error advantage translates to only a modest median score gain (`+6.03`), which is easily wiped out in the mean by a single mixed-precision covariance collapse (`seed 257`).
- Answering the core research question — whether transfer provides measurable advantages in **initial competence, adaptation speed, sample efficiency, final performance, shift stability, and knowledge retention** — requires a dedicated, multi-budget, multi-shift, properly powered comparative experiment (`CSP-P19B-E001`) with fresh disjoint seeds and matched budgets. See [PROPOSED_HYPOTHESES.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19b/PROPOSED_HYPOTHESES.md) and [EXPERIMENT_DESIGN.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19b/EXPERIMENT_DESIGN.md).
