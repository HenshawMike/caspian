# Phase 19F — Stage B: Boundary Observability & Identifiability Report

- **Experiment ID:** `CSP-P19F-STAGE-BC`
- **Machine-Readable Results:** [logs/phase19f/stage_bc_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19f/stage_bc_results.json)
- **Benchmark Script:** [experiments/phase19f_stage_bc.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase19f_stage_bc.py) (strictly read-only on `models/`)
- **Exploratory Seeds:** `9951–9965` ($n = 15$; future Stage E confirmatory seeds `391–410` remain completely untouched)

---

## 1. Controlled Observability Regimes ($N = 40$ Transitions per Trial)

Each seed trains the unmodified source `Cluster_A` world model (`state_bound = 1.60`, $N_{\text{src}} = 350$) and evaluates target trajectories (`bound = 1.15` vs `bound = 1.60`) across three contact regimes:

| Regime | Sampling Protocol | Mean Physical Wall Contacts (`/40`) | Information-Theoretic Ground Truth |
| :--- | :--- | :---: | :--- |
| **`B1_high_changed` / `B1_high_unchanged`** | Uniform init `[-1.20, 1.20]`, reset every 12 steps | `17.80` (`1.15`) / `8.53` (`1.60`) | **Identifiable** (`CHANGED` / `UNCHANGED`) |
| **`B2_low_changed` / `B2_low_unchanged`** | Interior init `[-0.55, 0.55]`, reset every 8 steps | `13.67` (`1.15`) / `5.13` (`1.60`) | **Identifiable** (`CHANGED` / `UNCHANGED`, higher latency) |
| **`B3_zero_changed` / `B3_zero_unchanged`** | Strictly interior `[-0.25, 0.25]`, max $|s'| < 1.05$ | **`0.00` (`1.15`) / `0.00` (`1.60`)** | **Unidentifiable** (`INSUFFICIENT_EVIDENCE` — trajectories are mathematically identical!) |

---

## 2. Stage B Aggregate Results Across All Five Mechanisms ($n = 15$)

| Mechanism | TP / FP / FN / TN *(B1+B2)* | Precision | Recall | F1 | FPR | Brier | 5-bin ECE | Mean Latency (steps) | `B3` Zero-Contact `INSUFFICIENT_EVIDENCE` Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_current_19e`** *(baseline)* | `5 / 0 / 25 / 30` | `1.000` | `0.167` | `0.2857` | `0.000` | `0.4167` | `0.4167` | `40.83` | **`0.0%` (`0/30`)** *(cannot abstain)* |
| **`M1_direct_contact`** | `29 / 2 / 1 / 28` | `0.936` | `0.967` | `0.9508` | `0.067` | `0.0401` | `0.1138` | `15.67` | **`100.0%` (`30/30`)** |
| **`M2_transition_residual`** | `30 / 2 / 0 / 28` | `0.938` | **`1.000`** | **`0.9677`** | `0.067` | `0.0360` | `0.0758` | **`14.07`** | **`100.0%` (`30/30`)** |
| **`M3_reachability_support`** | `30 / 22 / 0 / 8` | `0.577` | `1.000` | `0.7317` | **`0.733`** | `0.2331` | `0.2623` | `10.00` | **`0.0%` (`0/30`)** *(hallucinates walls!)* |
| **`M4_action_contrast_truncation`** | `30 / 2 / 0 / 28` | `0.938` | **`1.000`** | **`0.9677`** | `0.067` | **`0.0301`** | **`0.0394`** | `15.53` | **`100.0%` (`30/30`)** |

---

## 3. Key Stage B Scientific Findings

1. **Identifiability Limit Proven Experimentally (`B3_zero_contact`):**
   - When all transitions remain strictly inside `[-1.05, 1.05]` (`0.00` wall contacts), `bound = 1.15` and `bound = 1.60` produce **observationally indistinguishable** transition logs.
   - `M3_reachability_support` failed catastrophically: it hallucinated `CHANGED` on **`15/15` `B3_zero_unchanged`** and **`15/15` `B2_low_unchanged`** (`FPR = 73.3%`), proving that **reachable-state support alone cannot distinguish unvisited space from prohibited space**.
   - `M0_current_19e` output confident `UNCHANGED` on **`30/30`** zero-contact trials (`0.0%` abstention).
   - By contrast, `M1`, `M2`, and `M4` — all of which explicitly count **intended outer-region probes** ($|V_{\text{unc}, k}| > 0.68 \cdot \text{radius}_k$) — achieved **`100.0%` (`30/30`) `INSUFFICIENT_EVIDENCE`** with calibrated $p = 0.50$.
2. **Graceful Degradation from High Contact to Low Contact:**
   - Moving from `B1_high_changed` (`17.8` contacts) to `B2_low_changed` (`13.7` contacts) increased detection latency smoothly (`M2`: `11.2 -> 16.9` steps; `M4`: `11.5 -> 19.6` steps) while preserving **`100%` (`15/15`) recall** on `M2` and `M4` (`14/15` on `M1`), whereas `M0_current_19e` collapsed from `4/15` (`26.7%`) to **`1/15` (`6.7%`)**.
3. **Why `M0_current_19e` Failed Even at High Contact:**
   - Confirms Stage A's forensic diagnosis: `M0` missed `11/15` `B1_high_changed` trials despite `17.8` wall contacts/trial due to the discontinuous `mse_src_bnd > 0.012` global cliff.
