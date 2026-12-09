# Project Caspian — Phase 19H Stage 4.6H
## F9 Heavy Target-Wall Clipping & Target Geometry Analysis (`state_bound = 1.05`, `n = 10`)

**Verdict on F9:** **`PASS`** (`0/10` ICM FP vs. `MinUCD-C`'s `5/10` = `50%` ICM FP; `100%` finite) — **WITH CRITICAL RECALL TRADEOFF AT `N=40`**.

---

## 1. Head-to-Head `F9` Results (`CLUSTER_HEAVY_CLIP_105`, `N = 80`, Seeds `41131–41140`)

| Metric | `Caspian-MinUCD-D` (Repaired) | `Caspian-MinUCD-C` (Baseline) |
| :--- | :---: | :---: |
| **ICM False-Positive Count (`k / n`)** | **`0 / 10` (`0.0000`)** | **`5 / 10` (`0.5000`)** |
| **Exact 95% Clopper-Pearson CI** | **`[0.0000, 0.3085]`** | `[0.1871, 0.8129]` |
| **`ICM_INSUFFICIENT_INTERIOR` Abstention Rate** | **`10 / 10` (`1.0000`)** | `0 / 10` (`0.0000`) |
| **Finite / Crash-Free Rate** | **`10 / 10` (`1.0000`)** | `10 / 10` (`1.0000`) |

---

## 2. The Fundamental 4D Interior-Volume Tradeoff Exposed Across `F9`, `F1`, and `F3`

| Scenario | Budget `N` | `MinUCD-D` `ICM_INSUFFICIENT_INTERIOR` Rate | `MinUCD-D` Transfer Recall | `MinUCD-C` Transfer Recall |
| :--- | :---: | :---: | :---: | :---: |
| `F9` (`state_bound = 1.05`, heavy clip) | `80` | **`100%` (`10/10`)** *(desired!)* | `0%` (`0%` ICM FP!) | `50%` ICM FP |
| `F1` `C1_unchanged` (`state_bound = 1.60`) | `40` | **`100%` (`20/20`)** *(over-conservative!)* | **`0%`** | `90%` |
| `F1` `C2_repr_only` (`state_bound = 1.60`) | `40` | **`100%` (`20/20`)** *(over-conservative!)* | **`0%`** | `95%` |
| `F3` `C3_dyn_only` (`state_bound = 1.60`) | `40` | **`80%` (`8/10`)** *(over-conservative!)* | **`0%`** (`-22.709` vs `D0_19g`!) | `100%` (`-0.661` vs `D0_19g`) |
| `F1` `C1_unchanged` (`state_bound = 1.60`) | `80` | `10%` (`2/20`) | **`90%`** | `100%` |
| `F1` `C2_repr_only` (`state_bound = 1.60`) | `80` | **`65%` (`13/20`)** | **`35%`** | `90%` |

### Exact Geometric Diagnosis
Cross-fitting 5-fold $\tau = \max(0.025, 2/N_{-f})$ quantiles across all $K=4$ dimensions simultaneously and subtracting $2.5\sigma_{\text{tot}}$ works **brilliantly on `F9`** (`0/10` ICM FP vs `MinUCD-C`'s `50%`), **AND** works well on `C1_unchanged` at `N=80` (`90%` recall), **but** at `N=40` (`N_{-f}=32, \tau = 2/32 = 0.0625`), shrinking all 4 coordinates simultaneously leaves `< 20` interior points (`< 50%` of `N=40`) on **`100%` of `N=40` trajectories**! Combined with Stage 4.6F's rule that `ICM_INSUFFICIENT_INTERIOR` unconditionally blocks `TRANSFER` and `PARTIAL_TRANSFER`, this completely shuts down transfer at `N=40`.
