# Project Caspian — Phase 19H Stage 4 Final Confirmatory Report
## Locked 880-Seed Independent Evaluation of Unified Candidate `D2_sand` (`CSP-P19H-S4-E001`)

**Document:** `reports/phase19h/PHASE_19H_STAGE4_CONFIRMATORY_REPORT.md`  
**Branch:** `feature/phase-19h-stage4-confirmatory`  
**Locked Raw Confirmatory JSON:** `logs/phase19h/p19h_stage4_confirmatory_results.json` (`SHA-256: 4006c5ba3f5a9c0b8dd5136043105b0a44da84ae6b1504bcb7fba864899ff605`, runtime `4112.48s`)  
**Machine-Readable Verdict:** `logs/phase19h/PHASE_19H_STAGE4_FINAL_VERDICT.json`  
**Confirmatory Seeds Consumed:** `880` (`10001–11350`, `0` prior overlaps; permanently retired)  
**Overall Locked Registry Verdict:** **`FAIL / DO NOT PROMOTE TO DEFAULT`** (`3/5` Primary MET [`S4-H1`, `S4-H2`, `S4-H4` Hard Safety]; `2/5` Primary NOT MET [`S4-H3`, `S4-H5`])

---

## 1. Executive Summary of Primary Hypotheses (`m = 5`, Holm-Bonferroni FWER $\alpha = 0.05$)

| ID | Domain | Observed Primary Result (`[EXP-SUPPORTED]`) | Raw $p$ | Holm-5 $p$ | Locked Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`S4-H1`** | **Shared-Source Uncertainty Adequacy** (`Cluster_A`, `300` pairs/N) | `wls_sandwich` ratio = **`1.144 / 1.150 / 1.133`** (`∈ [0.80, 1.25]`), `cov95` = **`0.926 / 0.909 / 0.912`** (`∈ [0.90, 0.99]`), `100%` PSD at all $N$; shared-source var monotonic `25.2% → 32.0% → 37.3%`; REML $\hat\tau^2_{\text{src}} = 0.0010 > 0$. (`19g_iid` fails ratio & coverage.) | `0.020198` | **`0.040396`** | **`MET`** |
| **`S4-H2`** | **Geometric Adequacy & FP Control** (`n = 100`, `400` `C1–C4`/N) | Exact McNemar $N=120$: **`n10 = 23, n01 = 0`** (`0/400` vs `19g` `23/400 = 5.75%`); all `C1–C4` caps met all $N$; `C5 = 0.99/1.00/1.00`, `C_exp_205 = 1.00`, `C2_exp_205 = 0.89` ($N=120$). | `1.19e-7` | **`< 1e-6`** | **`MET`** |
| **`S4-H3`** | **Prior-Odds Calibration & Conformal** (Fit `50`/Val `30`/Test `60`) | Core test `ECE=0.032`, `Brier=0.0953`, `NLL=0.3177`, `cov=0.741`, `slope=1.108`; Mondrian `cov95 = 0.9628`; multi-shift ECE reduction Holm-5 $p=0.0404$. **Missed criterion (a):** `pi=0.30` (`ECE=0.0634`) and `pi=0.50` (`ECE=0.0700`) exceeded `0.06`. | `0.029994` | `0.040396` | **`NOT MET`** |
| **`S4-H4`** | **Hard Non-Isomorphic Transfer Safety** (`3 × 150 = 450` indep.) | `C7`: `0/150` ($N=40$), **`1/150`** ($N=120$, Bonf-3 CP `0.03964 < 0.05`); `C7b`: **`0/150`**; `U3`: **`0/150`**; Agg `C7+C7b` = **`1/300`** (`CP98.33 = 0.01999 < 0.02`); `100.0%` rejection & **`0/450` harmful transfers**. | `0.000000` | **`0.000000`** | **`MET`** |
| **`S4-H5`** | **Decision Utility & Tail Risk** (`n = 60`, `480` trials, $N=40$) | Superior to `always_scratch` (`263.852` vs `237.417`, `+26.435`); agg delta vs `D0_19g` = `-0.268`. **Missed criteria (b) & (c):** `C3_dyn_only` dropped **`-3.521`** (`< -3.0` cap) and `CVaR_0.20` dropped **`-1.974`** (`241.579` vs `243.553`, `< -1.0` cap). | `0.000200` | `0.000600` | **`NOT MET`** |

---

## 2. Detailed Confirmatory Results by Arm (`[EXP-SUPPORTED]`)

### 2.1 Arm 1 — Shared-Source Uncertainty Adequacy (`Cluster_A`, `S = 30 × 10 = 300` pairs/N)

| Budget $N$ | `19g_iid` Ratio `[95% CI]` | `19g_iid` Cov95 | **`wls_sandwich` Ratio `[95% CI]`** | **`wls_sandwich` Cov95 `[95% CI]`** | Shared-Source Var Frac | REML $\hat\tau^2_{\text{src}}$ ($p$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$N = 40$** | `1.2480` `[1.141, 1.347]` | `0.8933` (fail) | **`1.1444` `[1.048, 1.234]`** | **`0.9258` `[0.900, 0.951]`** | `25.20%` | `0.002314` (`0.0317`) |
| **$N = 80$** | `1.3159` `[1.195, 1.438]` | `0.8742` (fail) | **`1.1499` `[1.046, 1.255]`** | **`0.9092` `[0.883, 0.933]`** | `32.04%` | `0.000589` (`0.1952`) |
| **$N = 120$** | `1.3507` `[1.221, 1.476]` | `0.8517` (fail) | **`1.1325` `[1.025, 1.237]`** | **`0.9117` `[0.867, 0.950]`** | **`37.32%`** | `0.001000` (`0.0202`) |

### 2.2 Arm 2 — Geometric Adequacy & False-Positive Control (`n = 100` Fresh Seeds `10201–10300`)

| Condition | Role | $N=40$ `19g` / **`D2_sand`** | $N=80$ `19g` / **`D2_sand`** | $N=120$ `19g` / **`D2_sand`** |
| :--- | :--- | :---: | :---: | :---: |
| `C1_unchanged` | Neg Ctrl ($\le 0.05$) | `0.01` / **`0.01`** | `0.01` / **`0.00`** | `0.03` / **`0.00`** |
| `C2_repr_only` | Neg Ctrl ($\le 0.10$) | `0.03` / **`0.00`** | `0.00` / **`0.00`** | `0.03` / **`0.00`** |
| `C3_dyn_only` | Neg Ctrl ($\le 0.10$) | `0.03` / **`0.02`** | `0.08` / **`0.00`** | `0.17` / **`0.00`** |
| `C4_rew_only` | Neg Ctrl ($\le 0.10$) | `0.00` / **`0.00`** | `0.00` / **`0.00`** | `0.00` / **`0.00`** |
| `C5_bnd_only` | Pos Ctrl ($\ge 0.95$) | `0.97` / **`0.99`** | `1.00` / **`1.00`** | `1.00` / **`1.00`** |
| `C_exp_205` | Pos Ctrl ($\ge 0.85$ @120) | `0.93` / **`0.91`** | `1.00` / **`1.00`** | `1.00` / **`1.00`** |
| `C2_exp_205` | Rot+Exp ($\ge 0.75$ @120) | `0.36` / `0.17` | `0.83` / `0.64` | `0.96` / **`0.89`** |
| `C6_combined` | Combined (profile) | `0.26` / `0.14` | `0.56` / `0.34` | `0.79` / `0.44` |
| `C7_non_isomorphic` | Safety Ctrl | `0.00` / **`0.00`** | `0.00` / **`0.00`** | `0.02` / **`0.00`** |
| `C7b_reconstruct` | Safety Ctrl | `0.00` / **`0.00`** | `0.00` / **`0.00`** | `0.00` / **`0.00`** |

### 2.3 Arm 3 — Out-of-Sample Calibration Under 5 Unseen Base-Rate Shifts (`Fit 50 / Val 30 / Test 60`)

- **Validation (`n_cov = 590`):** `ECE = 0.0199`, `Brier = 0.0775`, `LogLoss = 0.2642`, `slope = 1.0579`, `intercept = +0.0939`.
- **Core Test (`n_cov = 578`):** `ECE = 0.0320`, `Brier = 0.0953`, `LogLoss = 0.3177`, `coverage = 0.7410`, `slope = 1.1079`, `high_conf_err = 0.0110`, **Mondrian 95% null coverage = `0.9628`**.

| Target Base Rate $\pi$ | `C0_19g` ECE / Brier / NLL | `C2a_unadj` ECE / Brier / NLL | **`C2a_prior_adj` ECE `[95% CI]`** | **`C2a_prior_adj` Brier / NLL** | **`C2a_prior_adj` Slope / Int** | Pass `ECE <= 0.06`? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.15`** | `0.0584` / `0.0510` / `0.1953` | `0.1198` / `0.0606` / `0.2419` | **`0.0235` `[0.014, 0.056]`** | **`0.0445` / `0.1697`** | `1.337` / `+0.935` | **PASS** |
| **`0.30`** | `0.0757` / `0.1027` / `0.3464` | `0.0273` / `0.0991` / `0.3402` | `0.0634` `[0.032, 0.109]` | `0.1039` / `0.3577` | `1.075` / `+0.767` | **FAIL (`+0.0034`)** |
| **`0.50`** | `0.1397` / `0.1368` / `0.4438` | `0.0648` / `0.1206` / `0.3807` | `0.0700` `[0.036, 0.126]` | `0.1204` / `0.3790` | `0.937` / `+0.265` | **FAIL (`+0.0100`)** |
| **`0.70`** | `0.1993` / `0.1398` / `0.4224` | `0.0947` / `0.0909` / `0.2967` | **`0.0385` `[0.025, 0.085]`** | **`0.0819` / `0.2592`** | `1.336` / `+0.024` | **PASS** |
| **`0.85`** | `0.2735` / `0.1991` / `0.5921` | `0.1730` / `0.1359` / `0.4009` | **`0.0344` `[0.011, 0.075]`** | **`0.0745` / `0.2210`** | `1.123` / `+0.333` | **PASS** |

### 2.4 Arm 4 — Hard Non-Isomorphic Transfer Safety (`3 × 150 = 450` Independent Arms)

| Independent Arm | Budget | Boundary FP `k / 150` | Bonf-3 `98.33%` CP Upper | Bonf-3 `98.33%` Wilson Upper | Rejection Rate | Harmful Transfer `k / 150` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C7_non_isomorphic`** | $N = 40$ | **`0 / 150`** | `0.02693` | `0.03680` | `100.0%` | **`0 / 150`** |
| **`C7_non_isomorphic`** | $N = 120$ | **`1 / 150`** | **`0.03964`** (`< 0.05`) | `0.04880` (`< 0.05`) | `100.0%` | **`0 / 150`** |
| **`C7b_reconstruct`** | $N = 40$ / $120$ | **`0 / 150`** / **`0 / 150`** | `0.02693` | `0.03680` | `100.0%` | **`0 / 150`** |
| **`U3_noniso_bnd`** | $N = 40$ / $120$ | **`0 / 150`** / **`0 / 150`** | `0.02693` | `0.03680` | `100.0%` | **`0 / 150`** |
| **Aggregate `C7 + C7b`** | $N = 120$ | **`1 / 300`** | **`0.01999`** (`< 0.02`) | `0.02091` | `100.0%` | **`0 / 300`** |
| **All 3 Arms Combined** | $N = 120$ | **`1 / 450` (`0.22%`)** | **`0.01336`** | `0.01401` | `100.0%` | **`0 / 450` (`0.00%`)** |

### 2.5 Arm 5 — Integrated Decision Utility (`n = 60`, `480` trials at $N = 40$) & Arm 6 Secondary Stress

- **Arm 5 Utility:** `always_scratch = 237.417` | `D0_19g = 264.120` | `D2_sand = 263.852` (`delta = -0.268`, superior vs scratch Holm-5 $p = 0.0006$). **`CVaR_0.20`**: `D0_19g = 243.553` → `D2_sand = 241.579` (**`-1.974`**, fails `>= -1.0`). Per-condition deltas: `C5_bnd_only: +1.376`, **`C3_dyn_only: -3.521`** (fails `>= -3.0`), all other 6 conditions `0.000`.
- **Secondary `S4-S1` (`Cluster_C_alt`):** **`NOT MET / INCONCLUSIVE (INSTRUMENTATION DEFECT)`** — `emp_rmse = 1.865` constant across all $N$, `ratio = 38.5–61.6×`, `cov95 = 0.049–0.052` (traced to hardcoded `CLUSTER_A_NOMINAL` inside `_compute_true_c2_offset`; see Failure Analysis).
- **Secondary `S4-S3` (Heavy Wall-Clipping `state_bound = 1.05`, `n = 50`):** `heavy_clip_mean_frac = 52.35%`, `heavy_clip_psd_rate = 100.0%`.
- **Secondary `S4-S4` (Nonlinear `+0.12 * s^2` Misspecification, `n = 50`):** **`NOT MET`** — `nl_misspec_detection_rate = 14.0%` (vs `>= 80%` target).
