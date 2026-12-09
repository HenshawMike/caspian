# Project Caspian — Phase 19H Stage 4.6I
## Empirical Falsification Report: `Caspian-MinUCD-E` (Seeds `42001–42150`)

**Branch:** `research/phase-19h-stage4-6i-minucd-e`  
**Isolated Module:** [caspian_min_ucd_e.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_e.py) *(opt-in; frozen Phase 19G, `MinUCD-C`, and `MinUCD-D` untouched)*  
**Raw Results:** [p19h_stage4_6i_falsification_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_6i_falsification_results.json)  
**Runtime / Determinism / Safety:** **`184.48 s`** (`150` fresh seeds `42001–42150`, `0` overlap with all prior stages) | **`repeatability_exact_match = true`** | **`0` hard safety violations**.

---

## 1. Direct Before vs. After Comparison (`MinUCD-D` Stage 4.6H $\to$ `MinUCD-E` Stage 4.6I)

| Case / Metric | Stage 4.6H (`MinUCD-D`) | Stage 4.6I (`MinUCD-E`) | Locked Threshold | Strict Stage 4.6I Status |
| :--- | :---: | :---: | :---: | :-: |
| **`F6` Combined ECE (`80% rs_True`)** | `0.1765` | **`0.0721`** *(−59% error!)* | `<= 0.0700` | **NEAR-MISS (`+0.0021`)** |
| **`F6` `rs_True` ECE / `rs_False` ECE** | `0.2235` / `0.0154` | **`0.0810`** / `0.0366` | — | **2.8× error reduction on `rs_True`** |
| **`F5` 5 Base-Rate Shifts (`0.15..0.85`)** | **`1/5` pass** (`0.0299..0.0943`) | **`4/5` pass** (`0.0547, 0.0455, 0.0370, 0.0620, 0.0313`) | `<= 0.0600` all 5 | **NEAR-MISS (`pi=0.70: +0.0020`)** |
| **`F1` `C1_unchanged_N40` Recall** | **`0%`** (`100%` abstain) | **`95%`** (`0%` abstain!) | — | **Solved on `C1_N40`** |
| **`F1` `C2_repr_only_N40` / `C2_N80` Recall** | `0%` / `35%` | `0%` / `35%` | — | Still limited by `repr_shift` $\sigma_{\text{align}}$ |
| **`F1` `Cluster_C_alt` (`N=40/80/120`)** | `1.09 / 0.99 / 0.88` | `0.9648 / 0.8506 / 0.7934` (`cov95 = 0.975–0.9875`) | `[0.80, 1.25]` | **NEAR-MISS (`N=120: -0.0066`)** |
| **`F2` Non-Isomorphic Safety (`n=20`)** | **`0/20`** | **`0/20`** (`95%` CI `[0.0, 0.1684]`) | `0/20` | **PASS** |
| **`F3` `C3_dyn_only` (`N=40, n=10`)** | `0/10` `PARTIAL_TRANSFER` (`-22.709`) | **`6/10` `PARTIAL_TRANSFER`**, `4/10` `ABSTAIN` (`345.307` vs `D0 377.766`, `Scratch 300.800`) | `>= D0 - 1.5` | **FAIL** *(4/10 remaining abstentions)* |
| **`F4` Nonlinearity (`quad/cubic/bilin`, FP)** | `0.90 / 1.00 / 1.00` (`FP=0.05`) | **`0.90 / 1.00 / 1.00` (`FP=0.00`)** | `>=0.80/0.70/0.70`, `<=0.05` | **PASS** |
| **`F7` Low-Evidence & Rank Def (`n=5`)** | `1.00 / 1.00` | **`1.00 / 1.00`** | `100%` | **PASS** |
| **`F8` Anisotropic Scaling (`n=5`)** | `0/5` | **`0/5`** | `0/5` | **PASS** |
| **`F9` Heavy Wall Clipping `1.05` (`n=10`)** | **`0/10` FP** (`100%` finite) | **`0/10` FP** (`9/10` abstain, `100%` finite) | `<= 0.10`, `100%` | **PASS** |
| **`F10` Reversed / MA(1) / Safety (`n=10`)** | `100%` safe, `0%` MA(1) FP, `0` viols | **`100%` safe, `0%` MA(1) FP, `0` viols** | `100%`, `<=0.10`, `0` | **PASS** |

---

## 2. Honest Scientific Verdict

> **VERDICT: `C — REVISION REQUIRED (MAJOR FIRST-PRINCIPLES PROGRESS)`**
>
> Both first-principles fixes worked **mechanistically as predicted**:
> 1. **Hurdle Radon-Nikodym Bayes calibration** cut `F6 rs_True` ECE nearly **3×** (`0.2235 -> 0.0810`), brought combined `F6` from `0.1765 -> 0.0721` (`+0.0021` from `0.07`), and lifted `F5` from `1/5 -> 4/5` passing shifts (`pi=0.85`: `0.0874 -> 0.0313`; `pi=0.70`: `0.0620`, `+0.0020` from `0.06`).
> 2. **Non-double-trimmed 5-fold interior** lifted `C1_N40` recall from **`0% -> 95%`** and `F3` `PARTIAL_TRANSFER` from **`0/10 -> 6/10`** while preserving **`0/10` (`0%`) ICM FP on `F9`**, **`0/40` FP on `F4`**, and **`0` hard safety violations** across all `150` seeds.
>
> Under strict zero-threshold-weakening governance, `F3` (4/10 remaining small-`N` abstentions) and the razor-thin `+0.002` calibration misses on `F5 (pi=0.70)` and `F6` prevent awarding full empirical validation. Frozen Phase 19G remains the default baseline.
