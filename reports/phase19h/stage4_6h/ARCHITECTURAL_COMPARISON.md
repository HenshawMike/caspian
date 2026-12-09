# Project Caspian — Phase 19H Stage 4.6H
## Fair Head-to-Head Architectural Comparison (`D0_19g`, `MinUCD-C`, `MinUCD-D`, Scratch)

All architectures were evaluated on **identical environment realizations, data budgets, evaluation episodes, and fresh seeds (`41001–41150`)**.

---

## 1. Head-to-Head Summary Matrix

| Dimension / Scenario | Frozen Phase 19G (`D0_19g`) | `Caspian-MinUCD-C` | `Caspian-MinUCD-D` | Scratch Baseline | Winner / Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`F2` Non-Isomorphic Safety (`n=20`)** | — | **`0/20`** (`[0.0, 0.1684]`) | **`0/20`** (`[0.0, 0.1684]`) | `0/20` | **Tie (`0/20` hard safety)** |
| **`F3` `C3_dyn_only` Utility (`N=40, n=10`)** | **`373.768`** (`CVaR=360.466`) | **`373.107`** (`delta=-0.661`) | **`351.059`** (`delta=-22.709`, `CVaR=289.048`) | `351.059` | **`D0_19g` & `MinUCD-C` win; `MinUCD-D` collapses to Scratch!** |
| **`F1` Compatible Recall (`C1/C2 N=40`)** | — | **`90% / 95%`** | **`0% / 0%`** (`100%` ICM abstain) | `0%` | **`MinUCD-C` wins decisively at `N=40`** |
| **`F1` Compatible Recall (`C1/C2 N=80`)** | — | **`100% / 90%`** | `90% / 35%` | `0%` | **`MinUCD-C` wins on `C2_N80`** |
| **`F4` Nonlinearity (`quad/cubic/bilin`, `N=80`)** | `~14%` (Stage 4) | **`100% / 100% / 100%`** (`FP=5%`) | `90% / 100% / 100%` (`FP=5%`) | N/A | **Both strong (`MinUCD-C` slightly higher on `quad`)** |
| **`F9` Heavy Wall Clip `1.05` (`N=80, n=10`)** | N/A | **`5/10` (`50%`) ICM FP** | **`0/10` (`0%`) ICM FP** (`10/10` abstain) | N/A | **`MinUCD-D` wins decisively (`50% -> 0%` FP!)** |
| **`F6` Calibration (`80% rs_True`)** | N/A | `0.1234` (Stage 4.6E) | `0.1765` (`rs_False=0.0154`, `rs_True=0.2235`) | N/A | **Neither passes `<= 0.07` on `rs_True`** |
| **Section 5 Hard Safety Invariants (All 150 seeds)** | N/A | Not fail-closed on `cal=None`/NaN | **`0` violations** (`100%` fail-closed) | N/A | **`MinUCD-D` strictly stronger on fail-closed invariants** |

---

## 2. Strategic Synthesis
`MinUCD-D` is **strictly safer** than `MinUCD-C` (eliminating `F9`'s `50%` ICM false-positive rate down to `0%`, enforcing `0` hard safety violations across all `150` seeds, and achieving `0%` MA(1)/het/meas FP), **but** pays an **unacceptable utility/recall collapse at `N=40`** (`F3: -22.709` vs `D0_19g`, `F1 N=40: 0%` recall) and **fails `F5`/`F6` calibration** due to the non-monotonic `z=0` point mass in `rs_True`. Neither `MinUCD-C` nor `MinUCD-D` is ready for default promotion.
