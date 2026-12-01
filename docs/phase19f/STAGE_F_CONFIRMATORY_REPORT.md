# Phase 19F Stage F (`CSP-P19F-E002`) — Independent Confirmatory Report

- **Locked Pre-Confirmatory Commit:** `7f23a46142f4a2472b23830870ac4f91ffabeed8` (`feature/application-prototype`)
- **Locked Confirmatory Results:** [logs/phase19f/p19f_stage_f_confirmatory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19f/p19f_stage_f_confirmatory_results.json) (`seeds 421–440`, $n = 20$, strictly disjoint from all prior seeds `1–410` & `9001–9975`)
- **Permanent Layer B Report:** [docs/CSP-P19F-E002.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/CSP-P19F-E002.docx) *(preserves `docs/CSP-P19F-E001.docx` untouched)*
- **Official Confirmatory Outcome:** **`4/6` Pre-Registered Hypotheses `MET`** (`P19F-F-H3, H4, H5, H6` `MET`; `P19F-F-H1, H2` `NOT MET`).

---

## 1. Pre-Registered Hypothesis Verdicts (`M6` Primary, $n = 20$)

| ID | Pre-Registered Criterion | Observed (`M6`) | Verdict |
| :--- | :--- | :--- | :---: |
| **`P19F-F-H1`** | Integrated `C1–C7b` `bnd_shift F1 >= 0.80`, `C7 FPR <= 0.05`, `C7 INSUFF >= 0.90`, `Macro-F1 >= 0.85` | `bnd_F1 = 0.6981`, `C7 FPR = 0.40` (`8/20`), `C7 INSUFF = 0.60` (`12/20`), `Macro-F1 = 0.8109` | **`NOT MET`** |
| **`P19F-F-H2`** | Isolated Stage C `F1 >= 0.85`, `FPR <= 0.15`, `C01_dyn_only FPR <= 0.15` | `F1 = 0.8833` (MET), `FPR = 0.175` (missed by `0.025`), `C01 FPR = 0.250` (`5/20`) | **`NOT MET`** |
| **`P19F-F-H3`** | Isolated Stage B `B1+B2 F1 >= 0.85`, `B3 zero-contact INSUFF >= 0.90` | **`F1 = 0.9877`** (`TP=40, FP=1, FN=0, TN=39`), **`B3 INSUFF = 1.000` (`40/40`)** | **`MET`** |
| **`P19F-F-H4`** | Stage C `Brier <= 0.12`, `5-bin ECE <= 0.12`, `Mean Latency <= 20.0` steps | **`Brier = 0.0829`**, **`ECE = 0.1182`**, **`Latency = 16.55` steps** | **`MET`** |
| **`P19F-F-H5`** | Gain vs scratch `>= +20.0` (`Holm p < 0.01`), delta vs `M0/M5 >= -1.0`, `C7 neg transfer == 0.0%` | **`+23.17` vs scratch (`95% CI [+16.62, +30.33]`, $d = +1.465$, Holm $p = 0.00040$)**, `+0.0069` vs `M0`, `0.0000` vs `M5`, **`0/20` (`0.0%`) C7 neg transfer** | **`MET`** |
| **`P19F-F-H6`** | `M6 diag <= 5.0 ms`, `adapt <= 2000 ms`, `infer <= 15 ms/step`, `det_diff == 0.0`, `AST == 0` | **`2.77 ms`**, **`1401.28 ms`**, **`7.95 ms/step`**, **`0.0`**, **`0` violations** | **`MET`** |

---

## 2. Stage F2 Mechanism Comparison — Isolated & Downstream Integration ($n = 20$)

### 2A. Isolated Stage B Observability (`120` Trials)
| Mechanism | TP / FP / FN / TN | F1 | FPR | Brier | 5-bin ECE | `B3` Zero-Contact `INSUFFICIENT_EVIDENCE` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M2`** | `40 / 2 / 0 / 38` | `0.9756` | `0.050` | `0.0207` | `0.0572` | `40/40 (100.0%)` |
| **`M4`** | `40 / 1 / 0 / 39` | **`0.9877`** | **`0.025`** | **`0.0088`** | **`0.0563`** | `40/40 (100.0%)` |
| **`M5`** | `40 / 1 / 0 / 39` | **`0.9877`** | **`0.025`** | `0.0145` | `0.0630` | `40/40 (100.0%)` |
| **`M6`** *(primary)* | **`40 / 1 / 0 / 39`** | **`0.9877`** | **`0.025`** | `0.0145` | `0.0630` | **`40/40 (100.0%)`** |
| **`M6_m2`** *(ablation)* | `40 / 2 / 0 / 38` | `0.9756` | `0.050` | `0.0207` | `0.0572` | `40/40 (100.0%)` |

### 2B. Isolated Stage C 2×2 Separation + Non-Isomorphic (`120` Trials)
| Mechanism | TP / FP / FN / TN *(2×2)* | F1 | FPR | `C01_dyn_only` FPs | `C_non_iso` FPs | `C_non_iso` `INSUFF` | Brier | 5-bin ECE | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M2`** | `60 / 8 / 0 / 32` | **`0.9375`** | `0.200` | `6/20 (0.300)` | `17/20 (0.85)` | `0/20 (0.0%)` | `0.0707` | `0.0964` | **`12.22`** |
| **`M4`** | `57 / 7 / 3 / 33` | `0.9194` | `0.175` | `5/20 (0.250)` | `17/20 (0.85)` | `0/20 (0.0%)` | `0.0804` | **`0.0669`** | `14.05` |
| **`M5`** | `58 / 7 / 2 / 33` | `0.9280` | `0.175` | `5/20 (0.250)` | `17/20 (0.85)` | `0/20 (0.0%)` | **`0.0705`** | `0.0928` | `13.63` |
| **`M6`** *(primary)* | `53 / 7 / 7 / 33` | `0.8833` | `0.175` | `5/20 (0.250)` | **`4/20 (0.20)`** | **`15/20 (75.0%)`** | `0.0829` | `0.1182` | `16.55` |
| **`M6_m2`** *(ablation)* | `54 / 8 / 6 / 32` | `0.8852` | `0.200` | `6/20 (0.300)` | **`4/20 (0.20)`** | **`15/20 (75.0%)`** | `0.0856` | `0.1172` | `15.25` |

### 2C. Downstream 8-Condition Integration (`C1–C7b`, `160` Trials per Mechanism)
| Mechanism | `bnd_F1` (All) | `bnd_F1` (`C1–C6`) | Macro-F1 | Prec / Rec | `C3` FPs | `C5 / C6` Rec | `C7` FPs | `C7` `INSUFF` | `C7` NegTr | Mean Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0`** *(19E legacy)* | `0.4839` | `0.4839` | `0.7573` | `0.682 / 0.375` | `2/20` | `0.40 / 0.35` | `0/20` | `20/20` | `0/20` | `270.05` |
| **`M2`** *(ungated)* | `0.6094` | `0.7222` | `0.7887` | `0.443 / 0.975` | `3/20` | `1.00 / 0.95` | `20/20` | `0/20` | `0/20` | `270.06` |
| **`M4`** *(ungated)* | `0.6726` | `0.8172` | `0.8045` | `0.521 / 0.950` | `2/20` | `1.00 / 0.90` | `20/20` | `0/20` | `0/20` | `270.06` |
| **`M5`** *(ungated)* | `0.6726` | `0.8172` | `0.8045` | `0.521 / 0.950` | `2/20` | `1.00 / 0.90` | `20/20` | `0/20` | `0/20` | `270.06` |
| **`M6`** *(primary)* | **`0.6981`** | `0.7551` | **`0.8109`** | **`0.561 / 0.925`** | `2/20` | `1.00 / 0.85` | **`8/20`** | **`12/20`** | **`0/20`** | **`270.06`** |
| **`M6_m2`** *(ablation)* | `0.6496` | `0.6972` | `0.7987` | `0.494 / 0.950` | `3/20` | `1.00 / 0.90` | `8/20` | `12/20` | `0/20` | `270.06` |

*(Reference: `always_scratch` mean score = `246.89` across `C1–C7b`.)*

---

## 3. Paired Statistical Tests (`M6`, Holm-Bonferroni Corrected)

| Comparison | Mean $\Delta$ | 95% Bootstrap CI | Cohen's $d_z$ | Permutation $p$ | Holm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`M6` vs `always_scratch`** | **`+23.1687`** | **`[+16.6217, +30.3329]`** | **`+1.465`** | **`0.00010`** | **`0.00040`** |
| **`M6` vs `M0` (Phase 19E)** | `+0.0069` | `[-0.0228, +0.0351]` | `+0.102` | `0.68063` | `1.00000` |
| **`M6` vs `M5` (ungated)** | `0.0000` | `[0.0000, 0.0000]` | `0.000` | `1.00000` | `1.00000` |
| **`M6` vs `M6_m2` (ablation)** | `0.0000` | `[0.0000, 0.0000]` | `0.000` | `1.00000` | `1.00000` |

See [STAGE_F_FORENSIC_RECORD.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19f/STAGE_F_FORENSIC_RECORD.md) for the complete legitimacy audit and first-principles root-cause analysis of `P19F-F-H1` and `P19F-F-H2`.
