# Project Caspian — Phase 19H Stage 4 Mathematical Verification
## Independent Recomputation of Every Primary Test Statistic, Bound & Multiplicity Correction

**Document:** `reports/phase19h/PHASE_19H_STAGE4_MATHEMATICAL_VERIFICATION.md`  
**Raw Input:** `logs/phase19h/p19h_stage4_confirmatory_results.json` (`SHA-256: 4006c5ba3f5a9c0b8dd5136043105b0a44da84ae6b1504bcb7fba864899ff605`)  
**Independent Scorer Output:** [PHASE_19H_STAGE4_FINAL_VERDICT.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/PHASE_19H_STAGE4_FINAL_VERDICT.json)

---

## 1. Holm-Bonferroni Primary Family Verification (`m = 5`, $\alpha_{\text{FWER}} = 0.05$, `[VERIFIED-MATH]`)

Sorted primary raw $p$-values and exact step-down multipliers $(m - \text{rank} + 1)$:

| Rank | Hypothesis | Raw $p$-Value | Multiplier | Unclipped $(m-r+1)p$ | Step-Down Holm-5 Adjusted $p$ | Significance ($\alpha = 0.05$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `S4-H4` | `0.000000` | `5` | `0.000000` | **`0.000000`** | Significant |
| 2 | `S4-H2` | `1.192093e-07` | `4` | `4.768372e-07` | **`0.000000`** (`4.77e-7`) | Significant |
| 3 | `S4-H5` | `0.000200` | `3` | `0.000600` | **`0.000600`** | Significant (vs scratch) |
| 4 | `S4-H1` | `0.020198` | `2` | `0.040396` | **`0.040396`** | Significant |
| 5 | `S4-H3` | `0.029994` | `1` | `0.029994` | **`0.040396`** *(monotonicity floor)* | Significant (ECE diff) |

Exact match (`0` rounding discrepancy) between runner output and independent SciPy recomputation.

---

## 2. Exact Binomial, McNemar & Clopper-Pearson Verification (`[VERIFIED-MATH]`)

1. **`S4-H2` Exact One-Sided Paired McNemar ($N = 120$, `400` `C1–C4` trials):**
   - Discordant pairs: $n_{10} = 23$ (`19g` FP, `D2_sand` correct), $n_{01} = 0$ (`D2_sand` FP, `19g` correct).
   - Exact one-sided $p = 2^{-23} = \frac{1}{8,388,608} = \mathbf{1.1920928955 \times 10^{-7}}$.
2. **`S4-H4` Exact Bonferroni-3 (`98.333%`, $\alpha = 0.05/3 = 0.016667$) Clopper-Pearson Upper Bounds:**
   - $k = 0 / 150$: $\text{Beta}^{-1}(1 - 0.016667;\, 1, 150) = \mathbf{0.02693}$ (`< 0.05`).
   - $k = 1 / 150$ (`C7` at $N=120$): $\text{Beta}^{-1}(1 - 0.016667;\, 2, 149) = \mathbf{0.03964}$ (`< 0.05`).
   - $k = 1 / 300$ (`C7 + C7b` aggregate at $N=120$): $\text{Beta}^{-1}(1 - 0.016667;\, 2, 299) = \mathbf{0.01999}$ (`< 0.02`).
   - $k = 1 / 450$ (all 3 arms combined at $N=120$): $\text{Beta}^{-1}(1 - 0.016667;\, 2, 449) = \mathbf{0.01336}$ (i.e., residual boundary FP risk bounded below `1.34%` at `98.33%` confidence; zero harmful transfer `0/450` has `98.33%` upper bound `0.00906`).
3. **Zero-Failure Discipline:** Neither `0/150` nor `0/450` is ever interpreted as zero underlying risk; exact Clopper-Pearson upper bounds are reported everywhere.
