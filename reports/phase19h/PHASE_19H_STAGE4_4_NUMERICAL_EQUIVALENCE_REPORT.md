# Project Caspian — Phase 19H Stage 4.4 Full-Scale Numerical Equivalence Report
## Paired Original vs. Optimized Comparison Across All 7 Stage 4 Workloads (`31001–31060`)

**Document:** `reports/phase19h/PHASE_19H_STAGE4_4_NUMERICAL_EQUIVALENCE_REPORT.md`  
**Raw Validation Data:** [p19h_stage4_4_validation_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_4_validation_results.json)  
**Fresh Synthetic Seeds:** `31001–31060` (`0` historical/confirmatory overlaps; `0` Stage 4 confirmatory seeds touched)

---

## 1. Continuous Numerical Equivalence Across All 7 Arms

| Quantity Compared | Max Abs Diff | Max Rel Diff | RMS Diff | Status |
| :--- | :---: | :---: | :---: | :---: |
| **EM Responsibilities (`Arm 1` `Cluster_A`)** | `6.38e-16` | `2.29e-14` | `2.38e-16` | **PASS (machine $\epsilon$)** |
| **EM Log-Likelihood (`Arm 1` `Cluster_A`)** | `5.68e-13` | `1.03e-15` | `2.22e-13` | **PASS (machine $\epsilon$)** |
| **WLS Predicted Uncertainty `sigma_pos` (`Arm 1` `A` + `C_alt`)** | `1.27e-14` | `1.06e-13` | `2.39e-15` | **PASS (machine $\epsilon$)** |
| **Covariance Diagonal `sigma_joint` (`Arm 1` `A` + `C_alt`)** | `1.01e-14` | `2.17e-13` | `5.80e-16` | **PASS (machine $\epsilon$)** |
| **REML Variance Components (`tau2_src`, `f_stat`, `A` & `C_alt`)** | **`0.0`** | **`0.0`** | **`0.0`** | **PASS (exact)** |
| **Geometric `z`-Statistics (`Arm 2`, `240` alignments)** | **`0.0`** | **`0.0`** | **`0.0`** | **PASS (exact)** |
| **Calibration Probabilities (`Arm 3`, `PriorOddsPlatt`)** | **`0.0`** | **`0.0`** | **`0.0`** | **PASS (exact)** |
| **Mondrian Conformal `p`-Values (`Arm 3`)** | **`0.0`** | **`0.0`** | **`0.0`** | **PASS (exact)** |
| **Decision Utility & `CVaR_0.20` (`Arm 5`, `32` evals)** | **`0.0`** | **`0.0`** | **`0.0`** | **PASS (exact)** |

---

## 2. Discrete Decision, PSD & Cross-Run Repeatability Audit

| Critical Check | Observed Count / Value | Verdict |
| :--- | :---: | :---: |
| **PSD Mismatches (`Arms 1, 2, 6` vs Original)** | **`0`** (`100.0%` match) | **PASS** |
| **Geometric Classification & Compatibility Disagreements (`Arm 2`, `240` trials)** | **`0 / 240`** (`100.0%` agree) | **PASS** |
| **Utility Transfer-Decision Disagreements (`Arm 5`, `32` trials)** | **`0 / 32`** (`100.0%` agree) | **PASS** |
| **Stress-Test Disagreements (`Arm 6`, heavy clip + nonlinear misspec)** | **`0 / 4`** (`100.0%` agree) | **PASS** |
| **Hard Safety Decisions (`Arm 4`, `24` trials: `D2_fp_bnd`, `D2_harmful_acc`, `compat`)** | **`0 / 24` decision disagreements** (`100.0%` agree) | **PASS** |
| **Hard Safety Diagnostic Flag (`Arm 4`, `seed 31041 C7 N=40` `psd` bool)** | **`1` non-decision diagnostic flip (`True → False`)** | **INVESTIGATED (see Failure Analysis)** |
| **Cross-Run Repeatability (`Optimized Run 1` vs `Run 2`)** | **`0.0` max abs diff** (100% bitwise identical) | **PASS** |
