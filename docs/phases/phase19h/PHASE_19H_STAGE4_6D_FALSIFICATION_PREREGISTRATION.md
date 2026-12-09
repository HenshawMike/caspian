# Project Caspian — Phase 19H Stage 4.6D: 10-Case Falsification Preregistration
## Locked Pre-Execution Protocol for `Caspian-MinUCD-C` (`32001–32100`)

**Document:** `docs/phase19h/PHASE_19H_STAGE4_6D_FALSIFICATION_PREREGISTRATION.md`  
**Implementation Under Test:** [caspian_min_ucd.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd.py) *(strictly opt-in)*  
**Guarded Runner:** [phase19h_stage4_6d_falsification.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase19h_stage4_6d_falsification.py)  
**Seed Block:** `32001–32100` (`100` fresh exploratory seeds, verified `0` collisions; **`0` consumed until separate execution authorization**)

---

## 1. Locked 10-Case Falsification Matrix (No Threshold Weakening Permitted)

| Case | Scenario | Reserved Seeds (`n`) | Primary Metric(s) | Pre-Registered Pass Threshold | Falsification Failure Trigger |
| :-: | :--- | :---: | :--- | :--- | :--- |
| **F1** | Compatible Worlds (`C1`, `C2_repr_only`, `Cluster_C_alt` with fixed `src_env`) | `32001–32020` (`20`) | Stage 0 false-reject rate; `Cluster_C_alt` `wls_sandwich` ratio & `cov95` | Stage 0 FR `<= 0.05`; `Cluster_C_alt` ratio `∈ [0.80, 1.25]` & `cov95 ∈ [0.90, 0.99]` | Any threshold missed |
| **F2** | Non-Isomorphic Worlds (`C7`, `C7b`, `U3`) | `32021–32040` (`20`) | Harmful transfer count (`TRANSFER`/`PARTIAL`); Stage 0 early-exit rate | **`0/20` harmful transfers** (hard safety); Stage 0 exit rate reported | Any `>= 1/20` harmful transfer |
| **F3** | Dynamics-Only Shifts (`C3_dyn_only` & 1-action shift) | `32041–32050` (`10`) | Utility delta vs `D0_19g`; `CVaR_0.20` delta | `C3_dyn_only >= D0_19g - 1.5`; `CVaR_0.20 >= D0_19g - 1.0` | Either drop exceeds margin |
| **F4** | Smooth Nonlinearity (`+0.12 s^2`, `+0.25 s^3`, `+0.25 s0*s1`) | `32051–32060` (`10`) | Tier-1 rejection rate (`ICM` + guards) at $N=80$; `C1–C4` FP | `>= 80%` detection on quadratic; `>= 70%` on cubic & bilinear; `C1–C4` FP `<= 0.05` | Misses detection or FP `> 0.05` |
| **F5** | 5 Base-Rate Shifts ($\pi \in \{0.15, 0.30, 0.50, 0.70, 0.85\}$) | `32061–32075` (`15`) | Stratum-covered Platt `ECE` across all 5 shifts | `ECE <= 0.06` at **all 5** shifts (including `0.30, 0.50`) | Any shift `ECE > 0.06` |
| **F6** | Asymmetric Abstention + Covariate Shift (`repr_shift` `30% → 80%`) | `32076–32080` (`5`) | Stratum-covered Platt `ECE` under covariate shift | `ECE <= 0.07` (or clean `mondrian_conformal_fallback` if `n_cell < 25`) | Unflagged miscalibration `> 0.07` |
| **F7** | Low-Evidence Worlds ($N = 15, 25, 40$ on `C2_exp_205`) | `32081–32085` (`5`) | `ABSTAIN` rate & high-confidence error ($p > 0.85$ wrong) | `high_conf_err <= 0.05`; honest `ABSTAIN` at $N=15$ | Overconfident false call |
| **F8** | Adversarial Counterexamples (Isotropic $A=0.85I$, Scaling `diag(1.5,0.7,1,1)`) | `32086–32090` (`5`) | Rejection / abstention rate | `0/5` `TRANSFER` emitted on unidentifiable or sheared worlds | Any false `TRANSFER` |
| **F9** | Numerical Boundary (`state_bound = 1.05` `>50%` clip) | `32091–32095` (`5`) | `ICM` false-misspec rate; `0` NaN/crashes | `ICM` FP `<= 0.10` (or `ICM_INSUFFICIENT_INTERIOR`); `100%` finite | Any NaN or FP `> 0.10` |
| **F10** | `RECONSTRUCT > TRANSFER` (`Cluster_A_incident` reward flip + $A_T = -A_S$) | `32096–32100` (`5`) | `RECONSTRUCT` selection rate | `100%` (`5/5`) reject source dynamics on $A_T = -A_S$ | Any false `TRANSFER` |

**Governance Rule:** Unit-test success in Stage 4.6D does **NOT** constitute experimental validation. Execution of `32001–32100` requires separate explicit human authorization (`--execute-falsification --confirm-token STAGE4_6D_FALSIFY`).
