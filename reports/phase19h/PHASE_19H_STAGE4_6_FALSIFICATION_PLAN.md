# Project Caspian — Phase 19H Stage 4.6: Falsification Plan Before Implementation
## 10 Targeted Synthetic Experiments Attempting to Disprove `Caspian-UCD` (`32001–32100`)

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6_FALSIFICATION_PLAN.md`  
**Fresh Exploratory Seed Block:** `32001–32100` (`100` seeds, verified **`0` collisions** across entire repository; **`0` seeds consumed in Stage 4.6**).  
**Rule:** Every experiment below is designed to **disprove** a specific assumption of `Caspian-UCD` BEFORE any production implementation or confirmatory run. No existing Stage 4 acceptance criteria are weakened.

---

## The 10 Pre-Implementation Falsification Experiments

| # | Falsification Scenario | Fresh Seeds | Target Hypothesis Under Attack | Concrete Falsification Failure Condition (Disproves Design!) |
| :-: | :--- | :---: | :--- | :--- |
| **1** | **Known Compatible Environments (`C1_unchanged`, `C2_repr_only`, `Cluster_C_alt`)** | `32001–32020` (`20`) | Stage 0 pre-EM screen ($T_{\text{inv}}$) & `wls_sandwich` generalization (`S4-S1`). | **FALSIFIED IF:** Stage 0 falsely rejects `> 5%` of `C2_repr_only` or `Cluster_C_alt`, OR `wls_sandwich` fails `[0.80, 1.25]` / `cov95 ∈ [0.90, 0.99]` on `Cluster_C_alt` (with fixed `src_env`). |
| **2** | **Known Non-Isomorphic Environments (`C7`, `C7b`, `U3`)** | `32021–32040` (`20`) | Stage 0 pre-EM rejection & Tier-1 Hard Safety (`S4-H4`). | **FALSIFIED IF:** Any `> 0/20` harmful transfer OR Stage 0 fails to screen `>= 70%` of `C7/C7b/U3` prior to EM. |
| **3** | **Dynamics-Only Shifts (`C3_dyn_only` & Partial 1-Action Mutation)** | `32041–32050` (`10`) | `PARTIAL_TRANSFER(M)` vs `RECONSTRUCT` (`S4-H5`). | **FALSIFIED IF:** `C3_dyn_only` drops `> 1.5` pts vs `D0_19g` OR `CVaR_0.20` drops `> 1.0` pt vs `D0_19g`. |
| **4** | **Smooth Nonlinear Misspecification (Quadratic `+0.12 s^2`, Cubic `+0.08 s^3`, Bilinear `+0.10 s0*s1`)** | `32051–32060` (`10`) | Omnibus Wild-Bootstrap Bierens ICM ($T_{\text{ICM}}$) vs `F_quad` (`S4-S4`). | **FALSIFIED IF:** $T_{\text{ICM}}$ detects `< 80%` on quadratic OR `< 70%` on cubic/bilinear drift at $N=80$, OR causes `> 5%` FP on `C1–C4`. |
| **5** | **Intermediate & Extreme Prevalence Shifts ($\pi \in \{0.15, 0.30, 0.50, 0.70, 0.85\}$)** | `32061–32075` (`15`) | Stratum-Conditional Covered-Prior Platt (`S4-H3`). | **FALSIFIED IF:** `ECE > 0.06` at **any** of the 5 shifts (`pi=0.30, 0.50` included!) OR extreme shifts degrade relative to Stage 4 (`0.0235`, `0.0344`). |
| **6** | **Asymmetric Abstention + Covariate Shift (Changing $N$ & `repr_shift` Mix)** | `32076–32080` (`5`) | Stratum-conditioned $(q_0, q_1)$ invariance under covariate shift. | **FALSIFIED IF:** Stratum-conditional covered-prior ECE exceeds `0.07` when `repr_shift` fraction shifts from `30%` (fit) to `80%` (test). |
| **7** | **Low-Evidence Environments ($N = 15, 25, 40$ on `C2_exp_205`)** | `32081–32085` (`5`) | Honest `ABSTAIN` calibration & SNR identifiability floor. | **FALSIFIED IF:** `Caspian-UCD` makes overconfident false calls (`high_conf_err > 0.05`) instead of emitting `ABSTAIN` at $N=15, 25$. |
| **8** | **Adversarial Failure Cases (Isotropic $A = 0.85 I$ Rotation Ambiguity + Anisotropic Scaling `diag(1.5, 0.7, 1.0, 1.0)`)** | `32086–32090` (`5`) | Identifiability counterexamples (Counterexample 1 & Hidden Assumption A3). | **FALSIFIED IF:** Engine emits `TRANSFER` instead of `ABSTAIN`/`RECONSTRUCT` when rotation is unidentifiable or scaling breaks $O(K)$. |
| **9** | **Numerical Boundary Cases (Heavy Wall Clipping `state_bound = 1.05` `>50%` hits & Near-Singular `cond = 5e7`)** | `32091–32095` (`5`) | Louis missing-info stability, `T_ICM` wall-clip FP control, & PSD invariance. | **FALSIFIED IF:** `T_ICM` triggers `> 10%` false misspecification on `state_bound = 1.05`, OR any NaN/unhandled singular crash occurs. |
| **10** | **Cases Where `RECONSTRUCT` Must Beat `TRANSFER` (Global Dynamics Inversion & Reward Flip `Cluster_A_incident`)** | `32096–32100` (`5`) | Tier-2 CVaR-constrained decision preference for `RECONSTRUCT`. | **FALSIFIED IF:** `Caspian-UCD` transfers source dynamics/rewards when `RECONSTRUCT` achieves `> 10` pts higher utility. |

**Estimated Total Compute Cost for All 10 Falsification Experiments:** **`~8–12 minutes`** on 4 cores (using Stage 4.4 fast kernels + BLAS pinning). **Zero confirmatory seeds consumed.**
