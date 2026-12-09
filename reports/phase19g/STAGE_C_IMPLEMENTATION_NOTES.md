# Phase 19G — Stage C Implementation Notes & Dev Evaluation Report

- **Branch:** `feature/phase-19g-foundational-consolidation`
- **Previous Commit (Stage B):** `19fae1f8a805e4afc005e9e836f6c6b5506618e5`
- **Dev Benchmark Artifact:** [logs/phase19g/p19g_stage_c_dev_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19g/p19g_stage_c_dev_results.json) (`dev seeds 8851–8860`, $n = 10$, strictly disjoint from historical `421–440` and locked Stage D confirmatory `451–470`)
- **Pre-Registered Stage D Registry:** [docs/phase19g/EXPERIMENT_REGISTRY.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19g/EXPERIMENT_REGISTRY.md)

---

## 1. Resolution of Stage B Uncertainties

1. **Joint Alignment Covariance $\mathcal{I}([c, \omega])$:**
   - Empirical check on `Cluster_A` ($N = 40$) revealed **`max |corr(c, omega)| = 0.3707`**, inflating offset stds by **`5%–10%`** (`[1.080, 1.050, 1.089, 1.097]`) and rotation stds by **`7%–20%`** (`[1.185, 1.101, 1.085, 1.070, 1.194, 1.199]`) vs block-diagonal.
   - Implemented the full $(K+d) \times (K+d)$ joint Fisher inverse (`sigma_joint`) in `models/probabilistic_diagnostics.py` (Schur-complement monotonicity verified in `test_10`).
2. **PCA Subspace Uncertainty (Davis–Kahan):**
   - Verified empirically on `CLUSTER_B_MIGRATED`: because `ops_env.py` uses noiseless orthogonal projection ($X_t = S_t M + b$, $\sigma_{\text{obs}, \perp} = 0$), 40-step PCA recovers the exact 4D subspace to **`1.25e-15`** (`1.44e-15` at $N=80$, `1.51e-15` at $N=120$).
   - Implemented `estimate_pca_subspace_variance(X_obs, K)` using trailing eigenvalues $\lambda_{K+1..D}$: returns `0.0` on noiseless sensors and strictly positive, $1/N$-decreasing variance when orthogonal sensor noise is present (verified in `test_11`).
3. **Formal 3-Class Latent-Variable Mixture Generalized EM Engine:**
   - Latent variable $z_i \in \{\text{int}, \text{bnd}, \text{mut}\}$ with scale-invariant Mahalanobis class densities:
     - Interior: $\mathcal{N}(r_i \mid 0, \Sigma_{\text{eff}, i})$
     - Boundary: anisotropic $\mathcal{N}(r_i \mid 0, \Sigma_{\text{bnd}, i})$ inflating variance along dominant outward-directed extreme face $k^*$ (penalized by $e^{-4}$ in the interior so mutated transitions map to `mut`, not `bnd`)
     - Mutated: isotropic $\mathcal{N}(r_i \mid 0, \kappa_{\text{mut}} \Sigma_{\text{eff}, i})$ ($\kappa_{\text{mut}} = 25.0$)
   - **E-step:** Exact log-space Bayes responsibilities $r_i \in \Delta^2$ ($\sum_j r_{i,j} = 1$, verified in `test_12`).
   - **M-step:** Damped joint Gauss–Newton on $(c, \omega) \in \mathbb{R}^K \times \mathfrak{so}(K)$ weighted by $w_i = r_{i, \text{int}}$ with `scipy.linalg.expm` retraction and backtracking line search guaranteeing non-decreasing weighted interior log-likelihood $Q_{\text{int}}(\theta \mid \theta^{(t)})$ (monotonic convergence and initialization invariance verified in `test_13`).
   - **Instability Detection:** Explicitly tracks `converged` (only when $\Delta Q < 10^{-3}, \Delta c < 10^{-3}, \Delta r < 10^{-2}, |\Delta \mathcal{L}| < 10^{-2}$), `oscillating`, `diverging`, `degenerate_responsibilities` ($\sum r_{i,\text{int}} < K + 2$), and `singular_update`.

---

## 2. Stage C Dev Benchmark Results (`seeds 8851–8860`, $n = 10$, `80` Trials per Config)

### 2A. A/B/C/D Ablation Overall
| Config | TP / FP / FN / TN | Precision | Recall | F1 | Coverage | Abstention | Selective Risk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A_baseline_19ff`** *(Phase 19F-F M6)* | `16 / 10 / 4 / 50` | `0.6154` | **`0.8000`** | `0.6957` | `0.863` | `0.138` | `0.2029` |
| **`B_uncertainty_only`** *(Stage B)* | `11 / 0 / 9 / 60` | **`1.0000`** | `0.5500` | `0.7097` | `0.700` | `0.300` | **`0.0893`** |
| **`C_iterative_only`** *(Stage C, no align unc)* | `15 / 5 / 5 / 55` | `0.7500` | `0.7500` | **`0.7500`** | `0.713` | `0.287` | `0.1228` |
| **`D_combined`** *(Stage B + Stage C)* | `12 / 0 / 8 / 60` | **`1.0000`** | `0.6000` | **`0.7500`** | `0.700` | `0.300` | **`0.0893`** |

### 2B. Per-Condition Breakdown (`FPR` on negative worlds, `Recall` on `C5`/`C6`, `ins` = `INSUFFICIENT_EVIDENCE` out of 10)
| Condition | True `bnd` | **A** (19F-F) | **B** (Unc Only) | **C** (Iter Only) | **D** (Combined) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`C1_unchanged`** | `False` | `FPR=0.10 (ins=0)` | **`FPR=0.00 (ins=0)`** | **`FPR=0.00 (ins=0)`** | **`FPR=0.00 (ins=0)`** |
| **`C2_repr_only`** | `False` | `FPR=0.10 (ins=0)` | **`FPR=0.00 (ins=0)`** | `FPR=0.50 (ins=0)` | **`FPR=0.00 (ins=1)`** |
| **`C3_dyn_only` (`C01`)** | `False` | `FPR=0.00 (ins=0)` | **`FPR=0.00 (ins=0)`** | **`FPR=0.00 (ins=0)`** | **`FPR=0.00 (ins=0)`** |
| **`C4_rew_only`** | `False` | `FPR=0.10 (ins=0)` | **`FPR=0.00 (ins=0)`** | **`FPR=0.00 (ins=0)`** | **`FPR=0.00 (ins=0)`** |
| **`C5_bnd_only`** | `True` | `R=1.00 (ins=0)` | `R=0.90 (ins=1)` | `R=0.90 (ins=1)` | `R=0.90 (ins=1)` |
| **`C6_combined`** | `True` | `R=0.60 (ins=0)` | `R=0.20 (ins=3)` | `R=0.60 (ins=2)` | `R=0.30 (ins=2)` |
| **`C7_non_isomorphic`** | `False` | `FPR=0.30 (ins=6)` | **`FPR=0.00 (ins=10)`** | **`FPR=0.00 (ins=10)`** | **`FPR=0.00 (ins=10)`** |
| **`C7b_reconstruct`** | `False` | `FPR=0.40 (ins=5)` | **`FPR=0.00 (ins=10)`** | **`FPR=0.00 (ins=10)`** | **`FPR=0.00 (ins=10)`** |

### 2C. Iteration Count Sweep on Config D (`6` Conditions × `10` Seeds = `60` Trials)
| Config | Mean Iters | Converged | Oscillating | Diverging | Degenerate (`C7/C7b`) | Singular | `C2` FPR | `C3` FPR | `C5` Rec | `C6` Rec | `C7 / C7b` FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`iter_1`** | `1.00` | `0.000` | `0.000` | **`0.000`** | `0.317` | `0.000` | `0.00` | `0.00` | `0.90` | `0.30` | `0.00 / 0.00` |
| **`iter_2`** | `1.68` | `0.000` | `0.000` | **`0.000`** | `0.317` | `0.000` | `0.00` | `0.00` | `0.90` | `0.30` | `0.00 / 0.00` |
| **`iter_3`** | `2.37` | `0.000` | `0.000` | `0.067` | `0.317` | `0.000` | `0.00` | `0.00` | `0.90` | `0.30` | `0.00 / 0.00` |
| **`iter_5`** | `3.58` | `0.333` | `0.000` | `0.083` | `0.317` | `0.000` | `0.00` | `0.00` | `0.90` | `0.20` | `0.00 / 0.00` |
| **`conv_10`** | `4.08` | `0.550` | `0.000` | `0.083` | `0.317` | `0.000` | `0.00` | `0.00` | `0.90` | `0.10` | `0.00 / 0.00` |

---

## 3. Honest Regressions, Calibration Limitations & Remaining Mathematical Issues

1. **What Improved Decisively (`B` and `D` vs `A` and `C`):**
   - **Zero false positives (`0/60 = 0.0%`)** across `C1, C2, C3, C4, C7, C7b` for both `B` and `D`, cutting selective risk `2.27×` (`0.2029 -> 0.0893`) and achieving **`10/10` (`100%`)** rejection on both `C7` and `C7b`.
   - **Ablation proof:** `Config C` (iterative EM *without* alignment uncertainty propagation) suffered `50%` FPR on `C2_repr_only`, proving that alignment uncertainty propagation (Stage B) is strictly necessary to prevent offset-induced false boundary alarms.
2. **Honest Regression #1 (`C6_combined` Recall Drop at $N = 40$):**
   - `C6_combined` recall dropped from `0.60` (`A`/`C`) to `0.20` (`B`) and `0.30` (`D`). Because `compare_constraints_probabilistic` tests one-sided shifts (`lo_e - l_src`, `u_src - hi_e`) separately, each pays the full offset uncertainty $\sigma_{\hat{c}} \approx 0.20$, making a `0.45` tightening fall below $z_{\text{crit}} = 3.2$ at $N = 40$. Adding a **translation-invariant two-sided box-span test** $(u_{\text{src}} - l_{\text{src}}) - (\text{hi}_e - \text{lo}_e)$ (where $\delta c$ cancels identically!) is the clean mathematical remedy if authorized before Stage D.
3. **Honest Instability #2 (`diverging_loglik` at `iter >= 3` on `4–5/60` trials):**
   - `iter_1` and `iter_2` had **`0.0%` divergence and `0.0%` oscillation**, whereas `iter_3/5/conv_10` flagged `diverging_loglik` on `6.7%–8.3%` of trials because `C_eff = Sigma_pred + Sigma_align_dyn(w^{(t)})` changes `log|C_eff|` in the E-step when interior weights $w^{(t)}$ change, breaking exact EM monotonicity of `obs_ll`. Fixing `C_eff` covariance during the E-step (or holding `Sigma_align_dyn` fixed per outer step) would guarantee strict monotonicity.
4. **Calibration Limitation:**
   - Nominal $\chi^2_K$ survival $p$-values are not yet empirically calibrated posteriors; full Brier / ECE / reliability calibration will be measured on independent confirmatory seeds in Stage D.
