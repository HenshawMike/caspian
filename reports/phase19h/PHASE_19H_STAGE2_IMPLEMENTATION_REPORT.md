# Phase 19H Stage 2 — Implementation Report

**Status:** `EXPLORATORY ONLY — NOT CONFIRMATORY EVIDENCE`  
**Branch:** `feature/phase-19h-uncertainty-adequacy`  
**Base Stage D Commit (Unchanged):** `2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee`  
**Frozen Phase 19G Model Base (Unchanged):** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6`  
**Stage D Raw JSON SHA-256 (Verified Intact):** `091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4`

---

## 1. Governance & Preservation Compliance

All Phase 19H Stage 2 functionality was implemented strictly as **opt-in candidate modules** in new files. Zero tracked files from Phase 19–19G were modified:

- `models/probabilistic_diagnostics.py` — **UNMODIFIED** (frozen at `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6`)
- `models/world_model.py` — **UNMODIFIED**
- `models/transfer_decision.py` — **UNMODIFIED**
- `logs/phase19g/p19g_stage_d_confirmatory_results.json` — **UNMODIFIED** (`091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4`)
- Confirmatory seeds (`501–530`, `1101–1150`, `1201–1260`, `1401–1950`) and spent Phase 19G seeds (`451–470`): **`0` touched**.

### Artifact SHA-256 Inventory

| Artifact | Path | SHA-256 |
|---|---|---|
| Opt-in Candidate Module | [uncertainty_adequacy.py](file:///home/henshawmike/Projects/Project_Caspian/models/uncertainty_adequacy.py) | `eae8cd88b4770effba7a78f933b8d794613b608d9ff249db0561847de5c48931` |
| Unit & Mathematical Verification Suite | [test_phase19h.py](file:///home/henshawmike/Projects/Project_Caspian/tests/test_phase19h.py) | `3c56549610614e302b347b61f2fc8b4c877c8c9d4afda3321f1ff86b3251442e` |
| Exploratory Investigation Runner | [phase19h_investigations.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase19h_investigations.py) | `7bd9e82ef93f59ae07b5d30d8dab3c78be5f81d6c08a6b0f216a235629809cd2` |
| Raw Exploratory Results JSON | [p19h_stage2_exploratory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage2_exploratory_results.json) | `7aec1788a84ea012e62b5eba2957b04e46f0b4beab2ec53900ddc76c278e591b` |
| Revised Stage 1.1 Registry (Input) | [PHASE_19H_REVISED_EXPERIMENT_REGISTRY.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_REVISED_EXPERIMENT_REGISTRY.md) | `c0327c7d195db741bf043901912a68fb367fe603f9e06e9bf9ba48ca7c10b2f8` |

---

## 2. Candidate Module Architecture ([uncertainty_adequacy.py](file:///home/henshawmike/Projects/Project_Caspian/models/uncertainty_adequacy.py))

All numerical routines are implemented in pure NumPy (zero external ML/optimization dependencies beyond NumPy/SciPy-free math) and strictly obey the Semantic Firewall.

### 2.1 Investigation A — Shared Source-Parameter Alignment Uncertainty
- `build_source_param_jacobian(M_hat, z_t, a_t)` — Constructs the exact per-transition source-parameter Jacobian $G_i = (I_K \otimes x_i^\top) \in \mathbb{R}^{K \times p_{\mathrm{src}}}$ in `M_hat`-aligned coordinates, where $x_i = [\tilde{z}_{t,i}^\top, a_{t,i}^\top, 1]^\top \in \mathbb{R}^{K+A+1}$, matching the row-major flattening of `cov_trans` in `world_model.py`.
- `estimate_shared_source_alignment_uncertainty(...)` — Implements three opt-in covariance modes alongside frozen `19g_iid`:
  1. `19g_iid`: Frozen Phase 19G per-transition independent epistemic variance (baseline reproduction).
  2. `wls_sandwich`: Soft-responsibility-consistent WLS sandwich estimator:
     $$\widehat{\Sigma}_{\hat{M}}^{\mathrm{sand}} = \mathcal{I}_{\mathrm{eff}}^{-1}\!\left(\mathcal{I}_{\mathrm{eff}} + \sum_{k=1}^{K} S_k^{\top}\Sigma_{\Theta,k} S_k\right)\!\mathcal{I}_{\mathrm{eff}}^{-1}$$
     where $S_k$ accumulates $\gamma_i W_{\mathrm{obs},i} J_i^\top G_{i,k}$ across all target transitions, preserving the $O(1/N_{\mathrm{src}})$ shared-source floor as $N \to \infty$, exact scale invariance under $z' = \alpha z$, and Safeguard C (`non-isomorphic` gating).
  3. `chol_woodbury_marg`: Cholesky-stabilized Woodbury marginal covariance using the Schur-complement precision $(H_{\mathrm{obs}} - B^\top (\Sigma_\Theta^{-1} + C)^{-1} B)^{-1}$ with symmetric Cholesky factorization that degrades gracefully and stays finite at $\Sigma_\Theta = 0$ (zero `inv(0)` singularity).
  4. `wls_sandwich_unweighted`: Ablation variant omitting soft responsibilities $\gamma_i$ to isolate responsibility-weighting effects.

### 2.2 Investigation B — Oracle-Free Geometric Uncertainty & Boundary Adequacy
- `estimate_box_orientation_uncertainty(source_states, U_box)` — Purely **source-only, oracle-free** estimator of box-axis rotational uncertainty. Identifies active near-boundary points on each box face, constructs the Lie-algebra tangent Jacobian on $SO(K)$ (skew-symmetric generators $\Omega \in \mathfrak{so}(K)$), computes the damped Gauss-Newton Hessian $H_\Omega$ of the boundary-alignment residual, and projects $H_\Omega^{-1}$ onto per-face support-function variance $\sigma_{\mathrm{geo}, j}^2$ plus self-prediction source exceedance rate $\hat{p}_{0,j}$. Strictly excludes any ground-truth orientation or true box half-widths.
- `compare_constraints_adequacy(...)` — Implements three opt-in expansion-test modes:
  1. `19g_z_expand`: Frozen Phase 19G z-score expansion test (using `19g_iid` alignment covariance).
  2. `geo_hessian`: Combined variance denominator $\sigma_{\mathrm{eff}}^2 = \sigma_{\mathrm{align,sand}}^2 + \sigma_{\mathrm{geo},j}^2$ using `wls_sandwich` alignment uncertainty and oracle-free `estimate_box_orientation_uncertainty`.
  3. `null_calibrated_binom`: Binomial exceedance test calibrated against source-only empirical exceedance rate $\hat{p}_{0,j}$ (evaluated as a secondary comparator).

### 2.3 Investigation C — Post-Hoc Calibration, Proper Scoring & Conformal Control
- `PriorOddsPlattCalibrator`: 2-parameter Platt logistic calibrator ($a \cdot \mathrm{logit}(p) + b$) fit by damped Newton-Raphson strictly on the disjoint `calib_fit` split (`7401–7420`), supporting exact Bayes prior-odds shift:
  $$\mathrm{logit}(p_{\mathrm{adj}}) = \mathrm{logit}(p_{\mathrm{cal}}) + \log\frac{\pi_{\mathrm{tgt}}(1 - \pi_{\mathrm{cal}})}{\pi_{\mathrm{cal}}(1 - \pi_{\mathrm{tgt}})}$$
- `BetaCalibrator`: 3-parameter Kull et al. (2017) beta calibration ($a \log p + b \log(1-p) + c$) with identical prior-odds shift capability.
- `SplitConformalBoundaryDetector` & `MondrianConformalBoundaryDetector`: Distribution-free split conformal and class-conditional (Mondrian) conformal $p$-value / prediction-set detectors for finite-sample false-alarm control.
- `compute_log_loss`, `brier_murphy_decomposition` (exact $\mathrm{Brier} = \mathrm{Reliability} - \mathrm{Resolution} + \mathrm{Uncertainty}$), and `compute_debiased_ece_and_ci` (L2 debiased ECE + 95% bootstrap CI).

### 2.4 Investigation D — Clip-Aware Compatibility & 5-Category Diagnostic Schema
- `evaluate_clip_aware_compatibility(...)`: Filters boundary-clipped transitions (transitions where $z_{t+1}$ lies within $\epsilon$ of the estimated box wall) when testing dynamics compatibility to isolate boundary clipping from true dynamics mismatch.
- `classify_five_categories(...)` (`FiveCategoryDiagnosticReport`): Maps diagnostic statistics into five mutually exclusive operational categories:
  1. `COMPATIBLE_VERIFIED`
  2. `GENUINE_INCOMPATIBILITY`
  3. `DYNAMICS_UNCERTAINTY`
  4. `GEOMETRIC_BOUNDARY_UNCERTAINTY`
  5. `SUSPECTED_MISSPECIFICATION` (triggered by goodness-of-fit Mahalanobis $d^2 > 2.2$)

---

## 3. Semantic Firewall & Regression Verification

- **AST Semantic Firewall Audit:** Scanned all **22** files across `models/*.py` and `prototype/caspian_ops_agent.py` (including the new `models/uncertainty_adequacy.py`). Result: **`0` violations (`passed: true`)**.
- **Phase 19H Unit & Mathematical Tests (`tests/test_phase19h.py`):** **`7/7` passed**.
- **Full Phase 19–19H Regression Suite:** Verified all historical Phase 19–19G tests remain `100%` passing alongside Phase 19H (zero behavioral drift on frozen baselines).
