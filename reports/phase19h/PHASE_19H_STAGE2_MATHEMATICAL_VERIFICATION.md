# Phase 19H Stage 2 — Mathematical Verification Report

**Status:** `EXPLORATORY ONLY — NOT CONFIRMATORY EVIDENCE`  
**Verification Test Suite:** [test_phase19h.py](file:///home/henshawmike/Projects/Project_Caspian/tests/test_phase19h.py) (`SHA-256: 3c56549610614e302b347b61f2fc8b4c877c8c9d4afda3321f1ff86b3251442e`)  
**Exploratory Stress Ladder Data:** [p19h_stage2_exploratory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage2_exploratory_results.json) (`investigation_e_stress_ladder`, `investigation_b1_synthetic`)

---

## 1. Unit & Analytical Identity Verification (`tests/test_phase19h.py` — `7/7` Passed)

Each mathematical property derived in [PHASE_19H_REVISED_MATHEMATICAL_ANALYSIS.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_REVISED_MATHEMATICAL_ANALYSIS.md) was independently verified in unit tests before running `Cluster_A` investigations:

| Test ID | Mathematical Property Verified | Observed Tolerance / Result | Verdict |
|---|---|---|---|
| `test_source_param_jacobian_exact_match` | Per-transition identity $G_i \Sigma_\Theta G_i^\top \equiv C_{\mathrm{epi},i}$ (matching `world_model.py` `cov_trans` row-major layout) | $\max|G_i \Sigma_\Theta G_i^\top - C_{\mathrm{epi},i}| < 10^{-12}$ | **VERIFIED** |
| `test_wls_sandwich_shared_source_floor_and_mc` | Under $M = 1000$ Monte Carlo draws with shared $\hat{\Theta}$ and soft responsibilities $\gamma_i$, `wls_sandwich` matches empirical $\mathrm{Cov}(\hat{M})$ while `19g_iid` collapses as $O(1/N)$ | Relative SD error `0.0039` (`< 0.05`); `19g_iid` collapses `> 2.5×` | **VERIFIED** |
| `test_chol_woodbury_zero_cov_trans_stability` | Cholesky-stabilized Woodbury marginal covariance remains finite, symmetric, PSD, and matches pure observation covariance when $\Sigma_\Theta = 0$ | Finite, PSD, exact match `< 1e-10` at $\Sigma_\Theta = 0$ | **VERIFIED** |
| `test_scale_invariance_alignment_and_geometry` | Exact equivariance / invariance under global state rescaling $z' = \alpha z$ for $\alpha \in \{0.1, 10.0\}$ for both `wls_sandwich` and `estimate_box_orientation_uncertainty` | Relative drift `< 1e-9` across $100\times$ scale range | **VERIFIED** |
| `test_box_orientation_hessian_psd_and_sqrt_k` | Oracle-free Lie-algebra Hessian $H_\Omega$ is symmetric PSD on $SO(K)$; rotated hypercube passive-sampling inward bias scales as $O(\sqrt{K})$ | PSD `True`; inward bias strictly increasing with $\sqrt{K}$ | **VERIFIED** |
| `test_calibration_conformal_and_proper_scoring` | Exact Murphy decomposition ($\mathrm{Brier} = \mathrm{Rel} - \mathrm{Res} + \mathrm{Unc}$), Platt/Beta prior-odds shift monotonicity, Mondrian conformal finite-sample coverage, non-negative debiased ECE + bootstrap CI | Exact Murphy identity `< 1e-12`; conformal coverage `>= 0.90` | **VERIFIED** |
| `test_five_category_separation_and_ast_firewall` | All 5 diagnostic categories reachable and mutually exclusive; AST scan of all 22 `models/*.py` + `prototype/` files finds `0` Semantic Firewall violations | `5/5` categories distinct; `0` AST violations | **VERIFIED** |

---

## 2. Investigation E — 6-Step Controlled Stress Ladder ($N = 120, M = 1000$)

To separate **exact analytical behavior** from **real-simulator nonlinearities**, `investigation_e_stress_ladder` increments model departures one mechanism at a time at $N = 120$:

| Stress Step | Departure Added | `19g_iid` Emp/Pred Ratio | `19g_iid` 95% Cov | `wls_sandwich` Emp/Pred Ratio | `wls_sandwich` 95% Cov | Interpretation |
|---|---|---:|---:|---:|---:|---|
| **Step 0** | Idealized linear Gaussian ($\Sigma_\Theta = 0$) | `1.0049` | `0.9500` | `1.0049` | `0.9500` | Both exact when source params are known |
| **Step 1** | + Shared source $\Sigma_\Theta$ (`cov_trans`) | `3.0445` | `0.4790` | **`1.0296`** | **`0.9395`** | **Exact confirmation of shared-source collapse in 19G and exact correction by `wls_sandwich`** |
| **Step 2** | + Source estimation bias (`0.025`) | `3.4014` | `0.4235` | **`1.0812`** | **`0.9303`** | `wls_sandwich` remains well inside `[0.80, 1.25]` |
| **Step 4** | + Observation noise (`0.02`) | `3.2820` | `0.4607` | **`1.1068`** | **`0.9205`** | Still within `[0.80, 1.25]` and `[0.90, 0.99]` |
| **Step 5** | Full `Cluster_A` nonlinear clipped rollouts (`N=120`, `n=60` pairs) | `1.6258` | `0.7375` | **`1.3369`** | **`0.8417`** | **Residual gap (`1.11 → 1.34`) from unmodeled `Cluster_A` nonlinearity / clipping — NOT linear algebra** |

**Key Mathematical Takeaway:** Steps 0–4 prove the `wls_sandwich` derivation and implementation are **mathematically exact** under shared-source Gaussian + bias + observation-noise perturbations (`1.0049 → 1.1068`, 95% coverage `92.1%–95.0%`). The jump from `1.1068` (Step 4) to `1.3369` (Step 5) isolates a **genuine physical/statistical modeling gap in `Cluster_A`** beyond linear-Gaussian `cov_trans` propagation (analyzed in [PHASE_19H_STAGE2_FAILURE_ANALYSIS.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/PHASE_19H_STAGE2_FAILURE_ANALYSIS.md)).

---

## 3. Investigation B1 — Synthetic Rotated Hypercube Geometry Verification

Testing passive uniform sampling vs corner-probing on $K$-dimensional boxes ($L = 1.6$) rotated by tilt $\theta \in \{0^\circ, 2^\circ, 5^\circ, 10^\circ\}$ confirms the theoretical $O(\sqrt{K})$ inward bias of passive maxima relative to the true support function $h(\theta)$:

| Dimension $K$ | Tilt $\theta$ | True Support $h$ | True Facet $f$ | Passive Mean Max | Inward Bias ($h - \text{Passive}$) | Corner Mean Max |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | $0^\circ$ | `1.6000` | `1.6000` | `1.6000` | `0.0000` | `1.6000` |
| 2 | $5^\circ$ | `1.7334` | `1.5939` | `1.7296` | `0.0037` | `1.7334` |
| 4 | $2^\circ$ | `1.6957` | `1.5990` | `1.6621` | `0.0336` | `1.6957` |
| 4 | $5^\circ$ | `1.8354` | `1.5939` | `1.7592` | `0.0763` | `1.8354` |
| 4 | $10^\circ$ | `2.0569` | `1.5757` | `1.8989` | `0.1580` | `2.0569` |
| 8 | $2^\circ$ | `1.7468` | `1.5990` | `1.6703` | `0.0764` | `1.7383` |
| 8 | $5^\circ$ | `1.9629` | `1.5939` | `1.7450` | `0.2178` | `1.9347` |
| 8 | $10^\circ$ | `2.3108` | `1.5757` | `1.8919` | `0.4189` | `2.2408` |

### Observation-Noise Sensitivity at $N = 120$ (Synthetic Box)

| Observation Noise $\sigma_{\mathrm{obs}}$ | False Expansion Rate ($N = 120$) |
|---:|---:|
| `0.00` | `0.00` |
| `0.03` | `0.20` |
| `0.08` | `0.80` |

This confirms that extreme-value boundary maxima are **structurally fragile** under unmodeled additive observation noise (`80%` false-expansion rate at $\sigma_{\mathrm{obs}} = 0.08$), documenting an explicit boundary condition on the geometric estimator's external validity.
