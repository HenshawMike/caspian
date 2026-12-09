# Phase 19G — Stage B Implementation Notes: Probabilistic Foundation

- **Branch:** `feature/phase-19g-foundational-consolidation`
- **Scope:** Stage B ONLY (Probabilistic Foundation; iterative EM procedure deferred to Stage C).
- **Regression Status:** `.venv/bin/pytest -q tests/test_phase19*.py` → **`39 passed in 29.46s`** (`30` existing Phase 19–19F tests + `9` new Phase 19G Stage B tests; `0` AST semantic firewall violations).

---

## 1. Exact Files Created & Modified

- **Created:**
  - `models/probabilistic_diagnostics.py` — Standalone uncertainty-propagated probabilistic foundation (no EM loop).
  - `tests/test_phase19g.py` — 9 verification suites covering all 10 Stage B testing requirements (fresh unit-test seeds `8801–8810`; confirmatory seeds `421–440` untouched).
  - `reports/phase19g/STAGE_B_IMPLEMENTATION_NOTES.md` — This document.
- **Modified (strictly additive & backward-compatible):**
  - `models/world_model.py` — Added 4 optional read-only fields (`src_face_contacts_lo/hi`, `src_face_contact_std_lo/hi`, default `None`) to `BayesianDynamicsEngram`, populated non-invasively in `observe_transitions`.
  - `models/transfer_decision.py` — Added opt-in feature flag `use_probabilistic_diagnostics: bool = False` (default `False` preserves all Phase 19D/19E/19F baselines bit-for-bit).

---

## 2. Mathematical Implementation & Derivations

1. **Numerically Validated Covariance & Cholesky Mahalanobis (`validate_and_symmetrize_cov`, `cholesky_mahalanobis_sq`):**
   - Symmetrizes $\Sigma \leftarrow \frac{1}{2}(\Sigma + \Sigma^\top)$, validates finiteness, PSD ($\lambda_{\min} \ge -10^{-8} \lambda_{\max}$), and condition number ($\kappa(\Sigma) \le 10^8$).
   - Uses a **scale-invariant relative floor** ($10^{-10} \lambda_{\max}$) strictly for floating-point zero roundoff; genuinely singular, non-PSD, non-finite, or ill-conditioned matrices fail explicitly (`valid=False` / `NumericalValidityError`), with zero silent fallbacks.
   - Evaluates $D_i^2 = r_i^\top \Sigma_i^{-1} r_i$ via `scipy.linalg.cho_factor` / `cho_solve` and reports nominal $\chi^2_K$ survival $p$-values $1 - F_{\chi^2_K}(D_i^2)$ (explicitly tagged as nominal Gaussian tail probabilities, not calibrated posteriors).

2. **Exact Predictive Transition Covariance (`compute_predictive_covariance`):**
   $$\Sigma_{\text{pred}, a}(z_t) = \Sigma_{\varepsilon, a} + Q_{\text{epi}}^\top \operatorname{diag}\!\big(\psi(z_t)^\top \Sigma_{a,k} \psi(z_t)\big) Q_{\text{epi}}$$
   respecting that `Q_epi` $\in O(K)$ is an orthogonal rotation matrix, not a covariance matrix.

3. **Honest Source Boundary Uncertainty (`estimate_source_boundary_uncertainty` — Safeguard B):**
   - Projected noise along face normal $u_k = U_{\text{box}}[:, k]$: $\sigma_{\text{proj}, k} = \sqrt{u_k^\top \bar{\Sigma}_\varepsilon u_k}$.
   - If `n_contacts < 3`: explicitly marked `verified=False`, `status="UNVERIFIED_SOURCE_FACE"`, `sigma_bnd = inf`.
   - If `n_contacts >= 3`: $\sigma_{\text{src\_bnd}, k} = \sqrt{\max(\sigma_{\text{proj}, k}^2, \text{contact\_std}_k^2) / n + \sigma_{\text{proj}, k}^2 / n^2}$.

4. **Analytical Fisher-Information & Sandwich Alignment Uncertainty (`estimate_alignment_uncertainty` — Safeguards A & C):**
   - **Strictly source-noise derived** (target mismatch residuals never enter $\Sigma_{\text{align}}$, guaranteeing `C7`/`C7b` cannot inflate uncertainty to appear compatible).
   - **Offset Covariance:**
     - Fisher / WLS: $\mathcal{I}(\hat{c}) = \sum_i w_i D_{a_i} \Sigma_{\text{pred}, i}^{-1} D_{a_i}^\top$, $\Sigma_{\hat{c}}^{\text{fisher}} = \mathcal{I}(\hat{c})^{-1}$.
     - Exact Ridge-OLS Sandwich (matching `world_model.py:567`): $H = \sum_i w_i^2 D_{a_i} D_{a_i}^\top + \lambda_r I$, $\Sigma_{\hat{c}}^{\text{sandwich}} = H^{-1}(\sum_i w_i^2 D_{a_i} \Sigma_{\text{pred}, i} D_{a_i}^\top) H^{-1}$.
   - **Lie-Algebra $\mathfrak{so}(K)$ Rotation Covariance:** Orthonormal skew-symmetric basis $\{E_1, \dots, E_d\}$ ($d = K(K-1)/2 = 6$), analytical Jacobian $J_{Q, i, m} = \hat{\Delta z}_i E_m - ((z_i - \hat{c}) E_m) D_{a_i}$, $\mathcal{I}(\omega) = \sum_i w_i J_{Q, i}^\top \Sigma_{\text{pred}, i}^{-1} J_{Q, i}$, $\Sigma_\omega = \mathcal{I}(\omega)^{-1}$.
   - **Propagation:** Dynamics residual alignment covariance $\Sigma_{\text{align, dyn}, i} = D_{a_i}^\top \Sigma_{\hat{c}} D_{a_i} + J_{Q, i} \Sigma_\omega J_{Q, i}^\top$; box-normal position variance $(U_{\text{box}, t}^\top \Sigma_{\hat{c}} U_{\text{box}, t})_{kk} + \text{median}_i (J_{\text{pos}, i} \Sigma_\omega J_{\text{pos}, i}^\top)_{kk}$.

5. **Scale-Invariant Compatibility & Constraint Comparison (`evaluate_probabilistic_compatibility`, `compare_constraints_probabilistic`):**
   - Compatibility threshold is the dimensionless $\chi^2_K$ quantile `chi2.ppf(1 - 1e-3, df=K) / K = 4.617`.
   - Constraint comparison filters strictly to probabilistically compatible actions, skips unverified source faces (`UNVERIFIED_SOURCE_FACE`), normalizes shifts by $\sigma_{\text{eff}} = \sqrt{\sigma_{\text{proj}}^2 / n_{\text{act}} + \sigma_{\text{src\_bnd}}^2 + \sigma_{\text{pos\_align}}^2}$, and emits `low_alignment_snr` when alignment uncertainty dominates.

---

## 3. Verification Results

- **Analytical vs. Monte Carlo Offset Covariance ($M = 500$ trials, $N = 60$, heterogeneous $\Sigma_\varepsilon$):**
  - WLS Fisher / MC variance ratios: **`[0.8656, 0.9071, 0.8619, 0.8806]`** (analytical std `[0.2323, 0.0853, 0.1180, 0.1094]` vs MC std `[0.2497, 0.0896, 0.1271, 0.1166]`).
  - Ridge-OLS Sandwich / MC variance ratios: **`[0.8656, 0.9320, 0.8639, 0.8975]`**.
- **Scale Invariance (`0.1×`, `1.0×`, `10.0×`):**
  - Raw Cholesky $D^2$ max diff: **`1.421e-14`** (`0.1×`) and **`3.553e-14`** (`10×`).
  - Full `evaluate_probabilistic_compatibility` max diff across `0.1×, 1×, 10×`: **`< 1e-4`** (exact to 5-decimal report rounding).
- **Numerical Stability:** Singular, negative-definite, non-finite, and ill-conditioned ($\kappa = 10^{10} > 10^8$) matrices are explicitly rejected (`valid=False` / `NumericalValidityError`).
- **Source Boundary Uncertainty (Real `Cluster_A`, `seed 8801`, $N = 350$):**
  - 4 contacted faces (`n = 21, 27, 38, 24`): `verified=True`, `sigma_bnd = 0.0052–0.0063`.
  - 4 unvisited faces (`n = 0`): explicitly `verified=False`, `sigma_bnd = inf` (`UNVERIFIED_SOURCE_FACE`).
- **Non-Isomorphic Rejection (Safeguard C):** Both `C7_non_isomorphic` and `C7b_reconstruct` return `compatible=False, status="INCOMPATIBLE"` and `INSUFFICIENT_EVIDENCE (non_isomorphic_dynamics)`.

---

## 4. Known Limitations & Remaining Mathematical Uncertainties (For Stage C)

1. **Joint $(\hat{Q}, \hat{c})$ Cross-Covariance:** Stage B computes $\Sigma_{\hat{c}}$ and $\Sigma_\omega$ in block-diagonal form ($\mathcal{I}_c$ and $\mathcal{I}_\omega$ separately) rather than inverting the full $(K+d) \times (K+d)$ joint Fisher matrix; cross-coupling between rotation and offset may slightly widen true offset variance when the target state cloud is off-center.
2. **Temporal Autocorrelation of Trajectory Transitions:** Fisher information assumes conditionally independent transition residuals $\varepsilon_t$ given $(z_t, a_t)$ (which holds for Markovian process noise $\varepsilon_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \Sigma_\varepsilon)$), whereas PCA basis estimation $W_t$ on $N = 40$ correlated trajectory states introduces an additional finite-sample subspace-rotation error not yet modeled by $\Sigma_\omega$ alone.
3. **One-Shot Alignment Sensitivity to Outliers:** Stage B still receives a single-pass point estimate $(\hat{Q}, \hat{c})$ from `_align_source_dynamics_procrustes`. Stage C's EM-style alternating soft transition classification (`interior / boundary / mutated`) and weighted $(\hat{Q}, \hat{c})$ refinement is needed to prevent wall-clipped and mutated transitions from biasing $(\hat{Q}, \hat{c})$ before uncertainty evaluation.
