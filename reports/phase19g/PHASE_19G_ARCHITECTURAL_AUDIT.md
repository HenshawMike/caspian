# Project Caspian — Phase 19G Stage A: Forensic Architectural Audit

- **Branch:** `feature/phase-19g-foundational-consolidation` (branched from `main` at `abefac2785fb6446fae54be20ea0a855e3d0ac83`)
- **Audit Scope:** Read-only forensic audit of `models/world_model.py`, `models/transfer_decision.py`, `models/constraint_inference.py`, `prototype/ops_env.py`, and locked Phase 19F-F confirmatory results (`logs/phase19f/p19f_stage_f_confirmatory_results.json`, `seeds 421–440`). **Zero code modifications performed in Stage A.**
- **Environment:** Python `3.14.7`, NumPy `2.5.2`, SciPy `1.18.1`, `Linux-6.12.108-1-MANJARO-x86_64`, 4 CPU cores.
- **Baseline Reproduction Status:** `.venv/bin/pytest -q tests/test_phase19.py ... tests/test_phase19f_stage_f.py` → **`30 passed in 26.31s`**.

---

## 1. Existing Phase 19 Architecture & Dependency Graph

```mermaid
flowchart LR
    OBS["Neutral Transitions O_t = (X_t, A_t, X_next, dE_t)"] --> TDE["TransferDecisionEngine (models/transfer_decision.py)"]
    WM["Source CaspianWorldModel + BayesianDynamicsEngram (models/world_model.py)"] --> TDE
    TDE -->|"1. r_sub > 0.12 -> SVD PCA W_t"| PROC["_align_source_dynamics_procrustes (world_model.py:463)"]
    PROC -->|"Point estimate (Q_hat, c_hat) [NO uncertainty]"| SEL["_evaluate_selective_transfer (world_model.py:641)"]
    SEL -->|"act_decs (TRANSFER/ADAPT/RECONSTRUCT)"| FC["f_compat = frac(TRANSFER only)"]
    FC -->|"M6: max(f_compat, f_compat_int[0.025])"| CIM["ConstraintInferenceModule (models/constraint_inference.py)"]
    CIM -->|"CHANGED / UNCHANGED / INSUFFICIENT_EVIDENCE"| CV["3-Fold Stratified Internal CV Utility"]
    CV --> EXEC["PRESERVE / ADAPT / RECONSTRUCT / REJECT"]
```

**Core Structural Coupling:**
- `TransferDecisionEngine` clones `CaspianWorldModel` via `to_bytes()` / `from_bytes()` and calls private methods `_align_source_dynamics_procrustes` and `_evaluate_selective_transfer` directly.
- `ConstraintInferenceModule` depends on `src_wm.dynamics[eid_src]` (`theta_trans`, `U_box`, `z_min`, `z_max`) and — when `aligned_src_latents` is omitted — independently clones `src_wm` and re-runs `_align_source_dynamics_procrustes`.
- `CaspianWorldModel._fit_orthogonal_box_boundary` (`world_model.py:289`) estimates `(U_box, z_min, z_max)` on source training data (`N = 350`) as **pure point estimates with zero per-face contact counts or bound uncertainty stored in `BayesianDynamicsEngram`**.

---

## 2. Complete Inventory of Raw / Scale-Dependent Thresholds

| File & Line | Threshold / Expression | Role | Mathematical Flaw |
| :--- | :--- | :--- | :--- |
| `models/world_model.py:567` | `1e-2 * np.eye(K)` in `c_vec` solve | Ridge regularization for Procrustes offset $\hat{c}$ | Fixed ridge biases $\hat{c}$ toward $0$ when $D_a \approx -0.14 I$ ($L^\top L \approx 0.02 N I$); no covariance $\Sigma_{\hat{c}}$ computed |
| `models/world_model.py:601, 604` | `max(3.0 * q30, 0.03)` / `max(4.0 * med0, 0.04)` | Inlier mask for orthogonal Adam refinement | Raw squared Euclidean floor (`0.03`/`0.04`) ignores `sigma_cov_trans` (`~0.0019`, 15× smaller!) |
| `models/world_model.py:711` | `C_pred = C_epi + sigma_cov_trans + 1e-4 * I` | Predictive covariance in Mahalanobis $m_a^2$ | Omits $\Sigma_{\text{align}}$ completely; tiny Procrustes error pushes compatible actions into `ADAPT` |
| `models/world_model.py:719, 723` | `stat <= 4.5` (`TRANSFER`), `<= 14.0` (`ADAPT`) | Per-action Mahalanobis decision | Hard thresholds without alignment variance or formal $\chi^2_K$ calibration |
| `models/world_model.py:750` | `med_mse <= 0.025` | Fixed-threshold `selective` mode | Scale-dependent raw MSE |
| `models/world_model.py:799–809` | `viol > 0.15`, `0.08`, `mse_xfer_bnd > 0.008` | Legacy boundary adaptation check | Raw coordinate margins without noise or offset uncertainty |
| `models/transfer_decision.py:163` | `r_sub > 0.12` | Representation shift trigger | Reasonable normalized ratio ($\|X_\perp\| / \|X\|$), scale-invariant |
| `models/transfer_decision.py:225` | `act_decs[a] == "TRANSFER"` | Computes `f_compat` | Treats `"ADAPT"` (`4.5 < stat <= 14.0`) as incompatible (`0`) |
| `models/transfer_decision.py:241` | `rho_rew > 12.0` | Reward shift trigger | Variance-normalized ratio (acceptable, though uncalibrated) |
| `models/transfer_decision.py:276, 281` | `mse_src_bnd > 0.012`, `max_viol > 0.45`, `span_shrink > 0.45` | Legacy M0 boundary detector | Discontinuous raw MSE cliff + raw coordinate spans |
| `models/constraint_inference.py:82, 146` | `interior_sq_thresh = 0.04` (25th pct) | Mutated-action filter | Unnormalized raw MSE (~20× larger than `sigma2_trans`) |
| `models/constraint_inference.py:202–204` | `lo_e + 0.10`, `max(sig_int, 0.035)` | Interior noise floor $\sigma_{\text{int}}$ | Ignores alignment offset uncertainty $\sigma_{\hat{c}}$ and source bound uncertainty $\sigma_{\text{src\_bnd}}$ |
| `models/constraint_inference.py:209, 217–219` | `0.04`, `exp_hi/lo > 0.35` (`>= 3` pts) | M2 active mask & expansion override | Hard raw expansion `0.35` triggered by $\hat{c}$ shift (`s=423`) and unvisited source face (`s=430`) |
| `models/constraint_inference.py:225–235` | `hi_e < u_src - 0.18`, `0.06`, `0.05` | M4 wall-directed truncation & pile-up | Raw coordinate margins (`0.18`, `0.06`, `0.05`) treat `l_src, u_src` and $\hat{c}$ as exact |
| `models/constraint_inference.py:354` | `median_mse_thresh = 0.025` | `compute_interior_compatibility` (Stage F) | **Primary C7/C7b leak:** unnormalized MSE overrides `raw_f_compat = 0.00` on `14/40` non-isomorphic trials |

---

## 3. Audit of Existing Covariance & Uncertainty Representations

Inspecting `BayesianDynamicsEngram` (`models/world_model.py:40–64`) and `sync_dynamics_to_basis` (`lines 187–206`) establishes the exact mathematical definitions and coordinate systems:

| Field | Shape | Coordinate System | Exact Mathematical Meaning |
| :--- | :---: | :--- | :--- |
| `theta_trans` | `(A, K+1, K)` | Current latent basis | Posterior mean $\hat{\Theta}_a$ for $\Delta z = [1, z_t] \Theta_a + \varepsilon_a$ |
| `cov_trans` | `(A, K, K+1, K+1)` | Fit-time epistemic axes | Empirical Bayes posterior covariance $\Sigma_{a,k} = \sigma^2_{a,k} (\Psi^\top \Psi + \lambda I)^{-1}$ for column $k$ of $\Theta_a$ |
| `Q_epi` | `(K, K)` | Fit-time $\to$ Current basis | **Orthogonal rotation matrix $Q_{\text{epi}} \in O(K)$** (`orth_err = 0.0`), **NOT a covariance matrix!** |
| `sigma_cov_trans` | `(A, K, K)` | Current latent basis | Full rotated aleatoric transition noise covariance $\Sigma_{\varepsilon, a}$ (mean diag $\approx 0.00194$, range $[0.00060, 0.00791]$) |
| `sigma2_trans` | `(A, K)` | Current latent basis | Diagonal of `sigma_cov_trans` |
| `cov_outcome` | `(phi+1, phi+1)` | Consequence feature space | EB posterior covariance for reward head |
| `sigma2_outcome` | scalar | Scalar $\Delta E$ | Aleatoric outcome noise variance |
| `z_min`, `z_max`, `U_box` | `(K,)`, `(K,)`, `(K,K)` | Source box-normal frame $V = Z U_{\text{box}}$ | **Point estimates only — zero per-face contact counts or bound variance stored!** |

**Exact Predictive Transition Covariance in Current Latent Basis:**
For transition $(z_t, a)$ with $\psi = [1, z_t]^\top \in \mathbb{R}^{K+1}$:
$$\Sigma_{\text{pred}, a}(z_t) = \Sigma_{\varepsilon, a} + Q_{\text{epi}}^\top \operatorname{diag}\!\big(\psi^\top \Sigma_{a, 1} \psi, \dots, \psi^\top \Sigma_{a, K} \psi\big) Q_{\text{epi}}.$$
Note that `world_model.py:710` computes this via `np.einsum("ki,nk,kj->nij", Qe, epi_diag, Qe)` (which is $Q_{\text{epi}}^\top \operatorname{diag}(\text{epi}) Q_{\text{epi}}$).

---

## 4. Contradictions Uncovered & Verified Root Causes (Against Locked Stage F Data)

Forensic inspection of `models/` and `logs/phase19f/p19f_stage_f_confirmatory_results.json` **explicitly disproved three of our prior assumptions** and established the true root causes:

### Contradiction 1 — `C01_dyn_only` FPs (`P19F-F-H2`, `5/20` seeds: `426, 429, 430, 432, 440`)
- **Prior Assumption (DISPROVED):** "Mutated action `a=4` slipped past the `0.04` 25th-percentile interior filter."
- **Verified Reality:** On all inspected failing seeds (`426, 429, 430`), `act_ok = [True, True, True, True, False]` — action `a=4` was **already correctly excluded**!
- **True Root Cause (Unmodeled Source Boundary Uncertainty):** On `Cluster_A` ($N = 350$), `_fit_orthogonal_box_boundary` outputs point estimates `l_src, u_src` with no uncertainty. When a face has few/zero contacts in `Cluster_A`, `l_src` drifts badly:
  - `s=426` face 1: `src=[-2.02, +1.33]` vs `emp_ok=[-1.80, +0.65]` → false tightening (`z=6.82, c=4.22`).
  - `s=429` face 0: `src=[-1.86, +1.60]` vs `emp_ok=[-1.63, +1.18]` → false tightening (`z=7.74, c=3.23`).
  - `s=430` face 0: `src=[-1.06, +1.60]` vs `emp_ok=[-1.60, +1.06]` → false expansion (`exp=(3,0), z=6.0, c=3.0`).
  When `C01_dyn_only`'s mutated `a=4` pushes states into the previously unvisited `-1.60` region, actions `a=0..3` sample the true `-1.60` wall and clash with the inaccurate point-estimate `l_src`!

### Contradiction 2 — `C2_repr_only` FPs (`P19F-F-H1`, `11/20` seeds, e.g., `422, 423, 424`)
- **Prior Assumption (PARTIALLY DISPROVED):** "40-step PCA rotation jitter inflated transition residuals."
- **Verified Reality:** On `s=422, 423, 424`, `act_decs = ['TRANSFER', 'TRANSFER', 'TRANSFER', 'TRANSFER']` (`f_compat = 1.00`) — dynamics residuals were tiny!
- **True Root Cause (Ill-Conditioned Procrustes Translation Offset $\hat{c}$):**
  In `_align_source_dynamics_procrustes` (`world_model.py:553–568`), $\hat{c}$ is estimated by solving $D_a^\top c^\top = (Z_t D_a + b_a - dZ)^\top$ where $D_a = A_{\text{dyn}} - I \approx -0.14 I$. Because $\sigma_{\min}(D_a) \approx 0.14$:
  1. Transition noise $\varepsilon \approx 0.03$ is amplified by $1/0.14 \approx 7.1\times$ into $\hat{c}$, yielding exact offset posterior covariance:
     $$\Sigma_{\hat{c}} = \left(\sum_{i} w_i D_{a_i} \Sigma_{\varepsilon, a_i}^{-1} D_{a_i}^\top + \Lambda_0\right)^{-1} \implies \sigma_{\hat{c}, k} \approx 0.15\text{–}0.30.$$
  2. In **dynamics residuals**, $\hat{c}$ error is multiplied by $D_a \approx -0.14 I$ (attenuated $7\times$, variance attenuated $50\times$), so all 4 actions pass `TRANSFER`.
  3. In **boundary face positions** $V_{\text{tgt}} = (Z_{\text{next}} - \hat{c}) \hat{Q}^\top U_{\text{box}}$, $\hat{c}$ error enters **unattenuated ($1\times$)**! Thus an unchanged wall at `+1.60` shifts rigidly to `+1.37` (`s=422`, `z=9.68, c=6.72`), `+2.01` (`s=423`, `exp=(0,5)`), or `+1.36` (`s=424`, `z=7.84, c=4.06`).

### Contradiction 3 — `C6_combined` `f_compat` Drop & `C7`/`C7b` Leaks (`14/29` downstream FPs)
- **Prior Assumption (DISPROVED):** "`_evaluate_selective_transfer` averaged Mahalanobis over all transitions including wall clips."
- **Verified Reality:** `world_model.py:716` ALREADY uses the **35th percentile**. `raw_f_compat` dropped on `C6` because (a) `C_pred` omits $\Sigma_{\text{align}}$, pushing compatible actions into `ADAPT` (`4.5 < stat <= 14.0`), and (b) `transfer_decision.py:225` counted only `"TRANSFER"` and discarded `"ADAPT"`.
- Meanwhile, `raw_f_compat` was `<= 0.25` on **`20/20` (`100%`)** of both `C7_non_isomorphic` and `C7b_reconstruct`. The **`8/20` `C7` and `6/20` `C7b` FPs** in Stage F were caused **100%** by our unnormalized `median_mse_thresh = 0.025` override in `compute_interior_compatibility`.

---

## 5. Potential Mathematical Problems & Safeguards

1. **Correlated Offset Error Across Faces:** The offset error $\delta c \sim \mathcal{N}(0, \Sigma_{\hat{c}})$ shifts $V_{\text{tgt}}$ and $V_{\text{unc}}$ identically on face $k$, so $\delta c$ does **not** inflate transition residuals $V_{\text{unc}} - V_{\text{tgt}}$, **only** absolute bound comparisons ($V_{\text{tgt}} - u_{\text{src}}$, $l_{\text{src}} - V_{\text{tgt}}$). Conversely, the **box width** $u_k - l_k$ is invariant to $\delta c$! Therefore, we must propagate $U_{\text{box}}^\top \Sigma_{\hat{c}} U_{\text{box}}$ specifically into bound-shift comparisons rather than blindly adding $\Sigma_{\hat{c}}$ to transition residuals.
2. **Non-Isomorphic Alignment Collapse:** If $\Sigma_{\text{align}}$ is estimated naively from the post-alignment empirical residual covariance on a non-isomorphic world (`C7`), huge residuals would inflate $\Sigma_{\text{align}}$ and falsely shrink $D^2 = r^\top \Sigma_{\text{eff}}^{-1} r$ toward $1$! **Safeguard:** $\Sigma_{\text{align}}$ MUST be derived from the **source noise model** $(\Sigma_{\varepsilon, a}, \Sigma_{a,k})$ propagated through the Jacobian/Fisher information of $(\hat{Q}, \hat{c})$ — NEVER from raw target mismatch residuals!
3. **Ill-Conditioned Covariance Matrices:** Enforce explicit symmetrization $\frac{1}{2}(\Sigma + \Sigma^\top)$, eigenvalue floor derived from machine precision / source noise scale, Cholesky solve (`scipy.linalg.cho_factor`/`cho_solve`), and condition-number monitoring (`cond(Sigma) > 1e8` triggers explicit diagnostic validity flag, never silent fallback).
4. **Zero Source Contacts on a Face:** When `n_src_contacts_lo[k] < 2` (or `hi`), the source bound on that face has unbounded one-sided epistemic uncertainty; target states visiting that face must emit `INSUFFICIENT_EVIDENCE` for that face rather than `CHANGED`.

---

## 6. Proposed Component Design & Exact Files for Stage B / C / D

To preserve 100% backward compatibility with Phases 19–19F, all Phase 19G components will live in a dedicated, clean module **`models/probabilistic_diagnostics.py`** wired behind an opt-in feature flag `use_probabilistic_diagnostics: bool = False` (plus ablation flags `prob_propagate_uncertainty: bool`, `prob_iterative_em: bool`, `prob_em_max_iters: int`) in `models/transfer_decision.py`, with read-only source-face contact metadata optionally attached (additive fields with defaults) to `BayesianDynamicsEngram` in `models/world_model.py`:

| Component | Location | Responsibility |
| :--- | :--- | :--- |
| **1. Uncertainty Estimator** | `models/probabilistic_diagnostics.py` | Computes symmetrized PSD $\Sigma_{\text{pred}, a}(z_t) = \Sigma_{\varepsilon, a} + Q_{\text{epi}}^\top \operatorname{diag}(\psi^\top \Sigma_{a,k} \psi) Q_{\text{epi}}$, Cholesky Mahalanobis $D^2$, conditioning diagnostics, and source-bound uncertainty $\sigma_{\text{src\_bnd}, k}$ |
| **2. Joint Alignment Engine** | `models/probabilistic_diagnostics.py` | Weighted Orthogonal Procrustes $(\hat{Q}, \hat{c})$ + analytical Fisher-information covariance $\Sigma_{\hat{c}} = (L^\top \Sigma_{\varepsilon}^{-1} L + \Lambda_0)^{-1}$ and rotation Jacobian covariance $\Sigma_{\hat{Q}}$ (strictly from source noise model — immune to C7 inflation!) |
| **3. Transition Classifier (EM)** | `models/probabilistic_diagnostics.py` | E-step soft responsibilities $(w_{\text{int}}, w_{\text{bnd}}, w_{\text{mut}})$ via $\chi^2_K$ likelihood ratios; M-step weighted $(\hat{Q}, \hat{c})$ update with configurable `max_iters in {1, 2, 3, 5}` + convergence/divergence detection |
| **4. Probabilistic Compatibility Engine** | `models/probabilistic_diagnostics.py` | Scale-invariant Mahalanobis interior compatibility + explicit 5-reason `INSUFFICIENT_EVIDENCE` (non-isomorphic, low alignment SNR, insufficient contact, unverified source face, ill-conditioned covariance) |
| **5. Uncertainty-Aware Constraint Engine** | `models/probabilistic_diagnostics.py` | Compares target vs source bounds accounting for BOTH $\sigma_{\text{src\_bnd}, k}$ and projected offset uncertainty $\sqrt{(U_{\text{box}}^\top \Sigma_{\hat{c}} U_{\text{box}})_{kk}}$, eliminating all raw coordinate thresholds |

**Exact Files Likely to Be Modified / Created in Stages B–D:**
- **Create:** `models/probabilistic_diagnostics.py`, `tests/test_phase19g.py`, `experiments/phase19g_experiments.py`, `docs/phase19g/EXPERIMENT_REGISTRY.md`, `reports/phase19g/PHASE_19G_FINAL_REPORT.md`
- **Additive, Backward-Compatible Edits Only:** `models/world_model.py` (optional source face-contact counts in `BayesianDynamicsEngram`, default `None`), `models/transfer_decision.py` (opt-in `use_probabilistic_diagnostics=False` flag & ablation hooks)
- **Untouched:** All Phase 19A–19F logs, reports, baseline implementations, and confirmatory seeds `1–440`.

---

## 7. Stage B Implementation Plan (Awaiting Authorization)

Upon authorization to proceed to **Stage B (Probabilistic Foundation)**:
1. Add optional per-face source contact counts (`src_face_contacts_lo`, `src_face_contacts_hi`, default `None`) to `BayesianDynamicsEngram` in `models/world_model.py` without changing any existing dynamics or boundary fit behavior.
2. Implement the **Uncertainty Estimator**, **Alignment Uncertainty Estimator** ($\Sigma_{\hat{c}}$ via Fisher information + $\Sigma_{\hat{Q}}$ via local tangent-space perturbation), **Numerically Stable Mahalanobis / $\chi^2_K$ Compatibility Engine**, and **Uncertainty-Aware Constraint Comparator** in `models/probabilistic_diagnostics.py`.
3. Add comprehensive unit tests in `tests/test_phase19g.py` verifying:
   - Exact scale invariance (rescaling coordinates by $c \in \{0.1, 1.0, 10.0\}$ leaves $D^2$ and compatibility invariant to `< 1e-10`),
   - PSD & Cholesky numerical stability + singular covariance rejection,
   - Analytical $\Sigma_{\hat{c}}$ calibration against empirical Monte Carlo offset errors,
   - Exact zero-regression backward compatibility on all 30 existing Phase 19–19F tests.
