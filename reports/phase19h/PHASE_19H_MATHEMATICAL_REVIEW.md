# Phase 19H Stage 1 — Independent Mathematical Review

**Document:** `reports/phase19h/PHASE_19H_MATHEMATICAL_REVIEW.md`  
**Target Under Review:** [PHASE_19H_MATHEMATICAL_ANALYSIS.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_MATHEMATICAL_ANALYSIS.md)  
**Frozen Code Audited (Read-Only):** `models/probabilistic_diagnostics.py`, `models/world_model.py`, `models/transfer_decision.py` at `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6`  
**Classification Vocabulary:** `VERIFIED` · `SUPPORTED` · `REQUIRES_CLARIFICATION` · `MATHEMATICAL_ERROR` · `METHODOLOGICAL_ERROR` · `UNTESTED_ASSUMPTION`

---

## 1. Review A — Shared Source-Parameter Epistemic Uncertainty

### 1.1 Independent Derivation of Joint Residual Covariance & Estimators
For a compatible interior target transition $i \in \{1, \dots, N\}$ under action $a_i \in \{0, \dots, A-1\}$, the residual at true alignment $\theta^\star = (c^\star, \omega^\star)$ is:
$$r_i(\theta^\star) = \Delta z_i - \widehat{\Delta z}_i(\theta^\star; \hat\Theta) = \varepsilon_i - \mathbf{G}_i \operatorname{vec}(\delta\Theta_{a_i}) + b_i,$$
where $\varepsilon_i \stackrel{\text{indep}}{\sim} \mathcal{N}(0, \Sigma_{\varepsilon, a_i})$, $\delta\Theta_a = \hat\Theta_a - \Theta_a^\star \sim \mathcal{N}(0, \Sigma_{\Theta_a})$ is **identical across all transitions taking action $a$**, and $b_i$ is unmodeled bias.

- **[VERIFIED] Exact Block-Structured Joint Covariance (Part A §A.1–§A.2):**  
  Because `models/world_model.py` fits per-action independent Bayesian regressions, $\operatorname{Cov}(r_i, r_j) = \mathbf{G}_i \Sigma_{\Theta_a} \mathbf{G}_j^\top$ for $i \neq j, a_i = a_j = a$, and $0$ for $a_i \neq a_j$. Thus $\mathbf{V} = \mathbf{R} + \mathbf{G} \Sigma_\Theta \mathbf{G}^\top$ has rank-$\le A K(K+1) = 100$ off-diagonal structure. Inspection of `models/probabilistic_diagnostics.py:431–450` confirms $\mathcal{I}_{\text{19G}} = \sum_{i=1}^N w_i J_i^\top C_i^{-1} J_i$ drops every off-diagonal block, causing $\Sigma_\theta^{\text{19G}} = O(1/N) \to 0$ instead of converging to the $\Theta(1/N_{\text{src}})$ shared-source floor.
- **[VERIFIED] Proposition A3 (WLS Sandwich) & Proposition A4 (Marginal Schur Bound):**  
  Independent vectorized Monte Carlo verification ($M = 20{,}000$, toy 2D linear model, no reserved seeds) confirms exact PSD ordering $\Sigma_{\text{19G}} \prec \mathcal{I}_{\text{marg}}^{-1} \prec \Sigma_{\text{sand}}$ and exact agreement between $\Sigma_{\text{sand}}$ and empirical WLS covariance as $N$ grows from `40 → 120 → 400`:
  - `N = 40`: `tr(19G)=0.01255`, `tr(marg)=0.12614`, `tr(sand)=0.12870`, `tr(MC_WLS)=0.12949`
  - `N = 120`: `tr(19G)=0.00431`, `tr(marg)=0.12402`, `tr(sand)=0.12563`, `tr(MC_WLS)=0.12574`
  - `N = 400`: `tr(19G)=0.00126`, `tr(marg)=0.12329`, `tr(sand)=0.12402`, `tr(MC_WLS)=0.12345`
  While `tr(19G)` collapses $10\times$, both `tr(sand)` and `tr(marg)` stabilize accurately at the shared-source floor (`~0.124`).
- **[VERIFIED] Scale Invariance & Safeguard C of WLS Sandwich:**  
  Under latent rescaling $z \mapsto \alpha z$, $H_{cc} \mapsto \alpha^{-2} H_{cc}$, $H_{c\omega} \mapsto \alpha^{-1} H_{c\omega}$, $B_a \Sigma_{\Theta_a} B_a^\top$ transforms identically to $H$, so $\Sigma_{cc}^{\text{sand}} \mapsto \alpha^2 \Sigma_{cc}^{\text{sand}}$, $\Sigma_{c\omega}^{\text{sand}} \mapsto \alpha \Sigma_{c\omega}^{\text{sand}}$, and $\Sigma_{\omega\omega}^{\text{sand}} \mapsto \Sigma_{\omega\omega}^{\text{sand}}$. Because target residuals $r_i$ never enter $\Sigma_{\text{sand}}$, Safeguard C (non-isomorphic immunity) is strictly preserved.

### 1.2 Mathematical Gaps & Required Corrections in Part A
- **[REQUIRES_CLARIFICATION] Exact Jacobian Convention for $\mathbf{G}_i$:**  
  §A.1 describes $\mathbf{G}_i$ as "a rotated $\psi_i^\top \otimes I_K$ block." Under standard column-major stacking $\operatorname{vec}(\Theta_a) = [\theta_{a,1}^\top, \dots, \theta_{a,K}^\top]^\top$ matching `cov_trans[a, k]` in `models/probabilistic_diagnostics.py:244`, the exact Jacobian is $\mathbf{G}_i = Q_{\text{epi}}^\top (I_K \otimes \psi_i^\top) \in \mathbb{R}^{K \times K(K+1)}$. Stage 2 implementation must explicitly lock this convention and verify `G_i @ Sigma_Theta_a @ G_i.T == C_epi[i]` to `< 1e-12` in unit tests.
- **[METHODOLOGICAL_ERROR] Weighting & Estimator Mismatch Between Actual ECM and Proposition A3:**  
  §A.3 treats the ECM M-step as a converged WLS estimator with $w_i \in \{0, 1\}$. In actual code (`models/probabilistic_diagnostics.py:1190–1250`, `1474–1479`):
  1. The M-step uses **soft interior responsibilities** $w_i = r_{i,0} \in [0, 1]$ (where $w_i^2 \neq w_i$, invalidating the simplified $H - D$ identity in §A.3!), runs backtracking against the **3-class mixture log-likelihood** (not pure WLS), and at `max_iters = 2` has `0%` convergence (retaining dependence on Procrustes initialization $(Q_0, c_0)$).
  2. Worse, `run_iterative_probabilistic_inference` line `1474` calls `evaluate_probabilistic_compatibility` with **`weights = None`** ($w_i \equiv 1$ on *every* transition, including mutated actions and boundary-clipped transitions!), directly contradicting the M-step weights.
  *Required Clarification:* Stage 2 must explicitly evaluate `A1_wls_sandwich` using actual final interior weights $w_i = r_{i,0}$ (and compare against `weights=None` and converged `conv_10` ECM) rather than silently assuming $w_i \in \{0,1\}$.
- **[REQUIRES_CLARIFICATION] Numerical Stability of Marginal Fisher $\mathcal{I}_{\text{marg}}$:**  
  §A.4 writes $(\Sigma_\Theta^{-1} + \mathbf{G}^\top \mathbf{R}^{-1} \mathbf{G})^{-1}$, which is **singular** when `cov_trans = 0` (Step 0 of the H7 stress ladder) or rank-deficient. Must use the Cholesky-factored Woodbury form $L_\Theta (I + L_\Theta^\top \mathbf{G}^\top \mathbf{R}^{-1} \mathbf{G} L_\Theta)^{-1} L_\Theta^\top$ (with $\Sigma_\Theta = L_\Theta L_\Theta^\top$), which remains well-conditioned down to $\Sigma_\Theta = 0$.
- **[UNTESTED_ASSUMPTION] Linearization & Source-Bias Ceiling:**  
  Both `A1_wls_sandwich` and `A2_marg_schur` assume $b_i = 0$ (unbiased source posterior) and valid first-order linearization around $\theta^\star$. If finite-sample clipped source trajectories induce systematic bias $b_i \neq 0$, variance propagation alone cannot eliminate it (correctly noted in §A.6, must be tested via nested ANOVA in Exp-A).

---

## 2. Review B — Source Geometry and Boundary Bias

### 2.1 Independent Audit of Derivations
- **[VERIFIED] Proposition B1 (`src_sigma_bnd` Lacks Bias/Orientation Terms):**  
  `models/probabilistic_diagnostics.py:309–317` computes pure sampling SE $\sqrt{\max(\sigma_{\text{proj}}^2, s_c^2)/n_c + \sigma_{\text{proj}}^2/n_c^2} \to 0$ as $n_c \to \infty$, incapable of representing non-shrinking geometric or orientation error.
- **[VERIFIED] Proposition B2 (Hypercube Support Function Under Tilt):**  
  For $[-b, b]^K$ and orthogonal frame error $R \in O(K)$, $h_{[-b,b]^K}(u_k) = b\|R u_k\|_1 \ge b$. Independent exact computation confirms $K = 4$ values (`1.060` at $2^\circ$, `1.147` at $5^\circ$, `1.286` at $10^\circ$ for 3-axis skew).
- **[VERIFIED] Proposition B3 (Statistical Inconsistency of `z_expand`):**  
  `models/probabilistic_diagnostics.py:815–832` filters $V_{t,k} < l_{\text{src},k} - 2\sigma_{\text{eff}}$ requiring $\ge 3$ points and divides the conditional tail mean by $\sigma_{\text{eff}} \downarrow \sigma_{\text{eff}}^\infty$. Under any inward bias $\Delta > 2\sigma_{\text{eff}}^\infty$ with positive corner visitation $p > 0$, $P(\text{false alarm}) \to 1$ as $N \to \infty$. Even under a pure Gaussian null, $\mathbb{E}[X \mid X > 2] = 2.3732$ (verified exact).

### 2.2 Gaps, Generalization Limits & Required Clarifications in Part B
- **[REQUIRES_CLARIFICATION] Dimensionality Sensitivity ($K$-Scaling Omitted):**  
  Part B analyzes only $K = 4$. For fixed total tilt $\phi$ distributed across $K - 1$ orthogonal axes, $\|R u_k\|_1 = \cos\phi + \sqrt{K - 1}\sin\phi$, growing as $O(\sqrt{K})$: at $\phi = 5^\circ$, inflation rises from `1.147` ($K=4$) to `1.227` ($K=8$), `1.334` ($K=16$), `1.482` ($K=32$), and `1.606` ($K=50$). Simultaneously, passive hypercube corner visitation probability decays exponentially in $K$. Stage 1 should document this $O(\sqrt{K})$ scaling explicitly as a structural limitation of axis-aligned box discovery.
- **[REQUIRES_CLARIFICATION] Observation Noise Omitted:**  
  `prototype/ops_env.py:108–112` has **zero sensor observation noise** ($x = sM + o$). Under additive observation noise $\nu_t \sim \mathcal{N}(0, \sigma_{\text{obs}}^2 I)$, observed extremes exceed $[-b, b]^K$ by $\Theta(\sigma_{\text{obs}}\sqrt{2\log N})$ even at $\phi = 0^\circ$ and induce errors-in-variables attenuation in IRLS. Part B's derivations apply strictly to noiseless-observation / pre-clip-process-noise regimes unless extended.
- **[UNTESTED_ASSUMPTION] Oracle-Free Estimator for Candidate (a) (`sigma_geo`) Underspecified:**  
  §B.5 Candidate (a) proposes adding $\sigma_{\text{geo}}^2$ from "estimated orientation uncertainty" of `U_box`, but provides **no mathematical formula** for estimating `U_box` orientation uncertainty from neutral source data (without ground-truth $U^\star$). Must be specified mathematically (e.g., bootstrap/Hessian of post-clip MSE over $\mathfrak{so}(K)$) before Stage 2 implementation.
- **[UNTESTED_ASSUMPTION] Generalization Beyond Orthogonal Hypercubes:**  
  Candidates (a) and (b) assume the true constraint set is an orthogonal hypercube $[-b, b]^K$. For general convex polytopes, ellipsoids, or coupled inequalities ($a^\top s \le c$), the $O(K)$ `U_box` parameterization is structurally misspecified. Only Candidate (c) (empirical exceedance-rate null from source self-prediction) generalizes geometrically — and even Candidate (c) assumes target state-visitation support does not exceed source support.

---

## 3. Review C — Probability Calibration

- **[VERIFIED] Propositions C1–C3 (Score Taxonomy, Moving Null, `0.50` Imputation Distortion):**  
  `experiments/phase19g_stage_d.py:100–104` implements a fixed logistic transform `_prob_from_z`, not a model-native posterior. As $N$ increases (`40 → 80 → 120`), the abstained positive rate drops `10/50 (0.200) → 7/47 (0.149) → 2/42 (0.048)` (verified directly from raw Stage D JSON), mechanically inflating imputed all-trial ECE.
- **[METHODOLOGICAL_ERROR] Missing Log Loss (Negative Log-Likelihood):**  
  Exp-C evaluates Brier score and ECE, omitting **Log Loss (proper cross-entropy scoring rule)**, which is strictly more sensitive than Brier score to extreme confident errors (`p = 0.066` on a true positive or `p = 0.99` on a false positive). Must be added to Exp-C and `P19H-H5`.
- **[METHODOLOGICAL_ERROR] Base-Rate Shift & Small-Sample Overfitting in Calibration:**  
  Covered positive prevalence is `~27–32%` on `C1–C7b` vs `50%` on covered unseen shifts (`U1` vs `U2`). Unadjusted discriminative calibrators (`Platt/Beta/isotonic`) will fail under prior shift unless likelihood-ratio / prior-odds separation is used. Additionally, fitting 2D isotonic regression on only `20` correlated exploratory sources (`~30` positives per $N$) risks severe overfitting; Stage 2 should restrict to low-DOF parametric calibrators (1D/2D Platt or Beta) and explicitly specify the calibration-vs-model split and Mondrian conditioning for `C4_conformal_p`.
- **[METHODOLOGICAL_ERROR] Covered-Only Calibration Can Be Gamed by Abstention:**  
  Evaluating `ECE <= 0.06` only on covered trials without a minimum coverage constraint allows an overly conservative policy to achieve low ECE by abstaining on all ambiguous trials.

---

## 4. Review D — Abstention and Decision Theory

- **[VERIFIED] Proposition D1 (`C5` 35th-Percentile Clipping Breakdown):**  
  `models/probabilistic_diagnostics.py:652` uses `np.percentile(d2_dim, 35.0)` against unclipped predictions. Whenever clipping fraction $p_a > 0.65$, the 35th percentile is wall-clipped, misclassifying pure boundary tightening as dynamics incompatibility.
- **[VERIFIED] Structural Utility Masking (`models/transfer_decision.py:421–466`):**  
  Because `5/8` conditions (`C2, C3, C4, C7, C7b`) route identically regardless of `boundary_status`, aggregate 8-condition utility dilutes `C5`/`C6` changes by $8\times$.
- **[METHODOLOGICAL_ERROR] Incomplete 5-Way Uncertainty Distinction (Model Misspecification Unseparated):**  
  The proposed framework does **not** separate (5) *model misspecification* (nonzero bias $b_i$, non-hypercube constraints) from (1)–(4), and still collapses *insufficient evidence* (`low_alignment_snr`, `unverified_source_face`) and *genuine incompatibility* (`non_isomorphic_dynamics`, `degenerate_responsibilities`) into the single `INSUFFICIENT_EVIDENCE` label for `boundary_status`.
- **[REQUIRES_CLARIFICATION] `C5` Simulator Restart Artifact (`prototype/ops_env.py:148–151`):**  
  `collect_telemetry_log` draws restarts from `[-1.2, 1.2]^4` even when `C5` has `state_bound = 1.15` (`15.7%` out-of-box restarts). Exp-D must separate clipping caused by valid interior transitions from out-of-box restarts so conclusions are not confounded by a simulator quirk.

---

## 5. Review E — External Validity & Power Math

- **[VERIFIED] Exact Wilson & Clopper-Pearson Calculations:**  
  Independent exact checks confirm every entry in §E.1 (`0/20`: Wilson `0.16113`, CP `0.16843`; `0/73`: Wilson `0.04999`, CP `0.04928`; `0/75`: Wilson `0.04872`, CP `0.04800`; `0/189`: Wilson `0.01992`; `0/381`: Wilson `0.00998`).
- **[MATHEMATICAL_ERROR] Self-Contradiction & Low Power in `0/75` (or `<= 1/75`) Claim (`P19H-H7`):**  
  1. For `1/75`, the 95% Wilson upper bound is **`0.07173` (`> 0.05`)** and CP is **`0.07114` (`> 0.05`)** — contradicting `P19H-H7`'s wording "`0/75` (or `<= 1/75`) with 95% Wilson upper bound `< 0.05`."
  2. Requiring `0/75` has only **`47.1%` power** when true FPR is `1%` (`0.01`) and **`22.0%` power** when true FPR is `2%` (`0.02`); `>= 80%` power at `p = 0.01` requires **`n = 150`** (`k <= 2`, Wilson upper `0.0472`, power `80.9%`).
  3. Evaluating `C7` and `C7b` on the **same 75 source engrams** violates cross-condition independence and lacks multiplicity correction (at Bonferroni $\alpha/2$, `0/75` exact upper bound is `0.0568 > 0.05`).
- **[VERIFIED] H7 Idealization Critique & Stress Ladder:**  
  All 5 idealizations in `experiments/phase19g_stage_d.py:342–357` are accurately identified. However, the stress ladder still stays within 4D linear-Gaussian box environments (no nonlinear dynamics or sensor noise) and must specify MC replicate count $M$ and target budget $N = 120$ at Step 1.
