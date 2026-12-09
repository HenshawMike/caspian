# Phase 19C (`CSP-P19C-E001`) — Stage A: First-Principles Mathematical Decomposition

- **Parent Experiments:** Phase 19 ([docs/CSP-P19-E001.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/CSP-P19-E001.docx)) & Phase 19B ([docs/CSP-P19B-E001.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/CSP-P19B-E001.docx), untouched & preserved)
- **Target Failure Addressed:** Unresolved `P19B-H4` failure on **S2 (`Cluster_C`):** simultaneous boundary tightening (`state_bound: 1.60 -> 1.15`) + single-action mutation (`a = 3`) at $N = 40$ transitions (`104.30` vs `scratch_caspian = 110.54`, $\text{CVaR}_{20\%} = 15.70$ vs `19.08`).
- **Stage A Status:** **First-Principles Mathematical Analysis ONLY.** No changes have been made to `models/`, `prototype/`, or any prior experiment logs.

---

## 1. Empirical Forensic Decomposition of S2 (`seeds 271–290`, $n = 20$)

Read-only forensic instrumentation of unmodified `CaspianWorldModel` ([models/world_model.py](file:///home/henshawmike/Projects/Project_Caspian/models/world_model.py#L457-L791)) across all 20 Phase 19B confirmatory seeds on `Cluster_C` (`N = 40`, where **only `a = 3`** is physically mutated) uncovered **three exact mathematical failure mechanisms**:

| Forensic Quantity on `S2_partial_bnd` (`seeds 271–290`) | Observed Value | Ground-Truth Expectation |
| :--- | :---: | :---: |
| Ground-truth boundary clipping rate by action (`a = 0..4`) | `[3.0%, 36.2%, 74.0%, 31.8%, 27.9%]` | `a = 2` hits the `1.15` wall on **74.0%** of transitions |
| False `RECONSTRUCT` rate by action (`out of 20`) | `[1, 4, 13, 9, 3]` | Only `a = 3` (`20/20`) should be reconstructed; `a = 2` was falsely rejected on **65%** (`13/20`) of seeds |
| False `ADAPT` downgrade rate by action (`out of 20`) | `[9, 6, 1, 7, 10]` | Unchanged actions `0, 1, 2, 4` should be `TRANSFER`ed |
| Procrustes orthogonal alignment error $\|\hat{Q} - Q_{\text{true}}\|_F$ | **Mean `0.8602`, Median `0.8834`, Max `2.1538`** | Near `0.0` (`< 0.25`); **`8/20` seeds had $\|\hat{Q} - Q_{\text{true}}\|_F > 1.0$** |
| Exact 1D reflection mismatch ($\det(\hat{Q}) \cdot \det(Q_{\text{true}}) < 0$) | **`3 / 20` seeds (`2.015–2.154`)** | `0 / 20` seeds |
| Mixed-precision covariance ratio ($\max_{a \in \text{REC}} \operatorname{tr}\Sigma_a / \text{med}_{a' \in \text{TR}} \operatorname{tr}\Sigma_{a'}$) | **Median `43.0x`, Max `562.2x`** (`17/20` seeds) | Balanced (`~1x–4x`) |

---

## 2. Fundamental Mathematical Truths & Challenged Assumptions

### Truth 1 — Orthogonal Procrustes Requires Full-Rank Interventional Span ($r = K$) or Explicit Reflection Completion
- **Existing Assumption (Challenged):** In `_align_source_dynamics_procrustes()` ([models/world_model.py](file:///home/henshawmike/Projects/Project_Caspian/models/world_model.py#L510-L515)), Leave-One-Action-Out computes $M_p = \Delta_{\text{src}}[\text{sub}]^T \Delta_{\text{tgt}}[\text{sub}] \in \mathbb{R}^{K \times K}$ and sets $Q_{\text{cand}} = U_p V_p^T$.
- **Why This Fails Mathematically:** With $A = 5$ discrete actions ($A - 1 = 4$ interventional actions) in latent dimension $K = 4$, dropping 1 mutated action leaves $|\text{sub}| = 3 < K = 4$ vectors. Therefore:
  $$\operatorname{rank}(M_p) \le 3 < 4 \implies \sigma_4(M_p) = 0$$
  On any rank-$(K-1)$ matrix, **both** orthogonal completions
  $$Q^{(+)} = U_p V_p^T \quad \text{and} \quad Q^{(-)} = U_p \operatorname{diag}(1, \dots, 1, -1) V_p^T$$
  achieve the **exact same** Procrustes objective on `sub`, differing by a reflection $2 u_K v_K^T$ ($\|Q^{(+)} - Q^{(-)}\|_F = 2.0$)! In `Cluster_C`, the 3 unmutated interventional actions `{a=1, a=2, a=4}` have zero component along thermal state $s_1$, so $s_1$ is *literally* $\ker(M_p)$. Evaluating only $Q^{(+)}$ leaves the sign of $s_1$ arbitrary, flipping $s_1 \mapsto -s_1$ whenever $\det(U_p V_p^T)$ disagrees with $Q_{\text{true}}$.
- **Fundamental Resolution:** Although the 3 interventional vectors cannot resolve the sign of $\ker(M_p)$, the **coupled state drift matrix** $D_0 = A_{\text{dyn}} - I$ (e.g., load-to-thermal coupling $A_{1,0} = 0.18$ and thermal-to-cache coupling $A_{3,1} = -0.10$) **does** break the sign symmetry! Testing **both** $Q^{(+)}$ and $Q^{(-)}$ against the full multi-action transition residuals uniquely identifies the true orientation in $O(K)$.

### Truth 2 — Clipped Boundary Transitions Violate Linear Shift Equivariance; Coordinate-Wise Median Breaks Above 50% Clipping
- **Existing Assumption (Challenged):** Lines 493 and 547 of [models/world_model.py](file:///home/henshawmike/Projects/Project_Caspian/models/world_model.py#L489-L547) estimate target action shifts via `np.median(dZ_rel[ia], axis=0)` and score candidate $(Q, c)$ pairs via the **60th percentile** of unclamped squared residuals `np.percentile(sq_err, 60.0)`.
- **Why This Fails Mathematically:**
  1. For a box-projected transition $z_{t+1} = \Pi_{\mathcal{B}}(z_t + D_a z_t + b_a)$, the observed displacement $\Delta z = z_{t+1} - z_t$ equals the true linear displacement $D_a z_t + b_a$ **if and only if** $z_{t+1} \in \operatorname{int}(\mathcal{B})$.
  2. When action `a = 2` clips on **`74.0%`** of transitions, the breakdown point of the sample median (`50%`) is exceeded — so `median(dZ_rel)` is a biased, wall-truncated vector!
  3. Worse, scoring $(Q, c)$ at the **60th percentile** of unclamped squared error across all $N = 40$ transitions (where `~35%` of all transitions are boundary-clipped AND `~20%` belong to mutated `a = 3` $\implies$ `~55%` total non-interior/mutated transitions!) puts the 60th percentile *inside the corrupted tail*, actively penalizing the true $Q_{\text{true}}$!
- **Fundamental Resolution (Correction A — Boundary-Aware, Reflection-Complete Procrustes):**
  1. **Unsupervised Interiority Filtering (Zero Oracle Knowledge):** In target latent coordinates $Z$, a transition $(z_t, a_t, z_{t+1})$ that hits a physical box wall lies near the extreme boundary of the empirical support of $Z_{\text{next}}$ (or has abnormally small step-norm along the action direction). Specifically, compute an unsupervised **interiority score** from the normalized distance of $z_{t+1}$ to the empirical coordinate-wise hull (or PCA-aligned quantile box $[q_{5\%}, q_{95\%}]$) and compute `delta_tgt[a-1]` using the **top-interior subset** (e.g., upper 50% most-interior transitions of action $a$, or minimum-norm residual selection) rather than all clipped samples.
  2. **Signed-Reflection Completion ($\det = \pm 1$):** Whenever $|\text{sub}| < K$ (or $\sigma_K(M_p) < 0.15 \sigma_1(M_p)$), generate **both** $Q^{(+)} = U_p V_p^T$ and $Q^{(-)} = U_p \operatorname{diag}(1, \dots, 1, -1) V_p^T$.
  3. **Interior-Quantile Candidate Scoring (30th Percentile):** Score every candidate $(Q, c)$ at the **30th percentile** (instead of 60th percentile) of squared residuals so up to `70%` combined boundary-clipping + action-mutation contamination cannot corrupt candidate selection, and restrict the 40-step orthogonal Adam refinement to interior inliers.
  4. **Leave-Two-Out Fallback (if $A - 1 \ge 4$):** Keep all-valid + leave-one-out subsets; with interiority-filtered `delta_tgt` + signed-reflection completion, `a = 2` is no longer corrupted, so dropping only mutated `a = 3` yields an exact, reflection-resolved $Q \approx Q_{\text{true}}$.

### Truth 3 — Mixed-Precision Bayesian Posteriors Induce Sample-Size Bias in Risk-Averse Planning
- **Existing Assumption (Challenged):** In `AutonomousPlanner.plan_action()` ([models/planner.py](file:///home/henshawmike/Projects/Project_Caspian/models/planner.py#L55-L60)), all candidate sequences are ranked by
  $$J(\mathbf{a}) = \sum_{h=0}^{H-1} \gamma^h \Big(\hat{\Delta e}_h(\mathbf{a}) - \beta \, \sigma_{\text{total}, h}(\mathbf{a})\Big)$$
  using raw uncalibrated $\Sigma_{a,k}$ directly from `_evaluate_selective_transfer()`.
- **Why This Fails Mathematically:** In a homogeneous model (`scratch_caspian`), every action $a \in \{0, \dots, A-1\}$ is estimated from $n_a \approx N / A$ transitions, so epistemic variances scale uniformly as $\operatorname{tr}(\Sigma_a) = O(A / N)$ and $-\beta \sigma_h$ acts as a balanced state-space regularizer. In a **selectively transferred** model, however, transferred actions have $N_{\text{src}} / A \approx 70$ effective samples whereas reconstructed actions have $n_a \approx N_{\text{tgt}} / A \approx 8$ samples (nearly singular Gram matrix $\Psi_a^T \Psi_a \in \mathbb{R}^{5 \times 5}$), creating a **`43x` median (`562x` max) epistemic variance ratio**! Under $\beta > 0$, this sample-size disparity is indistinguishable from physical hazard, causing the planner to systematically avoid genuinely useful reconstructed actions.
- **Fundamental Resolution (Correction B — Principled Mixed-Precision Uncertainty Calibration):**
  - Distinguish **two distinct roles of uncertainty**:
    1. *Monitoring / OOD / Surprise detection:* requires the true raw posterior variance $\Sigma_a^{\text{raw}}$.
    2. *Comparative action selection in mixed-precision transfer:* when both `TRANSFER`ed and `RECONSTRUCT`ed actions coexist in the same engram, normalize/bound the **epistemic planning covariance** of reconstructed actions to at most $\kappa_{\max} \cdot \operatorname{median}_{a' \in \text{TRANSFER}} \operatorname{tr}(\Sigma_{a'})$ ($\kappa_{\max} = 4.0$, i.e., $2\times$ standard deviation ratio), preserving risk aversion against genuinely uncertain trajectories while preventing `43x–562x` sample-size suppression.

---

## 3. Potential Side Effects & Interaction Risks to Test

Fixing one mechanism can degrade another. Phase 19C explicitly tests four potential failure interactions:
1. **Does 30th-percentile scoring + reflection completion cause false-positive transfer on S3 (`Cluster_D` incompatible)?** If 30th-percentile scoring is too permissive, could a spurious $Q$ match 30% of incompatible transitions? *(Mitigated because the per-action Mahalanobis gate still tests every action independently; tested directly on S3!)*
2. **Does interiority filtering degrade S1 (`Cluster_B` representation shift) when no boundary shift occurs?** Using fewer samples for `delta_tgt` could increase variance on clean S1 shifts. *(Tested directly on S1!)*
3. **Does Correction B ($\kappa_{\max} = 4.0$ covariance cap) cause overconfident planning on truly noisy reconstructed actions in S2 or S3?** *(Tested via both mean score and $\text{CVaR}_{20\%}$ on S2 and S3!)*
4. **Do Corrections A and B interact constructively or destructively?** Because Correction A reduces false `RECONSTRUCT` flags (e.g., on `a = 2`), fewer actions need Correction B, while on genuinely mutated `a = 3`, Correction B prevents planning suppression after Correction A accurately isolates `a = 3`. The **2×2 factorial design** (`V0`, `V1_A_only`, `V2_B_only`, `V3_A_and_B`) directly measures main effects and interaction!
