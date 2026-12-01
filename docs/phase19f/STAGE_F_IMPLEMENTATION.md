# Phase 19F Stage F — Implementation Report (`M6` Compatibility-Gated Constraint Diagnosis)

## 1. First-Principles Architectural Correction (Stage F1)

Comparative constraint diagnosis tests whether target constraints $\mathcal{C}_t = \{z : g_t(z) \le 0\}$ differ from source constraints $\mathcal{C}_s = \{z : g_s(z) \le 0\}$ by projecting target transitions into the source latent coordinate frame via an orthogonal Procrustes map $(Q, c) \in O(K) \times \mathbb{R}^K$.

This comparison is **structurally identifiable if and only if** a valid dynamics isomorphism exists between source and target ($f_{\text{compat}} \ge f_{\min}$, with $f_{\min} = 0.50$). When $f_{\text{compat}} < f_{\min}$ (e.g., `C7_non_isomorphic`), $(Q, c)$ is ill-posed and comparative boundary testing conflates structural non-isomorphism with boundary truncation.

## 2. Exact Source Modifications

1. **[models/constraint_inference.py](file:///home/henshawmike/Projects/Project_Caspian/models/constraint_inference.py):**
   - Added backward-compatible `reason: str = ""` field to `ConstraintDiagnosisReport` (`boundary_constraint_changed`, `sufficient_evidence_unchanged`, `insufficient_boundary_contact`, `incompatible_representation`).
   - Added `mechanism: str = "m5"` selector (`"m2"`, `"m4"`, `"m5"`) to `ConstraintInferenceModule.__init__` so `M2`, `M4`, `M5`, and `M6` share a single auditable codebase.
   - Added `compute_interior_compatibility(src_wm, eid_src, Z_t_in_src, A_t, Z_n_in_src, median_mse_thresh=0.025)`: evaluates the **median** (50th-percentile) per-action transition MSE in aligned source coordinates. Exploratory smoke testing (`9971–9975`) revealed that naive mean-residual `f_compat` collapses on tightened-boundary worlds (`C6`, `B1`) because 30–50% of transitions clip at the new wall; interior-median compatibility excludes wall-clipped tails while remaining `< 0.50` on genuinely non-isomorphic worlds (`C7`, `C7b`).
   - Added `diagnose_from_aligned_latents(...)` and optional `f_compat: Optional[float] = None, min_compat_frac: float = 0.50, aligned_src_latents=None` to `ConstraintInferenceModule.diagnose(...)`. When `f_compat is not None and f_compat < min_compat_frac`, comparative alignment and face scoring are **skipped completely** and `INSUFFICIENT_EVIDENCE` (`prob_changed=0.50`, `confidence=0.50`, `reason="incompatible_representation"`) is returned explicitly without collapsing to `UNCHANGED`.

2. **[models/transfer_decision.py](file:///home/henshawmike/Projects/Project_Caspian/models/transfer_decision.py):**
   - Added backward-compatible `boundary_status: str = "UNCHANGED"` and `boundary_reason: str = "legacy_heuristic"` to `TransferDecisionReport`.
   - Added opt-in feature flags `compatibility_gated_constraint_inference: bool = False` and `constraint_mechanism: str = "m5"` to `TransferDecisionEngine.__init__` (defaults preserve Phase 19D, 19E, and 19F Stage E bit-for-bit).
   - When `compatibility_gated_constraint_inference=True` (**M6**), passes `f_compat` and `min_compat_frac` into `ConstraintInferenceModule.diagnose(...)`, preserves explicit 3-way `boundary_status` (`CHANGED | UNCHANGED | INSUFFICIENT_EVIDENCE`), and routes incompatible worlds (`f_compat < min_compat_frac`) cleanly to `REJECT` / `RECONSTRUCT` with zero negative transfer.

3. **[tests/test_phase19f_stage_f.py](file:///home/henshawmike/Projects/Project_Caspian/tests/test_phase19f_stage_f.py):**
   - Verifies compatibility gate abstention without executing comparative alignment, zero-contact abstention preservation, downstream `C7_non_isomorphic` & `C5_bnd_only` integration, backward compatibility of default flags, determinism across `M2/M4/M5/M6`, and `0` AST semantic firewall violations.

4. **[experiments/phase19f_stage_f.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase19f_stage_f.py):**
   - Unified runner evaluating `M0, M2, M4, M5, M6, M6_m2` across isolated Stage B, isolated Stage C + Non-Isomorphic, and integrated downstream 7-condition transfer (`C1–C7`).

