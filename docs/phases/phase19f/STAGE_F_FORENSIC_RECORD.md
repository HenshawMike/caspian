# Phase 19F Stage F (`CSP-P19F-E002`) — Independent Forensic Audit & First-Principles Root-Cause Analysis

## 1. Pillar A — Legitimacy Audit ("Fake vs. Legit")

1. **Zero Data / Target Leakage & Semantic Purity (`LEGIT`):**
   - `ast_leakage_audit_phase19()` returned **`0` violations** across `models/` and `prototype/`.
   - Neither `ConstraintInferenceModule` nor `TransferDecisionEngine` accesses hidden environment labels, ground-truth bounds (`state_bound`), cluster names, or oracle transition matrices.
   - Pre-registration commit `7f23a46142f4a2472b23830870ac4f91ffabeed8` was locked strictly prior to running confirmatory seeds `421–440`.
2. **Real Computation, Determinism & Seed Independence (`LEGIT`):**
   - `determinism_max_diff = 0.0` across all 20 confirmatory seeds.
   - All 20 confirmatory seeds (`421–440`) produced distinct trajectories, distinct per-seed downstream scores (`246.89` scratch mean vs `270.06` `M6` mean, `95% CI [+16.62, +30.33]`), and genuine gradient/OLS parameter updates.
3. **Negative-Control & Honest Reporting (`LEGIT`):**
   - Zero-contact negative control (`B3_zero_contact`) achieved **`40/40` (`100.0%`) `INSUFFICIENT_EVIDENCE`** abstention (never falsely collapsing to `UNCHANGED`).
   - Non-isomorphic negative control (`C7_non_isomorphic`) achieved **`0/20` (`0.0%`) negative transfer**.
   - Both unmet hypotheses (`P19F-F-H1` and `P19F-F-H2`) are reported honestly without post-hoc threshold tuning or overwriting of `logs/phase19f/p19f_stage_f_confirmatory_results.json`.
4. **Historical Artifact Integrity (`LEGIT`):**
   - Zero modifications to Phase 19D, 19E, or 19F Stage B–E logs (`logs/phase19*`) or permanent reports (`docs/CSP-P19*.docx`, including `docs/CSP-P19F-E001.docx`).

---

## 2. Pillar B — First-Principles Root-Cause Analysis of Unmet Criteria

### 2.1 Root Cause of `P19F-F-H1` (`NOT MET`: `bnd_F1 = 0.6981`, `C7 FPR = 0.40`, `C7 INSUFF = 0.60`)

Isolating all 29 false positives of `M6` across the 160 downstream trials (`C1–C7b`, $n = 20$) reveals two distinct mathematical causes:

1. **Unnormalized MSE Override in the Compatibility Gate (`14/29` FPs: `8/20` on `C7_non_isomorphic`, `6/20` on `C7b_reconstruct`):**
   - Across **all `20/20` (`100%`)** seeds of both `C7_non_isomorphic` and `C7b_reconstruct`, the variance-normalized Mahalanobis compatibility `raw_f_compat` was strictly `<= 0.25 < 0.50` (`min = 0.00, max = 0.25`).
   - However, `M6` computed `f_compat_gate = max(raw_f_compat, f_compat_interior)` where `f_compat_interior` used an **unnormalized fixed MSE threshold (`median_mse_thresh = 0.025`)**. On 8/20 `C7` seeds (`423, 427, 428, 429, 430, 431, 433, 435`) and 6/20 `C7b` seeds (`421, 426, 427, 429, 430, 437`), PCA projection variance shrinkage along 2 of 4 actions caused raw unnormalized MSE to dip below `0.025`, falsely overriding `raw_f_compat = 0.00`!
   - **First-Principles Solution (for Phase 20):** Never override a Mahalanobis compatibility metric with an unnormalized MSE threshold. Compute **variance-normalized interior-median Mahalanobis compatibility** using the source model's own covariance `(Q_epi + cov_trans)` (the exact same scale as `raw_f_compat`, taking the lower-50% median per action instead of the mean to reject wall-clipped tails while remaining scale-invariant on non-isomorphic worlds).

2. **Unaccounted Procrustes Alignment Variance on Pure Representation Shifts (`11/29` FPs on `C2_repr_only`):**
   - On `C2_repr_only` (rotated/offset telemetry schema with unchanged `state_bound = 1.60`), `M4`, `M5`, and `M6` all incurred `11/20` FPs (`M2` incurred `18/20`).
   - Fitting a 4D target PCA basis on only $N = 40$ transitions and aligning via orthogonal Procrustes $(Q, c)$ introduces finite-sample alignment jitter ($\sim 0.15\text{–}0.25$ in box-normal coordinates) that exceeds the nominal interior noise scale `sigma_int ~ 0.05`.
   - **First-Principles Solution (for Phase 20):** When `repr_shift == True`, inflate the per-face noise floor $\sigma_{\text{int}, k}$ by the observed Procrustes alignment residual standard deviation ($\sigma_{\text{eff}, k} = \sqrt{\sigma_{\text{int}, k}^2 + \sigma_{\text{align}, k}^2}$) so finite-sample alignment jitter is not misread as boundary tightening.

*(Note: Across `C1, C3, C4, C5, C6`, `M6` was clean: `C1 = 1/20 FP`, `C3 = 2/20 FP`, `C4 = 1/20 FP`, `C5 = 20/20 TP (100%)`, `C6 = 17/20 TP (85%)`.)*

### 2.2 Root Cause of `P19F-F-H2` (`NOT MET`: Stage C `F1 = 0.8833` MET, `FPR = 0.175` vs `<= 0.15`, `C01_FP = 5/20` vs `<= 0.15`)

- `M6` met the Stage C F1 threshold (`0.8833 >= 0.85`), but missed `FPR <= 0.15` by a single trial (`7/40 = 0.175` vs `6/40 = 0.150`), driven by `5/20` (`0.25`) FPs on `C01_dyn_only` (identical across `M4`, `M5`, and `M6`).
- **Root Cause:** On `C01_dyn_only`, action `a=4` is mutated, and the 25th-percentile interior filter (`interior_sq_thresh = 0.04`) occasionally passes `a=4` when its mutated trajectories overlap source trajectories near the origin on a 40-step sample.
- **First-Principles Solution (for Phase 20):** Reuse `TransferDecisionEngine`'s variance-normalized per-action compatibility mask (`act_decs[a] == "TRANSFER"`) to exclude mutated actions from constraint inference instead of a fixed `0.04` 25th-percentile heuristic.
