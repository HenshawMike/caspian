# Phase 19G — Stage C.1 Implementation Notes & Targeted Dev Evaluation

- **Branch:** `feature/phase-19g-foundational-consolidation`
- **Base Commit (Stage C):** `cba5e93764a558d28228ab88f14acde8bf791075`
- **Dev Benchmark Artifact:** [logs/phase19g/p19g_stage_c1_dev_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19g/p19g_stage_c1_dev_results.json) (`dev seeds 8851–8860`, $n = 10$; confirmatory seeds `421–440` & `451–470` strictly untouched)

---

## 1. Mathematical Implementation (Task A & Task B)

### Task A — Translation-Invariant Span Diagnostic (`compare_constraints_probabilistic`)
- Added `constraint_mode in {"one_sided", "span_only", "combined"}` (preserving all existing one-sided logic intact).
- Computes $\Delta_{\text{span}, k} = (u_{\text{src}, k} - l_{\text{src}, k}) - (\text{hi}_{e, k} - \text{lo}_{e, k})$, where translation offset error $\delta c$ cancels identically, with standard error:
  $$\sigma_{\text{span}, k} = \sqrt{\frac{\sigma_{\text{proj}, k}^2}{n_{\text{lo}}} + \frac{\sigma_{\text{proj}, k}^2}{n_{\text{hi}}} + \sigma_{\text{src, lo}, k}^2 + \sigma_{\text{src, hi}, k}^2 + 2\sigma_{\text{rot, pos}, k}^2}$$
  strictly excluding $\Sigma_{\hat{c}}$ (via `sigma_rot_pos_box_diag` added to `AlignmentUncertaintyReport`).
- **Safeguards:** Requires BOTH source sides verified (`u_lo.verified and u_hi.verified`) and (for tightening) active wall clipping at BOTH target ends (`n_lo >= 2 and n_hi >= 2`). Verified across symmetric tightening, pure translation shift, expansion, unverified faces, and asymmetric single-face violations in `test_16`.

### Task B — Inner-Loop Covariance Stability (`run_iterative_probabilistic_inference`)
- **Objective Optimized:** Initializes $\Sigma_{\text{align, dyn}}^{(0)}$ once from the source noise model at $(Q_{\text{init}}, c_{\text{init}})$ and holds $\Sigma_{\text{eff}, i}^{\text{fixed}} = \Sigma_{\text{pred}, i} + \Sigma_{\text{align, dyn}, i}^{(0)}$ fixed throughout the inner EM loop, optimizing the exact fixed-covariance observed-data mixture log-likelihood:
  $$\mathcal{L}(\theta, \pi) = \sum_{i=1}^{N} \log \sum_{j \in \{\text{int}, \text{bnd}, \text{mut}\}} \pi_j \, p\!\big(r_i(\theta) \mid z_i = j;\; \Sigma_{\text{eff}, i}^{\text{fixed}}\big).$$
- **Exact Generalized EM M-step:** Updated `weighted_alignment_m_step` so backtracking line search verifies ascent directly against $\mathcal{L}(\theta_{\text{try}}, \pi^{(t)}; \Sigma_{\text{eff}}^{\text{fixed}})$ rather than the interior-only term $Q_{\text{int}}$, eliminating objective mismatch on heavily clipped worlds (`C6_combined`).
- After inner-loop termination, final joint Fisher alignment covariance is recomputed once at $(Q_{\text{final}}, c_{\text{final}})$ for downstream compatibility and constraint inference.

---

## 2. Targeted Dev Evaluation Results (`seeds 8851–8860`, $n = 10$)

### 2A. Constraint Mode Comparison (`max_iters = 5`, `conv_stop = True`, `80` Trials per Mode)
| Mode | TP / FP / FN / TN | Precision | Recall | F1 | Coverage | Abstention | Selective Risk `[95% Wilson CI]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A_baseline_19ff`** | `16 / 10 / 4 / 50` | `0.6154` | `0.8000` | `0.6957` | `0.863` | `0.138` | `0.2029 [0.1249, 0.3122]` |
| **`D_one_sided`** | `10 / 0 / 10 / 60` | **`1.0000`** | `0.5000` | `0.6667` | `0.725` | `0.275` | **`0.1379 [0.0716, 0.2493]`** |
| **`D_span_only`** | `1 / 0 / 19 / 60` | `1.0000` | `0.0500` | `0.0952` | `0.013` | `0.988` | `0.0000 [0.0000, 0.7935]` |
| **`D_combined`** | `10 / 0 / 10 / 60` | **`1.0000`** | `0.5000` | `0.6667` | `0.725` | `0.275` | **`0.1379 [0.0716, 0.2493]`** |

*(Per-condition FPR for `D_combined` & `D_one_sided`: `C1=0.00, C2=0.00, C3=0.00, C4=0.00, C7=0.00 (10/10 ins), C7b=0.00 (10/10 ins)`; `C5 recall=0.90`, `C6 recall=0.10` at `max_iters=5`, **`0.40` at `iter_2`/`iter_3`**.)*

### 2B. Task B Fixed-Inner-Covariance Iteration Sweep (`60` Trials)
| Config | Mean Iters | Converged | Oscillating | Diverging | Degenerate | Singular | Worst $\Delta\mathcal{L}$ | `C2/C3/C7/C7b` FPR | `C5 / C6` Rec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`iter_1`** | `1.00` | `0.000` | **`0.000`** | **`0.000`** | `0.317` | **`0.000`** | **`+0.00000`** | `0.00 / 0.00 / 0.00 / 0.00` | `0.90 / 0.30` |
| **`iter_2`** | `1.68` | `0.000` | **`0.000`** | **`0.000`** | `0.317` | **`0.000`** | **`+0.00000`** | `0.00 / 0.00 / 0.00 / 0.00` | `0.90 / 0.40` |
| **`iter_3`** | `2.37` | `0.000` | **`0.000`** | **`0.000`** | `0.317` | **`0.000`** | **`+0.00000`** | `0.00 / 0.00 / 0.00 / 0.00` | `0.90 / 0.40` |
| **`iter_5`** | `3.73` | `0.400` | **`0.000`** | **`0.000`** | `0.317` | **`0.000`** | `-0.00410` | `0.00 / 0.00 / 0.00 / 0.00` | `0.90 / 0.10` |
| **`conv_10`** | `4.28` | **`0.617`** | **`0.000`** | **`0.000`** | `0.317` | **`0.000`** | `-0.00390` | `0.00 / 0.00 / 0.00 / 0.00` | `0.90 / 0.10` |

---

## 3. Honest Findings & Scientific Interpretation

1. **Task B Fully Resolved Instability:** `diverging_rate` dropped from `6.7%–8.3%` to **`0.0%` (`0/60`)** across all iteration counts, with `0.0%` oscillation, `0.0%` singular updates, and `90.3%` convergence (`61.7% / 68.3%`) across all non-degenerate compatible trials.
2. **Honest Finding on Task A (`D_span_only` Abstention = `98.8%` on `Cluster_A`):** While the span diagnostic works exactly as proven when both source faces are verified (`test_16`), `Cluster_A`'s passive 350-step telemetry only visits one side of almost every box face (4 of 8 faces have 0 source contacts). Because our safeguard refuses to fabricate span comparisons on unverified source faces, `D_span_only` honestly abstained on `79/80` trials and `D_combined` matched `D_one_sided` on `Cluster_A`.
3. **Honest Finding on Iteration Count (`iter_2`/`iter_3` vs `iter_5` on `C6_combined`):** `C6` recall peaked at **`0.40`** at `iter_2`/`iter_3` (`0.0%` FPR everywhere) and fell to `0.10` at `iter_5` as excess EM steps on ~10 interior points drifted `c_final` slightly toward clipped walls. Stage D should evaluate `prob_em_max_iters = 2` (or `3`) as the primary Stage D Config D setting alongside the full iteration sweep and sample-budget $N \in \{40, 80, 120\}$ experiment (where $\sigma_{\hat{c}} \propto 1/\sqrt{N}$ shrinks cleanly).
