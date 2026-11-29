# Phase 19F — Stage C: Independent Constraint-Inference Mechanism Comparison & Stage D Recommendation

- **Experiment ID:** `CSP-P19F-STAGE-BC`
- **Machine-Readable Results:** [logs/phase19f/stage_bc_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19f/stage_bc_results.json)
- **Exploratory Seeds:** `9951–9965` ($n = 15$; zero modifications to `models/`)

---

## 1. 2×2 Constraint vs. Dynamics Separation Suite ($N = 40$)

| Condition | Boundary Changed? | Dynamics Changed? | Schema Rotated? | Expected Decision |
| :--- | :---: | :---: | :---: | :---: |
| **`C00_neither`** | No (`1.60`) | No | No | `UNCHANGED` |
| **`C10_bnd_only`** | **Yes (`1.15`)** | No | No | `CHANGED` |
| **`C01_dyn_only`** | No (`1.60`) | **Yes (`a=4` mutated)** | No | `UNCHANGED` |
| **`C11_both_same_sub`** | **Yes (`1.15`)** | **Yes (`a=4` mutated)** | No | `CHANGED` |
| **`C11_both_repr`** | **Yes (`1.15`)** | **Yes (`a=4` mutated)** | **Yes (Schema `C2`)** | `CHANGED` |

---

## 2. Independent Mechanism Benchmark Results ($n = 15$, $75$ Total Trials: $45$ Positive, $30$ Negative)

| Mechanism | TP / FP / FN / TN | Precision | Recall | F1 | FPR | FNR | Brier | 5-bin ECE | Mean Latency (steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_current_19e`** *(existing)* | `14 / 4 / 31 / 26` | `0.7778` | `0.3111` | `0.4444` | `0.1333` | `0.6889` | `0.4667` | `0.4667` | `40.69` |
| **`M1_direct_contact`** | `44 / 5 / 1 / 25` | `0.8980` | `0.9778` | `0.9362` | `0.1667` | `0.0222` | `0.0757` | `0.1008` | `12.11` |
| **`M2_transition_residual`** | **`45 / 6 / 0 / 24`** | `0.8824` | **`1.0000`** | **`0.9375`** | `0.2000` | **`0.0000`** | **`0.0562`** | **`0.0877`** | **`11.82`** |
| **`M3_reachability_support`** | `45 / 24 / 0 / 6` | `0.6522` | `1.0000` | `0.7895` | **`0.8000`** | `0.0000` | `0.1763` | `0.1823` | `10.00` |
| **`M4_action_contrast_truncation`** | `39 / 3 / 6 / 27` | **`0.9286`** | `0.8667` | `0.8966` | **`0.1000`** | `0.1333` | `0.0976` | `0.0960` | `16.22` |

### Per-Condition Breakdown (`CHANGED` count out of `15` seeds)

| Mechanism | `C00_neither` *(exp 0)* | `C10_bnd_only` *(exp 15)* | `C01_dyn_only` *(exp 0)* | `C11_both_same_sub` *(exp 15)* | `C11_both_repr` *(exp 15)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`M0_current_19e`** | `0/15` | `7/15` | `4/15` | `3/15` | `4/15` |
| **`M1_direct_contact`** | `1/15` | **`15/15`** | `4/15` | **`15/15`** | `14/15` |
| **`M2_transition_residual`** | `2/15` | **`15/15`** | `4/15` | **`15/15`** | **`15/15`** |
| **`M3_reachability_support`** | `13/15` *(fail!)* | `15/15` | `11/15` *(fail!)* | `15/15` | `15/15` |
| **`M4_action_contrast_truncation`** | **`1/15`** | **`15/15`** | **`2/15`** *(best!)* | **`15/15`** | `9/15` |

---

## 3. Complementarity & Failure Analysis

1. **Failed Mechanism Recorded — `M3_reachability_support` (REJECTED):**
   - `80.0%` FPR on Stage C (`13/15` FP on `C00_neither`, `11/15` FP on `C01_dyn_only`) and `73.3%` FPR on Stage B. Pure state support fails because finite 40-step trajectories rarely visit every corner of `[-1.6, 1.6]^4`, causing `M3` to confuse finite sampling sparsity with a tightened wall. **Excluded from Stage D.**
2. **Exact Complementary Trade-Off Between `M2` and `M4`:**
   - **`M2_transition_residual`** dominates on **recall (`100.0%`, `45/45` TPs)**, **combined rotated shifts (`15/15` on `C11_both_repr`, catching `6` unique TPs missed by `M4`)**, **calibration (`Brier = 0.056`, `ECE = 0.088`)**, and **detection latency (`11.82` steps)** — because face-level signed clipping residuals normalized by interior noise floor remain sharp even under small Procrustes alignment error.
   - **`M4_action_contrast_truncation`** dominates on **specificity / dynamics-vs-constraint separation (`FPR = 10.0%`, only `2/15` FP on `C01_dyn_only` and `1/15` FP on `C00_neither`, `P = 92.9%`)** and **Stage B calibration (`Brier = 0.030, ECE = 0.039`)** — because comparing wall-directed truncation against interior displacement error directly enforces $\text{Dynamics} \neq \text{Constraints}$.
   - **`M1_direct_contact`** is nearly subsumed by `M2` (`M1` contributes `0` unique TPs over `M2`, while `M2` catches `1` unique TP over `M1` with better Brier `0.056 vs 0.076`).

---

## 4. Evidence-Backed Recommendation for Stage D Architecture (Not Yet Implemented)

We recommend implementing a clean, standalone **`ConstraintInferenceModule`** (`models/constraint_inference.py`, feature-flagged and zero breaking changes) following the two-stage decoupled architecture:

1. **Stage 1 — Constraint Inference (`infer_constraints`):**
   - Filter out mutated actions first via 25th-percentile interior residual (`act_ok`) so dynamics changes (`C01_dyn_only`) cannot corrupt constraint estimation.
   - Estimate per-face constraint bounds $\hat{g}_{k,+}(z) = (z U)_k - \hat{u}_k \le 0$, $\hat{g}_{k,-}(z) = \hat{l}_k - (z U)_k \le 0$ together with per-face probe counts $n_{\text{probes}, k}$ and interior residual scale $\hat{\sigma}_{\text{int}, k}$.
2. **Stage 2 — Comparative Boundary-Shift Diagnosis (`diagnose_boundary_shift`):**
   - **Observability Gate:** If total outer-region probes $< 4$, output **`INSUFFICIENT_EVIDENCE`** ($p = 0.50$) rather than guessing (`100%` verified on `B3_zero_contact`).
   - **Evidence Fusion (`M2 + M4`):** Combine `M2`'s face-level one-sided residual $z$-score (for `100%` recall and `C11_both_repr` robustness) with `M4`'s wall-vs-interior action-contrast truncation check (to cut `C01_dyn_only` false positives in half), outputting calibrated $p_{\text{changed}} \in [0, 1]$ and 3-way decision `{CHANGED, UNCHANGED, INSUFFICIENT_EVIDENCE}`.
3. **Stage E Independent Confirmation (After Approval):**
   - Preregister hypotheses on fresh disjoint confirmatory seeds `391–410` ($n = 20$), verifying F1, FPR, FNR, zero-contact abstention accuracy, Brier/ECE calibration, detection latency, and downstream operational score on `C5`/`C6` vs unmodified Phase 19E.
