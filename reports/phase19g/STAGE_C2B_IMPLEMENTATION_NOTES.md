# Phase 19G — Stage C.2b Implementation Notes: Exact Mixture-Prior & ECM Monotonicity

- **Branch:** `feature/phase-19g-foundational-consolidation`
- **Base Commit (Stage C.1):** `55ef287475110b8c12ccbd007b25172a80fb75c6`
- **Dev Prior-Sensitivity Artifact:** [logs/phase19g/p19g_stage_c2b_dev_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19g/p19g_stage_c2b_dev_results.json) (`dev seeds 8851–8860`, $n = 10$; locked confirmatory seeds `421–440` and `451–470` strictly untouched)

---

## 1. Exact Mathematical Correction (Tasks A, B, C)

1. **Zero Internal Rounding & Full Float64 Simplex Validation (`validate_simplex_weights`):**
   - Removed `round(..., 4)` and independent `np.clip(..., 0.02, 0.96)` from internal optimization state `pi_cur` in `models/probabilistic_diagnostics.py`.
   - Enforced full float64 precision (`max_simplex_err = 2.22e-16` across all 720 dev runs).
2. **Symmetric Dirichlet-MAP Mixture-Weight Update (`dirichlet_map_pi_update`, `dirichlet_log_prior`):**
   $$\pi_j^{(t+1)} = \frac{\sum_{i=1}^{N} r_{i,j}^{(t)} + (\alpha - 1)}{N + 3(\alpha - 1)}, \qquad \alpha \ge 1.0.$$
   - **Rare / Empty Classes:** At $\alpha = 1.00$ (unregularized MLE), an empty class cleanly reaches $\pi_j = 0.0$ with $\log p(\pi; 1.00) \equiv 0$. At $\alpha = 1.02$, every class remains strictly positive ($\pi_j \ge 0.02 / 40.06 \approx 0.00050$ at $N = 40$), keeping $\log \pi_j$ finite while introducing `< 0.05%` bias on populated classes.
   - **Non-Identifiability Preserved:** Degeneracy ($\sum_i r_{i, 0} < K + 2$) is evaluated strictly on **raw** E-step responsibilities before any Dirichlet prior update, so pseudocounts never conceal non-isomorphic worlds (`C7`/`C7b`: `10/10` degenerate across all $\alpha$).
3. **Independent Objective Separation & Exact ECM Monotonicity Guarantee:**
   - Tracked independently in float64 inside `IterationTrace`:
     - $\mathcal{L}_{\text{observed}}(\theta, \pi) = \sum_i \log \sum_j \pi_j p(r_i(\theta) \mid z_i = j;\; \Sigma_{\text{eff}, i}^{\text{fixed}})$
     - $\mathcal{L}_{\text{MAP}}(\theta, \pi) = \mathcal{L}_{\text{observed}}(\theta, \pi) + \sum_{j=0}^{2} (\alpha - 1)\log \pi_j$
   - Implemented exact **Expectation-Conditional Maximization (ECM)** ordering inside each iteration:
     1. **CM-step 1 ($\pi^{(t)} \to \pi^{(t+1)}$ at fixed $\theta^{(t)}$):** Exact closed-form Dirichlet-MAP update guarantees $\mathcal{L}_{\text{MAP}}(\theta^{(t)}, \pi^{(t+1)}) \ge \mathcal{L}_{\text{MAP}}(\theta^{(t)}, \pi^{(t)})$.
     2. **CM-step 2 ($\theta^{(t)} \to \theta^{(t+1)}$ at fixed $\pi^{(t+1)}$):** Refreshes E-step at $(\theta^{(t)}, \pi^{(t+1)})$ and runs damped Gauss–Newton backtracking directly against $\mathcal{L}_{\text{observed}}(\theta_{\text{try}}, \pi^{(t+1)}; \Sigma_{\text{eff}}^{\text{fixed}})$ (identical to $\mathcal{L}_{\text{MAP}}$ at fixed $\pi^{(t+1)}$), guaranteeing $\mathcal{L}_{\text{MAP}}(\theta^{(t+1)}, \pi^{(t+1)}) \ge \mathcal{L}_{\text{MAP}}(\theta^{(t)}, \pi^{(t+1)}) - 10^{-12}$.
   - Chaining CM-steps 1 and 2 guarantees $\mathcal{L}_{\text{MAP}}^{(t+1)} \ge \mathcal{L}_{\text{MAP}}^{(t)} - 10^{-10}$ on **every** accepted complete iteration (verified in `test_18–test_20` and across all 720 dev runs). Note explicitly: when $\alpha > 1.0$, monotonic ascent is guaranteed for $\mathcal{L}_{\text{MAP}}$, **not** unconditionally for unregularized $\mathcal{L}_{\text{observed}}$.

---

## 2. Prior Sensitivity Results (Task E, Dev Seeds `8851–8860`, $n = 10$, `720` Total Runs)

| Prior $\alpha$ | Setting | `MAP` Viol | Worst $\Delta\mathcal{L}_{\text{MAP}}$ | Worst $\Delta\mathcal{L}_{\text{obs}}$ | Max Simplex Err | Min $\pi_j$ | Conv | F1 / Prec / Rec | Cov / SelRisk | `C1–C4` FPR | `C5 / C6` Rec | `C7 / C7b` FP / Ins / Deg |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1.00`** | `iter_2` | **`0`** | **`+0.000e+00`** | **`+0.000e+00`** | `2.22e-16` | `0.00022` | `0.013` | `0.7500 / 1.000 / 0.600` | `0.713 / 0.0877` | `0.00` | `0.90 / 0.30` | `0.00 / 10 / 10` both |
| **`1.00`** | `iter_5` | **`0`** | **`+0.000e+00`** | **`+0.000e+00`** | `2.22e-16` | `0.00000` | `0.250` | `0.7097 / 1.000 / 0.550` | `0.700 / 0.0893` | `0.00` | `0.90 / 0.20` | `0.00 / 10 / 10` both |
| **`1.00`** | `conv_10` | **`0`** | **`+0.000e+00`** | **`+0.000e+00`** | `2.22e-16` | `0.00000` | `0.600` | `0.7097 / 1.000 / 0.550` | `0.700 / 0.0893` | `0.00` | `0.90 / 0.20` | `0.00 / 10 / 10` both |
| **`1.02`** | `iter_2` | **`0`** | **`+0.000e+00`** | **`+0.000e+00`** | `2.22e-16` | `0.00075` | `0.013` | `0.7500 / 1.000 / 0.600` | `0.713 / 0.0877` | `0.00` | `0.90 / 0.30` | `0.00 / 10 / 10` both |
| **`1.02`** | `iter_5` | **`0`** | **`+0.000e+00`** | `-1.315e-05` | `2.22e-16` | `0.00052` | `0.263` | `0.7097 / 1.000 / 0.550` | `0.700 / 0.0893` | `0.00` | `0.90 / 0.20` | `0.00 / 10 / 10` both |
| **`1.02`** | `conv_10` | **`0`** | **`+0.000e+00`** | **`+0.000e+00`** | `2.22e-16` | `0.00052` | `0.625` | `0.7097 / 1.000 / 0.550` | `0.700 / 0.0893` | `0.00` | `0.90 / 0.20` | `0.00 / 10 / 10` both |
| **`1.05`** | `iter_2` | **`0`** | **`+0.000e+00`** | **`+0.000e+00`** | `2.22e-16` | `0.00152` | `0.013` | `0.7500 / 1.000 / 0.600` | `0.713 / 0.0877` | `0.00` | `0.90 / 0.30` | `0.00 / 10 / 10` both |
| **`1.05`** | `iter_5` | **`0`** | **`+0.000e+00`** | `-1.064e-04` | `2.22e-16` | `0.00130` | `0.300` | `0.7097 / 1.000 / 0.550` | `0.700 / 0.0893` | `0.00` | `0.90 / 0.20` | `0.00 / 10 / 10` both |
| **`1.05`** | `conv_10` | **`0`** | **`+0.000e+00`** | `-1.028e-04` | `2.22e-16` | `0.00130` | `0.650` | `0.7097 / 1.000 / 0.550` | `0.700 / 0.0893` | `0.00` | `0.90 / 0.20` | `0.00 / 10 / 10` both |

*(Oscillation rate = `0.000`, divergence rate = `0.000`, singular update rate = `0.000` across all 720 runs.)*

---

## 3. Statistical Rationale for Freezing $\alpha = 1.02$ Before Stage D

All three priors ($\alpha \in \{1.00, 1.02, 1.05\}$) produced **identical** downstream classification, precision, recall, FPR, coverage, selective risk, and degeneracy rates on the dev split — confirming complete insensitivity to the prior choice. We freeze **$\alpha = 1.02$** purely on statistical grounds:
- Prevents exact boundary collapse (`min_pi = 0.00000` under $\alpha = 1.00$, where $\log \pi_j \to -\infty$).
- Keeps raw-likelihood prior trade-off `8×` smaller than $\alpha = 1.05$ (`-1.3e-5` vs `-1.06e-4`).
- Guarantees `0/240` MAP monotonicity violations, `2.22e-16` simplex precision, faster convergence (`0.625` vs `0.600`), and `10/10` degeneracy detection on both `C7` and `C7b`.
