# Project Caspian — Phase 19H Stage 4.6B: Counterexamples & Failure Modes
## Challenging Every Proposed Correction Against All 8 Stage 4.6A Counterexamples + New Failure Modes

**Document:** `reports/phase19h/stage4_6b/COUNTEREXAMPLES_AND_FAILURE_MODES.md`

---

## 1. Mandatory Audit Against All 8 Stage 4.6A Counterexamples

| # | Stage 4.6A Counterexample | How `Caspian-MinUCD` Handles It | Remaining Residual Failure Mode (Honest Accounting) |
| :-: | :--- | :--- | :--- |
| **1** | **$A_T = -A_S$ with identical $B_a$ & $\bar s = 0$** | **CAUGHT AT STAGE 0:** Pooled $\hat A_T$ has $\operatorname{tr}(\hat A_T) = -\operatorname{tr}(A_S)$ and opposite eigenvalue signs (`> 4σ` mismatch). | If target flips $A$ for **only 1 of 5 actions**, pooled $\hat A_T$ dilutes by `1/5` (caught in Stage 3 per-action UCB instead of Stage 0). |
| **2** | **Large nonlinear drift $\delta(z) = 0.6 z^2$ truncated by $w_i > 0.85$** | **FIXED:** $\mathcal{I}_{\text{geo}}$ depends ONLY on $(z_i, a_i)$, never on $r_i$ — large interior nonlinear residuals are preserved and caught by $T_{\text{ICM}}^\perp$. | Nonlinearity strictly inside the wall band (`dist <= 2.5σ`) remains **unidentifiable** from wall clipping! |
| **3** | **Covariate shift ($N = 120 \to 40$) altering $q_y^T \ne q_y^{\text{cal}}$** | **MITIGATED:** Stratifies $\hat q_y(N, \text{repr\_shift})$ when $n_{\text{cell}} \ge 25$. | Still fails if target shifts to an **unseen** $N$ not present in `cal_fit`, or under unknown single-shot $\pi_T$. |
| **4** | **Unseen noise shift (`Cluster_C_alt` `0.03 → 0.045`) breaking Mondrian exchangeability** | **MITIGATED:** Shared pooled fit supplies target noise $\hat\Sigma_{\varepsilon,T}$ for pivotal studentized scores. | Exact finite-sample exchangeability still fails if higher moments (kurtosis/clipping fraction) change sharply. |
| **5** | **Unvisited cliff on $\|z\|_\infty \in (1.2, 1.6)$ at $N = 40$** | **UNFIXABLE BY ANY OPEN-LOOP ALGORITHM:** Explicitly documented as a fundamental impossibility condition (`FIRST_PRINCIPLES_PROBLEM_FORMULATION.md`). | Requires closed-loop active exploration or runtime safety shielding (outside open-loop $\mathcal{D}_T$). |
| **6** | **Small bias $\delta_a = 0.15$ when large $N=200$ makes `RECONSTRUCT` better** | **FIXED:** Closed-form Allen PRESS $\text{LOO-MSE}_{\text{scratch},a}$ shrinks as $O(1/N)$ and beats $\text{UCB}(\text{MSE}_{\text{src},a})$ at $N=200$, automatically selecting `RECONSTRUCT`! | At tiny $N=40$, `n_a ≈ 8` makes per-action UCB noisy (`t_{0.95, 7} = 1.895`). |
| **7** | **Miscalibrated model-predicted CVaR** | **ELIMINATED:** Uncomputable online CVaR removed; replaced with observable 1-step transition MSE UCB vs. PRESS LOO-MSE. | 1-step MSE is a proxy for horizon-3 closed-loop SLA utility; severe reward-weighted sensitivity can still decouple 1-step MSE from SLA score. |
| **8** | **Flat-landscape `C7` L-BFGS-B ULP flip (`seed 31041`)** | **MITIGATED:** Stage 0 rejects gross `C7` before L-BFGS-B; pinned BLAS (`1` thr) guarantees `0.0` cross-run repeatability. | Borderline `C7` worlds passing Stage 0's conservative `4σ` gate can still enter L-BFGS-B. |

---

## 2. Two New Failure Modes Specific to `Caspian-MinUCD` (Self-Red-Team)
1. **New Failure Mode A — Action-Heterogeneous Drift $A_{T,a} \ne A_{T,a'}$:** `Caspian-MinUCD`'s pooled-drift fit assumes a shared $A_T$ across actions (`ops_env.py` satisfies this!). If a future world has strongly action-specific linear drift matrices $A_{T,a}$, the pooled fit is misspecified and overestimates `LOO-MSE_scratch,a`, biasing Stage 3 toward `TRANSFER`.
2. **New Failure Mode B — Wall-Clipping Shrinkage of Pooled $\hat A_T$:** Under extreme clipping (`state_bound = 1.05`, `>50%` wall hits), pooled $\hat A_T$ is biased downward toward $0$ and $n_{\text{int}}$ can drop below `16` (triggering `ICM_INSUFFICIENT_INTERIOR`).
