# Project Caspian — Phase 19H Stage 4.6B: Computational Complexity Review
## Shared-Statistics Single-Pass Complexity & Honest Amdahl's-Law Ceilings

**Document:** `reports/phase19h/stage4_6b/COMPUTATIONAL_COMPLEXITY_REVIEW.md`

---

## 1. Single-Pass Computational Cost Per Trial ($K=4, A=5, N \in [40, 120]$)

| Stage | Operation | Complexity | Measured / Analytical Cost | Shared Output Reused By |
| :-: | :--- | :---: | :---: | :--- |
| **0** | Pooled-Drift Target Fit ($\Phi_{\text{pool}} \in \mathbb{R}^{N \times 9}$) + Allen PRESS | $O(N(K+A)^2 + (K+A)^3)$ | `< 0.08 ms` | Stage 0 invariants, Stage 3 scratch LOO-MSE, target noise $\hat\Sigma_{\varepsilon,T}$ |
| **1** | Single-Pass Batched Soft-ECM + `wls_sandwich` + `geo_hessian` | $O(I_{\text{EM}} N K^3)$ | `~4–6 ms` (Stage 4.4 verified) | Stage 2 safety, Stage 3 mask & calibration (eliminates Arm 4 duplicate EM!) |
| **2** | Safeguard D + Ratio + Projected Geo-Interior ICM ($B=500$) | $O(n_{\text{int}}^2 K + B n_{\text{int}}^2)$ | `~0.4 ms` | Tier-1 stochastic safety filter $\widehat{\mathcal{A}}_{\text{safe}}$ |
| **3** | Per-action UCB vs PRESS LOO-MSE + Stratum Covered-Prior + Mondrian | $O(N K^2)$ | `< 0.2 ms` | Final 4-action decision `{TRANSFER, PARTIAL, RECONSTRUCT, ABSTAIN}` |

---

## 2. Honest Amdahl's-Law Ceiling (Distinguishing Measured vs. Unmeasured)

- **Measured Performance Today (`Stage 4.4` on 4 Physical Cores, Frozen `19G` Intact):**
  - Actual measured 7-arm speedup = **`1.59×`** (`199.94s → 126.01s`; Arms 1–3 = `1.84×–2.52×`; Arms 4–6 = `0.93×–1.14×`), corresponding to **`~43.7–46.7 min`** on an 880-seed suite (down from `68.5 min`).
  - Live BLAS pinning verified: `4 → 1` OS/OpenBLAS threads per worker (`1.73×` CPU reduction).
- **Unmeasured Algorithmic Headroom (Explicitly Tagged `[HYPOTHESIS]` — NOT Reported as Measured):**
  - Eliminating duplicate EM in Arm 4 (`-50%` of Arm 4), Stage 0 conservative early exit on `C7` (`-50%` to `-70%` of `C7` EM), and Phase 20 vectorized `predict_step_latent` (`world_model.py:1188`) theoretically unlock `~3.0×–3.8×` total speedup (`~18–23 min` on 4 cores), subject to empirical verification once implemented.
