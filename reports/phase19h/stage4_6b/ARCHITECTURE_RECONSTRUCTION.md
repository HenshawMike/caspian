# Project Caspian — Phase 19H Stage 4.6B: Architecture Reconstruction (`Caspian-MinUCD`)
## Simplest Defensible Single-Pass Architecture Built on Shared Sufficient Statistics

**Document:** `reports/phase19h/stage4_6b/ARCHITECTURE_RECONSTRUCTION.md`

---

## 1. Design Philosophy: Maximum Rigor With Minimum Mechanisms

Following Stage 4.6A's red-team audit, we stripped away every unjustified abstraction (raw confounded Gram screen, residual-truncated $w_i > 0.85$ ICM, uncomputable online CVaR optimizer, and duplicate 19G/19H wrappers) and reconstructed **`Caspian-MinUCD` (Minimal Unified Constrained-Decision Transfer)** around **ONE shared sufficient-statistic object** and **FOUR clean stages**:

```mermaid
flowchart TD
    IN["Inputs: Cached Source Engram + Target Log D_T (N steps)"] --> S0
    S0["Stage 0: Shared Pooled-Drift Fit (9 params, 31 DOF @N=40)\n-> spec(A_T), G_delta, Allen PRESS LOO-MSE, Sigma_eps_T\n[Conservative 4-sigma pre-screen heuristic -> early exit C7]"] -->|Pass| S1
    S0 -->|4-sigma Fail| REC["RECONSTRUCT (0ms EM)"]
    S1["Stage 1: Single-Pass Batched Soft-ECM + wls_sandwich + geo_hessian\n(Verified Stage 4.4 fast kernels + BLAS=1; rank/PSD check)"] -->|Rank Deficient| ABS["ABSTAIN / RECONSTRUCT"]
    S1 -->|Identifiable| S2
    S2["Stage 2: Stochastic Tier-1 Safety Filter A_safe\nSafeguard D (excursion<=2.0) + Epistemic Ratio (<=2.5)\n+ Projected Geo-Interior Wild-Boot ICM (I_geo, n_int>=16)"] -->|Fail| REC
    S2 -->|Pass| S3
    S3["Stage 3: Computable Predictive-Risk Mask & Calibration\nPer-action UCB_95(MSE_src,a) < PRESS LOO-MSE_scratch,a\n+ Stratum Covered-Prior Platt (n_cell>=25) + Mondrian C4\n-> {TRANSFER | PARTIAL_TRANSFER(M) | RECONSTRUCT | ABSTAIN}"]
```

---

## 2. Why `Caspian-MinUCD` Is Simpler AND Stronger Than `Caspian-UCD`
1. **One shared linear factorization** (`Phi_pool`) simultaneously powers Stage 0 screening (fixing `A_T = -A_S` and `E[z|a]` confounding), Stage 3 scratch LOO-MSE (replacing uncomputable online CVaR!), and target noise estimation $\hat\Sigma_{\varepsilon,T}$ (improving score pivotality under noise shift).
2. **Zero residual-dependent selection** in ICM (`I_geo` uses only predicted pre-clip margin from $(z_i, a_i)$) + Jacobian projection removes $\hat\theta$ estimation drift.
3. **Single authoritative decision maker** — zero 19G/19H split-brain override, zero duplicate EM, and `RECONSTRUCT`/`ABSTAIN` axiomatically always safe.
4. **Compact footprint:** `~320` LOC strictly opt-in (smaller than `Caspian-UCD`), preserving frozen Phase 19G bit-for-bit.
