# Project Caspian — Phase 19H Stage 4.6F
## 9. Computational Complexity & Runtime Projection Review

**Baseline Benchmark (Stage 4.6E):** `Caspian-MinUCD-C` executed all `10` falsification cases (`100` seeds) in **`113.61 s`** (`1.14 s / seed`) on `4` cores with pre-NumPy BLAS 1-thread pinning and Stage 4.4 fast kernels.

---

## 1. Per-Component Asymptotic & Finite-Sample Complexity ($N \le 120$, $K = 4$, $A = 5$, $B = 250\text{–}500$)

| Component | `Caspian-MinUCD-C` Complexity | `Caspian-MinUCD-D` Complexity | Exact Overhead Delta per `diagnose()` Call |
| :--- | :--- | :--- | :--- |
| **Stage 0: Pooled Ridge-PRESS** | $O(N p^2 + p^3)$, $p = 9$ | Identical | `0.00 ms` |
| **Stage 1: Soft-ECM + `wls_sandwich`** | $O(N K^3 + N (K+d)^2)$ (Stage 4.4 batched) | Identical | `0.00 ms` |
| **Stage 2a: Cross-Fitted Interior $\mathcal{I}_{\text{safe}}$** | $O(N K^2)$ | $O(F \cdot N \log N \cdot K)$ for $F=5$ quantile folds | `< 0.15 ms` (`N=120, K=4`) |
| **Stage 2b: Dependent Wild Bootstrap ICM** | $O(n_{\text{int}}^2 K + B \cdot n_{\text{int}}^2)$ | $O(n_{\text{int}}^3 + B \cdot n_{\text{int}}^2)$ (one $n_{\text{int}} \times n_{\text{int}}$ Cholesky of Bartlett $W$ + vectorized matmul `L_W @ G`) | `+0.30 ms` for $n_{\text{int}} = 80$, $B = 250$ (`80^3 / 3 ≈ 1.7e5` FLOPs; Cholesky is `< 0.1 ms` in OpenBLAS) |
| **Stage 3: Paired HAC + Holm** | $O(N K + A \log A)$ | Identical | `0.00 ms` |
| **Layer 2: Per-Stratum Platt Fit** | $1 \times$ Newton/L-BFGS on $N_{\text{cal}}$ | $2 \times$ Newton/L-BFGS on $N_{\text{cal}}/2$ each | `< 1.0 ms` (one-time offline fit; `O(1)` per prediction) |

---

## 2. Vectorization Note for DWB-ICM
In `Caspian-MinUCD-C`, the bootstrap loop ran `for b in range(n_boot)` in Python (`250` iterations). In `Caspian-MinUCD-D`, the entire DWB can be vectorized in 3 lines of NumPy (`Xi = L_W @ rng.standard_normal((n_int, B))`) with memory footprint $O(n_{\text{int}} \cdot B \cdot K) \approx 80 \times 500 \times 4 \times 8\text{ B} = 1.28\text{ MB}$ — making DWB-ICM **faster** than the Stage 4.6D Python loop despite adding temporal-dependence Cholesky!

---

## 3. Wall-Clock Projection
- **Projected 100-seed falsification runtime (`4` workers, BLAS 1-thread pinned):** **`~110–120 s`** (essentially identical to Stage 4.6E's `113.61 s`, `< 2%` overhead).
- **Projected 880-seed full confirmatory runtime (`4` workers):** **`~16–18 min`** (vs. `68.5 min` for original Stage 4 — **`~4×` faster**).
- **Memory ceiling per worker:** `< 50 MB` RSS.
