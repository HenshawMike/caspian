# Project Caspian — Phase 19H Stage 4.6G.1
## Audit D: Dependent Wild Bootstrap & ICM Mathematical Validity Audit

**Inspected Component:** `dwb_block_length`, `build_bartlett_dwb_matrix`, `compute_dwb_geo_interior_icm` ([caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_d.py#L363-L487))  
**Verdict on DWB-ICM Component:** **`REVISION REQUIRED (MAJOR Defect F-02)`** — Bartlett PSD matrix and vectorized DWB algorithm are cleanly implemented, **but** the alignment-nuisance gate (`tau_nuis = 0.25`) measures the **wrong nuisance parameter** (translation $\sigma_c$ instead of rotation $\sigma_\omega$), and finite-sample validity at $n_{\text{int}} = 20$ is unproven.

---

## 1. Four-Way Epistemic Separation (Mandatory)

| Claim Level | Audit Status | Exact Basis |
| :--- | :-: | :--- |
| **1. Correct Matrix Construction** ($W_{ab} = (1 - |t_a - t_b|/\ell_n)_+$) | **Directly verified** | Exact (`1.110e-16` vs hand reference); strictly ascending original time indices $t_i$; guaranteed PSD for any subset of indices by Bochner's theorem ($\hat k(\omega) = \ell_n \operatorname{sinc}^2(\omega \ell_n/2) \ge 0$). |
| **2. Correct Implementation of Proposed Algorithm** | **Failed on Nuisance Gate (`F-02`)** | Vectorized Gaussian DWB (`L_W @ G`), median-distance RBF kernel, and mean-recentering are cleanly coded, **BUT** `L409–L411` gates on `sum(sigma_pos_box_diag^2) / sum(sigma_meas^2)` (translation $\sigma_c$, already removed by mean-centering!) instead of rotation uncertainty $\sigma_\omega$ (which actually leaks $\Delta A \cdot Z_t$ into mean-centered ICM!). |
| **3. Asymptotic Bootstrap Validity** | **Assumption-dependent** | Shao (2010) DWB consistency requires weak dependence (strong mixing), stationary residual autocovariance, finite 4th moments, $\ell_n \to \infty$, $\ell_n / n_{\text{int}} \to 0$, and negligible nuisance-estimation error $o_p(n_{\text{int}}^{-1/2})$. |
| **4. Finite-Sample Size Control ($n_{\text{int}} = 20$)** | **Unresolved / Not Established** | Not theoretically guaranteed at $n_{\text{int}} = 20$ ($\approx 6.7$ blocks); post-selection conditioning on cross-fitted random mask $\hat{\mathcal{I}}_{\text{safe}}$ adds unquantified finite-sample distortion. |

---

## 2. Adversarial Mathematical Audit (11 Questions)

1. **Is $W_{ab}$ PSD for arbitrary subsets of integer indices?** **YES** (Bochner's theorem for the triangular kernel; `1e-10 * I` jitter ensures strict PD).
2. **Does it preserve intended temporal dependence?** **Partially.** Original lag $|t_a - t_b|$ is preserved (verified `W[1,2] == 0.0` when `t = [0, 1, 5, 6]`, `l_n = 3`), so lags $\ge \ell_n$ are truncated to zero.
3. **Is $\ell_n = \max(2, \lceil n_{\text{int}}^{1/3}\rceil)$ justified?** **Asymptotic rate heuristic** (optimal MSE rate for Bartlett lag-window variance estimation under smooth spectral density); **not** optimal for arbitrary strong AR/MA processes at $n_{\text{int}} = 20$.
4. **Missing assumptions from contract:** Requires **covariance stationarity** of residuals on $\mathcal{I}_{\text{safe}}$, **$\alpha$-mixing / weak dependence**, **bounded 4th moments**, and **non-degenerate kernel bandwidth** $\gamma^2 > 0$. Nonstationary drift violates DWB.
5. **Is Jacobian projection mathematically correct for estimated nuisance parameters?** **ABSENT for rotation $\omega$!** Only constant-offset centering (`R_perp = R_int - mean(R_int)`) is implemented (intentionally, to preserve cubic $s^3$ power). No Jacobian projection for $(\hat Q, \hat c)$ exists.
6. **Does the implementation account for uncertainty in estimated nuisance quantities?** **NO (`MAJOR Defect F-02`)!** `L409–L411` computes `nuisance_ratio` using `sigma_pos_box_diag` (translation $\sigma_c$), NOT rotation uncertainty $\sigma_\omega$ (`cov_omega`)! Consequently, a high-rotation-error, low-translation-error alignment passes `tau_nuis = 0.25` and leaks linear $\Delta A \cdot Z_t$ directly into $T_n$, while a high-translation-error, zero-rotation-error alignment is unnecessarily abstained even though mean-centering already annihilated $\delta c$!
7. **Is the ICM test omnibus?** **On $\mathcal{I}_{\text{safe}}$ only**, against smooth alternatives $m(z) = \mathbb{E}[r \mid Z=z] \neq \text{const}$ in $L^2$ (RBF kernel is characteristic/universal). Blind to nonlinearities strictly outside $\mathcal{I}_{\text{safe}}$ (mitigated by full-support Safeguard D & Stage 3 PRESS).
8. **Valid size under $H_0^{\text{comp}}$?** Asymptotically yes if $\delta Q = o_p(n_{\text{int}}^{-1/2})$ and mixing holds; **unverified** in finite samples at $n_{\text{int}} = 20$.
9. **Bootstrap validity after cross-fitting & data-dependent support selection?** **Unproven in finite samples.** Because `Z_next` is excluded from $\hat{\mathcal{I}}_{\text{safe}}$, conditional on $(Z_t, A_t)$ the mask is fixed, which preserves MDS validity under zero measurement noise; under MA(1) measurement noise, `Z_t` correlates with `r_{t-1}`, creating weak conditioning bias that vanishes only asymptotically.
10. **False-positive control at claimed $\alpha/3 = 0.0167$?** **Unverified empirically** (`test_14` only checked 1 single seed!).
11. **Defensible at $n_{\text{int}} = 20$?** **Only as an asymptotically motivated diagnostic**, never as an exact finite-sample guarantee.
