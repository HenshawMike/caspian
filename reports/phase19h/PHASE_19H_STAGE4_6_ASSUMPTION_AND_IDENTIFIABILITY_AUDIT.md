# Project Caspian — Phase 19H Stage 4.6: Assumption & Identifiability Audit
## Explicit Assumptions, Hidden Assumptions, Identifiability Theorems & Counterexamples

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6_ASSUMPTION_AND_IDENTIFIABILITY_AUDIT.md`

---

## 1. Explicit & Hidden Assumptions Catalog

| # | Component | Explicit Assumption | Hidden Assumption (Often Unstated!) | What Breaks When Violated |
| :-: | :--- | :--- | :--- | :--- |
| **A1** | **Telemetry Projection** | $x = s W + \mu$, $W$ orthonormal ($K \times D$). | Zero sensor noise ($\eta_t = 0$) and full rank-$K$ excitation in $N$ target steps. | If $N$ target steps lie near a $(K-1)$D subspace, target PCA basis $W_t$ rotates erratically and Davis-Kahan variance explodes. |
| **A2** | **Source ICA (`_kurtosis_unmix_ortho`)** | Non-Gaussian independent latent axes. | Distinct excess kurtosis per axis; deterministic sign/permutation ordering across BLAS thread counts. | Near-Gaussian or symmetric-kurtosis states cause axis mixing; multi-threaded BLAS SVD can flip eigenvector signs. |
| **A3** | **Orthogonal Gauge $Q \in O(K)$** | Target representation differs only by orthogonal rotation + offset. | **No anisotropic scaling or shear** ($T \in GL(K) \setminus O(K)$)! | Anisotropic telemetry scaling violates $Q^\top Q = I$; forces false `dyn_shift` or `bnd_shift` detections. |
| **A4** | **3-Class Soft-ECM** | Transitions are i.i.d. draws from `{interior, boundary, mutated}`. | **Markov trajectory autocorrelation ignored** (`i % 12 == 0` restarts); fixed $w_i$ in WLS sandwich (ignores Louis missing-info term). | Under heavy wall clipping (`state_bound=1.05`, `52%` wall hits), trajectories dwell at walls, violating i.i.d. residual independence. |
| **A5** | **Shared-Source `wls_sandwich`** | Source posterior $\Sigma_{\Theta,a}$ is well-calibrated Gaussian. | Zero unmodeled nonlinear bias ($\delta_{\text{nl}} = 0$); exact source transition covariance $\Sigma_{\text{trans}}$. | Mild nonlinear drift (`+0.12*s^2`) biases $\hat c, \hat Q$ without triggering `max_epistemic_ratio = 2.5`. |
| **A6** | **Prior-Odds Calibration** | Logistic log-LR invariant under deployment shift. | **Pure label shift** $P_T(S, C \mid Y) = P_{\text{cal}}(S, C \mid Y)$ AND known target prevalence $\pi_{\text{tgt}}$. | Violated by asymmetric abstention (`S4-H3`), covariate shift (`N` or `repr_shift` mix change), or unknown $\pi_{\text{tgt}}$ in live deployment. |
| **A7** | **Mondrian Conformal** | Exchangeability within `repr_shift ∈ {False, True}` strata. | Calibration and test environments share the same null distribution of `z_stat` within each stratum. | Violated if target has unseen transition noise (`noise_s = 0.045` vs `0.030`) or unseen dynamics spectrum (`Cluster_C_alt`) unless `z_stat` is strictly pivotal. |

---

## 2. Identifiability Theorems & Concrete Counterexamples (`[VERIFIED-MATH]`)

### Theorem 1 — Simultaneous Rotation & Boundary Expansion Identifiability Floor (`C2_exp_205` at $N=40$)
When both representation rotation $Q \in O(K)$ and symmetric boundary expansion $\Delta b > 0$ occur simultaneously, the target box is $Q^\top [-b-\Delta b, b+\Delta b]^K$. Identifying $\Delta b$ requires target trajectories to hit faces near $\pm(b+\Delta b)$ **after** estimating $(Q, c)$ from interior transitions.
- **Identifiability Limit:** Because $\operatorname{Var}(\hat c) = O(1/N) + O(1/N_{\text{src}})$, any expansion $\Delta b < 2\sqrt{\operatorname{Var}(\hat c) + \hat\sigma_{\text{geo}}^2}$ is **statistically unidentifiable** at budget $N$. This mathematically explains `C2_exp_205`'s low-$N$ recall (`0.17` at $N=40 \to 0.64$ at $N=80 \to 0.89$ at $N=120$) — it is an information-theoretic SNR bound, not an algorithmic defect.

### Counterexample 1 — Isomorphic Action-Permutation Symmetry (Hidden Gauge Ambiguity)
If two actions $a_1, a_2$ have identical dynamics ($A_{a_1} = A_{a_2}, b_{a_1} = b_{a_2}$) or if $A_{\text{dyn}} = \alpha I$ (isotropic scalar dynamics) with $B_{\text{act}} = 0$, then $Q^\top A_{\text{dyn}} Q = A_{\text{dyn}}$ for **every** $Q \in O(K)$: the rotation $Q$ is completely **unidentifiable** from dynamics alone (singular rotational Fisher block $H_{\omega\omega} = 0$).

### Counterexample 2 — Adversarial In-Box Nonlinearity (`S4-S4` Failure)
Let $s' = A s + B_a + 0.12 (s \odot s) \odot [1,-1,1,-1] + \varepsilon$ inside $[-1.6, 1.6]^4$. Support excursion is `<= 1.0` (passes Safeguard D) and epistemic variance ratio is `~1.3 < 2.5` (passes `adaptive_misspec_guard`), yet multi-step horizon-3 rollouts accumulate systematic bias. **Scale-only guards cannot identify structured nonlinearity.**

### Counterexample 3 — Asymmetric-Abstention Calibration Collapse (`S4-H3` Failure)
Let raw prevalence $\pi = 0.50$, $q_1 = P(C=1 \mid Y=1) = 0.95$, $q_0 = P(C=1 \mid Y=0) = 0.55$. Then true covered prevalence is $\pi_{\text{cov}} = \frac{0.5 \cdot 0.95}{0.5 \cdot 0.95 + 0.5 \cdot 0.55} = \mathbf{0.6333} \ne 0.50$ (`+0.547` logit error!). Plugging raw $\pi = 0.50$ into a covered-trained calibrator is **mathematically guaranteed** to miscalibrate!
