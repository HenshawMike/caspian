# Project Caspian — Phase 19H Stage 4.6F
## 1. First-Principles Calibration Reconstruction

**Baseline Under Audit:** `Caspian-MinUCD-C` ([caspian_min_ucd.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd.py), immutable `SHA-256: 3db764b842c23b3fb2104832fd0b10748a7ab28b94b5181fa7be7eb26f415686`)  
**Empirical Failure Triggers (Stage 4.6E):** `F5` (`pi=0.85`: `ECE = 0.0815 > 0.06`), `F6` (`80% repr_shift`: `ECE = 0.1234 > 0.07`)  
**Epistemic Status:** Pure first-principles mathematical reconstruction (no implementation, no seed consumption).

---

## 1. Exact Generative Selection Graph & Post-Selection Bayes Identity

Let a target environment task generate $(Y, S, N, Z, C)$, where:
- $Y \in \{0, 1\}$ is the latent binary target event (e.g., boundary expansion `CHANGED`),
- $S \in \{0, 1\}$ is the observable structural stratum (`repr_shift = False/True`),
- $N \in \mathbb{N}$ is the target sample budget,
- $Z \in \mathbb{R}$ is the boundary adequacy test statistic (`max_z_stat`),
- $C = \mathbb{I}(\text{decision} \neq \text{INSUFFICIENT\_EVIDENCE}) \in \{0, 1\}$ is the **coverage (non-abstention) indicator**.

Because a probability estimate is emitted **only on covered instances ($C=1$)**, the target posterior probability is **coverage-conditioned**:
$$P_{\text{tgt}}(Y=1 \mid Z=z, C=1, S=s, N=n) = \sigma\!\left(\ell_{\text{tgt}}(z \mid s, n) + \operatorname{logit}\pi_{\text{cov,tgt}}(s, n)\right)$$
where $\sigma(u) = (1 + e^{-u})^{-1}$, the **stratum-conditional covered log-likelihood ratio** is:
$$\ell_{\text{tgt}}(z \mid s, n) = \log \frac{p_{\text{tgt}}(z \mid Y=1, C=1, S=s, N=n)}{p_{\text{tgt}}(z \mid Y=0, C=1, S=s, N=n)}$$
and the **stratum-specific covered prevalence** is:
$$\pi_{\text{cov,tgt}}(s, n) = P_{\text{tgt}}(Y=1 \mid C=1, S=s, N=n) = \frac{\pi_{\text{tgt}}(s)\,q_1(s, n)}{\pi_{\text{tgt}}(s)\,q_1(s, n) + \bigl(1 - \pi_{\text{tgt}}(s)\bigr)\,q_0(s, n)}$$
with **stratum-dependent selection probabilities** $q_y(s, n) = P(C=1 \mid Y=y, S=s, N=n)$.

---

## 2. Exact Taxonomy of Distributional Shifts & Identifiability

| Shift Regime | What Changes ($P_{\text{cal}} \to P_{\text{tgt}}$) | What Remains Invariant | Is $P_{\text{tgt}}(Y=1 \mid z, C=1, s)$ Identifiable? |
| :--- | :--- | :--- | :--- |
| **1. Pure Label / Base-Rate Shift** | $\pi_{\text{tgt}}(s)$ changes | $p(z \mid Y, C=1, S, N)$, $q_y(S, N)$, $P(S)$ | **Conditionally YES** iff $\pi_{\text{tgt}}(s)$ is explicitly known (or consistently estimated via BBSE) AND $q_y(s,n) > 0$ are accurately estimated. |
| **2. Covariate / Stratum Shift (`F6`)** | $P(S)$ shifts (e.g. `rs=1`: `33% -> 80%`) | $p(z \mid Y, C=1, S, N)$, $q_y(S, N)$ | **YES for stratum-specific models; NO for pooled models!** Pooling mixes $p(z \mid Y, C=1, S=0)$ and $S=1$, whose scales differ because $\Sigma_{\text{align}}$ inflates the denominator of $z$ under $S=1$. |
| **3. Asymmetric Coverage Selection** | $q_1(s,n) \neq q_0(s,n)$ | Conditional likelihoods | **YES iff selection is accounted for per stratum** via $\operatorname{logit}\pi_{\text{cov,tgt}}(s,n) = \operatorname{logit}\pi_{\text{tgt}}(s) + \log\frac{q_1(s,n)}{q_0(s,n)}$. |
| **4. Concept Drift** | $p(z \mid Y, C=1, S, N)$ or $q_y(S, N)$ shifts (e.g. new noise floor, new boundary magnitude) | Nothing guaranteed | **NO — FUNDAMENTALLY UNIDENTIFIABLE** without labeled target calibration data. Parametric probability calibration **MUST BE REJECTED**. |

### Proof of Why `Caspian-MinUCD-C` Failed `F6` (`ECE = 0.1234`)
`StratumCoveredPriorCalibrator.fit()` fitted **one pooled Platt model** across $S \in \{0, 1\}$, estimating:
$$\hat g_{\text{pool}}(z, n) \approx \log \frac{\sum_s w_1^{\text{cal}}(s)\,p(z \mid 1, 1, s, n)}{\sum_s w_0^{\text{cal}}(s)\,p(z \mid 0, 1, s, n)} + \operatorname{logit}\pi_{\text{cal,cov}}$$
Because `S=1` (`repr_shift=True`) compresses $z$ via alignment variance $\Sigma_{\text{align}}$, $p(z \mid Y, C=1, S=1) \neq p(z \mid Y, C=1, S=0)$. Shifting $P(S=1)$ from `33%` to `80%` changes the mixture weights $w_y(s)$, invalidating the pooled likelihood ratio AND subtracting the pooled $\operatorname{logit}\pi_{\text{cal,cov}}$ instead of $\operatorname{logit}\pi_{\text{cal,cov}}(s)$.

---

## 3. Finite-Sample Uncertainty in Estimated Selection Probabilities

Let $\hat q_y(s) = \frac{k_y(s) + 1}{n_y(s) + 2}$ be the Laplace-smoothed coverage rate from $n_y(s)$ calibration instances in stratum $s$. By the delta method, the estimation variance of the **selection log-odds correction** $\hat\delta_q(s) = \log\frac{\hat q_1(s)}{\hat q_0(s)}$ is:
$$\operatorname{Var}\!\bigl(\hat\delta_q(s)\bigr) \approx \frac{1 - q_1(s)}{n_1(s)\,q_1(s)} + \frac{1 - q_0(s)}{n_0(s)\,q_0(s)}$$
**Critical Insight:** The variance scales inversely with **$n_y(s)\,q_y(s) = n_{y,\text{cov}}(s)$** (the **covered** count, NOT the total count $n_y(s)$!). If $n_1(s) = 10$ and $q_1(s) = 0.4$, then $n_{1,\text{cov}} = 4$, giving $\operatorname{SE}(\hat\delta_q) \approx 0.61$ logits — which alone induces $>0.10$ probability error even if the Platt slope is exact!

---

## 4. Forensic Audit of the Stage 4.6E `F5` Protocol Deviation

In [phase19h_stage4_6d_falsification.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase19h_stage4_6d_falsification.py#L380-L395), two deviations from the Stage 4.6D preregistration occurred in `F5`:
1. **Cell-Guard Override:** `StratumCoveredPriorCalibrator(min_cell_n=10)` was instantiated instead of the preregistered `min_cell_n=25`, suppressing the Mondrian fallback on sparse strata ($n_y \approx 10\text{–}20$).
2. **Covered-Pool vs. Unconditional Resampling:** `F5` resampled directly from `pos_p` ($Y=1, C=1$) and `neg_p` ($Y=0, C=1$) at proportion $\pi_t$, forcing the **covered** test base rate to equal $\pi_t$, whereas `cal.predict(..., deploy_prior=pi_t)` interpreted `pi_t` as the **unconditional** base rate and mapped it to $\pi_{\text{cov},t} = \frac{\pi_t q_1}{\pi_t q_1 + (1-\pi_t) q_0} < \pi_t$ (whenever $q_1 < q_0$).

### Which Stage 4.6E `F5` / `F6` Conclusions Remain Statistically Interpretable?
- **NOT interpretable as clean covered-prior validation:** The `F5` passing cells (`pi=0.15..0.70`, `ECE = 0.0338–0.0499`) were evaluated under a mismatched resampling protocol (covered base rate $=\pi_t$ instead of unconditional base rate $=\pi_t$) and must **not** be cited as proof of covered-prior shift invariance.
- **FULLY interpretable as valid falsifications:**
  1. `F6` (`ECE = 0.1234`) unambiguously falsifies pooled-across-stratum Platt calibration under covariate shift.
  2. `F5` at `pi = 0.85` (`ECE = 0.0815`) unambiguously exposes both the catastrophic sensitivity to `min_cell_n < 25` and the necessity of explicitly distinguishing unconditional $\pi_{\text{tgt}}$ vs. covered $\pi_{\text{cov,tgt}}$ in the API contract.

---

## 5. Exact Validity Conditions, Rejection Gate & Mondrian Fallback Limits

### Conditions Under Which Stratified Platt Calibration Is Valid (`Caspian-MinUCD-D`)
1. **Separate Per-Stratum Fit:** Fit $\hat g_s(z, n) = \hat\alpha_s + \hat\beta_s z + \hat\gamma_s \log(n)$ separately for $S=0$ and $S=1$ on covered calibration rows $C=1$, subtracting $\operatorname{logit}\hat\pi_{\text{cal,cov}}(s)$ to isolate $\hat\ell_s(z, n)$.
2. **Explicit Prior Contract:** Caller must explicitly supply `(prior_type="unconditional" | "covered", pi_value)` — never ambiguous.
3. **Strict Finite-Sample Support Gate (No Silent Override):**
   - $n_{0,\text{cov}}(s) \ge 25$ **and** $n_{1,\text{cov}}(s) \ge 25$ (covered counts, not total counts!),
   - $\operatorname{SE}(\hat\delta_q(s)) = \sqrt{\frac{1-\hat q_1}{n_1\hat q_1} + \frac{1-\hat q_0}{n_0\hat q_0}} \le 0.30$ (when `prior_type="unconditional"`),
   - Monotonicity: $\hat\beta_s > 0$ with $z_{\text{Wald}}(\hat\beta_s) > 2.0$,
   - In-support check: $z \in [\min(\mathcal{D}_{\text{cal},s}), \max(\mathcal{D}_{\text{cal},s})]$ (or flagged extrapolation).
4. **No Concept Drift:** Conditional likelihoods $p(z \mid Y, C=1, S=s)$ invariant between calibration and target.

### Mandatory Calibration Rejection (`CALIBRATION_UNAVAILABLE`)
If **any** of conditions (1)–(3) fails, OR if `deploy_prior is None`, the calibrator **MUST NOT** output a numeric posterior probability (`prob_covered = None`, `calibration_status = "INVALID_OR_UNAVAILABLE"`).

### Exact Limitations of Mondrian Conformal Fallback
When parametric calibration is rejected, Mondrian conformal p-values $p_{\text{conf}}(z, s) = \frac{1 + \sum_{i \in \mathcal{D}_{0,\text{cov},s}} \mathbb{I}(z_i \ge z)}{1 + n_{0,\text{cov}}(s)}$ provide:
- **Valid Guarantee:** Finite-sample distribution-free Type-I error control $P(p_{\text{conf}} \le \alpha \mid Y=0, C=1, S=s) \le \alpha$ **strictly under within-stratum exchangeability of covered nulls** (no concept drift on $Y=0$).
- **Hard Limitations:**
  1. **Not a Posterior Probability:** Cannot be substituted for $P(Y=1 \mid z)$ in Bayes expected-utility equations!
  2. **Discrete Granularity:** Requires $n_{0,\text{cov}}(s) \ge 19$ merely to make $p_{\text{conf}} \le 0.05$ mathematically attainable.
  3. **No Power Guarantee & No Concept-Drift Robustness:** Under null concept drift (e.g. unmodeled variance inflation), exchangeability breaks and Type-I error control is lost.
