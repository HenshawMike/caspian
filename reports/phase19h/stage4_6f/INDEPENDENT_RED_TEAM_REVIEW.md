# Project Caspian — Phase 19H Stage 4.6F
## 10. Independent Adversarial Red-Team Review of `Caspian-MinUCD-D`

**Mandate:** Challenge `Caspian-MinUCD-D` adversarially from first principles without bias toward approval. Identify every remaining vulnerability, empirical risk, and over-claim.

---

## 1. Adversarial Audit Across All Four Reconstructed Pillars

| Pillar | Red-Team Attack Question | Audit Finding | Severity |
| :--- | :--- | :--- | :-: |
| **1. Stratified Platt + Conformal Fallback** | Can `StratumPlattConformalCalibrator` fail silently under concept drift or sparse strata? | **Sparse strata:** Closed by non-overridable $n_{0,\text{cov}}(s), n_{1,\text{cov}}(s) \ge 25$ + $\operatorname{SE}(\hat\delta_q) \le 0.30$ + typed `None` sentinel (forbidding `prob or 0.5`).<br>**Concept drift:** Fundamental unidentifiability (Counterexample 1 & 2) — **cannot** be closed without labeled target data; must remain an explicitly declared boundary (A7, A9). | **LOW** *(properly bounded)* |
| **2. Cross-Fitted Conservative Target Interior $\mathcal{I}_{\text{safe}}$** | Does intersecting with cross-fitted trimmed $Z_t$ support + $2.5\sigma_{\text{tot}}$ over-abstain on compatible linear worlds at $N=40$ (`C1`, `C2_repr_only`)? | **REAL EMPIRICAL RISK:** At $N=40$ (`repr_shift=True`), `F=5`-fold $\tau = 2/32$ quantiles minus $2.5\sigma_{\text{tot}}$ in all $K=4$ coordinates simultaneously could push $n_{\text{int}} < 20$, causing `Stage 2c` to conservatively downgrade `C2_repr_only` from `TRANSFER` to `ABSTAIN`. Safe (zero harmful transfers), but **utility/recall must be empirically audited at $N=40$ and $N=80$** before any confirmatory promotion. | **MEDIUM** *(empirical recall risk, NOT a safety bug)* |
| **3. DWB-ICM + Nuisance Gate $\tau_{\text{nuis}}$** | Is DWB-ICM exact in finite samples ($n_{\text{int}} \in [20, 60]$)? What if $\tau_{\text{nuis}}$ is mis-set? | **NOT exact finite-sample:** Asymptotically valid under weak dependence (MA(1) measurement noise), with $\pm 0.02\text{–}0.04$ finite-sample size uncertainty. Exact value of $\tau_{\text{nuis}}$ (recommended `0.25`) must be pre-registered and checked on `F1` (`C2_repr_only`) vs `F4` (`quad/cubic/bilinear`). | **LOW–MEDIUM** *(must be pre-registered)* |
| **4. Unified Decision Theory (Non-Silent Escalation)** | Can an invalid calibration estimate or unverified ICM interior ever silently authorize confident `TRANSFER`? | **CLOSED:** Typed `CALIBRATION_INVALID` / `MONDRIAN_CONFORMAL_ONLY` sentinels and `Stage 2c` ICM-abstention cap strictly forbid silent escalation to confident `TRANSFER`. | **CLOSED** |
| **5. Calibration Pool Sizing in Future Falsification** | Will a 10-seed calibration split (`F5/F6` in Stage 4.6E) satisfy $n_{0,\text{cov}}(s), n_{1,\text{cov}}(s) \ge 25$? | **NO!** With `2` `repr_shift=True` conditions (`C2_repr_only`, `C2_exp_205`) at `N=40`, `10` fit seeds yield at most `10` rows per cell — **guaranteed** to trigger `MONDRIAN_CONFORMAL_ONLY`! Any future `F5/F6` falsification testing Stratified Platt MUST allocate **$\ge 35$ fit seeds** (so covered counts per `(rs, y)` cell genuinely exceed `25`) while keeping `min_cell_n = 25` strictly locked. | **CRITICAL PROTOCOL REQUIREMENT** |

---

## 2. Red-Team Verdict on Mathematical Soundness

- **Are there any internal mathematical contradictions or hidden leakage flaws in `Caspian-MinUCD-D`?** **No.**
- **Are all three Stage 4.6E failures (`F5`, `F6`, `F9`) resolved by exact first-principles mechanisms rather than heuristic patches?** **Yes.**
- **Are asymptotic vs. finite-sample claims and unidentifiable regimes (concept drift, unvisited walls) honestly separated?** **Yes.**
- **Remaining Pre-Implementation Conditions:** Lock `tau_nuis = 0.25`, `min_interior_n = 20`, `min_cell_n = 25` (non-overridable), and size any future `F5/F6` calibration fit cohort to $\ge 35$ fresh seeds (never reusing `32001–32100`).
