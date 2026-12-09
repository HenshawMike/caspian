# Project Caspian — Phase 19H Stage 4.6E (Phase A): Independent Preregistration Audit
## Pre-Execution Verification of All 10 Falsification Cases (`32001–32100`)

**Document:** `reports/phase19h/stage4_6e/PREREGISTRATION_AUDIT.md`  
**Preregistration Audited:** [PHASE_19H_STAGE4_6D_FALSIFICATION_PREREGISTRATION.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_STAGE4_6D_FALSIFICATION_PREREGISTRATION.md)  
**Audit Verdict:** **`PASS — AUTHORIZED TO EXECUTE PHASE B (SEEDS 32001–32100)`**

---

## 10-Point Independent Audit Checklist

| # | Audit Item | Independent Finding | Status |
| :-: | :--- | :--- | :---: |
| **1** | Complete preregistration review | All `10` cases (`F1`–`F10`) have explicit seed ranges, primary metrics, and falsification triggers. | **PASS** |
| **2** | Verification of all 10 cases | Covers compatible + `Cluster_C_alt` (`F1`), `C7/C7b/U3` (`F2`), `C3_dyn_only` (`F3`), quad/cubic/bilinear (`F4`), 5 prevalence shifts (`F5`), covariate shift (`F6`), low-$N$ (`F7`), adversarial isotropic/scaling (`F8`), heavy wall clip (`F9`), and `RECONSTRUCT > TRANSFER` (`F10`). | **PASS** |
| **3** | Hypotheses, thresholds & stopping criteria | All thresholds match or tighten Stage 4 criteria (`0/20` harmful, `ECE <= 0.06`, `C3 >= -1.5`, `CVaR >= -1.0`, `>= 80%` quad / `>= 70%` cubic & bilinear). Zero weakening. | **PASS** |
| **4** | Seed allocation & zero confirmatory overlap | `32001–32100` (`100` pairwise-disjoint seeds) verified `0` overlaps with all historical & Stage 4 confirmatory seeds (`10001–11350`). | **PASS** |
| **5** | Frozen Phase 19G preservation | All `8` prior manifests (`Stage 3.1` through `Stage 4.6C`) + Stage 4.6D (`10/10`) intact bit-for-bit; `0` edits to frozen Phase 19G. | **PASS** |
| **6** | Runner guard & overwrite protection | Requires `--execute-falsification --confirm-token STAGE4_6D_FALSIFY`; raises `FileExistsError` if output JSON exists; pre-NumPy BLAS 1-thread pinned. | **PASS** |
| **7** | Statistical power & Type-I evaluation | Exploratory falsification (`n = 5–20`/case) is designed to *expose defects quickly*; passing F1–F10 is necessary for broader confirmatory validation, NOT confirmatory proof. | **PASS** |
| **8** | Newey-West HAC lag sensitivity | Lag-1 Bartlett HAC ($\max(\hat\gamma_0 + \hat\gamma_1, 0.5\hat\gamma_0)$) captures lag-1 Markov autocorrelation at `n_a ≈ 8` without losing degrees of freedom to higher lags. | **PASS** |
| **9** | ICM wild-bootstrap validity | Strictly $z_t$-measurable $\mathcal{I}_{\text{geo}}$ + constant-offset centering preserves heteroskedasticity-robust null calibration (`20`-draw check: mean $p \approx 0.48$) and power on quad/cubic/bilinear alternatives. | **PASS** |
| **10** | Calibration & conformal scope | Explicitly enforces `n_cell >= 25` for covered-prior shift and falls back to prior-free Mondrian conformal when strata are sparse or $\pi$ is unknown. | **PASS** |
