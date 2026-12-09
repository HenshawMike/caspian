# Project Caspian — Phase 19H Stage 4.6B: Architecture Comparison
## Uniform Evaluation of `D2_sand`, `V2`, `Caspian-UCD`, `Caspian-UCD-R`, and `Caspian-MinUCD`

**Document:** `reports/phase19h/stage4_6b/ARCHITECTURE_COMPARISON.md`

---

| Scientific Requirement | `D2_sand` (Stage 4) | `V2` (Stage 4.5) | `Caspian-UCD` (4.6) | `Caspian-UCD-R` (4.6A) | **`Caspian-MinUCD` (4.6B)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mathematical Closure (0 Known Analytic Defects)** | No (`H3`, `H5`, `S4`) | No (`z^2`-only) | No (`3` defects) | Partial (`3`-DOF unpooled OLS; `12`-pt 2-fold split) | **YES (all defects resolved; caveats explicit)** |
| **Stage 0 Pre-EM Robustness (`N=40`)** | None | None | Invalid (confounded) | High variance (`3` DOF/action) | **Pooled drift (`31` DOF @ $N=40$)** |
| **Nonlinear Adequacy (`S4-S4`)** | `14%` on $+0.12s^2$ | $z^2$-only | Broken ($w_i>0.85$) | 2-fold too sparse at $N=40$ | **Full-$n_{\text{int}}$ Projected $\mathcal{I}_{\text{geo}}$ ICM** |
| **Decision Computability (`S4-H5`)** | Failed `C3`/`CVaR` | Heuristic remove | Uncomputable CVaR | Separate per-action LOO fits | **Closed-form PRESS LOO from shared fit** |
| **Calibration & Conformal Honesty (`S4-H3`)** | Selection-biased | Label-shift only | Overstated C4 | Explicit assumptions | **Stratified $q_y$ + pivotal $\hat\Sigma_{\varepsilon,T}$ + C4** |
| **Hard Safety (`S4-H4`)** | Proven `0/450` | Unverified | Overstated safe set | Stochastic $\widehat{\mathcal{A}}_{\text{safe}}$ | **Stochastic $\widehat{\mathcal{A}}_{\text{safe}}$ + axiomatic fallback** |
| **Architectural Simplicity (LOC / Mechanisms)** | Medium (wrapper) | Moderate (~350) | Complex (~450) | Moderate (~380) | **Simplest (~320 LOC, 1 shared fit)** |
| **Experimental Evidence Status** | `3/5` Primary MET | Unverified | Unverified | Unverified | **Unverified (ready for falsification)** |

**Why `Caspian-MinUCD` Wins:** It does NOT add more machinery than `Caspian-UCD` or `Caspian-UCD-R` — it **removes** unpooled `3`-DOF regressions, removes `12`-point 2-fold splits, removes uncomputable online CVaR, and unifies Stage 0 + scratch LOO-MSE + noise estimation into **one shared `9`-parameter pooled linear factorization**.
