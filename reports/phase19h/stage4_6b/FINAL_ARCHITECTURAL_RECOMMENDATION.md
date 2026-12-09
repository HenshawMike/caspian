# Project Caspian — Phase 19H Stage 4.6B: Final Architectural Recommendation
## Mathematical Closure Verdict & Governance Decision Gate

**Document:** `reports/phase19h/stage4_6b/FINAL_ARCHITECTURAL_RECOMMENDATION.md`  
**Branch:** `research/phase-19h-stage4-6-first-principles`  
**Governance Note:** `AGENTS.md` and `.agents/rules/first-principles-architecture-review.md` already enforce the mandatory first-principles & holistic architecture review principle — no further `AGENTS.md` modification is needed.

---

## 1. Formal Decision Gate Verdict

> ### **DECISION: `A. MATHEMATICALLY DEFENSIBLE — proceed to implementation and falsification design.`**

### Evidence-Based Justification:
1. **Every Stage 4.6A Red-Team Defect Is Mathematically Closed:**
   - **Defect 1 (Confounded Stage 0 Gram Screen):** Replaced by **shared `9`-parameter pooled-drift regression** (`31` DOF at $N=40$) emitting both $\operatorname{spec}(\hat A_T)$ (catches $A_T = -A_S$) and state-mean-free $G_\delta$, downgraded strictly to a conservative `4σ` necessary-condition pre-screen heuristic.
   - **Defect 2 ($w_i(r_i) > 0.85$ ICM Truncation Bias):** Replaced by a **strictly $z_t$-measurable geometric interior mask** $\mathcal{I}_{\text{geo}}$ + **Jacobian-projected wild bootstrap** ($T_{\text{ICM}}^\perp$, with $n_{\text{int}} \ge 16$ abstention guard and explicit wall-band unidentifiability disclosure).
   - **Defect 3 (Uncomputable Online `CVaR_0.20`):** Replaced by **closed-form Allen PRESS LOO-MSE** (reusing the exact same Stage 0 pooled factorization!) vs. per-action $\text{UCB}_{0.95}(\text{MSE}_{\text{src},a})$, keeping `CVaR_0.20` strictly as an offline evaluation metric and keeping `RECONSTRUCT`/`ABSTAIN` axiomatically inside stochastic $\widehat{\mathcal{A}}_{\text{safe}}$.
   - **Defect 4 (Overstated Calibration/Conformal Claims):** Bounded strictly to exact label-shift / stratum-exchangeability assumptions with target noise normalization $\hat\Sigma_{\varepsilon,T}$ and explicit single-shot prior-free fallback.
2. **Simpler, Not More Complex:** `Caspian-MinUCD` (`~320` LOC opt-in) eliminates unpooled `3`-DOF regressions, eliminates `12`-point 2-fold splits, eliminates uncomputable online CVaR, and eliminates duplicate 19G/19H EM — uniting four mechanisms behind **one shared sufficient-statistic object**.
3. **Zero Overstated Guarantees:** Every scope boundary (`A_{T,a}` heterogeneity, $K \le 8$, $O(1/N)$ boundary-indicator coupling at $N=40$, wall-band nonlinearity, unvisited cliffs) is transparently documented in [MATHEMATICAL_CLAIMS_LEDGER.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6b/MATHEMATICAL_CLAIMS_LEDGER.md).

---

## 2. Recommended Next Step (Pending Explicit Human Authorization)

1. Authorize opt-in prototype implementation of **`Caspian-MinUCD`** (`models/caspian_min_ucd.py`, zero edits to frozen Phase 19G or Stage 4 runner) + execution of the **10-case synthetic falsification suite** on the verified unused exploratory seed block **`32001–32100`** (`~8–12 min` on 4 cores).
2. Return full falsification results (including any failing cases!) for human review before designing or locking any Stage 5 confirmatory validation.

**STOPPED AT DECISION GATE:** Zero code implemented, zero seeds consumed, zero frozen artifacts modified, zero branches merged, and Phase 20 not started.
