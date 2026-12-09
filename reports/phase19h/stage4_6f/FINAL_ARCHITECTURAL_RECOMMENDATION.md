# Project Caspian — Phase 19H Stage 4.6F
## 12. Final Architectural Recommendation (`Caspian-MinUCD-D`)

**Date:** 2026-12-04  
**Branch:** `research/phase-19h-stage4-6-first-principles`  
**Immutable Baselines Preserved:** Frozen Phase 19G (`dcc4d68`), Stage 3.1–4.6E manifests, `Caspian-MinUCD-C` ([caspian_min_ucd.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd.py), `SHA-256: 3db764b842c23b3fb2104832fd0b10748a7ab28b94b5181fa7be7eb26f415686`).

---

## 1. Explicit Final Verdict

> ### **VERDICT: `A — MATHEMATICALLY DEFENSIBLE`**
>
> The reconstructed **`Caspian-MinUCD-D`** architecture is mathematically coherent, minimal (`~420` LOC projected, `< 2%` runtime overhead vs `Caspian-MinUCD-C`), free of internal contradictions, and cleanly resolves all three Stage 4.6E falsification failures (`F5`, `F6`, `F9`) from first principles without weakening any threshold or obscuring any identifiability limit.

---

## 2. Why Verdict `A` (and Not `B` or `C`)

- **All three Stage 4.6E defects have exact first-principles closures:**
  1. **`F6` & `F5` (Calibration):** Per-stratum Platt models with stratum-specific $\pi_{\text{cal,cov}}(s)$, explicit `prior_type ∈ {"unconditional", "covered"}`, non-overridable covered-count & logit-SE gates ($n_{0,\text{cov}}, n_{1,\text{cov}} \ge 25$, $\operatorname{SE}(\hat\delta_q) \le 0.30$), and typed `CALIBRATION_INVALID` / `MONDRIAN_CONFORMAL_ONLY` sentinels.
  2. **`F9` (Target Geometry):** Cross-fitted ($F=5$-fold) trimmed empirical $Z_t$ support intersected with the source box, total uncertainty margin $\sigma_{\text{tot}} = \sqrt{\sigma_{\text{trans}}^2 + \sigma_{\text{align}}^2 + \sigma_{\text{meas}}^2}$, `min_interior_n = 20`, and explicit abstention when geometry is boundary- or alignment-noise-dominated — without ever assuming empirical extrema identify physical walls.
  3. **Structural Adequacy & Unified Decision Theory:** Shao (2010) Dependent Wild Bootstrap ICM (original time indices $t_i$) + alignment-nuisance gate $\tau_{\text{nuis}}$ + strict non-silent-escalation invariant forbidding invalid calibration or abstained ICM from authorizing confident `TRANSFER`.
- **Honest Epistemic Boundaries Preserved:** Asymptotic validity (DWB-ICM, paired HAC, Platt) is explicitly separated from finite-sample guarantees (ridge-PRESS, Mondrian conformal under exchangeability), and unidentifiable regimes (concept drift, unvisited walls) are explicitly documented.

---

## 3. Recommended Next Step (Requires Separate Human Authorization)

If authorized by the human lead, proceed to **Phase 19H Stage 4.6G (Isolated Implementation & Fresh-Seed Exploratory Re-Falsification of `Caspian-MinUCD-D`)** with:
1. New isolated module `models/caspian_min_ucd_d.py` (preserving `models/caspian_min_ucd.py` and frozen Phase 19G completely untouched) + comprehensive unit & gradient/invariance tests.
2. Locked preregistration before execution with `tau_nuis = 0.25`, `min_interior_n = 20`, non-overridable `min_cell_n = 25`, unconditional-then-covered `F5` resampling, and $\ge 35$ fresh fit seeds for `F5/F6`.
3. Fresh disjoint exploratory seed block (never overlapping Stage 4 `10001–11350` or Stage 4.6E `32001–32100`), specifically auditing `F5`, `F6`, `F9`, **and** `C1/C2` $N=40$ recall under the conservative cross-fitted interior mask.

---

## 4. Strict Stopping Condition Honored

**STOPPED.** No implementation of `Caspian-MinUCD-D`, no falsification execution, no seed consumption, no default promotion, no branch merges, and no Phase 20 advancement have been performed.
