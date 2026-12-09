# Project Caspian — Phase 19H Stage 4.5 Architectural Analysis
## Structural Tensions in the Layered 19G + 19H Design & Internal Consistency Audit

**Document:** `reports/phase19h/PHASE_19H_STAGE4_5_ARCHITECTURAL_ANALYSIS.md`

---

## 1. The Core Architectural Diagnosis: Wrapper Debt vs. Native Integration

During Phase 19H, a strict governance rule froze Phase 19G (`dcc4d68`) and forced every 19H innovation (`wls_sandwich`, Safeguard D, `geo_hessian`, `PriorOddsPlatt`, `MondrianConformal`) to live **outside** `TransferDecisionEngine` as opt-in post-hoc wrappers. That rule was essential for fair scientific comparison against Phase 19G, **but it created four structural architectural defects**:

1. **Split-Brain Decision Authority (`S4-H5` Root Cause):**
   - `TransferDecisionEngine` (`19G`) computes its own per-action dynamics diagnosis (`dyn_shift` via `rho_dyn > 3.5` and `act_decs`), its own reward diagnosis (`rho_rew > 12.0`), and its own `TRANSFER / ADAPT / RECONSTRUCT` decision.
   - `D2_sand` then wraps `rep_0` with a *second* global compatibility gate (`c_compat`) and a hard-coded override (`if rep_0.decision == "RECONSTRUCT" and c_compat.compatible and not repr_s: force ADAPT`).
   - **Result:** Two incompatible models of dynamics compatibility fought each other on `C3_dyn_only` — `19G` correctly saw per-action dynamics shift and chose `RECONSTRUCT`, while `D2_sand`'s global mixture gate overrode it to `ADAPT`, losing `-3.521` pts on `C3_dyn_only` and `-1.974` pts on `CVaR_0.20` (`S4-H5: NOT MET`).
2. **Duplicate EM Execution (`Arm 4` & `Arm 5` Compute Waste):**
   - Because `D2_sand` sits outside `TransferDecisionEngine`, every safety and utility trial runs `run_iterative_probabilistic_inference` once for `D2_sand` and a **second** time inside `eng_19g.diagnose_and_execute` on the exact same `(X_t, A_t, X_next)` transitions (`~31%` wasted compute in Arm 4).
3. **Decoupled Abstention & Calibration Layers (`S4-H3` Root Cause):**
   - `compare_constraints_adequacy` decides abstention (`INSUFFICIENT_EVIDENCE`), while `PriorOddsPlattCalibrator` assumes raw deployment prevalence $\pi_{\text{tgt}}$ without conditioning on the abstention indicator $C=1$. The two layers do not share the selection rates $(q_0, q_1)$.
4. **Post-EM Safety Gating Instead of Pre-EM Structural Screening (`Stage 4.4 seed 31041` & `S4-H4` `1/150` `C7`):**
   - Non-isomorphic `C7` worlds are currently pushed all the way through Procrustes alignment and 2-iteration L-BFGS-B M-step *before* Safeguard D (`max_support_excursion > 2.0`) and `adaptive_misspec_guard` (`ratio > 2.5`) reject them. That wastes `100%` of `C7` EM compute and exposes `C7` to flat-landscape L-BFGS-B sensitivity.

---

## 2. Internal Consistency Matrix of Current `D2_sand`

| Interface | Internally Consistent? | Failure / Tension Observed |
| :--- | :---: | :--- |
| `Soft-ECM` $\to$ `wls_sandwich` | **YES** | Validated (`S4-H1: MET`, `ratio 1.13–1.15`, `cov95 0.91–0.93`). |
| `wls_sandwich` + `geo_hessian` $\to$ `C1–C4` / `C5` / `C2_exp_205` | **YES** | Validated (`S4-H2: MET`, `23` vs `0` McNemar, $p = 1.19\text{e-}7$). |
| `Safeguard D` + `adaptive_misspec_guard` $\to$ `C7/C7b/U3` | **YES** | Validated (`S4-H4: MET`, `0/450` harmful transfers, `1/450` bnd FP). |
| `Abstention (3-way)` $\to$ `PriorOddsPlattCalibrator` | **NO** | Pre-abstention vs. covered prevalence mismatch (`S4-H3: NOT MET`). |
| `19G dyn_shift` $\leftrightarrow$ `19H global c_compat override` | **NO** | Split-brain override hurt `C3_dyn_only` (`-3.521`) & `CVaR_0.20` (`-1.974`) (`S4-H5: NOT MET`). |
| `adaptive_misspec_guard` $\to$ Smooth Nonlinearity | **NO** | Isotropic variance ratio blind to structured $z^2$ drift (`S4-S4: 14%`). |
| `Generalization Harness` $\to$ Non-`Cluster_A` Worlds | **NO** | `_compute_true_c2_offset` hardcoded `CLUSTER_A_NOMINAL` (`S4-S1: Inconclusive`). |
