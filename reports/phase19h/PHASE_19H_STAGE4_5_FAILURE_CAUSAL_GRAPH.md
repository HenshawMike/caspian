# Project Caspian — Phase 19H Stage 4.5 Failure Causal Graph
## Mapping Shared Root Causes vs. Independent Defects Across Stage 4 & Stage 4.4

**Document:** `reports/phase19h/PHASE_19H_STAGE4_5_FAILURE_CAUSAL_GRAPH.md`

---

## 1. End-to-End Failure Causal Graph

```mermaid
flowchart TD
    R1["Root Cause 1:\n19G Freeze Forced Post-Hoc\nDecision Wrapper (Split-Brain)"] --> F1["S4-H5 NOT MET:\nC3_dyn_only -3.521 &\nCVaR_0.20 -1.974"]
    R1 --> F2["Arm 4 Compute Waste:\nDuplicate EM inside\ndiagnose_and_execute (0.93x-1.01x)"]

    R2["Root Cause 2:\nAbstention & Calibration Decoupled\n(Pre-Abstention vs Covered Prior)"] --> F3["S4-H3 NOT MET:\npi=0.30 ECE=0.0634 &\npi=0.50 ECE=0.0700"]

    R3["Root Cause 3:\n0th-Order Scale-Only Misspec Guard\n(No Residual-State Structure Test)"] --> F4["S4-S4 NOT MET:\nOnly 14% detection on\n+0.12*s^2 nonlinear drift"]

    R4["Root Cause 4:\nL-BFGS-B EM Runs BEFORE\nStructural Non-Isomorphism Screen"] --> F5["Stage 4.4 seed 31041:\nULP-sensitive C7 psd bool flip\n(0 safety decision change)"]
    R4 --> F6["S4-H4 Edge Case:\n1/150 C7 boundary FP @N=120\n(0/450 harmful transfers)"]

    R5["Root Cause 5 (Instrumentation Only):\n_compute_true_c2_offset Hardcoded\nCLUSTER_A_NOMINAL (line 104-105)"] --> F7["S4-S1 INCONCLUSIVE:\nConstant 1.865 emp_rmse on\nCluster_C_alt (NOT model failure)"]

    R6["Root Cause 6:\nUnbatched Frozen 19G Kernels\n(predict_step_latent 190k einsums)"] --> F8["Stage 4.4 Amdahl Ceiling:\n43.7-46.7 min projected vs\n20-25 min target"]
```

---

## 2. Classification of Failures: Shared Causes vs. Independent Defects

| Observed Failure | Root Cause Class | Shares Root Cause With | Scientific vs. Engineering |
| :--- | :--- | :--- | :--- |
| **`S4-H5` (`C3_dyn_only -3.521`, `CVaR_0.20 -1.974`)** | Architectural (Split-brain wrapper) | `Arm 4` duplicate EM (`0.93–1.01×` speedup) | **Both** (fixing wrapper fixes `S4-H5` AND speeds up `Arm 4`!) |
| **`S4-H3` (`pi=0.30/0.50` ECE `0.063/0.070`)** | Mathematical (Selection-biased prior transport) | `INSUFFICIENT_EVIDENCE` abstention layer | **Mathematical** (2-line covered-prior Bayes correction) |
| **`S4-S4` (`14%` nonlinear detection)** | Statistical (Scale-only guard) | None (distinct from `C7` structural mismatch) | **Statistical** (requires quadratic residual $F$-test) |
| **`S4-S1` (`Cluster_C_alt` `1.865` RMSE)** | **Instrumentation bug** (`CLUSTER_A_NOMINAL` hardcoded) | None (model `wls_sandwich` scaled cleanly) | **Test harness defect** (generalization unproven, not refuted) |
| **`Stage 4.4 seed 31041` (`C7` `psd` flip) & `S4-H4` `1/150`** | Algorithmic (Late post-EM gating on non-convex `C7`) | Wasted `C7` EM compute | **Both** (pre-EM structural screen fixes stability AND compute) |
| **`Stage 4.4` `46.7 min` vs `20–25 min` target** | Computational (Frozen 19G `predict_step_latent` + `fit_source`) | `Arm 5` (`1.07×`) & `Arm 6` (`1.03×`) | **Engineering** (Amdahl's-Law ceiling under 19G freeze) |
