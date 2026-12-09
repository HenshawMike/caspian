# Phase 19H Stage 2.1 — Independent Forensic & Methodological Audit

**Audit Date:** 2026-12-01  
**Audit Verdict:** **`PASS — CLEARED FOR STAGE 3 PROTOCOL LOCK`** (with 3 mandatory statistical requirements carried into the Stage 3 Confirmatory Protocol)  
**Branch / Base Commit:** `feature/phase-19h-uncertainty-adequacy` @ `2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee`  
**Frozen Phase 19G Model Base:** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6` (verified untouched)

---

## 1. Deliverable & Cryptographic Integrity Verification

All Stage 2 and Stage 2.1 artifacts exist on disk, match their recorded SHA-256 hashes, and introduce **zero modifications** to any tracked Phase 19–19G file (`git diff --stat` empty):

| Artifact | Verified SHA-256 | Integrity |
|---|---|---|
| `logs/phase19g/p19g_stage_d_confirmatory_results.json` (Frozen) | `091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4` | **INTACT** |
| `models/probabilistic_diagnostics.py` (Frozen) | `1fac93ef0e785c50eca8513b011e347ac59b09636713b2615b043330059cf84e` | **INTACT** |
| `models/world_model.py` (Frozen) | `63d375b535e6ce6451a3a0f1276d15bf6c8b1538a4a043d1e59a27097b5abaab` | **INTACT** |
| `models/transfer_decision.py` (Frozen) | `aeeee163fbe462c0737ac7a821c95e0460ce695e3918fc9f49f9910a73109003` | **INTACT** |
| `models/uncertainty_adequacy.py` (Opt-in Candidate) | `eb9c697e62170499ac10b7bb170c79da287628ee152738f09ccb301d713bf638` | **VERIFIED** |
| `tests/test_phase19h.py` (`10/10`, `60/60` Phase 19–19H) | `5ac232da004f61244be27d07550a08ecd045b9d699683560a3dc4ff38b62a7c3` | **VERIFIED** |
| `experiments/phase19h_stage2_1_investigations.py` | `6d63ea8b7ff367d6e09bb0112907e63677b6e1e28cff0b40f7ea01eceda9292b` | **VERIFIED** |
| `logs/phase19h/p19h_stage2_1_exploratory_results.json` | `8fdd8010befc61bb53a09128a15903d8e65eebf7bca34af20e25baa9cd13b7fd` | **VERIFIED** |
| `docs/CSP-P19H-S2_1-E001.docx` | `17a21aa144b46aa9d7a0e601f470ef63c72ff028c30e53069b432fc08341040e` | **VERIFIED** |

- **Internal JSON Consistency:** `script_sha256` and `candidate_module_sha256` embedded inside `p19h_stage2_1_exploratory_results.json` match the files on disk bit-for-bit; Inv A contains `216` pair-budget rows (`72 × 3`); Inv B contains `480` per-seed rows (`40 × 3 × 4`); `confirmatory_seeds_touched == 0`.
- **AST Semantic Firewall:** `22` files scanned (`models/` + `prototype/`), **`0` violations**.

---

## 2. Independent Mathematical & Statistical Methodology Audit

### 2.1 Verified Soundness
1. **Empirical Huber-White HC1 Sandwich (`wls_hc1`):** Exact analytical derivation $M_{\mathrm{HC1}} = \frac{N_{\mathrm{eff}}}{N_{\mathrm{eff}} - p} \sum s_i s_i^\top + M_{\mathrm{shared}}$ verified PSD, scale-equivariant/invariant (`< 1e-8` across `0.1×–10×`), and free of arbitrary inflation constants. Soft ECM responsibility weighting was empirically proven necessary (`wls_hc1_unweighted` collapses to `0.38–0.59`).
2. **Safeguard C & Safeguard D Separation:** Code audit confirms dynamics compatibility gating uses *only* source-only `wls_sandwich` (zero target residuals) + scale-invariant Safeguard D ($\rho_{\mathrm{sup}} \le 2.0, \rho_{\mathrm{epi}} \le 2.5$). `wls_hc1` is strictly invoked post-compatibility, preventing target-residual leakage into the `C7` safety gate.
3. **Out-of-Sample Calibration Hygiene:** `PriorOddsPlattCalibrator`, `BetaCalibrator`, and `MondrianConformalBoundaryDetector` were fit strictly on disjoint `7801–7825` and evaluated on `7701–7725` with zero data leakage.
4. **Honest Reporting:** All failed hypotheses (`wls_hc1_unweighted`, `wls_cluster`, `null_calibrated_binom`) and residual trade-offs ($N=40$ `C2_exp_205` recall `0.150`, Brier/LogLoss resolution trade-off, low-$N$ label priority overlap) were reported candidly without threshold manipulation.

### 2.2 Mandatory Statistical Upgrades Required for Stage 3 Protocol
1. **Source-Cluster Bootstrap for Inv A (`P19H-H2`):** In Stage 2.1 Inv A, `72` pairs (`12` sources × `6` targets) shared source engrams, so pair-level bootstrap CIs slightly understate uncertainty. **Stage 3 MUST use source-cluster bootstrap** (resampling entire source engrams with replacement) for all `P19H-H2` confidence intervals.
2. **Explicit Multiplicity Correction Across Primary Endpoints:** Stage 2.1 was exploratory (`p`-values/CIs unadjusted). **Stage 3 MUST apply Holm-Bonferroni family-wise error control ($\alpha_{\mathrm{FWER}} = 0.05$)** across all primary directional hypotheses while keeping hard safety bounds (`P19H-H7`) unrelaxed.
3. **Preservation of Documented $N=40$ `C2_exp_205` Recall Limitation:** Stage 3 MUST NOT relax `wls_hc1` or `geo_hessian` thresholds to chase $N=40$ `C2_exp_205` recall (`0.150`); the limitation must remain explicitly documented in the confirmatory protocol and report.
