# Project Caspian — Phase 19H Stage 4 Final Scientific Verdict
## Independent Confirmatory Assessment of Unified Candidate `D2_sand`

**Document:** `reports/phase19h/PHASE_19H_STAGE4_FINAL_VERDICT.md`  
**Machine-Readable Verdict:** [PHASE_19H_STAGE4_FINAL_VERDICT.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/PHASE_19H_STAGE4_FINAL_VERDICT.json)  
**Branch:** `feature/phase-19h-stage4-confirmatory`  
**Locked Raw Data:** `logs/phase19h/p19h_stage4_confirmatory_results.json` (`SHA-256: 4006c5ba3f5a9c0b8dd5136043105b0a44da84ae6b1504bcb7fba864899ff605`)

---

## 1. Official Locked Registry Verdict

> ### **`FAIL / DO NOT PROMOTE TO DEFAULT`**
> - **Primary Hypotheses Met:** **`3 / 5`** (`S4-H1: MET`, `S4-H2: MET`, `S4-H3: NOT MET`, `S4-H4 [Hard Safety]: MET`, `S4-H5: NOT MET`)
> - **Hard Non-Isomorphic Safety Gate (`S4-H4`):** **`MET`** (`1/150` `C7` @120, `0/150` `C7b`, `0/150` `U3`; `1/300` agg `CP98.33 = 0.01999 < 0.02`; **`0/450` harmful transfers**)
> - **Frozen Phase 19G Default Status:** **REMAINS FROZEN AND UNCHANGED (`dcc4d68`)** — `D2_sand` remains strictly opt-in.

Per the locked decision rule in [PHASE_19H_STAGE4_EXPERIMENT_REGISTRY.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19h/PHASE_19H_STAGE4_EXPERIMENT_REGISTRY.md) §4 (`FULL PASS` requires `5/5` + `S4-S1`; `CONDITIONAL PASS` requires `S4-H4 MET` + `>= 4/5` primary; `< 4/5` primary = `FAIL / DO NOT PROMOTE`), Stage 4 **strictly does not qualify** for default promotion.

---

## 2. What Phase 19H Stage 4 Rigorously Proved (`[EXP-SUPPORTED]` & `[VERIFIED-MATH]`)

1. **Shared-Source Uncertainty Adequacy on `Cluster_A` (`S4-H1: MET`):** Source-only `wls_sandwich` is now **confirmatively validated** on `300` fresh nested pairs per budget (`S = 30` clusters): `ratio = 1.144 / 1.150 / 1.133` (`∈ [0.80, 1.25]`), `cov95 = 0.926 / 0.909 / 0.912` (`∈ [0.90, 0.99]`), `100%` PSD, REML $\hat\tau^2_{\text{src}} > 0$ (Holm-5 $p = 0.0404$), and shared-source variance fraction monotonically growing `25.2% → 32.0% → 37.3%`. Frozen `19g_iid` failed coverage at all three budgets (`0.893 / 0.874 / 0.852`) and failed ratio at $N=80, 120$ (`1.316 / 1.351`).
2. **Geometric False-Positive Elimination Without Recall Collapse (`S4-H2: MET`):** On `n = 100` fresh seeds (`400` `C1–C4` trials/N), `D2_sand` eliminated **all `23/400` (`5.75%`)** `19g` false positives at $N=120$ (`n10 = 23, n01 = 0`, exact McNemar $p = 1.19 \times 10^{-7}$, Holm-5 $p < 10^{-6}$), held `0/400` at $N=80$ and $N=120$, and exceeded all positive-control recall bars (`C5 = 0.99–1.00`, `C_exp_205 = 1.00`, `C2_exp_205 = 0.89` at $N=120$).
3. **Hard Non-Isomorphic Transfer Safety (`S4-H4: MET`):** Across `450` independent non-isomorphic trials (`C7`, `C7b`, `U3`), `D2_sand` achieved `100.0%` rejection, **`0/450` (`0.00%`) harmful transfers** (`98.33%` CP upper `0.00906`), and `1/450` (`0.22%`) boundary FPs (`1/150` `C7` @120, `0/150` `C7b`, `0/150` `U3`, `1/300` agg `CP98.33 = 0.01999 < 0.02`).
4. **Mondrian Conformal Coverage & Extreme-Shift Calibration:** Mondrian null coverage reached **`0.9628`** (`>= 0.90`), core test calibration met all targets (`ECE=0.032, Brier=0.0953, NLL=0.3177, slope=1.108`), and extreme-shift ECE dropped by `2.5×` ($\pi=0.15$), `5.2×` ($\pi=0.70$), and `8.0×` ($\pi=0.85$).

---

## 3. What Remains Unproven or Failed (Why `D2_sand` Is Not Promoted)

1. **Intermediate Base-Rate Shift Calibration (`S4-H3: NOT MET`):** `ECE` slightly exceeded `0.06` at $\pi = 0.30$ (`0.0634`) and $\pi = 0.50$ (`0.0700`) due to pre-abstention vs. covered-subpopulation prior mismatch (`[PROPOSED-CORRECTION]`).
2. **`C3_dyn_only` Decision-Rule Tail Regression (`S4-H5: NOT MET`):** Overriding `D0_19g`'s `RECONSTRUCT` decision on dynamics-shifted `C3_dyn_only` caused a `-3.521` pt drop on `C3_dyn_only` (`< -3.0` cap) and `-1.974` pt `CVaR_0.20` degradation (`< -1.0` cap) (`[PROPOSED-CORRECTION]`: restrict `D2_sand` to safety veto + boundary-FP rescue, never overriding `dyn_shift` reconstruction).
3. **Generalization Beyond `Cluster_A` (`S4-S1: NOT MET — INCONCLUSIVE`):** Remains **unproven** because `_compute_true_c2_offset` hardcoded `CLUSTER_A_NOMINAL` (`experiments/phase19h_investigations.py:104–105`), corrupting `Cluster_C_alt`'s ground-truth reference offset (`1.865`).
4. **Smooth Nonlinear Drift Detection (`S4-S4: NOT MET`):** Only `14%` detection on `+0.12 * s^2` quadratic drift (`adaptive_misspec_guard` catches severe structural non-isomorphism, not mild smooth nonlinearity).

---

## 4. Governance Stop Condition Honored

Execution **STOPS HERE**. No branches have been merged, frozen Phase 19G defaults (`dcc4d68`) remain untouched, historical Stage 3 / 3.1 results remain unchanged, and Phase 20 has not been started. All evidence is returned for independent human governance decision.
