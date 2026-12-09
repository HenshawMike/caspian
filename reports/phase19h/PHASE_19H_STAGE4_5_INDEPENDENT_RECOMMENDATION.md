# Project Caspian — Phase 19H Stage 4.5 Independent Recommendation
## Direct Answers to All 11 Governance Review Questions

**Document:** `reports/phase19h/PHASE_19H_STAGE4_5_INDEPENDENT_RECOMMENDATION.md`  
**Recommendation:** **ADOPT ALTERNATIVE B (Selective Mathematical & Algorithmic Restructuring — `TransferDecisionEngineV2` Opt-In)**  
**Governance Status:** **STOPPED AT REVIEW GATE — Awaiting Human Authorization Before Any Code or Experimentation**

---

## Direct Answers to the 11 Final Governance Review Questions

1. **What are the deepest underlying problems in the current system?**
   Five structural issues: (i) split-brain decision authority caused by bolting `D2_sand` onto frozen `19G` as a post-hoc override (`S4-H5` + duplicate EM); (ii) selection-biased prior transport ignoring `INSUFFICIENT_EVIDENCE` abstention rates (`S4-H3`); (iii) 0th-order scale-only misspecification gating blind to structured nonlinear drift (`S4-S4`); (iv) running L-BFGS-B EM *before* structural non-isomorphism screening (`seed 31041` ULP sensitivity + wasted `C7` compute); and (v) unbatched frozen `19G` rollout/unmixing loops capping end-to-end speedup at `1.59×`.

2. **Which failures share common causes?**
   - **`S4-H5` (`C3_dyn_only -3.521`, `CVaR_0.20 -1.974`) AND `Arm 4` `0.93–1.01×` speedup** share the exact same root cause: the 19G/19H post-hoc wrapper split.
   - **`Stage 4.4 seed 31041` (`C7` `psd` flip) AND wasted `C7` EM compute** share the same root cause: running L-BFGS-B EM before structural non-isomorphism screening.
   - **`S4-H3` (`pi=0.30/0.50` ECE)** is coupled directly to the `INSUFFICIENT_EVIDENCE` abstention mechanism.
   - By contrast, **`S4-S1` (`Cluster_C_alt` `1.865` RMSE)** is an independent test-harness bug (`CLUSTER_A_NOMINAL` hardcoded in `_compute_true_c2_offset`), and **`S4-S4` (`14%` nonlinear detection)** is a distinct statistical limitation of variance-ratio gating.

3. **Which components should be retained?**
   Retain **every** confirmatively validated core: (1) source-only `wls_sandwich` (`S4-H1: MET`), (2) oracle-free Lie-algebra `geo_hessian` (`S4-H2: MET`), (3) Safeguard D (`max_support_excursion = 2.0`) + `adaptive_misspec_guard` (`S4-H4: MET`, `0/450` harmful), (4) `MondrianConformalBoundaryDetector` (`0.9628` coverage), (5) Semantic Firewall & pure-NumPy analytical stack, and (6) Stage 4.4 opt-in `uncertainty_adequacy_fast.py` + pre-NumPy BLAS 1-thread pinning.

4. **Which components should be redesigned?**
   (1) The post-hoc 19G/19H decision wrapper → single-pass `TransferDecisionEngineV2` with lexicographic Tier-1 safety + per-action `dyn_shift` preservation; (2) `PriorOddsPlattCalibrator` prior transport → covered-population `(q_0, q_1)` Bayes transport; (3) `adaptive_misspec_guard` → augment with whitened-residual quadratic predictability test $F_{\text{nl}}$; (4) `_compute_true_c2_offset` → parameterize `src_env`; (5) Phase 20 `predict_step_latent` → batched tensor rollout.

5. **Which mathematical formulations should be reconsidered?**
   (1) Raw-prior Platt transport (replace with covered-population Bayes transport); (2) isotropic variance-ratio-only misspecification testing (augment with structured $F_{\text{nl}}$); (3) global-only `c_compat` override of per-action `dyn_shift` (replace with lexicographic safety-constrained rule). **Do NOT replace** `wls_sandwich`, `geo_hessian`, or `MondrianConformal` — their mathematics are validated and optimal for this regime.

6. **Which architectural changes could resolve multiple weaknesses?**
   **Single-pass `TransferDecisionEngineV2` + Pre-EM structural screen** simultaneously resolves `S4-H5` (`C3_dyn_only` & `CVaR_0.20`), eliminates `Arm 4` duplicate EM (`~31%` compute savings), removes `seed 31041` flat-landscape L-BFGS-B sensitivity, and strengthens `S4-H4` hard safety.

7. **What is the biggest opportunity to reduce computational cost?**
   **Algorithmic elimination over micro-optimization:** (1) eliminating duplicate EM in Arm 4 (`~5 min`), (2) pre-EM `C7` rejection (`~3–4 min`), and (3) batching `world_model.py:1188:predict_step_latent` in Phase 20 (`~8–10 min`), which together with Stage 4.4's `uncertainty_adequacy_fast.py` + BLAS pinning bring an 880-seed run from **`68.5 min` → `~17–22 min`**.

8. **What improvements could strengthen both scientific validity and computational efficiency?**
   (1) Single-pass `TransferDecisionEngineV2` (fixes `S4-H5` + eliminates duplicate EM); (2) Pre-EM non-isomorphic screen (fixes `C7` L-BFGS-B instability + cuts `C7` compute `~70%`); (3) Pre-NumPy BLAS 1-thread pinning (improves floating-point determinism + `1.32×` wall-clock gain); (4) Batched 3D Cholesky E-step & `wls_sandwich` (`14–38×` faster at `< 1.3e-14` exact equivalence).

9. **What should we stop doing?**
   - **Stop** bolting more post-hoc override wrappers onto frozen `TransferDecisionEngine` (`19G`).
   - **Stop** running `4,100s` confirmatory sweeps before running cheap `3–6 min` falsification probes (E1–E3) on targeted mathematical hypotheses.
   - **Stop** extrapolating isolated kernel speedups (`14–38×`) into end-to-end runtime claims without Amdahl's-Law accounting.
   - **Stop** treating `C7` post-EM `psd` flags as equivalent to pre-EM structural incompatibility.

10. **What should we investigate next?**
    Execute the prioritized 3-probe exploratory sequence from [PHASE_19H_STAGE4_5_PROPOSED_RESEARCH_ROADMAP.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/PHASE_19H_STAGE4_5_PROPOSED_RESEARCH_ROADMAP.md) (`~14 min` total compute on fresh exploratory seeds): **E1** (`Cluster_C_alt` generalization with fixed `src_env`, `~3 min`) → **E2** (covered-prior `S4-H3` + $F_{\text{nl}}$ `S4-S4`, `~5 min`) → **E3** (single-pass `V2` decision rule `S4-H5`, `~6 min`), followed by human review before any Stage 5 confirmatory lock.

11. **Is the current architecture worth continuing, or is a more fundamental restructuring justified?**
    **The statistical core is emphatically worth continuing; the layered 19G/19H wrapper is NOT.** Three of five primary hypotheses (`S4-H1`, `S4-H2`, and hard safety `S4-H4` at `0/450` harmful transfers) are already confirmatively proven on `880` pristine seeds. A monolithic rewrite (Alternative C) would be scientifically reckless and unnecessary; **Alternative B (selective restructuring into opt-in `TransferDecisionEngineV2`)** is the exact minimum-complexity, maximum-rigor path forward.
