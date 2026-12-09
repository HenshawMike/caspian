# Project Caspian — Phase 19H Stage 4.5 Proposed Research Roadmap
## Prioritized Experimental Strategy, Evidence Separation & Revalidation Matrix

**Document:** `reports/phase19h/PHASE_19H_STAGE4_5_PROPOSED_RESEARCH_ROADMAP.md`  
**Status:** **PROPOSAL ONLY — ZERO CONFIRMATORY EXECUTION AUTHORIZED IN STAGE 4.5**

---

## 1. Strict Evidence Separation Ledger

| Evidence Tier | Claims Covered |
| :--- | :--- |
| **`[VERIFIED-MATH]`** | Source-only `wls_sandwich` variance decomposition; HC1 over-correction on unshrunk 2-iter ECM residuals; exact covered-population prior-odds formula $\pi_{\text{tgt}}^{\text{cov}} = \frac{\pi_{\text{tgt}} q_1}{\pi_{\text{tgt}} q_1 + (1-\pi_{\text{tgt}})q_0}$; quadratic residual predictability $F_{\text{nl}}$ test; exact Holm-5, McNemar, and Bonf-3 Clopper-Pearson bounds; Amdahl's-Law ceiling. |
| **`[EXP-SUPPORTED]`** | Locked Stage 4 (`880` seeds): `S4-H1` MET (`Cluster_A` `ratio 1.13–1.15`, `cov95 0.91–0.93`), `S4-H2` MET (`23` vs `0` McNemar, $p=1.19\text{e-}7$), `S4-H4` MET (`0/450` harmful, `1/450` bnd FP), Mondrian `0.9628` coverage; Stage 4.4 `1.59×` actual speedup (`1.84–2.52×` Arms 1–3, `0` decision changes, `0.0` repeat diff). |
| **`[HYPOTHESIS]`** | Covered-prior transport fixes `S4-H3` (`ECE <= 0.06` all 5 shifts); lexicographic single-pass `V2` engine fixes `S4-H5` (`C3_dyn_only` & `CVaR_0.20`); $F_{\text{nl}}$ achieves `>= 80%` detection on `+0.12*s^2` (`S4-S4`) with `<= 0.05` FP; `wls_sandwich` generalizes to `Cluster_C_alt` (`S4-S1`) once `_compute_true_c2_offset(src_env)` is parameterized. |
| **`[PROPOSED-CORRECTION]`** | Implement Alternative B (`TransferDecisionEngineV2` opt-in + covered-prior transport + $F_{\text{nl}}$ + pre-EM structural screen + parameterized `src_env` harness + Phase 20 batched `predict_step_latent`). |
| **Unresolved Questions** | Does `wls_sandwich` genuinely generalize to `Cluster_C_alt` and non-Gaussian / heavy-clipping worlds? Can `F_nl` separate mild quadratic drift from `state_bound = 1.05` wall clipping without false positives? |

---

## 2. Prioritized Experimental Roadmap (Ranked by Information Gain / Compute Cost)

| Priority | Stage / Experiment | Resolves | Dependencies | Fresh Seed Budget | Est. Compute (4 Cores) | Falsification Criterion |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| **P1** | **E1: Non-`Cluster_A` Generalization Audit** (fix `src_env` in `_compute_true_c2_offset` on fresh seeds) | `S4-S1` (unproven generalization) | None (`10`-line test harness fix) | `40` (`S=30 × 10` on `Cluster_C_alt`, exploratory) | **`~3 min`** (with Stage 4.4 fast path) | Refuted if `wls_sandwich` fails `[0.80, 1.25]` or `cov95 ∈ [0.90, 0.99]` on `Cluster_C_alt`. |
| **P2** | **E2: Covered-Prior Calibration & $F_{\text{nl}}$ Exploratory Ablation** | `S4-H3` + `S4-S4` simultaneously | E1 clean | `120` exploratory seeds (`Fit/Val/Test` + `S4-S4` + `S4-S3` clip) | **`~5 min`** | Refuted if `ECE > 0.06` at any $\pi \in [0.15, 0.85]$ OR `F_nl` detection `< 80%` OR `C1–C4`/clip FP `> 0.05`. |
| **P3** | **E3: Single-Pass `TransferDecisionEngineV2` + Pre-EM Screen Prototype** | `S4-H5` + `Arm 4` duplicate EM + `seed 31041` C7 stability | E2 clean | `80` exploratory seeds (`C1–C7b` + utility + `CVaR_0.20`) | **`~6 min`** | Refuted if any condition drops `> 3.0`, `CVaR_0.20` drops `> 1.0`, or `C7/C7b` harmful transfer `> 0`. |
| **P4** | **E4: Locked Stage 5 Final Confirmatory Lock of `V2`** (strictly unweakened criteria) | Formal promotion gate for Phase 19H → Phase 20 | Human review of E1–E3 + locked registry | `~880` fresh pristine seeds (`40001+`) | **`~25–30 min`** (with single-pass EM + Stage 4.4 fast path) | Must pass **`5/5` primary + `S4-S1`** (zero weakening). |
| **P5** | **E5: Phase 20 Batched `predict_step_latent` & System Integration** | `< 20 min` full-suite runtime + Phase 20 consolidation | E4 `FULL PASS` + Phase 20 authorization | Phase 20 fresh splits | `~15–20 min` | Exact `< 1e-12` equivalence vs frozen `predict_step_latent`. |

---

## 3. Explicit Revalidation Matrix (What Remains Valid vs. What Must Be Revalidated)

- **Remains Valid Without Re-Testing:** Frozen Phase 19G (`dcc4d68`) baseline; Stage 4 `S4-H1` (`Cluster_A` `wls_sandwich` adequacy) and `S4-H2` (`geo_hessian` FP elimination) remain valid as long as `wls_sandwich` and `geo_hessian` are unchanged.
- **MUST Be Independently Revalidated After Alternative B Changes:**
  - `S4-H3` (after covered-prior `(q_0, q_1)` transport)
  - `S4-H4` (after pre-EM structural screen + $F_{\text{nl}}$ — **never assume safety is preserved without re-running `3 × 150` independent arms!**)
  - `S4-H5` (after single-pass lexicographic `V2` decision rule)
  - `S4-S1` & `S4-S4` (fresh generalization & nonlinear misspecification arms)
