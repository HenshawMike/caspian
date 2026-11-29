# Phase 19F (`CSP-P19F-E001`) — Stage E Independent Confirmatory Report

- **Locked Pre-Confirmatory Commit:** `ad7a4f8235abd90c76fcfa1299944b84fd8155e8` (`feature/application-prototype`)
- **Locked Confirmatory Results:** [logs/phase19f/p19f_confirmatory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19f/p19f_confirmatory_results.json) (`seeds 391–410`, $n = 20$, strictly disjoint from all prior seeds `1–380` & `9001–9965`)
- **Permanent Layer B Report:** [docs/CSP-P19F-E001.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/CSP-P19F-E001.docx)
- **Official Confirmatory Outcome:** **`5/6` Pre-Registered Hypotheses `MET`** (`P19F-H1, H2, H3, H4, H6` `MET`; `P19F-H5` `NOT MET`).

---

## 1. Stage C — 2×2 Constraint vs. Dynamics Separation (All 6 Mechanisms, $n = 20$, $100$ Trials)

| Mechanism | TP / FP / FN / TN | Precision | Recall | F1 | FPR | `C01_dyn_only` FPs | Brier | 5-bin ECE | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_current_19e`** *(baseline)* | `18 / 5 / 42 / 35` | `0.783` | `0.300` | `0.4337` | `0.125` | `5/20` | `0.4700` | `0.4700` | `40.7` |
| **`M1_direct_contact`** | `56 / 7 / 4 / 33` | `0.889` | `0.933` | `0.9106` | `0.175` | `5/20` | `0.0959` | `0.0887` | `12.5` |
| **`M2_transition_residual`** | **`59 / 2 / 1 / 38`** | **`0.967`** | **`0.983`** | **`0.9752`** | **`0.050`** | **`0/20`** | **`0.0295`** | `0.0671` | **`11.4`** |
| **`M3_reachability_support`** *(failed)* | `60 / 18 / 0 / 22` | `0.769` | `1.000` | `0.8696` | **`0.450`** | `6/20` | `0.1361` | `0.1291` | `10.0` |
| **`M4_action_contrast_truncation`** | `54 / 2 / 6 / 38` | `0.964` | `0.900` | `0.9310` | **`0.050`** | **`0/20`** | `0.0735` | **`0.0659`** | `15.2` |
| **`M5_constraint_inference`** *(new)* | **`58 / 4 / 2 / 36`** | **`0.935`** | **`0.967`** | **`0.9508`** | **`0.100`** | **`2/20`** | **`0.0460`** | **`0.0765`** | **`12.2`** |

---

## 2. Stage B — Observability & Zero-Contact Abstention ($n = 20$, $120$ Trials)

| Mechanism | TP / FP / FN / TN *(B1+B2)* | F1 | FPR | Brier | 5-bin ECE | `B3` Zero-Contact `INSUFFICIENT_EVIDENCE` (`40` trials) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_current_19e`** | `12 / 0 / 28 / 40` | `0.4615` | `0.000` | `0.3500` | `0.3500` | **`0.0%` (`0/40`)** |
| **`M1_direct_contact`** | `40 / 3 / 0 / 37` | `0.9639` | `0.075` | `0.0366` | `0.1054` | **`100.0%` (`40/40`)** |
| **`M2_transition_residual`** | `40 / 4 / 0 / 36` | `0.9524` | `0.100` | `0.0491` | `0.0886` | **`100.0%` (`40/40`)** |
| **`M3_reachability_support`** | `40 / 29 / 0 / 11` | `0.7339` | **`0.725`** | `0.2392` | `0.2731` | **`0.0%` (`0/40`)** |
| **`M4_action_contrast_truncation`** | `40 / 3 / 0 / 37` | `0.9639` | `0.075` | **`0.0317`** | **`0.0427`** | **`100.0%` (`40/40`)** |
| **`M5_constraint_inference`** | **`40 / 3 / 0 / 37`** | **`0.9639`** | **`0.075`** | **`0.0463`** | **`0.0870`** | **`100.0%` (`40/40`)** |

---

## 3. Forensic Analysis of `P19F-H5` (`NOT MET`) & Key Scientific Observations

1. **Why `P19F-H5` Missed `bnd_shift F1 >= 0.80` (`0.7238`) Despite `20/20` on `C5` and `18/20` on `C6`:**
   - Across all compatible conditions `C1–C6`, `M5` achieved **`20/20` (`100%`)** on `C5_bnd_only`, **`18/20` (`90%`)** on `C6_combined`, and low FPs on `C1–C4` (`3/20, 2/20, 2/20, 2/20` $\implies$ `C1–C6` `bnd_shift F1 = 0.8736`).
   - However, in `models/transfer_decision.py`, `use_constraint_inference=True` invoked `ConstraintInferenceModule` *before* gating on `f_compat < self.min_compat_frac`. On **`C7_non_isomorphic`** (where no $Q \in O(K)$ aligns source dynamics to target dynamics and `true_bnd = 0`), `M5` was evaluated on an unaligned non-isomorphic world, producing **`18/20` false positives** that alone pulled `bnd_shift F1` from `0.8736` down to `0.7238` and `Macro-F1` from `~0.90` to `0.8596` (still exceeding Phase 19E's `0.80` bar and `2.69x` higher than Phase 19E's `0.2692`!).
   - Downstream operational score remained strong: **`+27.49` vs `always_scratch` ($p = 0.0001$)**, **`+0.23` vs Phase 19E**, and **`0.00` negative transfer on `C7_non_isomorphic` (`0.0%` negative-transfer rate)**.
   - *First-principles lesson for Phase 20:* Comparative boundary diagnosis is only identifiable when the underlying dynamics are alignable (`f_compat >= 0.50`); on non-isomorphic worlds (`f_compat < 0.50`), comparative boundary diagnosis must emit `INSUFFICIENT_EVIDENCE` (`False`), not `CHANGED`.
2. **Honest Finding on `M2` vs `M5`:**
   - On unseen confirmatory seeds `391–410`, standalone `M2_transition_residual` slightly edged `M5_constraint_inference` on Stage C (`F1 = 0.9752 vs 0.9508`, `Brier = 0.0295 vs 0.0460`, `C01_FP = 0/20 vs 2/20`), while `M5` edged `M2` on Stage B (`F1 = 0.9639 vs 0.9524`, `FPR = 7.5% vs 10.0%`, `Brier = 0.0463 vs 0.0491`). Both decisively outperform `M0` (`0.4337`) and `M3` (`45%–72.5%` FPR) at **`< 1 ms` (`0.982 ms`)** compute cost.
