# Phase 19H Stage 2.1 — Targeted Exploratory Resolution Research Plan

**Status:** `EXPLORATORY ONLY — NOT CONFIRMATORY EVIDENCE`  
**Branch:** `feature/phase-19h-uncertainty-adequacy`  
**Base Stage D Commit (Unchanged):** `2fc42b487e3efeed19b1b43b0ce2d3ce7e9005ee`  
**Frozen Phase 19G Model Base (Unchanged):** `dcc4d68c68e83c977cb8e8c8bb19084e1ae772a6`  
**Stage D Raw JSON SHA-256 (Verified Intact):** `091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4`

---

## 1. Objective & Scope

Stage 2.1 resolves the five concrete methodological weaknesses exposed by Phase 19H Stage 2 (`CONDITIONAL — ADDITIONAL EXPLORATION REQUIRED`) before any Stage 3 confirmatory locking:

1. **Investigation A — Close the `1.34×` WLS Sandwich Uncertainty Gap:** Diagnose and resolve the residual underestimation of alignment uncertainty on `Cluster_A` ($N_{\mathrm{src}}=350, N\in\{80, 120\}$) via empirical Huber-White residual meat (`HC0`, `HC1` finite-sample degrees-of-freedom correction, and episode cluster-robust covariance), without arbitrary inflation factors and while preserving Safeguard C.
2. **Investigation B — `C7_non_isomorphic` Safety Failure at $N=120$:** Reconstruct the exact failing Stage 2 exploratory seed (`7205`), derive a principled, seed-agnostic mathematical safeguard against out-of-support epistemic covariance inflation (Safeguard D), and test it on **40 fresh, independent exploratory seeds** across `C7`, `C7b`, and negative controls.
3. **Investigation C — `C6_combined` Recall Reduction (`0.65 → 0.40`) & Calibration:** Decompose whether the `C6` recall drop is caused by honest uncertainty estimation, excessive abstention, calibration errors, information limitations, or threshold mismatch — preserving proper scoring rules (Brier, Log Loss) and out-of-sample calibration without concealing uncertainty.
4. **Investigation D — Five-Category Misspecification & Clipping Triggers:** Construct controlled exploratory stress conditions independently activating (i) shared-source error, (ii) geometric misspecification, (iii) nonlinear transition misspecification, (iv) heavy wall clipping (including forced-clip `C5` rescue), and (v) insufficient observational evidence, reporting per-category FPR/FNR.
5. **Investigation E — Integrated Decision Safety:** Evaluate the best surviving candidate combination against frozen Phase 19G on fresh exploratory seeds across overall utility, per-condition utility, worst-20% `CVaR`, negative-transfer frequency, FPR/FNR, coverage, selective risk, and calibration quality.

---

## 2. Preservation & Fresh Exploratory Seed Governance

- **Frozen Phase 19G (`dcc4d68`) & Historical Artifacts:** Zero edits to tracked Phase 19–19G files. All Stage 2.1 methods are opt-in additions to [uncertainty_adequacy.py](file:///home/henshawmike/Projects/Project_Caspian/models/uncertainty_adequacy.py).
- **Confirmatory Seed Isolation:** Zero access to locked confirmatory blocks (`501–530`, `1101–1150`, `1201–1260`, `1401–1950`) or spent Phase 19G seeds (`451–470`).
- **Newly Verified Exploratory Seed Blocks (Verified `0` Overlaps Across All 335 Repo JSON Logs):**

| Block Name | Seed Range | Count | Purpose |
|---|---:|---:|---|
| `s21_unit` | `7501–7520` | 20 | Synthetic unit & Monte Carlo verification |
| `s21_inv_a_src` × `s21_inv_a_tgt` | `7601–7612` × `7651–7656` | 72 pairs | Independent Inv A HC0/HC1/Cluster sandwich validation |
| `s21_eval_src` | `7701–7725` | 25 | Independent Inv C (`C6` recall/cal), Inv D (5-cat/clip), Inv E (utility) |
| `s21_calib_fit` | `7801–7825` | 25 | Disjoint calibration-fit split for Inv C & Inv E |
| `s21_c7_stress` | `7901–7940` | 40 | Independent Inv B `C7` / `C7b` / negative-control safety stress test ($N=40,80,120$) |

- **Diagnostic-Only Inspection:** Stage 2 exploratory seed `7205` is inspected *only* for forensic root-cause reconstruction in Inv B; all validation of the proposed safeguard is performed strictly on the independent `7901–7940` and `7701–7725` blocks.

---

## 3. Baseline Pre-Implementation SHA-256 Provenance

| File | Pre-Stage 2.1 SHA-256 |
|---|---|
| `logs/phase19g/p19g_stage_d_confirmatory_results.json` | `091e14b998bf1296e8adf709991af1928303744594f772578e1bccbb5340dfa4` |
| `models/probabilistic_diagnostics.py` | `1fac93ef0e785c50eca8513b011e347ac59b09636713b2615b043330059cf84e` |
| `models/world_model.py` | `63d375b535e6ce6451a3a0f1276d15bf6c8b1538a4a043d1e59a27097b5abaab` |
| `models/transfer_decision.py` | `aeeee163fbe462c0737ac7a821c95e0460ce695e3918fc9f49f9910a73109003` |
| `models/uncertainty_adequacy.py` (Stage 2 baseline) | `eae8cd88b4770effba7a78f933b8d794613b608d9ff249db0561847de5c48931` |

