# Phase 19H — Full-Repository Seed Provenance & Data-Splitting Audit

**Document:** `docs/phase19h/PHASE_19H_SEED_PROVENANCE_AUDIT.md`  
**Audit Scope:** Every JSON experiment log across the entire repository (`logs/**/*.json` — **`40` files with integer seeds, `321` unique historical seeds across Phases 1–19G**)  
**Verification Date:** 2026-12-01  
**Machine-Readable Companion:** [PHASE_19H_STAGE1_1_VERIFICATION.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/PHASE_19H_STAGE1_1_VERIFICATION.json)

---

## 1. Historical Seed Inventory & `seed 555` Collision Resolution

In Stage 1, `conf_h2` was initially allocated `551–625`, which passed a Phase 19-only scan (`logs/phase19*/*.json`, `20` files) but collided with **`seed 555`** in four historical Phase 7–8 logs discovered by the independent full-repository scan:
- `logs/phase7_e004_results.json` (and archive copy `logs/archive_pre_phase10/phase7_e004_results.json`)
- `logs/phase7_e005_results.json` (and archive copy)
- `logs/phase7_e005_r2_results.json` (and archive copy)
- `logs/phase8_e002_results.json` (and archive copy)

**Resolution:** Range `551–625` has been **permanently retired** from Phase 19H. All `11` revised Phase 19H seed splits below were programmatically verified against all **`40` historical JSON logs (`321` unique seeds)** with **`0` historical overlaps** and **`0` mutual overlaps**.

---

## 2. Verified Collision-Free Phase 19H Seed Allocation (`11` Strictly Disjoint Splits)

| # | Split Name | Seed Range | Count | Purpose & Stage | Overlaps (`40` Repo Logs) | Mutual Overlaps |
| :-: | :--- | :---: | :---: | :--- | :---: | :---: |
| 1 | `synth_unit` | `7101–7150` | `50` | Stage 2 unit, gradient, scale-invariance, and exploratory synthetic geometry tests (`tests/test_phase19h.py`) | **`0`** | **`0`** |
| 2 | `exp_src` | `7201–7220` | `20` | Stage 2 exploratory source engrams (model & candidate development) | **`0`** | **`0`** |
| 3 | `exp_tgt` | `7301–7310` | `10` | Stage 2 independent exploratory target logs per source (`20 × 10 = 200` pairs) | **`0`** | **`0`** |
| 4 | `calib_fit` | **`7401–7430`** | **`30`** | **Dedicated Stage 2 calibration & split-conformal fit split** (strictly disjoint from `exp_src` and all confirmatory splits) | **`0`** | **`0`** |
| 5 | `conf_primary` | **`501–530`** | **`30`** | **Stage 3 Locked Confirmatory** primary benchmark (`C1–C7b` + `U1–U3` + `C_exp_205` across $N \in \{40, 80, 120\}$) | **`0`** | **`0`** |
| 6 | `conf_synth_h3` | **`1101–1150`** | **`50`** | **Stage 3 Locked Confirmatory** synthetic ground-truth geometry split for `P19H-H3` (strictly disjoint from `synth_unit`) | **`0`** | **`0`** |
| 7 | `conf_nested_src` | **`1201–1230`** | **`30`** | **Stage 3 Locked Confirmatory** nested sources for `P19H-H1` & `P19H-H2` (expanded `S = 15 → 30` for `>= 91%` worst-case cluster power) | **`0`** | **`0`** |
| 8 | `conf_nested_tgt` | **`1251–1260`** | **`10`** | **Stage 3 Locked Confirmatory** independent target logs per nested source (`30 × 10 = 300` pairs per $N$) | **`0`** | **`0`** |
| 9 | `conf_h2_c7` | **`1401–1550`** | **`150`** | **Stage 3 Locked Confirmatory** high-power `P19H-H7` independent `C7_non_isomorphic` split (`k<=1/150` → Bonferroni-3 Wilson `0.04877 < 0.05`) | **`0`** | **`0`** |
| 10 | `conf_h2_c7b` | **`1601–1750`** | **`150`** | **Stage 3 Locked Confirmatory** independent `C7b_reconstruct` split (zero shared source engrams with `C7`) | **`0`** | **`0`** |
| 11 | `conf_h2_u3` | **`1801–1950`** | **`150`** | **Stage 3 Locked Confirmatory** independent `U3_noniso_bnd` split (zero shared source engrams with `C7`/`C7b`) | **`0`** | **`0`** |

**Spent Historical Reference (Never Confirmatory):** Phase 19G seeds `451–470` are permanently excluded from all Phase 19H confirmatory splits and may be inspected only for read-only diagnostic replay of already-reported Phase 19G behavior.

---

## 3. Strict Information-Flow & Data-Splitting Firewall

```mermaid
flowchart LR
    U["Unit & Synth Dev<br/>7101–7150 (n=50)"] --> D["Stage 2 Candidate Selection<br/>exp_src 7201–7220 x exp_tgt 7301–7310"]
    D -->|"Frozen Candidate Model"| CF["Dedicated Calibration Split<br/>calib_fit 7401–7430 (n=30)"]
    CF -->|"Frozen Calibrator + Conformal Quantiles"| L{"Stage 2 Lock Commit<br/>(SHA-256 Frozen)"}
    L -->|"Zero Feedback"| C1["Confirmatory Primary<br/>501–530 (n=30)"]
    L -->|"Zero Feedback"| C2["Confirmatory Synth H3<br/>1101–1150 (n=50)"]
    L -->|"Zero Feedback"| C3["Confirmatory Nested A<br/>1201–1230 x 1251–1260 (300 pairs)"]
    L -->|"Zero Feedback"| C4["Confirmatory H7 Safety<br/>C7: 1401–1550 | C7b: 1601–1750 | U3: 1801–1950"]
```

**Three Hard Firewall Rules:**
1. **Model-Development vs Calibration Boundary:** Candidate covariance/geometry/gate formulations are selected using **only** `7101–7150` and `7201–7220 × 7301–7310`. Once candidate formulas are fixed, post-hoc calibrators (`Platt/Beta/LR`) and Mondrian split-conformal nonconformity quantiles are fit **strictly** on the untouched `calib_fit` (`7401–7430`) split — preventing in-sample calibration optimism.
2. **Stage 2 → Stage 3 Lock Boundary:** Before ANY seed in `{501–530, 1101–1150, 1201–1260, 1401–1950}` is evaluated, all code, calibrator parameters, conformal quantiles, and registry thresholds are committed and hashed.
3. **Cross-Condition Independence in `P19H-H7`:** `C7`, `C7b`, and `U3` each generate independent `Cluster_A` source engrams from their own disjoint 150-seed block, eliminating shared-engram correlation across safety endpoints.
