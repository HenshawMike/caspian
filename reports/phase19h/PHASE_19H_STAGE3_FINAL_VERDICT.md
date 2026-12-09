# Phase 19H Stage 3 — Final Confirmatory Verdict & Disposition

**Date:** 2026-12-01  
**Confirmatory Verdict:** **`CONDITIONAL PASS — PARTIAL VALIDATION`** (`3/7` Primary Hypotheses `MET`, `4/7` `NOT MET`, `0` `REFUTED`)  
**Safety Gate (`P19H-H7`):** **`MET (0/300 False Transfers at Both N=40 and N=120)`** — Frozen Phase 19G FAILED (`3/300` at $N=120$)

---

## 1. Scientific Synthesis

Independent locked confirmatory validation across **`570` pristine, never-before-seen confirmatory trials/seeds** (`501–530`, `1101–1136`, `1201–1260`, `1401–1550`, `1601–1750`, `1801–1830`) established three decisive, statistically confirmed improvements over frozen Phase 19G (`dcc4d68`) and four honest limitations:

### Confirmed Scientific Wins (`MET`)
1. **Superior Non-Isomorphic Safety (`P19H-H7: MET`):** `D1_19h` (Safeguard C + Safeguard D + defense-in-depth) achieved **`0/300` (`0.00%`, 1-sided 95% CP upper `0.00994`)** false transfer acceptances across `150` independent `C7` + `150` independent `C7b` trials at BOTH $N = 40$ and $N = 120$, whereas frozen Phase 19G suffered **`1/300`** at $N = 40$ and **`3/300` (`1.0%`)** at $N = 120$.
2. **Confirmed Out-of-Sample Calibration Stability (`P19H-H4: MET`):** `PriorOddsPlattCalibrator` (fit strictly on disjoint `1201–1260`) cut $N = 120$ `ECE` by **`2.6×`** (`0.0648 → 0.0251`, Holm-adjusted $p = 0.0240$), maintained `ECE <= 0.032` across all $N \in \{40, 80, 120\}$, recovered `C6` recall to `0.720` at $N = 120$, and paired with `MondrianConformal` (`0.950–0.967` negative coverage).
3. **Confirmed Decision Utility Non-Inferiority & Zero Regressions (`P19H-H6: MET`):** `D1_19h` matched/exceeded `D0_19g` (`+0.035`, 95% CI `[0.000, +0.106]`, Holm-adjusted non-inferiority $p = 0.0010$; `+29.194` vs scratch), preserved identical `CVaR_0.20` (`241.947`), reduced FN transfers (`0.0778 → 0.0722`), and had **zero per-condition regressions**.
4. **Confirmed Secondary Stress Robustness (`1801–1830`):** Forced heavy-clip `C5` (`0.85`) rescued from `0.600 → 0.967` (`+36.7%`); `adaptive_misspec_guard` achieved `0.000` (`0/30`) clean FP and `1.000` (`30/30`) nonlinear hit rate.

### Honest Confirmatory Shortfalls (`NOT MET`)
1. **`P19H-H1` & `P19H-H2` (`NOT MET`):** Locked `wls_hc1` was mildly over-conservative at $N = 40$ (`0.7349 < 0.75`) and $N = 80$ (`0.8552`, `|r-1| = 0.145` vs `19g`'s `0.074`), even while hitting **`1.0502`** (`cov95 = 0.9694`) at $N = 120$. By contrast, **source-only `wls_sandwich`** satisfied `[0.80, 1.25]` and `[0.90, 0.99]` at all three budgets (`0.894 / 0.943 / 1.129`, `cov95 = 0.956 / 0.975 / 0.957`).
2. **`P19H-H3` (`NOT MET`):** Operational `C1–C4` FP was **`0/360` (`0.00%`)** across all budgets (`C5=1.00, C2_exp_205=0.90` at $N=120$), but frozen `19g` only had `3/120` FPs at $N=120$, capping paired permutation $p$ at `0.1268` (Holm-adjusted `0.3803`).
3. **`P19H-H5` (`NOT MET`):** Unseen `U1–U3` prior-odds adjustment improved Brier (`0.126 → 0.113`), LogLoss (`0.394 → 0.374`), and ECE (`0.163 → 0.073`), but was underpowered for statistical significance at $n = 30$ ($p = 0.26 / 0.32$).

---

## 2. Recommendation for Human Review Gate (No Automatic Phase 20 Advancement)

- **Adopt for Production / Integration Review:** Safeguard C (`wls_sandwich`) + Safeguard D (`enable_support_guard=True`), `geo_hessian`, `PriorOddsPlattCalibrator`, `MondrianConformal`, `adaptive_misspec_guard` + `clip_aware`.
- **Replace `wls_hc1` with `wls_sandwich` at $N \le 80$ (or adopt `wls_sandwich` uniformly):** Confirmatory Arm 1 demonstrated that source-only `wls_sandwich` is better calibrated across $N \in \{40, 80, 120\}$ (`0.894 / 0.943 / 1.129`) without HC1's $N=40$ conservatism (`0.735`) or $N=40$ `C2_exp_205` recall penalty (`0.100`).
- **Stopped cleanly at Gate D.** Do NOT advance to Phase 20 or merge branches until human review of these confirmatory results is completed.
