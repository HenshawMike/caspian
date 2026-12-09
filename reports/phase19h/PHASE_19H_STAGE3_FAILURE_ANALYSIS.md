# Phase 19H Stage 3 — Confirmatory Failure & Shortfall Analysis

**Status:** `LOCKED CONFIRMATORY VALIDATION — HONEST SHORTFALL DISSECTION`

Every `NOT MET` hypothesis (`P19H-H1`, `P19H-H2`, `P19H-H3`, `P19H-H5`) and every non-zero safety or accuracy anomaly in Stage 3 is reported here with complete candor. No threshold was altered post-hoc.

---

## 1. Exact Root-Cause Analysis of All 4 `NOT MET` Hypotheses

### 1.1 `P19H-H2` (`NOT MET`) — Finite-Sample HC1 Over-Conservatism at $N = 40$ (`0.7349 < 0.75`)
- **Exact Miss:** Locked `wls_hc1` passed `P19H-H2` cleanly at $N = 80$ (`0.8552`, `cov95 = 0.9847`) and $N = 120$ (`1.0502`, `cov95 = 0.9694`), with `100%` PSD matrices, but missed the `0.75` lower bound at $N = 40$ by **`0.0151`** (`ratio = 0.7349`, cluster CI `[0.626, 0.852]`, `cov95 = 0.9875`).
- **Mathematical Cause:** At $N = 40$ with $p = 10$ estimated alignment parameters, HC1's $\frac{N_{\mathrm{eff}}}{N_{\mathrm{eff}} - 10}$ multiplier inflates variance by `~1.35×` (`~1.16×` SD) on top of empirical residual dispersion. On the 30-source confirmatory sample, `emp_rmse` was slightly lower than in exploratory Stage 2.1, pushing `wls_hc1` slightly conservative.
- **Crucial Confirmatory Insight:** On the exact same `180` confirmatory pairs, **source-only `wls_sandwich`** achieved **`0.8940` ($N=40$), `0.9427` ($N=80$), `1.1287` ($N=120$)** with `cov95 = 0.9556 / 0.9750 / 0.9569` — satisfying `[0.80, 1.25]` and `[0.90, 0.99]` at ALL three budgets! (Per confirmatory discipline, `P19H-H2` remains strictly `NOT MET` because `wls_hc1` was the locked primary estimator.)

### 1.2 `P19H-H1` (`NOT MET`) — `N = 80` `|ratio - 1|` Inversion (`0.145` vs `19g`'s `0.074`)
- **Exact Miss:** `wls_hc1` beat `19g_iid` with overwhelming statistical significance on `cov95` at BOTH $N = 80$ (`p = 0.0002`) and $N = 120$ (`p = 0.0002`), and dramatically beat `19g_iid` at $N = 120$ (`1.0502` vs `1.3760`). However, on the confirmatory sample `1101–1130`, frozen `19g_iid` happened to sit near `1.0742` at $N = 80$, while conservative `wls_hc1` sat at `0.8552` (`|r - 1| = 0.145 > 0.074`, $p = 0.5737$, Holm-adjusted `0.6303`).
- **Implication:** The shared-source $O(1/N_{\mathrm{src}})$ variance floor becomes dominant at $N \ge 120$ (`19g_iid: 1.376 → wls_hc1: 1.050`), whereas at $N \le 80$ HC1 finite-sample inflation makes `wls_hc1` slightly over-conservative relative to `wls_sandwich` (`0.943`).

### 1.3 `P19H-H3` (`NOT MET`) — Zero Confirmatory `C1–C4` FPs (`0/120`), Underpowered by Low `19g` Baseline (`3/120`)
- **Exact Miss:** `D1_19h` met **every single clinical/operational threshold** of `P19H-H3`: `C1–C4` aggregate FP = **`0.000`** (`0/120`, `<= 0.03`), `C5 = 1.000` (`>= 0.95`), `C2_exp_205 = 0.900` (`>= 0.85`). However, because frozen `19g` only emitted **`3/120` (`2.5%`)** `C1–C4` FPs on `501–530` (lower than the `6.25%` exploratory rate used in power planning), a paired sign-flip test with only `3` non-zero differences has a mathematical floor of $2^{-3} = 0.125$ (`p = 0.1268`, Holm-adjusted `0.3803`).
- **Implication:** Operational elimination of `C1–C4` FPs (`0/120` across all 3 budgets `N=40, 80, 120` = **`0/360`** total!) is clinically clear, but statistical superiority over a `2.5%` baseline requires larger $n$ than `30` seeds.

### 1.4 `P19H-H5` (`NOT MET`) — Directional Unseen `U1–U3` Gains Underpowered at $n = 30$
- **Exact Miss:** Prior-adjusted `PriorOddsPlattCalibrator` improved **every** unseen `U1–U3` metric (`Brier: 0.1262 → 0.1133`, `LogLoss: 0.3943 → 0.3736`, `ECE: 0.1625 → 0.0727`, `Rel: 0.0593 → 0.0106`), but paired seed-level variance across only 2 covered unseen conditions per seed yielded $p = 0.2623$ (Brier) / `0.3151` (LogLoss, Holm-adjusted `0.6303`).

---

## 2. Safety & Accuracy Nuances Recorded Transparently

1. **Standalone `19h_compat` Leak on `2/150` `C7@N120` Seeds (`1532`, `1545`):** While the integrated `D1_19h` transfer decision achieved **`0/300` (`0.00%`)** false transfer acceptances at BOTH $N = 40$ and $N = 120$ (vs frozen `D0_19g`'s **`3/300` failures at $N = 120$**), two `C7_non_isomorphic` seeds at $N = 120$ (`1532`, `1545`) passed the standalone `19h_compat` gate (and `1/150` flagged `19h_bnd_changed`) without triggering Safeguard D ($\rho_{\mathrm{sup}} \le 2.0, \rho_{\mathrm{epi}} \le 2.5$). Defense-in-depth with `TransferDecisionEngine`'s dynamics check prevented any unsafe transfer (`0/300`), demonstrating that **Safeguard D + `TransferDecisionEngine` defense-in-depth** is essential rather than relying on `19h_compat` in isolation.
2. **Documented $N = 40$ `C2_exp_205` Recall Limitation Replicated:** `19g = 0.500` vs `19h = 0.100` at $N = 40$ (recovering to `0.633` at $N = 80$ and `0.900` at $N = 120$), matching Stage 2.1's exploratory prediction (`0.150`) and confirming HC1 conservatism at low $N$.
3. **Proper-Score Resolution Trade-Off:** On `C1–C6` at $N = 120$, `C2a_19h_platt` beat `19g` `2.6×` on `ECE` (`0.0251` vs `0.0648`) and `3.0×` on `Reliability` (`0.0034` vs `0.0101`), while `19g` retained slightly lower raw Brier (`0.0396` vs `0.0483`) and LogLoss (`0.1530` vs `0.1844`) due to higher score resolution (`0.1847` vs `0.1692`).
