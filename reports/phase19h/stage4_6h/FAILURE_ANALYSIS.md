# Project Caspian — Phase 19H Stage 4.6H
## Honest Failure Analysis (`F3`, `F5`, `F6`, and `F1` `N=40` Recall Collapse)

Stage 4.6H exposed **two crystal-clear, distinct root causes** explaining every single failure (`F3`, `F5`, `F6`, and `F1 N=40` recall):

---

## 1. Failure Mechanism #1 — 4D Cross-Fitted Interior Collapse at `N = 40` (`F3` `-22.709`, `F1 N=40` `0%` Recall, `C2 N=80` `35%` Recall)

- **Observed Evidence:**
  - `F1`: `C1_N40` `D_icm_abstain_rate = 1.00` (`0%` transfer vs `MinUCD-C` `90%`); `C2_N40` `D_icm_abstain_rate = 1.00` (`0%` vs `95%`); `C2_N80` `D_icm_abstain_rate = 0.65` (`35%` vs `90%`).
  - `F3` (`C3_dyn_only`, `N=40`): `8/10 ABSTAIN`, `2/10 RECONSTRUCT`, `0/10 PARTIAL_TRANSFER` $\implies$ `MinUCD-D = 351.059` vs `D0_19g = 373.768` (**`-22.709`**) and `MinUCD-C = 373.107` (**`-22.048`**).
- **Exact Mathematical Root Cause:**
  1. `estimate_cross_fitted_target_interior` trims $\tau = \max(0.025, 2/N_{-f}) = 2/32 = 0.0625$ from both tails of **each** of the $K=4$ coordinates, then subtracts $2.5\,\sigma_{\text{tot}}$ from each face, AND requires $n_{\text{int}} \ge 20$ (half of all $N=40$ samples!). In 4D, the probability of a trajectory point lying simultaneously inside all 4 double-trimmed margins is $< 0.35$, so $n_{\text{int}} < 20$ triggers on `100%` of `N=40` runs!
  2. Compounding this, `apply_non_silent_escalation_guard` treats `ICM_INSUFFICIENT_INTERIOR` as a hard block on BOTH `TRANSFER` and `PARTIAL_TRANSFER` — even when Stage 2's full-support clip-aware compatibility (`Safeguard D`) and Stage 3's paired PRESS action mask have verified linear adequacy!
- **Why This Was Not Fixed Here:** Per Section 10 stopping rules, `models/caspian_min_ucd_d.py` is frozen; we report the empirical failure honestly and STOP.

---

## 2. Failure Mechanism #2 — Non-Monotonic `z = 0` Point Mass in `rs_True` (`F6` `rs_True ECE = 0.2235`, `F5` `4/5` Shifts `> 0.06`)

- **Observed Evidence:**
  - `F6 rs_False`: **`ECE = 0.0154`** (Brier `0.0008`, Log loss `0.0159`) — **near-perfect calibration!**
  - `F6 rs_True`: **`ECE = 0.2235`** (Brier `0.1427`, Log loss `0.4240`) — reliability bins show `emp_y = 0.4054` in `[0.0, 0.2)`, dropping to **`0.0000`** across `[0.2, 0.8)` (`0/53`!), then jumping to `1.0000` in `[0.8, 1.0]`.
  - `F5` (mixed `rs_False` + `rs_True`): passes at `pi=0.15` (`0.0299`), fails at `pi=0.30/0.50/0.70/0.85` (`0.0602, 0.0813, 0.0943, 0.0874`).
- **Exact Root Cause:**
  1. In `_w_cal_row_seed`, when `MinUCD-D` aborts in Stage 1/2 (e.g. `RECONSTRUCT`/`ABSTAIN` on `C2_exp_205` at `N=40` where `rep.details` is `{}`), `z = rep.details.get("max_z_stat", 0.0)` injects a **`z = 0.0` default** for `y = 1` instances — AND `covered = (rep.boundary_decision != "INSUFFICIENT_EVIDENCE")` was `True` on `98.8%` of `rs_True` rows (`n1_cov = 80/80`!), meaning `y=1` rows with `z = 0.0` (where no boundary contact or early exit produced `max_z_stat = 0`) entered the `covered` calibration and test pools!
  2. A monotonic parametric Platt model $\sigma(\alpha + \beta z + \gamma \log N)$ **cannot** fit a U-shaped conditional probability $P(Y=1 \mid z)$ that has high positive rate at `z = 0.0`, `0%` positive rate across `z ∈ [0.5, 2.5]`, and `100%` positive rate for `z > 3`.
  3. Notice that **all 4 Stage 4.6G.2 calibration gates passed** (`n_cov >= 79`, `SE = 0.0216`, `Wald z = 6.93`, `cond = 1847`), empirically proving Stage 4.6G's warning that *passing parametric regularity gates does NOT guarantee valid calibration when the score distribution is non-monotonic!*
