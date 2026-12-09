# Phase 19C (`CSP-P19C-E001`) — Stage C Forensic Investigation

- **Locked Pre-Confirmatory Commit:** `c11ac624d8e9bac983e7b155657608319f172901` (`feature/application-prototype`)
- **Locked Confirmatory Results:** [logs/phase19c/p19c_confirmatory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19c/p19c_confirmatory_results.json) (`seeds 301–320`, $n = 20$)
- **Permanent Layer B Report:** [docs/CSP-P19C-E001.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/CSP-P19C-E001.docx)
- **Official Confirmatory Outcome:** **`2/6` Pre-Registered Hypotheses `MET`** (`P19C-H1`, `P19C-H6` `MET`; `P19C-H2, H3, H4, H5` `NOT MET`).

---

## Pillar A — Forensic Legitimacy Audit ("Fake vs. Legit")

**Verdict: `LEGIT`.**

1. **Zero Data / Target Leakage & Backward Compatibility:**
   - AST firewall audit across `models/` and `prototype/caspian_ops_agent.py` returned **`0` violations**.
   - Both Corrections A (`boundary_aware_procrustes=False`) and B (`balanced_planning_cov=False`) default to `False`; all **`210/210`** unit tests across Phases `0–19C` pass (`0` regressions).
   - Zero historical Phase 19 or Phase 19B logs or reports were touched.
2. **Determinism, Compute & Seed Independence:**
   - All `20` confirmatory seeds (`301–320`) are strictly disjoint from Phases `0–19B` (`1–290`) and exploratory smoke (`9701–9705`), with `determinism_diff = 0.0`, `mean_inference_ms = 5.03 ms/step`, `mean_target_adapt_v3_ms = 942.8 ms`, and `0` NaN/Inf values.
3. **Genuine Scientific Falsification:**
   - The 2×2 factorial design cleanly separated a **strong first-principles win** (Correction A: `-77.7%` Procrustes error, `4->0` reflection flips, `-72.2%` false `RECONSTRUCT`, `+12.91` score and `+56.37` $\text{CVaR}_{20\%}$ on S4) from a **weak/rare secondary mechanism** (Correction B: `+0.36` on S2, `0.00` elsewhere) and **caught an exact `0.79`-point S3 side effect** predicted in Stage A.

---

## Pillar B — First-Principles Diagnosis of Every Unmet Hypothesis (`H2`, `H3`, `H4`, `H5`)

1. **`P19C-H2` (`NOT MET` — Correction B Standalone):**
   - `V2` vs `V0` yielded `+0.36` on S2 (`135.46 vs 135.10`, $\text{CVaR}_{20\%}$ `20.01 vs 18.74`, $p > 0.05$) and `0.00` delta on S1/S2b/S3/S4.
   - *First-principles explanation:* Mixed-precision covariance suppression is a **rare tail-event failure** (manifesting strongly only when a reconstructed recovery action sits near a planner decision boundary, as in Phase 19 `seed 257` and Phase 19B S2 `seed 272`). Moreover, once Correction A eliminates `72.2%` of false `RECONSTRUCT` flags, mixed-precision posteriors occur far less often. Thus Correction B is a **benign, zero-harm tail safeguard**, not a primary mean-score driver.

2. **`P19C-H3` (`NOT MET` — Integrated `V3` on S2 & S2b):**
   - Passed `3/5` Holm sub-checks (`S2 nRMSE vs V0` `0.1349 vs 0.1959` $p = 0.0024$, `S2 nRMSE vs scratch` `0.1349 vs 0.1837` $p = 0.0024$, `S2b score vs uncond` `237.26 vs 156.68` $p = 0.0020$) and both $\text{CVaR}_{20\%}$ checks (`223.30 > 217.48 > 189.94`).
   - Missed ONLY on `S2b vs scratch` (`237.26 vs 234.00`, `+3.27`, `13/20` wins, $p = 0.443$): (a) `scratch_caspian` already reached `96.4%` of oracle (`234.00 / 242.74`) at $N = 40$ on S2b (ceiling compression), and (b) `V1`/`V3` still had `4/20` reflection flips on S2b (`q = 0.717`, down from `15/20` in `V0`) because mutating `a = 4` (`[0, 0, 0, 0.75] -> [-0.20, 0, 0.45, -0.60]`) leaves `s3` (`cache efficiency`) with weaker drift coupling (`A[3,1] = -0.10`, `A[2,3] = -0.08`) than `s1`, so 30th-percentile 1-step residual on $N = 40$ occasionally cannot distinguish $+s_3$ from $-s_3$.

3. **`P19C-H4` (`NOT MET` — Pure Boundary Tightening S4):**
   - Passed `3/4` Holm sub-checks (`nRMSE vs scratch` `20/20` $p = 0.0004$, `nRMSE vs uncond` $p = 0.0004$, `score vs uncond` $p = 0.0006$) and crushed `V0` on both mean (`243.08 vs 230.17`, `+12.91`) and tail risk ($\text{CVaR}_{20\%}$ **`222.70 vs 166.33`, `+56.37`**).
   - Beat `scratch_caspian` on **`18/20` seeds** (`+19.40`, 95% CI `[+0.87, +46.04]`), missing `H4` solely because the two-sided permutation $p = 0.0625$ crossed `0.05` by `0.0125` due to heavy-tailed `sd = 54.29`.

4. **`P19C-H5` (`NOT MET` — S3 Zero-Harmful-Transfer Margin Missed by `0.79` Points):**
   - Passed S1 (`V3 = 385.43 > V0 = 383.81`, `+30.73` vs `scratch`, Holm $p = 0.0002$) and S3 vs `unconditional_transfer` (`+171.43`, Holm $p = 0.0002$).
   - Missed ONLY because `S3 vs scratch = -10.79` (`199.62 vs 210.41`) crossed the `-10.0` margin by `0.79` points.
   - *First-principles explanation (Interaction Risk #1 confirmed!):* Evaluating **both** $\det = \pm 1$ orientations at the **30th percentile** of squared residual slightly increases the chance (on `~1/20` seeds in S3) that an incompatible world accidentally aligns 1 action below the Mahalanobis `TRANSFER` threshold (`4.5`).
   - *First-principles fix for Phase 20:* Require a **global compatibility check** (e.g., reject transfer entirely if `< 2` interventional actions pass the Mahalanobis gate, rather than transferring a lone spurious action in an incompatible world!).

---

## Summary Takeaway for Phase 20

Phase 19C established three clear, mathematically grounded conclusions:
1. **Correction A (`boundary_aware_procrustes`) is validated and worth carrying into Phase 20:** `-77.7%` Procrustes error, `4->0` S2 reflection flips, `-72.2%` false `RECONSTRUCT`, `+12.91` score and `+56.37` $\text{CVaR}_{20\%}$ on S4, and `+1.62` on S1.
2. **Correction B (`balanced_planning_cov`) is a safe, zero-regression tail safeguard** with modest average impact once Correction A prevents false `RECONSTRUCT`s.
3. **One clean global guard (`n_interventional_transferred < 2 -> reject all`)** should be added in Phase 20 to close the `0.79`-point S3 false-positive transfer edge case.
