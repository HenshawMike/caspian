# Phase 19B (`CSP-P19B-E001`) — Stage C Forensic Investigation

- **Locked Pre-Confirmatory Commit:** `3c93d2cb84dda44c6bde594514e4f8d19e69229a` (`feature/application-prototype`)
- **Locked Confirmatory Results:** [logs/phase19b/p19b_confirmatory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19b/p19b_confirmatory_results.json) (`seeds 271–290`, $n = 20$)
- **Permanent Layer B Report:** [docs/CSP-P19B-E001.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/CSP-P19B-E001.docx)
- **Stage A Prior Investigation (Preserved Intact):** [docs/phase19b/INVESTIGATION.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19b/INVESTIGATION.md)
- **Official Confirmatory Verdicts:**
  - **Primary Unmodified Architecture (Option 1):** **`5/6` `MET`** (`P19B-H1, H2, H3, H5, H6` `MET`; `P19B-H4` `NOT MET` solely on `S2_partial_bnd`)
  - **Separate Architectural Ablation (Option 2 — `P19B-ABL1`):** **`MET`** (`+6.20` pts on `S2_partial_bnd`, 95% CI `[+0.16, +16.01]`, `+0.94` $\text{CVaR}_{20\%}$, `0.00` diff on `S1`/`S3`)

---

## Pillar A — Forensic Legitimacy Audit ("Fake vs. Legit")

**Verdict: `LEGIT`.**

1. **Zero Data / Target Leakage & Unmodified Core Architecture:**
   - AST firewall audit across all files in `models/` and `prototype/caspian_ops_agent.py` returned **`0` violations**.
   - `git diff` confirms **zero** edits to `models/world_model.py`, `models/planner.py`, `models/memory.py`, `models/transfer_v3.py`, `prototype/caspian_ops_agent.py`, `prototype/ops_env.py`, or any Phase 19 historical artifact (`logs/phase19/`, `docs/CSP-P19-E001.docx`).
   - All 4 cluster environments (`Cluster_A`, `Cluster_B`, `Cluster_C`, `Cluster_D`) pass `Observation.assert_semantic_purity()` with `0` semantic labels and `0` `cluster_id` exposure.
2. **Cross-Seed Independence, Determinism & Finiteness:**
   - All `20` confirmatory seeds (`271–290`) are strictly disjoint from Phases `0–19` (`1–265`) and smoke seeds (`9601–9605`), producing `20` distinct per-seed learning curves and `120` distinct episode trajectories per condition.
   - `determinism_diff = 0.0` on exact seed `271` re-run; `0` NaN/Inf values across the entire confirmatory JSON.
3. **Valid Negative Control (`S3_incompat`, Non-Isomorphic `Cluster_D`):**
   - `unconditional_transfer` collapsed to `46.84` (`CVaR-20% = -22.53`) on `Cluster_D`, proving the shift is genuinely incompatible. Selective `transferred_caspian` rejected the incompatible source dynamics and achieved `210.66` (`+163.82` over unconditional transfer, Holm $p = 0.0006$; `+24.92` over `scratch_caspian`, `0.0` negative transfer).
4. **Equal-Compute Verification:**
   - Even when `scratch_equal_compute` was granted matched target wall-clock compute (`648–956 ms` via bootstrap ensemble vs `transferred_caspian`'s `722–843 ms`), `transferred_caspian` still won on operational score at `N = 15` (`+120.72, p = 0.0011`), `N = 40` (`+39.20, p = 0.0001, 20/20`), `N = 60` (`+13.71, p = 0.0001, 19/20`), and `N = 100` (`+9.48, p = 0.0003, 17/20`), and beat it on telemetry `nRMSE` at **all 5 budgets** ($p = 0.0001$).

---

## Pillar B — First-Principles Root-Cause Analysis of `P19B-H4` (`S2_partial_bnd`)

Inside `P19B-H4`, **S1** (`Cluster_B`: `383.37 vs 330.72`, `CVaR 369.33 vs 209.83`, Holm $p = 0.0005$) and **S3** (`Cluster_D`: `210.66 vs uncond 46.84`, Holm $p = 0.0006$, zero negative transfer) **both passed**. Only **S2 (`Cluster_C`: simultaneous boundary tightening `1.60 -> 1.15` + partial mutation of `a = 3` at $N = 40$)** missed (`transfer = 104.30` vs `scratch = 110.54`, $\Delta = -6.23$, `11/20` wins, Holm $p = 0.7937$; $\text{CVaR}_{20\%} = 15.70$ vs `19.08`).

Per-seed forensic inspection of `S2_partial_bnd` (`seeds 271–290`) reveals **two compounding first-principles mechanisms**:

1. **Mechanism 1 — Mixed-Precision Covariance Asymmetry (`+6.20` pt Drag, Independently Confirmed by `P19B-ABL1` `MET`):**
   - By construction of `S2`, action `a = 3` (`Boost Cooling & Rebalance`) is mutated while `a in {0, 1, 2, 4}` remain physically unchanged. Whenever `uncertainty_guided` transfers some actions (`N_src ~ 70`/action, low posterior covariance) and reconstructs `a = 3` (`N_tgt ~ 8`/action, ~`60x` higher covariance), $\beta = 0.5$ uncertainty penalization selectively suppresses the reconstructed action during planning.
   - Our pre-registered separate ablation (`P19B-ABL1`, `BalancedCovAblationAgent`) directly verified this mechanism on the exact same 20 unseen confirmatory seeds: capping reconstructed-action covariance at `<= 4x` median transferred-action trace triggered on **`17/20` seeds** in S2 and recovered **`+6.20` points** (`104.30 -> 110.50`, 95% CI `[+0.16, +16.01]`, e.g. `seed 272: 19.42 -> 100.23`, `seed 286: 52.43 -> 89.06`), **completely closing the gap to `scratch_caspian` (`110.54`)** and lifting $\text{CVaR}_{20\%}$ by `+0.94` while leaving S1 and S3 untouched (`0.00` diff).

2. **Mechanism 2 — Simultaneous Boundary-Clipping Contamination of Leave-One-Action-Out Procrustes at $N = 40$:**
   - On `S2`, tightening `state_bound` from `1.60` to `1.15` causes large-displacement action `a = 2` (`Emergency Throttle`, `B[2] = [-0.65, 0, +0.75, 0]`) to clip frequently against the `1.15` walls. Because `N = 40` provides only `~8` transitions per action, the empirical action-mean displacement $\bar{\Delta z}_2$ is shrunk toward the interior by boundary clipping.
   - When Leave-One-Action-Out Procrustes aligns source vs target action centroids using both mutated `a = 3` and boundary-clipped `a = 2`, the resulting orthogonal rotation `Q` absorbs slight bias on `~13/20` seeds, inflating Mahalanobis scores for unchanged actions: `a = 2` was falsely marked `RECONSTRUCT` on **`15/20` seeds** and unchanged `a in {0, 1, 4}` were downgraded to `ADAPT` on `10–14/20` seeds (raising S2 telemetry nRMSE to `0.178` vs `0.057` on S1).
   - **First-Principles Remedy (Carry Forward to Phase 20 Integration):**
     1. Compute Procrustes action displacements strictly over **interior (non-clipped) transitions** (weighting transitions by distance from empirical min/max hull) before running the Mahalanobis compatibility gate.
     2. Integrate the verified `P19B-ABL1` **balanced-covariance ratio cap (`<= 4x`)** into mixed-precision planning so reconstructed actions are never asymmetrically penalized out of multi-step recovery plans.
