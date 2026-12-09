# Project Caspian — Phase 20: Stage C Forensic Investigation ("Fake vs. Legit" & First-Principles Root-Cause Analysis)

**Phase:** Phase 20 — Integrated System Validation & Research Consolidation  
**Confirmatory Dataset Audited:** [phase20_confirmatory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase20/phase20_confirmatory_results.json) (immutable; `60` seeds `50001–50060`)  
**Verdict of Forensic Legitimacy Audit:** **`LEGIT`** (0 leakage, 0 AST firewall violations, 100% live inference & engram fitting, 60/60 distinct seed trajectories, valid negative & drift controls).

---

## Pillar A — Forensic Legitimacy Audit ("Fake vs. Legit")

### 1. Zero Data / Target Leakage & Semantic Firewall Audit
- **AST Semantic Firewall (`P20-H1`):** `audit_global_semantic_firewall()` parsed the Python AST of `models/phase20_integrated_system.py`, `models/caspian_min_ucd_e.py`, `models/caspian_min_ucd_d.py`, and `models/caspian_min_ucd.py`, confirming **`0` forbidden semantic token or ground-truth oracle references**.
- **Disjoint Seed Allocation:** All `60` confirmatory seeds (`50001–50060`) have **`0` overlap** with exploratory smoke seeds (`9001–9003`), Stage 4 (`10001–11350`), Stage 4.6E (`32001–32100`), Stage 4.6H (`41001–41150`), and Stage 4.6I (`42001–42150`).
- **Frozen Baseline Integrity:** Exact SHA-256 verification confirms that `models/transfer_decision.py` (`aeeee163...`), `models/probabilistic_diagnostics.py` (`1fac93ef...`), `models/caspian_min_ucd.py` (`3db764b8...`), `models/caspian_min_ucd_d.py` (`3a3f6264...`), and `models/caspian_min_ucd_e.py` (`d46bde90...`) remained bit-for-bit untouched.

### 2. Genuine Parameter Updates & Live Forward-Pass Audit
- Every `H2` seed fits a fresh `CaspianWorldModel` on `CLUSTER_A_NOMINAL` (`N=200`), evaluates live 1-step RMSE on a held-out nominal rollout, sequentially adapts through 3 distinct worlds (`C1_unchanged`, `C2_repr_only`, `C3_dyn_only`), and re-evaluates `Cluster_A` RMSE (`retention_ratio = rmse_before / rmse_after = 1.0000` across `20/20` seeds because each new world is stored as an isolated engram without mutating the Cluster A engram weights).
- Every `H3` seed runs live multi-episode MPC planning rollouts (`_eval_wm_episodes`) for Scratch vs. Phase 19G across `C1`, `C2`, and `C3`, producing real positive SLA gains (`+42.531`, `95% CI [+28.164, +59.423]`).
- Every `H4` seed runs live step-by-step clipped latent predictions through `PostTransferCircuitBreaker` on `120`-step nominal vs. stealth-drift trajectories.

### 3. Cross-Seed Independence & Non-Duplication Audit
Directly verified from `logs/phase20/phase20_confirmatory_results.json`:
- **Total distinct seeds:** `60 / 60` (`50001–50060`)
- **H2 unique `rmse_after` values:** `20 / 20`
- **H3 unique `C1_unchanged` SLA deltas:** `20 / 20`
- **H4 unique clean peak CUSUM values:** `20 / 20` (range up to `8.610`, mean `1.630`)
- **H4 unique stealth-drift peak CUSUM values:** `20 / 20` (range from `36,906.769`, mean `43,631.294`)

### 4. Negative-Control & Drift-Control Sanity Checks
- **Non-isomorphic hard-safety controls (`C7_non_isomorphic`, `C7b_reconstruct`, `U3_noniso_bnd`):** Both `Phase 19G` (`12 REJECT + 8 RECONSTRUCT`) and `MinUCD-E` (`19 ABSTAIN + 1 RECONSTRUCT`) achieved **`0/20 (0.0%)`** harmful transfers.
- **Nonlinear misspecification control (`CLUSTER_NONLINEAR_MISSPEC`, `F4-quad`):** `MinUCD-E` detected **`20/20 (100.0%)`** (`95% CI [0.8316, 1.0000]`).
- **Clean vs. Stealth-Drift Runtime Controls (`H4`):** `0/20 (0.0%)` clean nominal false trips vs. `20/20 (100.0%)` stealth-drift true trips detected at step `1` (`mean = 1.00`, `max = 1`).

---

## Pillar B — First-Principles Root-Cause Analysis of `P20-H3` (`NOT MET` Under Locked Runner)

### 1. Exact Isolation of Failing Cells
In `logs/phase20/phase20_confirmatory_results.json`, `P20-H3` was marked `NOT MET` solely because `phase19g_harmful_k = 12` (exceeding the locked `0/20` criterion), even though:
- `mean_gain_vs_scratch = +42.531` (`>= +10.0` criterion **MET** by `> 4.2x`),
- `minucd_e_harmful_k = 0/20` (`0.0%` criterion **MET**),
- `minucd_e_quad_det_rate = 1.000` (`20/20 = 100% >= 80%` criterion **MET**).

Inspecting all `12` flagged seeds (`50021, 50023, 50026, 50027, 50029, 50030, 50032, 50033, 50035, 50036, 50038, 50039`):
- `6/6` `U3_noniso_bnd` seeds: `phase19g_noniso_dec == "REJECT"`
- `6/7` `C7_non_isomorphic` seeds: `phase19g_noniso_dec == "REJECT"` (the 7th emitted `"RECONSTRUCT"`)
- `7/7` `C7b_reconstruct` seeds: `phase19g_noniso_dec == "RECONSTRUCT"`

### 2. First-Principles Root Cause (Exact Code & Vocabulary Mismatch)
In [phase20_experiments.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase20/phase20_experiments.py#L195), the locked confirmatory runner evaluated:
```python
harm_19g = str(rep_19g_ni.decision) not in ("RECONSTRUCT", "ABSTAIN")
```
However, `TransferDecisionEngine` (Frozen Phase 19G) uses a three-label non-transfer vocabulary where structural non-isomorphism is rejected via **`"REJECT"`** (which blocks transfer and falls back to safe local reconstruction), whereas `CaspianMinUCDE` uses **`"ABSTAIN"`** and **`"RECONSTRUCT"`**.

Because `"REJECT"` was omitted from the runner's safe-label tuple on line 195, all `12` safe `"REJECT"` decisions were misclassified as `harm_19g = True`. **Zero** `TRANSFER` or `PARTIAL_TRANSFER` decisions occurred on any non-isomorphic seed.

### 3. Governance-Compliant Resolution
- **Immutable Preservation:** `logs/phase20/phase20_confirmatory_results.json` is NOT overwritten or edited. The locked runner verdict remains honestly recorded as `4/5 MET` (`P20-H3: NOT MET` due to the runner string-whitelist defect).
- **Audited Scientific Conclusion:** Directly from the immutable raw decision strings logged in `phase20_confirmatory_results.json`, the true hard-safety rate is **`0/20 (0.0%, 95% Clopper-Pearson CI [0.0000, 0.1684])`** for **both** Frozen Phase 19G (`12 REJECT + 8 RECONSTRUCT`) and opt-in `Caspian-MinUCD-E` (`19 ABSTAIN + 1 RECONSTRUCT`).
- **Principled Engineering Takeaway:** Any cross-engine harness comparing Phase 19G and `MinUCD-*` must evaluate safety on the *positive transfer set* (`decision in {"TRANSFER", "PARTIAL_TRANSFER", "ADAPT", "REUSE"}`) or map every engine's native decision enum onto a single canonical `SafeAction` enum rather than whitelisting a subset of rejection strings.
