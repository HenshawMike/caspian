# Project Caspian — Phase 20: Operational Record

**Phase:** Phase 20 — Integrated System Validation & Research Consolidation  
**Active Branch:** `research/architecture`  
**Base Main Commit:** `6c0be2c`  
**Stage A Pre-Registration Commit:** `b52cd5c` (`Phase 20 Stage A: pre-registration, architecture review, integrated system, circuit breaker, unit tests, and 3-seed smoke`)  
**Frozen Phase 19G Default Baseline:** `dcc4d68` (untouched)

---

## 1. Execution Provenance

| Stage | Command | Seeds | Runtime | Output Artifact |
| :--- | :--- | :--- | :---: | :--- |
| **Stage A Smoke** | `.venv/bin/python -m experiments.phase20.phase20_experiments --smoke` | `9001–9003` (`3`) | `27.91 s` | [phase20_smoke.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase20/phase20_smoke.json) |
| **Stage B Confirmatory** | `.venv/bin/python -m experiments.phase20.phase20_experiments --confirmatory --confirm-token PHASE20_CONFIRMATORY --max-workers 4` | `50001–50060` (`60`) | `198.84 s` | [phase20_confirmatory_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase20/phase20_confirmatory_results.json) |
| **Stage B Analyzer & Report** | `.venv/bin/python -m experiments.analyzers.analyze_phase20` | — (read-only) | `< 1 s` | [CSP-P20-E001.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/reports/CSP-P20-E001.docx), [PHASE20_SHA256_MANIFEST.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase20/PHASE20_SHA256_MANIFEST.json) |

---

## 2. Locked Confirmatory Verdicts (`50001–50060`)

| Hypothesis | Locked Verdict | Summary |
| :-: | :-: | :--- |
| **P20-H1** | **MET** | `0` AST Semantic Firewall violations across core model files; all frozen baseline SHA-256 hashes intact. |
| **P20-H2** | **MET** | `20/20` seeds (`50001–50020`): mean retention ratio `= 1.0000`, min `= 1.0000`, `0` crashes/NaNs across `Cluster_A -> C1 -> C2 -> C3`. |
| **P20-H3** | **NOT MET** *(runner label-whitelist bug; true raw-decision harmful = `0/20`)* | Phase 19G SLA gain `= +42.531` (`95% CI [+28.164, +59.423]`); `MinUCD-E` `0/20` harmful & `20/20 (100%)` `F4-quad` detection. Phase 19G raw logged decisions on non-isomorphic worlds were `12 REJECT + 8 RECONSTRUCT` (`0/20` actual harmful transfers), but locked runner line 195 omitted `"REJECT"` from its safe-label tuple. Preserved unmodified per governance; full proof in [INVESTIGATION.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phases/phase20/INVESTIGATION.md). |
| **P20-H4** | **MET** | `PostTransferCircuitBreaker` (`50041–50060`): `0/20 (0.0%)` clean nominal false trips (`max CUSUM = 8.610 << 18.0`); `20/20 (100.0%)` stealth drift true trips at step `1` (`min CUSUM = 36,906.769 >> 18.0`). |
| **P20-H5** | **MET** | `100%` bit-for-bit exact repeatability across repeated runs (`seed 50001` & `seed 50041`). |

---

## 3. Frozen Model SHA-256 Hashes (Verified Unchanged)

- `models/transfer_decision.py`: `aeeee163fbe462c0737ac7a821c95e0460ce695e3918fc9f49f9910a73109003`
- `models/probabilistic_diagnostics.py`: `1fac93ef0e785c50eca8513b011e347ac59b09636713b2615b043330059cf84e`
- `models/caspian_min_ucd.py`: `3db764b842c23b3fb2104832fd0b10748a7ab28b94b5181fa7be7eb26f415686`
- `models/caspian_min_ucd_d.py`: `3a3f6264b7d1849bc40c2c8a6568a1f8b4e620327f9d92c35f77ed76b90639b1`
- `models/caspian_min_ucd_e.py`: `d46bde9052368d98fc59e9ccf9f6252e1729f44cf638ae1720c4894a3c80bf72`
- `models/phase20_integrated_system.py`: `d2fcb3d7bc96fc79724384bb3040fb24d13663725ad1fe1e0204146f899476ca`
