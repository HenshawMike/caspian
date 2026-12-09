# Project Caspian — Phase 20: Experiment Registry (Stage A Pre-Registration)
## Integrated System Validation & Research Consolidation

**Phase:** Phase 20 — Integrated System Validation & Research Consolidation  
**Branch:** `research/architecture`  
**Default System Baseline:** Frozen Phase 19G (`TransferDecisionEngine`, commit `dcc4d68`) wrapped in `CaspianIntegratedSystem` ([phase20_integrated_system.py](file:///home/henshawmike/Projects/Project_Caspian/models/phase20_integrated_system.py))  
**Opt-In Research Arm:** `Caspian-MinUCD-E` ([caspian_min_ucd_e.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_e.py))  
**Stage A Status:** Pre-registered & unit-tested; **`0` confirmatory seeds consumed**.

---

## 1. Seed Allocation (100% Disjoint from All Prior Phases)

- **Exploratory Smoke Seeds:** `9001–9003` (`3` seeds)
- **Locked Confirmatory Seeds (NOT executed in Stage A):** **`50001–50060`** (`60` seeds total):
  - `50001–50020` (`20`): End-to-end multi-world lifecycle & continual-memory retention (`P20-H1`, `P20-H2`)
  - `50021–50040` (`20`): Integrated transfer utility & head-to-head comparison (`Phase 19G` vs `MinUCD-E` opt-in vs Scratch across `C1`, `C2`, `C3`, `C7`, `F9`, `F4-quad`) (`P20-H3`)
  - `50041–50060` (`20`): Post-transfer runtime circuit-breaker validation (clean nominal false-trip rate vs. stealth post-transfer drift/poisoning detection) & deterministic reproducibility (`P20-H4`, `P20-H5`)
- **Overlap with Stage 4 (`10001–11350`), Stage 4.6E (`32001–32100`), Stage 4.6H (`41001–41150`), Stage 4.6I (`42001–42150`):** **`0`**.

---

## 2. Pre-Registered Primary Hypotheses & Locked Acceptance Criteria

| ID | Hypothesis | Test Statistic $T$ | Locked Acceptance Criterion |
| :-: | :--- | :--- | :--- |
| **P20-H1** | **Global Semantic Firewall & Provenance Integrity** | AST forbidden-token count across `models/`; runtime `assert_semantic_purity()` violations; frozen Phase 19G / Phase 19H SHA-256 checks | **`0`** AST violations; **`0`** runtime firewall violations; `100%` frozen baseline hashes intact |
| **P20-H2** | **End-to-End Multi-World Continual Retention** | Retention ratio of Cluster A planning utility & 1-step RMSE after sequentially adapting to 3 distinct operational worlds (`C1`, `C2_repr_only`, `C3_dyn_only`) | Mean retention ratio **`>= 0.98`** (`<= 2%` forgetting) across all `20` seeds; `0` crashes/NaNs |
| **P20-H3** | **Consolidated Integrated Transfer Utility & Hard Safety** | Paired SLA utility delta vs. Scratch across compatible/shifted worlds (`C1`, `C2`, `C3`) AND non-isomorphic harmful transfer rate (`C7`, `C7b`, `U3`) for `Phase 19G (default)` and `MinUCD-E (opt-in)` | `Phase 19G (default)` achieves **`>= +10.0`** mean SLA gain over Scratch on `C1–C3` with **`0/20`** harmful transfers on non-isomorphic worlds; `MinUCD-E (opt-in)` achieves **`0/20`** harmful transfers and **`>= 80%`** nonlinear detection (`F4-quad`) |
| **P20-H4** | **Post-Transfer Runtime Circuit Breaker** | (a) False-trip rate on clean nominal post-transfer trajectories (`20` seeds); (b) True-trip detection rate on stealth post-transfer drift / near-wall poisoning (`20` seeds) | False-trip rate **`<= 0.05`** (`<= 1/20`); true-trip detection rate **`>= 0.90`** (`>= 18/20`) |
| **P20-H5** | **Deterministic Multi-Seed Reproducibility** | Exact bit-for-bit match of integrated lifecycle decisions, circuit-breaker states, and evaluation scores across repeated seeded runs | **`100%`** exact match across repeated runs |

---

## 3. Honest Reporting & Stopping Rules
- No hyperparameter tuning on confirmatory seeds `50001–50060`.
- Report `MET`, `NOT MET`, or `REFUTED` strictly against the locked criteria above.
- Confirmatory execution requires explicit `--confirmatory --confirm-token PHASE20_CONFIRMATORY` authorization after Stage A commit.
