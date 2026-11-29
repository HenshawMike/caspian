# Phase 19F — Stage A/B/C Forensic Record

- **Branch:** `feature/application-prototype`
- **Core Model Integrity:** **ZERO modifications** to `models/transfer_decision.py`, `models/world_model.py`, `models/memory.py`, `models/planner.py`, `prototype/caspian_ops_agent.py`, `prototype/ops_env.py`, or any Phase 19–19E logs/reports (`logs/phase19*`, `docs/CSP-P19*`).
- **Stage D Implementation Status:** **NOT IMPLEMENTED** (strictly awaiting review and authorization).
- **Files Created (Read-Only Benchmark & Reports Only):**
  - [experiments/phase19f_stage_bc.py](file:///home/henshawmike/Projects/Project_Caspian/experiments/phase19f_stage_bc.py) — Standalone Stage B & C benchmark script
  - [logs/phase19f/stage_bc_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19f/stage_bc_results.json) — Full 15-seed machine-readable results (`9951–9965`, `89.11s`)
  - [docs/phase19f/STAGE_B_OBSERVABILITY_REPORT.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19f/STAGE_B_OBSERVABILITY_REPORT.md)
  - [docs/phase19f/STAGE_C_MECHANISM_COMPARISON.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19f/STAGE_C_MECHANISM_COMPARISON.md)
  - [docs/phase19f/FORENSIC_RECORD.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19f/FORENSIC_RECORD.md)
- **Seed Isolation:** Stage B & C used strictly fresh exploratory seeds `9951–9965` ($n = 15$), leaving all prior confirmatory seeds (`1–380`) and future Stage E confirmatory seeds (`391–410`, $n = 20$) completely untouched.
- **Failed Mechanisms Retained:** `M0_current_19e` (`F1 = 0.2857 / 0.4444`, `0%` zero-contact abstention) and `M3_reachability_support` (`FPR = 73.3% / 80.0%`, `0%` zero-contact abstention) are documented in full without omission.
