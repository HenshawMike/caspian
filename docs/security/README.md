# Project Caspian — Security, Sandboxing & Contamination Threat Model

This document summarizes Project Caspian's isolation boundaries, how recent research on sandboxed agent contamination applies under Caspian's documented operating conditions, what an attacker could and could not achieve, and what hardening is required before any real-world or adversarial deployment.

---

## 1. Architectural Context: What Caspian Is (and Is Not)

Project Caspian is a **pure-NumPy/SciPy label-free world-modeling and transfer-decision system** ([world_model.py](file:///home/henshawmike/Projects/Project_Caspian/models/world_model.py), [caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_d.py)).

- **No LLM or natural-language context window:** Models operate strictly on fixed-dimension numeric telemetry $(X_t, A_t, X_{t+1}, \Delta E)$.
- **No general-purpose tool execution:** Actions are restricted to a hard-coded discrete allowlist (`PERMITTED_OPS_ACTIONS` in [ops_env.py](file:///home/henshawmike/Projects/Project_Caspian/prototype/ops_env.py)); invalid actions raise `PermissionError`.

---

## 2. Caspian's Three Conceptual Sandboxing Layers

While Caspian does not run an OS/container security sandbox (e.g., Docker or `seccomp`), it enforces three architectural isolation boundaries:

1. **Simulated Operational Sandbox ([ops_env.py](file:///home/henshawmike/Projects/Project_Caspian/prototype/ops_env.py)):** All experiments execute inside self-contained mathematical cluster simulators (`OperationalClusterEnv`) rather than live infrastructure or external networks.
2. **Information Sandbox (Semantic Firewall):** Models in `models/` are strictly walled off from ground-truth simulator internals and semantic labels (`food`, `hazard`, `reward`, `decode`, `unmix_ground_truth`, `hidden_state_delta`), verified at runtime (`assert_semantic_purity()`) and via automated AST static scans.
3. **Experimental / Architectural Isolation:** Candidate architectures ([caspian_min_ucd.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd.py), [caspian_min_ucd_d.py](file:///home/henshawmike/Projects/Project_Caspian/models/caspian_min_ucd_d.py)) are quarantined in opt-in modules on isolated research branches, while frozen baselines (Phase 19G `dcc4d68`) and prior results are protected by SHA-256 manifests and overwrite guards.

---

## 3. Applicability of Sandbox Contamination Research

Recent AI safety research shows that sandboxed agents with tools and context windows can cause harm once their context is contaminated (e.g., indirect prompt injection, poisoned RAG, tool hijacking).

| Threat Class | Applicable to Caspian Today? | Why |
| :--- | :---: | :--- |
| **LLM prompt injection / tool hijacking / arbitrary code execution** | **No** | Caspian has no LLM, no text context window, and no general-purpose tool interface. |
| **Numeric data, memory, or calibration contamination** | **Yes** | Caspian's numeric inputs—target telemetry logs, calibration pools, and stored source engrams—serve as its functional "context" and can bias transfer and control decisions under documented unidentifiable regimes. |

---

## 4. What an Attack Means for Caspian (Threat Profile & Blast Radius)

### Bounded Blast Radius (What an Attacker *Cannot* Do)
Even under worst-case contamination of Caspian's current architecture, an attacker **cannot** execute arbitrary code, exfiltrate secrets, or invoke actions outside `PERMITTED_OPS_ACTIONS`. Harm is strictly bounded to **suboptimal or unsafe control decisions within the permitted action space** (e.g., SLA degradation or crossing operational safety limits).

### Outcome A — Loud / Noisy Attack $\to$ Forced Paralysis (Denial of Transfer)
Because `Caspian-MinUCD-D` is **fail-closed** (verified in [SAFETY_AND_DECISION_AUDIT.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6h/SAFETY_AND_DECISION_AUDIT.md) with `0` hard safety violations across `150` seeds):
- Obvious corruption (`NaN`/`Inf`, gross sensor scaling, severe drift, missing calibration, non-PSD covariance) triggers `ABSTAIN` or `RECONSTRUCT` rather than unsafe `TRANSFER`.
- **Operational impact:** Availability/efficiency degradation (forced scratch relearning), **not** catastrophic takeover.

### Outcome B — Stealth / Subtle Contamination $\to$ Harmful Operational Decisions
A sophisticated attacker exploiting documented unidentifiable regimes ([ASSUMPTIONS_AND_IDENTIFIABILITY_LEDGER.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6f/ASSUMPTIONS_AND_IDENTIFIABILITY_LEDGER.md), [COUNTEREXAMPLES_AND_FAILURE_MODES.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6f/COUNTEREXAMPLES_AND_FAILURE_MODES.md), [GEOMETRY_IDENTIFIABILITY_AUDIT.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6g1/GEOMETRY_IDENTIFIABILITY_AUDIT.md)) could cause real operational harm via:

1. **Calibration Pool Poisoning / Concept Drift (Assumptions A7 & A9):** Neither Stratified Platt nor Mondrian Conformal can detect concept drift or calibration contamination from unlabeled target telemetry. All observable gates (`n >= 25`, `SE <= 0.20`, `Wald z > 2`) can pass while emitting miscalibrated boundary-change probabilities (empirically illustrated by the `rs_True` `z=0` artifact in Stage 4.6H, `ECE = 0.2235`).
2. **Source Engram / Persistent Memory Poisoning:** Caspian's transfer engine assumes the source dynamics engram (`src_dyn`) is clean. Poisoning telemetry during source training (or continual learning) can propagate flawed dynamics across future compatible transfers.
3. **Near-Wall, Multimodal-Hole, or Rare-Regime Backdoors:** Keeping the certified interior $\mathcal{I}_{\text{safe}}$ linear lets `DWB-ICM` pass while hiding harmful dynamics near operational boundaries or inside unsupported regions—failing precisely when the system is pushed to its limits.

---

## 5. Required Hardening Before Real-World or Adversarial Deployment

Because no purely statistical test on unlabeled target data can eliminate concept drift or poisoned memory alone, real-world deployment requires four external defense layers:

1. **Authenticated / Signed Engram & Calibration Stores:** Treat stored dynamics engrams and calibration pools as integrity-protected artifacts with strict provenance so untrusted inputs cannot silently modify them.
2. **Post-Transfer Runtime Circuit Breaker:** Continuously monitor live prediction residuals and SLA outcomes *after* `TRANSFER` is authorized, automatically rolling back to a safe fallback policy or human operator if live residuals diverge from predicted uncertainty.
3. **Periodic Labeled Calibration Audits:** Periodically evaluate calibration against ground-truth operational audits to detect silent concept drift.
4. **Strict Separation from Future LLM / Tool Layers:** If Caspian is ever wrapped by an LLM orchestrator or connected to live actuators, never permit untrusted text or LLM outputs to directly mutate Caspian's numeric world model, calibration state, or action allowlist.

---

## 6. Primary Audit References
- [ASSUMPTIONS_AND_IDENTIFIABILITY_LEDGER.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6f/ASSUMPTIONS_AND_IDENTIFIABILITY_LEDGER.md)
- [COUNTEREXAMPLES_AND_FAILURE_MODES.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6f/COUNTEREXAMPLES_AND_FAILURE_MODES.md)
- [GEOMETRY_IDENTIFIABILITY_AUDIT.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6g1/GEOMETRY_IDENTIFIABILITY_AUDIT.md)
- [SAFETY_AND_DECISION_AUDIT.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6h/SAFETY_AND_DECISION_AUDIT.md)
- [FAILURE_ANALYSIS.md](file:///home/henshawmike/Projects/Project_Caspian/reports/phase19h/stage4_6h/FAILURE_ANALYSIS.md)
