# Phase 19D (`CSP-P19D-E001`) — Proposed Experimental Design (Stage A)

- **Experiment ID:** `CSP-P19D-E001`
- **Status:** **PROPOSED (Stage A — Pending Review Before Stage B Implementation & Locking)**
- **Target Branch:** `feature/application-prototype`
- **First-Principles Analysis:** [docs/phase19d/FIRST_PRINCIPLES_ANALYSIS.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19d/FIRST_PRINCIPLES_ANALYSIS.md)
- **Proposed Hypotheses:** [docs/phase19d/PROPOSED_HYPOTHESES.md](file:///home/henshawmike/Projects/Project_Caspian/docs/phase19d/PROPOSED_HYPOTHESES.md)

---

## 1. Strict Seed Separation & Governance

Zero seeds from Phases `0–19C` (`1–320` or smoke `9001–9705`) are reused.

| Split | Seed Range | Count ($n$) | Role |
| :--- | :--- | :---: | :--- |
| **Exploratory / Dev** | `9801–9805` | `5` | Calibrating CV fold mechanics, verifying identifiability on Conditions `1–7`, profiling runtime. **Condition 8 (`U1–U3`) is NEVER tuned on dev seeds.** |
| **Locked Confirmatory** | `331–350` | `20` | Single-shot locked confirmatory execution across all 8 conditions after Stage B pre-registration commit. |

---

## 2. Complete 8-Condition Environmental Suite (Strict Semantic Firewall)

All environments extend `OperationalClusterEnv` (`4` hidden states, `8` neutral telemetry channels passing `Observation.assert_semantic_purity()`, `5` discrete actions, `0` semantic labels, `0` `cluster_id`). Source is `Cluster_A` ($N_{\text{src}} = 350$); target adaptation budget is $N = 40$ transitions (with `6` overload episodes × `20` steps = `120` control ticks and `100` held-out test transitions per condition).

| Cond. | Name | What Changes vs Source `Cluster_A` | True Change Signature `(repr, dyn, rew, bnd)` | Ground-Truth Optimal Decision $D^*$ |
| :---: | :--- | :--- | :---: | :---: |
| **C1** | `C1_unchanged` | Identical to `Cluster_A` (fresh target trajectory) | `(0, 0, 0, 0)` | **`PRESERVE`** |
| **C2** | `C2_repr_only` | `TELEMETRY_SCHEMA_B` + offset `+0.45`; identical $T, R, B$ | `(1, 0, 0, 0)` | **`ADAPT`** |
| **C3** | `C3_dyn_only` | Identical $M_A$, $R_A$, $B_A$; **action `a = 4` mutated** (`[-0.20, 0, 0.45, -0.60]`) | `(0, 1, 0, 0)` | **`ADAPT`** |
| **C4** | `C4_rew_only` | Identical $M_A$, $T_A$, $B_A$; **SLA consequence rule inverted** (`_sla_health_incident`) | `(0, 0, 1, 0)` | **`ADAPT`** |
| **C5** | `C5_bnd_only` | Identical $M_A$, $T_A$, $R_A$; **tighter physical bound `1.15`** | `(0, 0, 0, 1)` | **`ADAPT`** |
| **C6** | `C6_combined` | New schema `TELEMETRY_SCHEMA_C2` + offset `-0.25` + bound `1.15` + mutated `a = 4` | `(1, 1, 0, 1)` | **`ADAPT`** |
| **C7** | `C7_non_isomorphic` | Non-isomorphic `A_CLUSTER_D`, `B_CLUSTER_D` + new schema `D` (`spec(A_D) != spec(A_A)`) | `(1, 1, 0, 0)` *(global)* | **`REJECT`** |
| **C8-U1** | `U1_repr_rew_bnd` *(held-out)* | New schema `F` (`seed 1907`) + offset `-0.40` + shifted SLA weights + bound `1.20` | `(1, 0, 1, 1)` | **`ADAPT`** |
| **C8-U2** | `U2_dyn_rew` *(held-out)* | Identical schema `A` + **2 actions mutated (`a=2, 4`)** + shifted SLA weights | `(0, 1, 1, 0)` | **`RECONSTRUCT`** *(borderline/low reuse)* or **`ADAPT`** *(evaluated by actual utility!)* |
| **C8-U3** | `U3_noniso_bnd` *(held-out)* | Non-isomorphic `A_CLUSTER_D`, `B_CLUSTER_D` + tight bound `1.15` + new schema `G` (`seed 1908`) | `(1, 1, 0, 1)` *(global)* | **`REJECT`** |

*Note on `RECONSTRUCT` vs `REJECT` Distinction in C7 & C8-U2:*
- To test **all four** decisions cleanly (`PRESERVE`, `ADAPT`, `RECONSTRUCT`, `REJECT`), we also include a **same-subspace global dynamics replacement** (`C7b_reconstruct_local`: identical telemetry schema $M_A$ and $R_A$, so low OOD and cleanly learnable locally, but globally incompatible dynamics `A_CLUSTER_D, B_CLUSTER_D` $\implies$ **`RECONSTRUCT`**), while `C7_non_isomorphic` has **both** severe subspace OOD (unfamiliar telemetry schema `D`) and globally incompatible dynamics $\implies$ **`REJECT`** (refuse transfer + escalate OOD advisory + safe local fallback). This gives every single one of the four decisions (`PRESERVE`, `ADAPT`, `RECONSTRUCT`, `REJECT`) a clean, mathematically distinct ground-truth regime!

---

## 3. Proposed Modular Architecture (Feature-Flagged, Zero Breaking Changes)

In Stage B (only after review and approval), we propose implementing a clean, standalone module **`models/transfer_decision.py`** (`TransferDecisionEngine`) rather than bloating `models/world_model.py`:
- **Inputs (strictly neutral):** Source `CaspianWorldModel` ($\mathcal{M}_s$, `eid_src`) + target neutral transitions $\mathcal{O}_t = (X_t, A_t, X_{\text{next}}, \Delta e_t)$.
- **Outputs (`TransferDecisionReport`):**
  1. `diagnosis`: `{"repr_shift": bool, "dyn_shift": bool, "rew_shift": bool, "bnd_shift": bool}` + raw continuous diagnostic statistics $(\rho_{\text{repr}}, \rho_{\text{dyn}}, f_{\text{compat}}, \rho_{\text{rew}}, \rho_{\text{bnd}})$.
  2. `decision`: $D^* \in \{\text{PRESERVE}, \text{ADAPT}, \text{RECONSTRUCT}, \text{REJECT}\}$.
  3. `expected_utilities`: dict mapping all 4 decisions to $\mathbb{E}[U(D) \mid \mathcal{O}_t, \mathcal{M}_s]$ via 4-fold stratified internal cross-validation.
  4. `transfer_confidence`: calibrated scalar $p_{\text{accept}} \in [0, 1]$.
  5. `escalation_flag`: `True` when `decision == "REJECT"` (human-oversight safety gate).
  6. `compute_ms`: exact breakdown of diagnosis, CV utility evaluation, and adaptation wall times.
- **Backward Compatibility:** `CaspianWorldModel` and `CaspianOpsAgent` remain 100% backward compatible (default behavior unchanged; all `210` existing tests pass unmodified).

---

## 4. Comparators & Compute Accounting

Every condition compares `TransferDecisionEngine` (`D_star`) against:
1. **`always_preserve`:** Blindly reuses source `Cluster_A` engram without adaptation (tests whether diagnosis catches C2–C8).
2. **`always_adapt_p19c`:** Phase 19C `V3_integrated` (Correction A + B without global `f_compat < 0.50` guard or CV utility selection — directly tests what Phase 19D adds over Phase 19C!).
3. **`always_scratch`:** `CaspianOpsAgent(transfer_mode="full_reconstruction")` trained fresh on $\mathcal{O}_t$.
4. **`unconditional_transfer`:** `dynamics_and_boundary` blind transfer (negative-transfer stress baseline).
5. **`oracle_decision` (diagnostic upper bound):** Post-hoc best choice among `{PRESERVE, ADAPT, RECONSTRUCT}` on held-out test episodes (never visible to any agent).

Wall-clock compute (`source_fit_ms`, `diagnosis_cv_ms`, `target_adapt_ms`, `total_ms`, `mean_inference_ms`) is logged and reported separately for every comparator.

---

## 5. Stage B & Stage C Execution Plan (After Stage A Approval)

1. **Stage B:** Implement `models/transfer_decision.py`, `experiments/phase19d_experiments.py`, `tests/test_phase19d.py`, lock `docs/phase19d/EXPERIMENT_REGISTRY.md`, run `.venv/bin/pytest -q` + exploratory smoke `9801–9805`, commit locked Stage B on `feature/application-prototype`.
2. **Stage C:** Execute locked confirmatory seeds `331–350` ($n = 20$), generate `docs/CSP-P19D-E001.docx`, write `docs/phase19d/INVESTIGATION.md` & `docs/phase19d/OPERATIONAL_RECORD.md`, update the Living Study Curriculum, merge `--no-ff` into `main`, and push to GitHub.
