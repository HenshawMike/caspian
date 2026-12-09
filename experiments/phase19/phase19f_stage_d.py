"""Phase 19F Stage D: Exploratory Dependence, Probe-Diversity & Fusion Verification (seeds 9951..9965 ONLY).

Quantifies:
1. Statistical dependence (Pearson r, agreement rate) between M2 (transition residual) and
   M4 (action-contrast truncation) on exploratory seeds 9951..9965.
2. Probe diversity & coverage ablation (probe count only vs count + face coverage + action diversity).
3. Performance of the new ConstraintInferenceModule (M5) vs M0–M4 on exploratory Stage B & C suites
   before locking Stage E confirmatory seeds 391..410.
"""
import json
from pathlib import Path
import numpy as np

from experiments.phase19f_stage_bc import (
    STAGE_BC_SEEDS,
    _align_into_source_box_frame,
    collect_controlled_contact_log,
    mech_m2_transition_residual,
    mech_m4_action_contrast_truncation,
)
from experiments.phase19b_experiments import SHIFT_BUDGET
from experiments.phase19c_experiments import B_CLUSTER_C2, CLUSTER_C2_CONTROLLABLE
from experiments.phase19d_experiments import CLUSTER_C3_DYN_ONLY, CLUSTER_C5_BND_ONLY, compute_ece
from models.constraint_inference import ConstraintInferenceModule
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL, OperationalClusterEnv


def run_stage_d_exploratory() -> dict:
    ci = ConstraintInferenceModule()
    ci_count_only = ConstraintInferenceModule(min_faces_probed=1, min_distinct_actions=1)

    c11_same = OperationalClusterEnv(
        name="C11_both_same_sub",
        telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
        telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
        A_dyn=CLUSTER_A_NOMINAL.A_dyn,
        B_act=B_CLUSTER_C2,
        sla_fn=CLUSTER_A_NOMINAL.sla_fn,
        action_costs=CLUSTER_A_NOMINAL.action_costs,
        state_bound=1.15,
    )
    stage_c_specs = [
        ("C00_neither", CLUSTER_A_NOMINAL, "UNCHANGED"),
        ("C10_bnd_only", CLUSTER_C5_BND_ONLY, "CHANGED"),
        ("C01_dyn_only", CLUSTER_C3_DYN_ONLY, "UNCHANGED"),
        ("C11_both_same_sub", c11_same, "CHANGED"),
        ("C11_both_repr", CLUSTER_C2_CONTROLLABLE, "CHANGED"),
    ]

    m2_stats, m4_stats, agree_flags = [], [], []
    tp = fp = fn = tn = 0
    probs, labels = [], []
    z_ins_full = z_ins_count = 0

    for seed in STAGE_BC_SEEDS:
        log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=350, seed=seed * 100 + 1)
        src_ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
        eid_a = src_ag.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])

        for idx, (cname, env, exp) in enumerate(stage_c_specs):
            log_t = env.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=seed * 100 + 30 + idx)
            V_t, V_tgt, V_unc, l_s, u_s, act_ok = _align_into_source_box_frame(
                src_ag.world_model, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"]
            )
            r2 = mech_m2_transition_residual(V_t, V_tgt, V_unc, log_t["A_t"], l_s, u_s, act_ok)
            r4 = mech_m4_action_contrast_truncation(V_t, V_tgt, V_unc, log_t["A_t"], l_s, u_s, act_ok)
            m2_stats.append(r2["stat"]); m4_stats.append(r4["stat"])
            agree_flags.append(1.0 if r2["decision"] == r4["decision"] else 0.0)

            rep = ci.diagnose_from_box_frame(V_t, V_tgt, V_unc, log_t["A_t"], l_s, u_s, act_ok)
            yt = (exp == "CHANGED"); yp = (rep.decision == "CHANGED")
            tp += int(yt and yp); fp += int((not yt) and yp); fn += int(yt and (not yp)); tn += int((not yt) and (not yp))
            probs.append(rep.prob_changed); labels.append(1.0 if yt else 0.0)

        # Zero-contact abstention comparison: diversity+coverage gate vs count-only gate
        for z_idx, env in enumerate((CLUSTER_C5_BND_ONLY, CLUSTER_A_NOMINAL)):
            log_z = collect_controlled_contact_log(env, SHIFT_BUDGET, seed * 100 + 14 + z_idx, 0.25, 3, True)
            rep_f = ci.diagnose(src_ag.world_model, eid_a, log_z["X_t"], log_z["A_t"], log_z["X_next"])
            rep_c = ci_count_only.diagnose(src_ag.world_model, eid_a, log_z["X_t"], log_z["A_t"], log_z["X_next"])
            z_ins_full += int(rep_f.decision == "INSUFFICIENT_EVIDENCE")
            z_ins_count += int(rep_c.decision == "INSUFFICIENT_EVIDENCE")

    corr_m2_m4 = float(np.corrcoef(m2_stats, m4_stats)[0, 1])
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    out = {
        "seeds": STAGE_BC_SEEDS,
        "m2_m4_pearson_r": round(corr_m2_m4, 4),
        "m2_m4_decision_agreement": round(float(np.mean(agree_flags)), 4),
        "stage_c_m5": {
            "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fpr": round(fp / max(fp + tn, 1), 4),
            "fnr": round(fn / max(fn + tp, 1), 4),
            "brier": round(float(np.mean((np.array(probs) - np.array(labels)) ** 2)), 4),
            "ece_5bin": round(compute_ece(np.array(probs), np.array(labels), n_bins=5), 4),
        },
        "zero_contact_ins_full_gate": f"{z_ins_full}/30",
        "zero_contact_ins_count_only": f"{z_ins_count}/30",
    }
    Path("logs/phase19f").mkdir(parents=True, exist_ok=True)
    with open("logs/phase19f/stage_d_exploratory.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    print(json.dumps(run_stage_d_exploratory(), indent=2))
