"""Phase 19F Stage B (Observability) & Stage C (Mechanism Comparison) Read-Only Benchmark.

Strictly preserves models/transfer_decision.py, models/world_model.py, and all Phase 19-19E
historical artifacts unmodified. Uses fresh exploratory seeds ONLY (9951..9965, n=15),
leaving future Stage E confirmatory seeds (391..410) completely untouched.

Evaluates:
1. Stage B — Observability Regimes (High-Contact, Low-Contact, Zero-Contact) for bound 1.15 vs 1.60.
2. Stage C — 2x2 Constraint vs Dynamics Separation (Neither, Boundary-Only, Dynamics-Only, Both)
   comparing 4 independent constraint-inference mechanisms + existing Phase 19E baseline:
     - M0_current_19e:               Unmodified Phase 19E bnd_shift
     - M1_direct_contact:            Direct wall pile-up / clipping-impulse inference
     - M2_transition_residual:       Face-level one-sided transition residual inference
     - M3_reachability_support:      Pure reachable-state support distribution inference
     - M4_action_contrast_truncation: Intended vs realized action-contrast truncation (interior vs wall)
"""
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import numpy as np

from experiments.phase19b_experiments import SHIFT_BUDGET
from experiments.phase19c_experiments import B_CLUSTER_C2, CLUSTER_C2_CONTROLLABLE
from experiments.phase19d_experiments import CLUSTER_C3_DYN_ONLY, CLUSTER_C5_BND_ONLY, compute_ece
from models.transfer_decision import TransferDecisionEngine
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import CLUSTER_A_NOMINAL, OPS_N_ACTIONS, OPS_N_LATENT, OperationalClusterEnv

STAGE_BC_SEEDS = list(range(9951, 9966))  # 15 fresh exploratory seeds (9951..9965)


def collect_controlled_contact_log(
    env: OperationalClusterEnv,
    n_steps: int,
    seed: int,
    init_radius: float = 1.2,
    reset_every: int = 12,
    enforce_zero_contact: bool = False,
) -> Dict[str, np.ndarray]:
    """Collect neutral telemetry log under controlled observability (high / low / zero contact)."""
    rng = np.random.default_rng(seed)
    X_t = np.zeros((n_steps, 8), dtype=float)
    A_t = np.zeros(n_steps, dtype=int)
    X_n = np.zeros((n_steps, 8), dtype=float)
    dE = np.zeros(n_steps, dtype=float)
    S_t = np.zeros((n_steps, OPS_N_LATENT), dtype=float)
    S_n = np.zeros((n_steps, OPS_N_LATENT), dtype=float)

    s = rng.uniform(-init_radius, init_radius, size=OPS_N_LATENT)
    for i in range(n_steps):
        if i % reset_every == 0:
            s = rng.uniform(-init_radius, init_radius, size=OPS_N_LATENT)
        if enforce_zero_contact:
            # Pick a random action whose next state stays strictly inside [-1.05, 1.05] (zero contact with 1.15 or 1.60)
            chosen = False
            for _ in range(25):
                a = int(rng.integers(0, OPS_N_ACTIONS))
                sn_try, de_try, _ = env.step(s, a, rng=rng)
                if float(np.max(np.abs(sn_try))) < 1.05:
                    sn, de = sn_try, de_try
                    chosen = True
                    break
            if not chosen:
                s = rng.uniform(-0.25, 0.25, size=OPS_N_LATENT)
                a = 0
                sn, de, _ = env.step(s, a, rng=rng)
        else:
            a = int(rng.integers(0, OPS_N_ACTIONS))
            sn, de, _ = env.step(s, a, rng=rng)
        S_t[i] = s; S_n[i] = sn
        X_t[i] = env.observe_telemetry(s)
        X_n[i] = env.observe_telemetry(sn)
        A_t[i] = a; dE[i] = de
        s = sn
    return {"X_t": X_t, "A_t": A_t, "X_next": X_n, "dE": dE, "S_t": S_t, "S_next": S_n}


def _align_into_source_box_frame(
    src_wm, eid_src: int, X_t: np.ndarray, A_t: np.ndarray, X_next: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[bool]]:
    """Map target transitions into source orthogonal box-face coordinates V = Z @ U_box_src.
    Returns (V_t, V_tgt, V_unc, l_src, u_src, action_interior_ok).
    """
    src_dyn = src_wm.dynamics[eid_src]
    K = src_wm.n_latent
    A = src_wm.n_actions
    r_sub = float(np.mean(src_wm.subspace_ood_score(X_t, eid=eid_src)))

    if r_sub <= 0.12:
        Z_t = src_wm.encode(X_t, eid=eid_src)
        Z_n = src_wm.encode(X_next, eid=eid_src)
    else:
        # Neutral PCA + boundary-aware Procrustes alignment into source frame
        x_mean_t = np.mean(X_next, axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(X_next - x_mean_t, full_matrices=False)
        W_t = Vt[:K].T
        Z_t_raw = (X_t - x_mean_t) @ W_t
        Z_n_raw = (X_next - x_mean_t) @ W_t
        probe = src_wm.from_bytes(src_wm.to_bytes())
        probe.boundary_aware_procrustes = True
        Q_hat, c_hat, _ = probe._align_source_dynamics_procrustes(src_dyn, Z_t_raw, A_t, Z_n_raw)
        Z_t = (Z_t_raw - c_hat) @ Q_hat.T
        Z_n = (Z_n_raw - c_hat) @ Q_hat.T

    Psi = np.hstack([np.ones((len(Z_t), 1), dtype=float), Z_t])
    Z_unc = np.zeros_like(Z_n)
    action_interior_ok: List[bool] = []
    # Check each action's interior prediction accuracy (25th-percentile squared residual) to separate mutated actions
    for a in range(A):
        ia = np.where(A_t == a)[0]
        if len(ia) == 0:
            action_interior_ok.append(True)
            continue
        Z_unc[ia] = Z_t[ia] + Psi[ia] @ src_dyn.theta_trans[a]
        sq = np.mean((Z_unc[ia] - Z_n[ia]) ** 2, axis=1)
        # 25th percentile is strictly interior even under 60% boundary clipping!
        action_interior_ok.append(bool(float(np.percentile(sq, 25.0)) < 0.04))

    U = src_dyn.U_box
    return Z_t @ U, Z_n @ U, Z_unc @ U, src_dyn.z_min.copy(), src_dyn.z_max.copy(), action_interior_ok


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x)))))


# =============================================================================
# FOUR INDEPENDENT CONSTRAINT-INFERENCE MECHANISMS (3-WAY + CONFIDENCE)
# =============================================================================

def mech_m1_direct_contact(
    V_t: np.ndarray, V_tgt: np.ndarray, V_unc: np.ndarray, A_t: np.ndarray,
    l_src: np.ndarray, u_src: np.ndarray, act_ok: List[bool],
) -> Dict[str, Any]:
    """M1: Direct Contact / Clipping-Impulse Inference.
    Detects physical wall pile-ups strictly inside [l_src, u_src] where multiple transitions
    terminate on a sharp extremal plane while unclamped predictions cross that plane.
    """
    ok_mask = np.array([act_ok[int(a)] for a in A_t], dtype=bool)
    if int(np.sum(ok_mask)) < 6:
        return {"decision": "INSUFFICIENT_EVIDENCE", "prob_changed": 0.50, "stat": 0.0, "n_probes": 0}

    Vt = V_tgt[ok_mask]; Vu = V_unc[ok_mask]
    K = Vt.shape[1]
    n_probes = 0
    max_evidence = 0.0
    max_pileup_hits = 0

    for k in range(K):
        # Count transitions probing near or beyond source-relative outer zone (|v_unc| > 0.70 * bound)
        rad_k = 0.5 * (u_src[k] - l_src[k])
        mid_k = 0.5 * (u_src[k] + l_src[k])
        probes_k = int(np.sum(np.abs(Vu[:, k] - mid_k) > 0.68 * rad_k))
        n_probes += probes_k

        # Upper wall pile-up strictly inside u_src[k] - 0.18
        hi_emp = float(np.max(Vt[:, k]))
        if hi_emp < u_src[k] - 0.18:
            on_wall = (Vt[:, k] >= hi_emp - 0.06) & (Vu[:, k] > hi_emp + 0.06)
            hits = int(np.sum(on_wall))
            max_pileup_hits = max(max_pileup_hits, hits)
            if hits >= 2:
                mean_imp = float(np.mean(Vu[on_wall, k] - Vt[on_wall, k]))
                max_evidence = max(max_evidence, hits * mean_imp)

        # Lower wall pile-up strictly inside l_src[k] + 0.18
        lo_emp = float(np.min(Vt[:, k]))
        if lo_emp > l_src[k] + 0.18:
            on_wall = (Vt[:, k] <= lo_emp + 0.06) & (Vu[:, k] < lo_emp - 0.06)
            hits = int(np.sum(on_wall))
            max_pileup_hits = max(max_pileup_hits, hits)
            if hits >= 2:
                mean_imp = float(np.mean(Vt[on_wall, k] - Vu[on_wall, k]))
                max_evidence = max(max_evidence, hits * mean_imp)

        # Expansion beyond source bounds (requires >= 2 consistent points to avoid single-outlier FP)
        if int(np.sum(Vt[:, k] > u_src[k] + 0.18)) >= 2 or int(np.sum(Vt[:, k] < l_src[k] - 0.18)) >= 2:
            max_evidence = max(max_evidence, 1.5)

    if n_probes < 4:
        return {"decision": "INSUFFICIENT_EVIDENCE", "prob_changed": 0.50, "stat": round(max_evidence, 4), "n_probes": n_probes}
    prob = _sigmoid(4.5 * (max_evidence - 0.35))
    dec = "CHANGED" if max_evidence >= 0.35 else "UNCHANGED"
    return {"decision": dec, "prob_changed": round(prob, 4), "stat": round(max_evidence, 4), "n_probes": n_probes}


def mech_m2_transition_residual(
    V_t: np.ndarray, V_tgt: np.ndarray, V_unc: np.ndarray, A_t: np.ndarray,
    l_src: np.ndarray, u_src: np.ndarray, act_ok: List[bool],
) -> Dict[str, Any]:
    """M2: Face-Level State-Transition Residual Inference.
    Compares one-sided clipping residual reduction per face (normalized by interior noise floor,
    NOT a hard-coded global 0.012 MSE cliff!).
    """
    ok_mask = np.array([act_ok[int(a)] for a in A_t], dtype=bool)
    if int(np.sum(ok_mask)) < 6:
        return {"decision": "INSUFFICIENT_EVIDENCE", "prob_changed": 0.50, "stat": 0.0, "n_probes": 0}

    Vt = V_tgt[ok_mask]; Vu = V_unc[ok_mask]
    K = Vt.shape[1]
    n_probes = 0
    best_z = 0.0

    for k in range(K):
        rad_k = 0.5 * (u_src[k] - l_src[k])
        mid_k = 0.5 * (u_src[k] + l_src[k])
        n_probes += int(np.sum(np.abs(Vu[:, k] - mid_k) > 0.68 * rad_k))

        lo_e, hi_e = float(np.min(Vt[:, k])), float(np.max(Vt[:, k]))
        # Estimate interior residual scale strictly on points well inside [lo_e, hi_e]
        int_m = (Vt[:, k] > lo_e + 0.10) & (Vt[:, k] < hi_e - 0.10)
        sig_int = float(np.std(Vu[int_m, k] - Vt[int_m, k])) if int(np.sum(int_m)) >= 4 else 0.05
        sig_int = max(sig_int, 0.035)

        # Residual reduction from clamping at empirical [lo_e, hi_e] vs source [l_src, u_src]
        err_src = np.abs(np.clip(Vu[:, k], l_src[k], u_src[k]) - Vt[:, k])
        err_emp = np.abs(np.clip(Vu[:, k], lo_e, hi_e) - Vt[:, k])
        # Focus strictly on transitions where empirical clamp actually activates (outer points)
        act_m = (Vu[:, k] > hi_e + 0.04) | (Vu[:, k] < lo_e - 0.04)
        n_act = int(np.sum(act_m))
        if n_act >= 2:
            gain_z = float(np.mean(err_src[act_m] - err_emp[act_m])) / sig_int * math.sqrt(n_act)
            best_z = max(best_z, gain_z)

    if n_probes < 4:
        return {"decision": "INSUFFICIENT_EVIDENCE", "prob_changed": 0.50, "stat": round(best_z, 4), "n_probes": n_probes}
    prob = _sigmoid(0.9 * (best_z - 3.2))
    dec = "CHANGED" if best_z >= 3.2 else "UNCHANGED"
    return {"decision": dec, "prob_changed": round(prob, 4), "stat": round(best_z, 4), "n_probes": n_probes}


def mech_m3_reachability_support(
    V_t: np.ndarray, V_tgt: np.ndarray, V_unc: np.ndarray, A_t: np.ndarray,
    l_src: np.ndarray, u_src: np.ndarray, act_ok: List[bool],
) -> Dict[str, Any]:
    """M3: Pure Reachability / Support-Distribution Inference.
    Ignores transition predictions V_unc and compares empirical state support [min, max]
    directly against source bounds [l_src, u_src]. Intentionally tests whether support alone
    can distinguish unvisited regions (zero contact) from true walls!
    """
    K = V_tgt.shape[1]
    V_all = np.vstack([V_t, V_tgt])
    span_src = np.maximum(u_src - l_src, 1e-6)
    span_emp = np.max(V_all, axis=0) - np.min(V_all, axis=0)
    shrink_ratio = float(np.mean(1.0 - span_emp / span_src))
    # Pure support has no notion of intended probes; flags CHANGED if average span shrank > 18%
    prob = _sigmoid(12.0 * (shrink_ratio - 0.18))
    dec = "CHANGED" if shrink_ratio >= 0.18 else "UNCHANGED"
    return {"decision": dec, "prob_changed": round(prob, 4), "stat": round(shrink_ratio, 4), "n_probes": len(V_tgt)}


def mech_m4_action_contrast_truncation(
    V_t: np.ndarray, V_tgt: np.ndarray, V_unc: np.ndarray, A_t: np.ndarray,
    l_src: np.ndarray, u_src: np.ndarray, act_ok: List[bool],
) -> Dict[str, Any]:
    """M4: Action-Contrast Truncation Inference (Dynamics != Constraints).
    Compares intended displacement d_int = V_unc - V_t against realized displacement d_real = V_tgt - V_t
    separately on wall-directed steps vs interior steps:
      - True boundary shift: interior displacement matches d_int (error ~ 0), while wall-directed
        steps are systematically truncated toward [lo_e, hi_e] strictly inside [l_src, u_src].
      - Dynamics-only shift: interior error is ALSO large, so truncation contrast (wall - interior) ~ 0!
    """
    ok_mask = np.array([act_ok[int(a)] for a in A_t], dtype=bool)
    if int(np.sum(ok_mask)) < 6:
        return {"decision": "INSUFFICIENT_EVIDENCE", "prob_changed": 0.50, "stat": 0.0, "n_probes": 0}

    V0 = V_t[ok_mask]; Vt = V_tgt[ok_mask]; Vu = V_unc[ok_mask]
    K = Vt.shape[1]
    n_probes = 0
    best_contrast = 0.0

    for k in range(K):
        rad_k = 0.5 * (u_src[k] - l_src[k])
        mid_k = 0.5 * (u_src[k] + l_src[k])
        n_probes += int(np.sum(np.abs(Vu[:, k] - mid_k) > 0.68 * rad_k))

        lo_e, hi_e = float(np.min(Vt[:, k])), float(np.max(Vt[:, k]))
        # Wall-directed steps whose intended endpoint Vu crosses empirical face strictly inside source wall
        hi_dir = (hi_e < u_src[k] - 0.18) & (Vu[:, k] > hi_e + 0.05) & ((Vu[:, k] - V0[:, k]) > 0.05)
        lo_dir = (lo_e > l_src[k] + 0.18) & (Vu[:, k] < lo_e - 0.05) & ((Vu[:, k] - V0[:, k]) < -0.05)
        wall_m = hi_dir | lo_dir
        int_m = ~wall_m

        n_w = int(np.sum(wall_m))
        if n_w >= 2 and int(np.sum(int_m)) >= 4:
            # Signed truncation magnitude on wall-directed steps vs median absolute error on interior steps
            trunc_w = np.abs(Vu[wall_m, k] - Vt[wall_m, k])
            err_int = float(np.median(np.abs(Vu[int_m, k] - Vt[int_m, k]))) + 0.03
            # Truncation ratio: how much larger is wall-directed shortfall than interior error?
            contrast = float(np.mean(trunc_w) / err_int) * min(1.0, n_w / 3.0)
            best_contrast = max(best_contrast, contrast)

    if n_probes < 4:
        return {"decision": "INSUFFICIENT_EVIDENCE", "prob_changed": 0.50, "stat": round(best_contrast, 4), "n_probes": n_probes}
    prob = _sigmoid(1.8 * (best_contrast - 2.2))
    dec = "CHANGED" if best_contrast >= 2.2 else "UNCHANGED"
    return {"decision": dec, "prob_changed": round(prob, 4), "stat": round(best_contrast, 4), "n_probes": n_probes}


MECHANISMS = {
    "M1_direct_contact": mech_m1_direct_contact,
    "M2_transition_residual": mech_m2_transition_residual,
    "M3_reachability_support": mech_m3_reachability_support,
    "M4_action_contrast_truncation": mech_m4_action_contrast_truncation,
}


def _detection_latency(mech_fn, V_t, V_tgt, V_unc, A_t, l_src, u_src, act_ok) -> int:
    """Earliest prefix t in [10, 40] (step 2) where mechanism detects CHANGED; 41 if never."""
    for t in range(10, len(V_t) + 1, 2):
        res = mech_fn(V_t[:t], V_tgt[:t], V_unc[:t], A_t[:t], l_src, u_src, act_ok)
        if res["decision"] == "CHANGED":
            return int(t)
    return int(len(V_t) + 1)


def run_stage_bc() -> Dict[str, Any]:
    t0 = time.perf_counter()
    eng_19e = TransferDecisionEngine(decoupled_tr_adapt=True, identity_first_align=True)

    # Stage B regimes: (name, env, init_radius, reset_every, enforce_zero, expected_3way)
    stage_b_specs = [
        ("B1_high_changed",    CLUSTER_C5_BND_ONLY, 1.20, 12, False, "CHANGED"),
        ("B1_high_unchanged",  CLUSTER_A_NOMINAL,   1.20, 12, False, "UNCHANGED"),
        ("B2_low_changed",     CLUSTER_C5_BND_ONLY, 0.55,  8, False, "CHANGED"),
        ("B2_low_unchanged",   CLUSTER_A_NOMINAL,   0.55,  8, False, "UNCHANGED"),
        ("B3_zero_changed",    CLUSTER_C5_BND_ONLY, 0.25,  3, True,  "INSUFFICIENT_EVIDENCE"),
        ("B3_zero_unchanged",  CLUSTER_A_NOMINAL,   0.25,  3, True,  "INSUFFICIENT_EVIDENCE"),
    ]

    # Stage C 2x2 Constraint x Dynamics separation suite
    stage_c_specs = [
        ("C00_neither",       CLUSTER_A_NOMINAL,       "UNCHANGED"),
        ("C10_bnd_only",      CLUSTER_C5_BND_ONLY,     "CHANGED"),
        ("C01_dyn_only",      CLUSTER_C3_DYN_ONLY,     "UNCHANGED"),
        ("C11_both_same_sub", OperationalClusterEnv(
            name="C11_both_same_sub",
            telemetry_matrix=CLUSTER_A_NOMINAL.telemetry_matrix,
            telemetry_offset=CLUSTER_A_NOMINAL.telemetry_offset,
            A_dyn=CLUSTER_A_NOMINAL.A_dyn,
            B_act=B_CLUSTER_C2,
            sla_fn=CLUSTER_A_NOMINAL.sla_fn,
            action_costs=CLUSTER_A_NOMINAL.action_costs,
            state_bound=1.15,
        ), "CHANGED"),
        ("C11_both_repr",     CLUSTER_C2_CONTROLLABLE, "CHANGED"),
    ]

    per_seed = []
    for seed in STAGE_BC_SEEDS:
        log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=350, seed=seed * 100 + 1)
        src_ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
        eid_a = src_ag.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])

        sb_out: Dict[str, Any] = {}
        for idx, (rname, env, irad, rstep, zflag, exp3) in enumerate(stage_b_specs):
            log_t = collect_controlled_contact_log(env, SHIFT_BUDGET, seed * 100 + 10 + idx, irad, rstep, zflag)
            n_contacts = int(np.sum(np.any(np.abs(log_t["S_next"]) >= env.state_bound - 1e-6, axis=1)))
            V_t, V_tgt, V_unc, l_s, u_s, act_ok = _align_into_source_box_frame(
                src_ag.world_model, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"]
            )
            _, _, rep0 = eng_19e.diagnose_and_execute(
                src_ag.world_model, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"], log_t["dE"]
            )
            m_res = {
                "M0_current_19e": {
                    "decision": "CHANGED" if rep0.diagnosis["bnd_shift"] else "UNCHANGED",
                    "prob_changed": 1.0 if rep0.diagnosis["bnd_shift"] else 0.0,
                    "stat": rep0.invariants["rho_bnd"],
                    "latency": 40 if rep0.diagnosis["bnd_shift"] else 41,
                }
            }
            for mname, mfn in MECHANISMS.items():
                r_m = mfn(V_t, V_tgt, V_unc, log_t["A_t"], l_s, u_s, act_ok)
                r_m["latency"] = _detection_latency(mfn, V_t, V_tgt, V_unc, log_t["A_t"], l_s, u_s, act_ok)
                m_res[mname] = r_m
            sb_out[rname] = {"expected": exp3, "n_contacts": n_contacts, "mechanisms": m_res}

        sc_out: Dict[str, Any] = {}
        for idx, (cname, env, exp3) in enumerate(stage_c_specs):
            log_t = env.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=seed * 100 + 30 + idx)
            n_contacts = int(np.sum(np.any(np.abs(log_t["S_next"]) >= env.state_bound - 1e-6, axis=1)))
            V_t, V_tgt, V_unc, l_s, u_s, act_ok = _align_into_source_box_frame(
                src_ag.world_model, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"]
            )
            _, _, rep0 = eng_19e.diagnose_and_execute(
                src_ag.world_model, eid_a, log_t["X_t"], log_t["A_t"], log_t["X_next"], log_t["dE"]
            )
            m_res = {
                "M0_current_19e": {
                    "decision": "CHANGED" if rep0.diagnosis["bnd_shift"] else "UNCHANGED",
                    "prob_changed": 1.0 if rep0.diagnosis["bnd_shift"] else 0.0,
                    "stat": rep0.invariants["rho_bnd"],
                    "latency": 40 if rep0.diagnosis["bnd_shift"] else 41,
                }
            }
            for mname, mfn in MECHANISMS.items():
                r_m = mfn(V_t, V_tgt, V_unc, log_t["A_t"], l_s, u_s, act_ok)
                r_m["latency"] = _detection_latency(mfn, V_t, V_tgt, V_unc, log_t["A_t"], l_s, u_s, act_ok)
                m_res[mname] = r_m
            sc_out[cname] = {"expected": exp3, "n_contacts": n_contacts, "mechanisms": m_res}

        per_seed.append({"seed": seed, "stage_b": sb_out, "stage_c": sc_out})

    # Aggregate Stage B & Stage C tables
    all_mechs = ["M0_current_19e"] + list(MECHANISMS.keys())

    def summarize_suite(suite_key: str, cond_names: List[str]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for m in all_mechs:
            tp = fp = fn = tn = ins_correct = ins_total_exp = ins_emitted = 0
            probs, labels, lats_pos = [], [], []
            per_cond: Dict[str, Any] = {}
            for cn in cond_names:
                decs = [r[suite_key][cn]["mechanisms"][m]["decision"] for r in per_seed]
                exp = per_seed[0][suite_key][cn]["expected"]
                contacts = [r[suite_key][cn]["n_contacts"] for r in per_seed]
                per_cond[cn] = {
                    "expected": exp,
                    "mean_contacts": round(float(np.mean(contacts)), 2),
                    "counts": {d: decs.count(d) for d in ("CHANGED", "UNCHANGED", "INSUFFICIENT_EVIDENCE")},
                    "exact_acc": round(float(np.mean([1.0 if d == exp else 0.0 for d in decs])), 4),
                    "mean_latency": round(float(np.mean([r[suite_key][cn]["mechanisms"][m]["latency"] for r in per_seed])), 2),
                }
                for r in per_seed:
                    d = r[suite_key][cn]["mechanisms"][m]["decision"]
                    p = r[suite_key][cn]["mechanisms"][m]["prob_changed"]
                    if d == "INSUFFICIENT_EVIDENCE":
                        ins_emitted += 1
                    if exp == "INSUFFICIENT_EVIDENCE":
                        ins_total_exp += 1
                        if d == "INSUFFICIENT_EVIDENCE":
                            ins_correct += 1
                    else:
                        yt = (exp == "CHANGED")
                        yp = (d == "CHANGED")
                        tp += int(yt and yp); fp += int((not yt) and yp)
                        fn += int(yt and (not yp)); tn += int((not yt) and (not yp))
                        probs.append(p); labels.append(1.0 if yt else 0.0)
                        if yt:
                            lats_pos.append(r[suite_key][cn]["mechanisms"][m]["latency"])
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-8)
            fpr = fp / max(fp + tn, 1)
            fnr = fn / max(fn + tp, 1)
            brier = float(np.mean((np.array(probs) - np.array(labels)) ** 2)) if probs else 0.0
            ece = compute_ece(np.array(probs), np.array(labels), n_bins=5) if probs else 0.0
            out[m] = {
                "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "fpr": round(fpr, 4),
                "fnr": round(fnr, 4),
                "brier": round(brier, 4),
                "ece_5bin": round(ece, 4),
                "mean_latency_pos": round(float(np.mean(lats_pos)), 2) if lats_pos else 0.0,
                "insufficient_emitted": ins_emitted,
                "insufficient_correct_rate": round(ins_correct / max(ins_total_exp, 1), 4) if ins_total_exp > 0 else None,
                "per_condition": per_cond,
            }
        return out

    # Pairwise complementarity matrix on Stage C positive trials (C10, C11_same, C11_repr)
    pos_c = ["C10_bnd_only", "C11_both_same_sub", "C11_both_repr"]
    comp: Dict[str, Any] = {}
    for m1 in MECHANISMS:
        comp[m1] = {}
        for m2 in MECHANISMS:
            only_m1 = sum(
                1 for r in per_seed for cn in pos_c
                if r["stage_c"][cn]["mechanisms"][m1]["decision"] == "CHANGED"
                and r["stage_c"][cn]["mechanisms"][m2]["decision"] != "CHANGED"
            )
            comp[m1][m2] = only_m1

    res = {
        "experiment_id": "CSP-P19F-STAGE-BC",
        "seeds": STAGE_BC_SEEDS,
        "n_seeds": len(STAGE_BC_SEEDS),
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "stage_b_summary": summarize_suite("stage_b", [x[0] for x in stage_b_specs]),
        "stage_c_summary": summarize_suite("stage_c", [x[0] for x in stage_c_specs]),
        "stage_c_complementarity_unique_tp": comp,
        "per_seed": per_seed,
    }
    Path("logs/phase19f").mkdir(parents=True, exist_ok=True)
    with open("logs/phase19f/stage_bc_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    r = run_stage_bc()
    print(f"=== Phase 19F Stage B & C Complete (n={r['n_seeds']}, {r['wall_time_s']}s) ===")
    print("--- STAGE B (Observability) ---")
    for m, v in r["stage_b_summary"].items():
        print(f"  {m:30s}: F1={v['f1']:.4f} P={v['precision']:.3f} R={v['recall']:.3f} FPR={v['fpr']:.3f} Brier={v['brier']:.3f} ZeroContact_INS={v['insufficient_correct_rate']}")
    print("--- STAGE C (2x2 Constraint vs Dynamics Separation) ---")
    for m, v in r["stage_c_summary"].items():
        print(f"  {m:30s}: F1={v['f1']:.4f} P={v['precision']:.3f} R={v['recall']:.3f} FPR={v['fpr']:.3f} Brier={v['brier']:.3f} ECE={v['ece_5bin']:.3f} Lat={v['mean_latency_pos']:.1f}")
    print("Complementarity (unique TPs of row over col):", r["stage_c_complementarity_unique_tp"])
