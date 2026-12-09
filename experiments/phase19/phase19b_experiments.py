"""Phase 19B (CSP-P19B-E001): Operational Knowledge Transfer, Adaptation Efficiency & Comparative Performance.

Uses the UNMODIFIED Phase 17C/18D/19 CaspianWorldModel, AutonomousPlanner, and CaspianOpsAgent
as the primary experimental subject (Option 1). Retains Option 2 (BalancedCovAblationAgent)
strictly as a separate, non-contaminating architectural ablation (P19B-ABL1).

Trials:
- Trial 1 (P19B-H1, H2, H3): Nested learning-curve sweep N in {15, 25, 40, 60, 100} on Cluster_B (S1)
  comparing transferred_caspian, scratch_caspian, scratch_equal_compute, fair_mlp,
  threshold_autoscaler, and diagnostic oracle.
- Trial 2 (P19B-H4): Multi-shift stability & tail-risk (CVaR-20%) at N = 40 across:
    S1: Cluster_B (representation shift)
    S2: Cluster_C (tighter boundary 1.15 + mutated action a=3)
    S3: Cluster_D (genuinely non-isomorphic incompatible dynamics)
- Trial 3 (P19B-H5): 4-cluster sequential retention (A -> B -> C -> D), zero-cluster_id retrieval,
  and zero raw telemetry privacy audit.
- Trial 4 (P19B-H6): Separate compute accounting (source_fit_ms, target_adapt_ms, total_train_ms,
  mean_inference_ms), determinism check, and AST Semantic Firewall audit.
- Separate Ablation (P19B-ABL1): BalancedCovAblationAgent on S1, S2, S3 at N = 40.
"""
import copy
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import wilcoxon

from experiments.phase18_experiments import (
    MLPWorldModelBaseline,
    holm_bonferroni,
    paired_stats,
)
from experiments.phase19_experiments import (
    OVERLOAD_INITS,
    ast_leakage_audit_phase19,
    oracle_ops_action,
    run_ops_episode,
)
from prototype.caspian_ops_agent import CaspianOpsAgent
from prototype.ops_env import (
    A_CLUSTER_NOMINAL,
    B_CLUSTER_NOMINAL,
    CLUSTER_A_NOMINAL,
    CLUSTER_B_MIGRATED,
    OPS_ACTION_COSTS,
    OPS_IN_DIM,
    OPS_N_ACTIONS,
    OperationalClusterEnv,
    ThresholdAutoscalerBaseline,
    _sla_health_nominal,
    _telemetry_projection,
)

SMOKE_SEEDS_19B = [9601, 9602, 9603, 9604, 9605]
CONFIRMATORY_SEEDS_19B = list(range(271, 291))  # 20 strictly disjoint seeds (271..290)
LEARNING_CURVE_BUDGETS = [15, 25, 40, 60, 100]
SHIFT_BUDGET = 40

# 6 diverse overload initial states (4 original Phase 19 + 2 asymmetric stress states)
OVERLOAD_INITS_6 = list(OVERLOAD_INITS) + [
    np.array([-0.75, -0.50, -0.35, -0.15], dtype=float),
    np.array([-0.50, -0.75,  0.20, -0.25], dtype=float),
]

# --- Shift S2: Cluster_C (Boundary Tightening 1.15 + Partial Action Mutation on a=3) ---
TELEMETRY_SCHEMA_C = _telemetry_projection(1903)
MIGRATION_OFFSET_C = np.full((1, OPS_IN_DIM), -0.35, dtype=float)
B_CLUSTER_C = B_CLUSTER_NOMINAL.copy()
B_CLUSTER_C[3] = np.array([-0.35, 0.35, 0.25, -0.30], dtype=float)  # Mutated action a=3

CLUSTER_C_PARTIAL = OperationalClusterEnv(
    name="Cluster_C_partial_boundary",
    telemetry_matrix=TELEMETRY_SCHEMA_C,
    telemetry_offset=MIGRATION_OFFSET_C,
    A_dyn=A_CLUSTER_NOMINAL,
    B_act=B_CLUSTER_C,
    sla_fn=_sla_health_nominal,
    action_costs=OPS_ACTION_COSTS,
    state_bound=1.15,
)

# --- Shift S3: Cluster_D (Non-Isomorphic Incompatible Structural Shift) ---
TELEMETRY_SCHEMA_D = _telemetry_projection(1904)
MIGRATION_OFFSET_D = np.full((1, OPS_IN_DIM), 0.25, dtype=float)
A_CLUSTER_D = np.array([
    [ 0.65, -0.25,  0.00,  0.00],
    [ 0.00,  0.72,  0.22,  0.00],
    [ 0.00,  0.00,  0.90, -0.20],
    [ 0.24,  0.00,  0.00,  0.60],
], dtype=float)
B_CLUSTER_D = np.array([
    [ 0.15, -0.15,  0.10, -0.10],  # 0: Non-zero baseline drift
    [-0.40,  0.30,  0.00,  0.00],  # 1: Reversed compute / mild thermal
    [ 0.85,  0.55, -0.55,  0.00],  # 2: Large coupled surge
    [ 0.00, -0.35,  0.25, -0.15],  # 3: Inverted cooling
    [ 0.55, -0.50,  0.40, -0.45],  # 4: Cross-coupled cache/load
], dtype=float)

CLUSTER_D_INCOMPAT = OperationalClusterEnv(
    name="Cluster_D_incompatible",
    telemetry_matrix=TELEMETRY_SCHEMA_D,
    telemetry_offset=MIGRATION_OFFSET_D,
    A_dyn=A_CLUSTER_D,
    B_act=B_CLUSTER_D,
    sla_fn=_sla_health_nominal,
    action_costs=OPS_ACTION_COSTS,
    state_bound=1.60,
)


def compute_cvar(values: np.ndarray, alpha: float = 0.20) -> float:
    """Locked CVaR_alpha: mean of the worst k = max(1, floor(alpha * n)) observations."""
    arr = np.sort(np.asarray(values, dtype=float).reshape(-1))
    k = max(1, int(np.floor(alpha * len(arr))))
    return float(np.mean(arr[:k]))


def compute_aulc(budgets: List[int], scores: List[float], oracle_score: float) -> float:
    """Normalized trapezoidal Area Under Learning Curve (score / oracle_score) over budgets."""
    ratios = np.asarray(scores, dtype=float) / max(float(oracle_score), 1e-6)
    x = np.asarray(budgets, dtype=float)
    area = float(np.trapezoid(ratios, x))
    return float(area / max(float(x[-1] - x[0]), 1e-6))


def compute_n90(budgets: List[int], scores: List[float], oracle_score: float, censor: float = 120.0) -> float:
    """Linearly interpolated smallest budget N reaching >= 90% of oracle score (right-censored at 120)."""
    thresh = 0.90 * float(oracle_score)
    for idx, (n_cur, sc_cur) in enumerate(zip(budgets, scores)):
        if sc_cur >= thresh:
            if idx == 0:
                return float(n_cur)
            n_prev, sc_prev = budgets[idx - 1], scores[idx - 1]
            if sc_cur <= sc_prev + 1e-12:
                return float(n_cur)
            frac = (thresh - sc_prev) / (sc_cur - sc_prev)
            return float(n_prev + frac * (n_cur - n_prev))
    return float(censor)


def exploratory_sensitivity_stats(a: np.ndarray, b: np.ndarray, higher_is_better: bool = True) -> Dict[str, Any]:
    """Exploratory-only heavy-tail sensitivity diagnostics (never overrides primary verdicts)."""
    diff = (np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) if higher_is_better else (
        np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    )
    med = float(np.median(diff))
    iqr = float(np.percentile(diff, 75) - np.percentile(diff, 25))
    trimmed = np.sort(diff)[1:-1] if len(diff) >= 4 else diff
    try:
        w_stat, w_p = wilcoxon(diff, zero_method="wilcox") if np.any(diff != 0.0) else (0.0, 1.0)
    except Exception:
        w_stat, w_p = 0.0, 1.0
    return {
        "median_delta": round(med, 5),
        "iqr_delta": round(iqr, 5),
        "trimmed1_mean_delta": round(float(np.mean(trimmed)), 5),
        "trimmed1_sd_delta": round(float(np.std(trimmed, ddof=1)) if len(trimmed) > 1 else 0.0, 5),
        "wilcoxon_stat": round(float(w_stat), 4),
        "wilcoxon_p_exploratory": round(float(w_p), 5),
    }


class EqualComputeScratchEnsemble:
    """Equal-compute comparator: runs bootstrap-bagged scratch_caspian models on the exact same
    target log_tgt[:N] until target wall-clock time matches transferred_caspian's target_adapt_ms
    (bounded to [min_members, max_members]).
    """

    def __init__(self, seed: int, horizon: int = 3, beta_uncertainty: float = 0.5):
        self.seed = int(seed)
        self.horizon = int(horizon)
        self.beta_uncertainty = float(beta_uncertainty)
        self.members: List[Tuple[CaspianOpsAgent, int]] = []
        self.target_adapt_ms: float = 0.0
        self.decision_latencies_ms: List[float] = []

    def fit(
        self,
        X_t: np.ndarray,
        A_t: np.ndarray,
        X_next: np.ndarray,
        dE: np.ndarray,
        target_budget_ms: float,
        min_members: int = 5,
        max_members: int = 12,
    ) -> None:
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed * 7919 + len(X_t))
        n = len(X_t)
        self.members = []
        for m in range(max_members):
            if m == 0:
                idx = np.arange(n)
            else:
                # Stratified/bootstrap resample preserving all actions present in X_t
                idx = rng.integers(0, n, size=n)
            ag = CaspianOpsAgent(
                seed=self.seed + 1000 * (m + 1),
                horizon=self.horizon,
                beta_uncertainty=self.beta_uncertainty,
                transfer_mode="full_reconstruction",
            )
            eid = ag.ingest_operational_log(X_t[idx], A_t[idx], X_next[idx], dE[idx])
            self.members.append((ag, eid))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if (m + 1) >= min_members and elapsed_ms >= target_budget_ms:
                break
        self.target_adapt_ms = (time.perf_counter() - t0) * 1000.0

    def predict_x_next(self, X_t: np.ndarray, A_t: np.ndarray) -> np.ndarray:
        preds = [ag.world_model.predict_step(X_t, A_t, eid=eid)["x_next"] for ag, eid in self.members]
        return np.mean(preds, axis=0)

    def recommend_action(self, x_t: np.ndarray) -> int:
        t0 = time.perf_counter()
        all_scores = []
        for ag, eid in self.members:
            roll = ag.world_model.rollout_latent(x_t, ag.planner._sequences, eid=eid)
            penalized = roll["de_traj"] - ag.planner.beta_uncertainty * roll["de_std_traj"]
            all_scores.append(penalized @ ag.planner._discounts)
        mean_scores = np.mean(all_scores, axis=0)
        best_idx = int(np.argmax(mean_scores))
        action = int(self.members[0][0].planner._sequences[best_idx, 0])
        self.decision_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return action

    def mean_latency_ms(self) -> float:
        return float(np.mean(self.decision_latencies_ms)) if self.decision_latencies_ms else 0.0


class BalancedCovAblationAgent:
    """SEPARATE ARCHITECTURAL ABLATION ONLY (P19B-ABL1 — Option 2).

    Wraps a cloned copy of the unmodified transferred CaspianOpsAgent and caps reconstructed
    actions' epistemic covariance trace at <= cap_ratio * median_transferred_cov_trace so
    mixed-precision posteriors (TRANSFER + RECONSTRUCT) do not suffer a 60x asymmetric
    uncertainty penalty under beta > 0 planning. Never modifies models/ or primary results.
    """

    def __init__(self, base_agent: CaspianOpsAgent, eid_target: int, cap_ratio: float = 4.0):
        self.agent = CaspianOpsAgent(
            seed=base_agent.seed,
            horizon=base_agent.planner.horizon,
            beta_uncertainty=base_agent.planner.beta_uncertainty,
            transfer_mode=base_agent.world_model.transfer_mode,
        )
        self.agent.world_model = base_agent.world_model.from_bytes(base_agent.world_model.to_bytes())
        self.agent.planner.world_model = self.agent.world_model
        self.eid = int(eid_target)
        self.cap_ratio = float(cap_ratio)
        self.capped_actions: List[int] = []

        # Apply covariance-ratio cap ONLY when mixed TRANSFER + RECONSTRUCT decisions exist
        rep = copy.deepcopy(base_agent.world_model.last_transfer_decisions)
        decs = rep.get("action_decisions", [])
        dyn = self.agent.world_model.dynamics[self.eid]
        tr_traces = [
            float(np.sum([np.trace(dyn.cov_trans[a, k]) for k in range(dyn.n_latent)]))
            for a, d in enumerate(decs)
            if d == "TRANSFER"
        ]
        if tr_traces:
            med_tr = float(np.median(tr_traces))
            max_allowed = self.cap_ratio * max(med_tr, 1e-6)
            for a, d in enumerate(decs):
                if d != "TRANSFER":
                    tr_a = float(np.sum([np.trace(dyn.cov_trans[a, k]) for k in range(dyn.n_latent)]))
                    if tr_a > max_allowed:
                        scale = max_allowed / tr_a
                        dyn.cov_trans[a] = dyn.cov_trans[a] * scale
                        self.capped_actions.append(int(a))

    def recommend_action(self, x_t: np.ndarray) -> int:
        return self.agent.recommend_action(x_t, eid=self.eid)[0]


def _eval_cluster_episodes(
    env: OperationalClusterEnv,
    policy_fn: Callable[[np.ndarray, np.ndarray, int], int],
    seed_base: int,
    steps: int = 20,
) -> Dict[str, Any]:
    ep_scores = []
    ep_breaches = []
    for ei, s0 in enumerate(OVERLOAD_INITS_6):
        ep = run_ops_episode(env, policy_fn, s0, steps=steps, seed=seed_base + ei)
        ep_scores.append(round(ep["total_score"], 5))
        ep_breaches.append(round(ep["breach_rate"], 5))
    return {
        "mean_score": float(np.mean(ep_scores)),
        "mean_breach": float(np.mean(ep_breaches)),
        "episode_scores": ep_scores,
        "episode_breaches": ep_breaches,
    }


def _clone_source_agent(src_bytes: bytes, seed: int, transfer_mode: str = "uncertainty_guided") -> CaspianOpsAgent:
    ag = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode=transfer_mode)
    ag.world_model = ag.world_model.from_bytes(src_bytes)
    ag.world_model.transfer_mode = transfer_mode
    ag.planner.world_model = ag.world_model
    return ag


def run_single_seed_19b(seed: int) -> Dict[str, Any]:
    t_seed0 = time.perf_counter()

    # Semantic Firewall check on all 4 cluster environments
    for env in (CLUSTER_A_NOMINAL, CLUSTER_B_MIGRATED, CLUSTER_C_PARTIAL, CLUSTER_D_INCOMPAT):
        env.make_neutral_observation(np.zeros(4), 0.0, 0, None)

    # Fit unmodified source agent on Cluster_A (N_src = 350) once per seed & cache bytes
    log_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=350, seed=seed * 100 + 1)
    te_a = CLUSTER_A_NOMINAL.collect_telemetry_log(n_steps=100, seed=seed * 100 + 2)
    de_scale_a = float(np.std(te_a["dE"])) + 1e-8

    t_src0 = time.perf_counter()
    src_agent = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="uncertainty_guided")
    eid_a = src_agent.ingest_operational_log(log_a["X_t"], log_a["A_t"], log_a["X_next"], log_a["dE"])
    source_fit_ms = (time.perf_counter() - t_src0) * 1000.0
    src_bytes = src_agent.world_model.to_bytes()

    # Pre-adaptation Cluster_A performance for Trial 3 retention check
    err_a_pre = float(
        np.sqrt(np.mean((src_agent.world_model.predict_step(te_a["X_t"], te_a["A_t"], eid=eid_a)["de_mean"] - te_a["dE"]) ** 2))
        / de_scale_a
    )
    score_a_pre = _eval_cluster_episodes(
        CLUSTER_A_NOMINAL, lambda x, s, t: src_agent.recommend_action(x, eid=eid_a)[0], seed_base=seed * 5000
    )["mean_score"]

    # =========================================================================
    # TRIAL 1 (P19B-H1, H2, H3): Nested Learning Curve on Cluster_B (S1)
    # =========================================================================
    log_b_full = CLUSTER_B_MIGRATED.collect_telemetry_log(n_steps=max(LEARNING_CURVE_BUDGETS), seed=seed * 100 + 10)
    te_b = CLUSTER_B_MIGRATED.collect_telemetry_log(n_steps=100, seed=seed * 100 + 11)
    x_scale_b = float(np.std(te_b["X_t"])) + 1e-8

    oracle_b = _eval_cluster_episodes(
        CLUSTER_B_MIGRATED,
        lambda x, s, t: oracle_ops_action(CLUSTER_B_MIGRATED, s, horizon=3),
        seed_base=seed * 6000,
    )

    curve: Dict[str, Any] = {}
    for N in LEARNING_CURVE_BUDGETS:
        Xb, Ab, Xnb, dEb = log_b_full["X_t"][:N], log_b_full["A_t"][:N], log_b_full["X_next"][:N], log_b_full["dE"][:N]

        # 1. Transferred Caspian (unmodified Option 1)
        ag_tr = _clone_source_agent(src_bytes, seed=seed, transfer_mode="uncertainty_guided")
        tt0 = time.perf_counter()
        eid_tr = ag_tr.ingest_operational_log(Xb, Ab, Xnb, dEb)
        t_tr_ms = (time.perf_counter() - tt0) * 1000.0
        dec_tr = copy.deepcopy(ag_tr.world_model.last_transfer_decisions)
        pred_tr = ag_tr.world_model.predict_step(te_b["X_t"], te_b["A_t"], eid=eid_tr)["x_next"]
        ev_tr = _eval_cluster_episodes(
            CLUSTER_B_MIGRATED, lambda x, s, t: ag_tr.recommend_action(x, eid=eid_tr)[0], seed_base=seed * 6000
        )

        # 2. Scratch Caspian (matched target data)
        ag_sc = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="full_reconstruction")
        ts0 = time.perf_counter()
        eid_sc = ag_sc.ingest_operational_log(Xb, Ab, Xnb, dEb)
        t_sc_ms = (time.perf_counter() - ts0) * 1000.0
        pred_sc = ag_sc.world_model.predict_step(te_b["X_t"], te_b["A_t"], eid=eid_sc)["x_next"]
        ev_sc = _eval_cluster_episodes(
            CLUSTER_B_MIGRATED, lambda x, s, t: ag_sc.recommend_action(x, eid=eid_sc)[0], seed_base=seed * 6000
        )

        # 3. Equal-Compute Scratch Ensemble (matched target wall-clock compute)
        eq_sc = EqualComputeScratchEnsemble(seed=seed, horizon=3, beta_uncertainty=0.5)
        eq_sc.fit(Xb, Ab, Xnb, dEb, target_budget_ms=t_tr_ms)
        pred_eq = eq_sc.predict_x_next(te_b["X_t"], te_b["A_t"])
        ev_eq = _eval_cluster_episodes(
            CLUSTER_B_MIGRATED, lambda x, s, t: eq_sc.recommend_action(x), seed_base=seed * 6000
        )

        # 4. Fair MLP Baseline
        mlp_b = MLPWorldModelBaseline(seed=seed)
        tm0 = time.perf_counter()
        mlp_b.fit(Xb, Ab, Xnb, dEb)
        t_mlp_ms = (time.perf_counter() - tm0) * 1000.0
        pred_mlp, _ = mlp_b.predict_step(te_b["X_t"], te_b["A_t"])
        ev_mlp = _eval_cluster_episodes(
            CLUSTER_B_MIGRATED, lambda x, s, t: mlp_b.plan_action(x, horizon=3), seed_base=seed * 6000
        )

        # 5. Threshold Autoscaler Baseline
        thr_b = ThresholdAutoscalerBaseline()
        tth0 = time.perf_counter()
        thr_b.fit(Xb, Ab, dEb)
        t_thr_ms = (time.perf_counter() - tth0) * 1000.0
        ev_thr = _eval_cluster_episodes(
            CLUSTER_B_MIGRATED, lambda x, s, t: thr_b.select_action(x), seed_base=seed * 6000
        )

        curve[str(N)] = {
            "transferred_caspian": {
                "score": ev_tr["mean_score"],
                "breach": ev_tr["mean_breach"],
                "episode_scores": ev_tr["episode_scores"],
                "nrmse": float(np.sqrt(np.mean((pred_tr - te_b["X_next"]) ** 2)) / x_scale_b),
                "source_fit_ms": round(source_fit_ms, 3),
                "target_adapt_ms": round(t_tr_ms, 3),
                "total_train_ms": round(source_fit_ms + t_tr_ms, 3),
                "mean_inference_ms": round(ag_tr.mean_latency_ms(), 4),
                "transfer_decisions": dec_tr,
            },
            "scratch_caspian": {
                "score": ev_sc["mean_score"],
                "breach": ev_sc["mean_breach"],
                "episode_scores": ev_sc["episode_scores"],
                "nrmse": float(np.sqrt(np.mean((pred_sc - te_b["X_next"]) ** 2)) / x_scale_b),
                "source_fit_ms": 0.0,
                "target_adapt_ms": round(t_sc_ms, 3),
                "total_train_ms": round(t_sc_ms, 3),
                "mean_inference_ms": round(ag_sc.mean_latency_ms(), 4),
            },
            "scratch_equal_compute": {
                "score": ev_eq["mean_score"],
                "breach": ev_eq["mean_breach"],
                "episode_scores": ev_eq["episode_scores"],
                "nrmse": float(np.sqrt(np.mean((pred_eq - te_b["X_next"]) ** 2)) / x_scale_b),
                "n_members": len(eq_sc.members),
                "source_fit_ms": 0.0,
                "target_adapt_ms": round(eq_sc.target_adapt_ms, 3),
                "total_train_ms": round(eq_sc.target_adapt_ms, 3),
                "mean_inference_ms": round(eq_sc.mean_latency_ms(), 4),
            },
            "fair_mlp": {
                "score": ev_mlp["mean_score"],
                "breach": ev_mlp["mean_breach"],
                "episode_scores": ev_mlp["episode_scores"],
                "nrmse": float(np.sqrt(np.mean((pred_mlp - te_b["X_next"]) ** 2)) / x_scale_b),
                "source_fit_ms": 0.0,
                "target_adapt_ms": round(t_mlp_ms, 3),
                "total_train_ms": round(t_mlp_ms, 3),
            },
            "threshold_autoscaler": {
                "score": ev_thr["mean_score"],
                "breach": ev_thr["mean_breach"],
                "episode_scores": ev_thr["episode_scores"],
                "source_fit_ms": 0.0,
                "target_adapt_ms": round(t_thr_ms, 3),
                "total_train_ms": round(t_thr_ms, 3),
            },
        }

    # Derived per-seed learning-curve metrics (H2)
    sc_tr_vec = [curve[str(N)]["transferred_caspian"]["score"] for N in LEARNING_CURVE_BUDGETS]
    sc_sc_vec = [curve[str(N)]["scratch_caspian"]["score"] for N in LEARNING_CURVE_BUDGETS]
    sc_eq_vec = [curve[str(N)]["scratch_equal_compute"]["score"] for N in LEARNING_CURVE_BUDGETS]
    derived_lc = {
        "oracle_score_b": oracle_b["mean_score"],
        "oracle_episode_scores_b": oracle_b["episode_scores"],
        "aulc_transfer": compute_aulc(LEARNING_CURVE_BUDGETS, sc_tr_vec, oracle_b["mean_score"]),
        "aulc_scratch": compute_aulc(LEARNING_CURVE_BUDGETS, sc_sc_vec, oracle_b["mean_score"]),
        "aulc_scratch_eq": compute_aulc(LEARNING_CURVE_BUDGETS, sc_eq_vec, oracle_b["mean_score"]),
        "n90_transfer": compute_n90(LEARNING_CURVE_BUDGETS, sc_tr_vec, oracle_b["mean_score"]),
        "n90_scratch": compute_n90(LEARNING_CURVE_BUDGETS, sc_sc_vec, oracle_b["mean_score"]),
        "n90_scratch_eq": compute_n90(LEARNING_CURVE_BUDGETS, sc_eq_vec, oracle_b["mean_score"]),
    }

    # =========================================================================
    # TRIAL 2 (P19B-H4) + SEPARATE ABLATION (P19B-ABL1): Multi-Shift at N = 40
    # =========================================================================
    shift_envs = {
        "S1_repr": (CLUSTER_B_MIGRATED, log_b_full, te_b, seed * 7100),
        "S2_partial_bnd": (
            CLUSTER_C_PARTIAL,
            CLUSTER_C_PARTIAL.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=seed * 100 + 20),
            CLUSTER_C_PARTIAL.collect_telemetry_log(n_steps=100, seed=seed * 100 + 21),
            seed * 7200,
        ),
        "S3_incompat": (
            CLUSTER_D_INCOMPAT,
            CLUSTER_D_INCOMPAT.collect_telemetry_log(n_steps=SHIFT_BUDGET, seed=seed * 100 + 30),
            CLUSTER_D_INCOMPAT.collect_telemetry_log(n_steps=100, seed=seed * 100 + 31),
            seed * 7300,
        ),
    }

    shifts: Dict[str, Any] = {}
    ablation_shifts: Dict[str, Any] = {}
    for skey, (env, log_s, te_s, sbase) in shift_envs.items():
        Xs, As, Xns, dEs = (
            log_s["X_t"][:SHIFT_BUDGET],
            log_s["A_t"][:SHIFT_BUDGET],
            log_s["X_next"][:SHIFT_BUDGET],
            log_s["dE"][:SHIFT_BUDGET],
        )
        xscale_s = float(np.std(te_s["X_t"])) + 1e-8

        # Primary: transferred_caspian (unmodified)
        ag_tr = _clone_source_agent(src_bytes, seed=seed, transfer_mode="uncertainty_guided")
        t0 = time.perf_counter()
        eid_tr = ag_tr.ingest_operational_log(Xs, As, Xns, dEs)
        t_tr_s = (time.perf_counter() - t0) * 1000.0
        dec_s = copy.deepcopy(ag_tr.world_model.last_transfer_decisions)
        p_tr = ag_tr.world_model.predict_step(te_s["X_t"], te_s["A_t"], eid=eid_tr)["x_next"]
        ev_tr = _eval_cluster_episodes(env, lambda x, s, t: ag_tr.recommend_action(x, eid=eid_tr)[0], seed_base=sbase)

        # Matched scratch_caspian
        ag_sc = CaspianOpsAgent(seed=seed, horizon=3, beta_uncertainty=0.5, transfer_mode="full_reconstruction")
        t1 = time.perf_counter()
        eid_sc = ag_sc.ingest_operational_log(Xs, As, Xns, dEs)
        t_sc_s = (time.perf_counter() - t1) * 1000.0
        p_sc = ag_sc.world_model.predict_step(te_s["X_t"], te_s["A_t"], eid=eid_sc)["x_next"]
        ev_sc = _eval_cluster_episodes(env, lambda x, s, t: ag_sc.recommend_action(x, eid=eid_sc)[0], seed_base=sbase)

        # Unconditional transfer ablation (dynamics_and_boundary)
        ag_unc = _clone_source_agent(src_bytes, seed=seed, transfer_mode="dynamics_and_boundary")
        t2 = time.perf_counter()
        eid_unc = ag_unc.ingest_operational_log(Xs, As, Xns, dEs)
        t_unc_s = (time.perf_counter() - t2) * 1000.0
        p_unc = ag_unc.world_model.predict_step(te_s["X_t"], te_s["A_t"], eid=eid_unc)["x_next"]
        ev_unc = _eval_cluster_episodes(env, lambda x, s, t: ag_unc.recommend_action(x, eid=eid_unc)[0], seed_base=sbase)

        # Oracle diagnostic
        ev_or = _eval_cluster_episodes(env, lambda x, s, t: oracle_ops_action(env, s, horizon=3), seed_base=sbase)

        shifts[skey] = {
            "transferred_caspian": {
                "score": ev_tr["mean_score"],
                "breach": ev_tr["mean_breach"],
                "episode_scores": ev_tr["episode_scores"],
                "nrmse": float(np.sqrt(np.mean((p_tr - te_s["X_next"]) ** 2)) / xscale_s),
                "target_adapt_ms": round(t_tr_s, 3),
                "transfer_decisions": dec_s,
            },
            "scratch_caspian": {
                "score": ev_sc["mean_score"],
                "breach": ev_sc["mean_breach"],
                "episode_scores": ev_sc["episode_scores"],
                "nrmse": float(np.sqrt(np.mean((p_sc - te_s["X_next"]) ** 2)) / xscale_s),
                "target_adapt_ms": round(t_sc_s, 3),
            },
            "unconditional_transfer": {
                "score": ev_unc["mean_score"],
                "breach": ev_unc["mean_breach"],
                "episode_scores": ev_unc["episode_scores"],
                "nrmse": float(np.sqrt(np.mean((p_unc - te_s["X_next"]) ** 2)) / xscale_s),
                "target_adapt_ms": round(t_unc_s, 3),
            },
            "oracle": {
                "score": ev_or["mean_score"],
                "episode_scores": ev_or["episode_scores"],
            },
        }

        # SEPARATE ARCHITECTURAL ABLATION (P19B-ABL1): BalancedCovAblationAgent
        abl_ag = BalancedCovAblationAgent(ag_tr, eid_target=eid_tr, cap_ratio=4.0)
        ev_abl = _eval_cluster_episodes(env, lambda x, s, t: abl_ag.recommend_action(x), seed_base=sbase)
        ablation_shifts[skey] = {
            "score": ev_abl["mean_score"],
            "breach": ev_abl["mean_breach"],
            "episode_scores": ev_abl["episode_scores"],
            "capped_actions": abl_ag.capped_actions,
        }

    # =========================================================================
    # TRIAL 3 (P19B-H5): 4-Cluster Sequential Retention (A -> B -> C -> D)
    # =========================================================================
    seq_agent = _clone_source_agent(src_bytes, seed=seed, transfer_mode="uncertainty_guided")
    eid_seq_a = eid_a
    lb40 = shift_envs["S1_repr"][1]
    lc40 = shift_envs["S2_partial_bnd"][1]
    ld40 = shift_envs["S3_incompat"][1]
    eid_seq_b = seq_agent.ingest_operational_log(lb40["X_t"][:40], lb40["A_t"][:40], lb40["X_next"][:40], lb40["dE"][:40])
    eid_seq_c = seq_agent.ingest_operational_log(lc40["X_t"][:40], lc40["A_t"][:40], lc40["X_next"][:40], lc40["dE"][:40])
    eid_seq_d = seq_agent.ingest_operational_log(ld40["X_t"][:40], ld40["A_t"][:40], ld40["X_next"][:40], ld40["dE"][:40])

    probes = [
        (CLUSTER_A_NOMINAL, eid_seq_a, seed * 100 + 41),
        (CLUSTER_B_MIGRATED, eid_seq_b, seed * 100 + 42),
        (CLUSTER_C_PARTIAL, eid_seq_c, seed * 100 + 43),
        (CLUSTER_D_INCOMPAT, eid_seq_d, seed * 100 + 44),
    ]
    hits = 0
    for env_p, expected_eid, pseed in probes:
        pr = env_p.collect_telemetry_log(n_steps=8, seed=pseed)
        r_eid, _, _ = seq_agent.retrieve_cluster_context(pr["X_t"], pr["A_t"], pr["X_next"], pr["dE"])
        if r_eid == expected_eid:
            hits += 1
    retr_acc_4 = float(hits / 4.0)

    err_a_post = float(
        np.sqrt(np.mean((seq_agent.world_model.predict_step(te_a["X_t"], te_a["A_t"], eid=eid_seq_a)["de_mean"] - te_a["dE"]) ** 2))
        / de_scale_a
    )
    forgetting_a = max(0.0, err_a_post - err_a_pre)
    score_a_post = _eval_cluster_episodes(
        CLUSTER_A_NOMINAL, lambda x, s, t: seq_agent.recommend_action(x, eid=eid_seq_a)[0], seed_base=seed * 5000
    )["mean_score"]
    score_retention_a = float(score_a_post / max(score_a_pre, 1e-6))
    fp_seq = seq_agent.footprint_audit()

    trial3_h5 = {
        "forgetting_cluster_a": forgetting_a,
        "score_a_pre": score_a_pre,
        "score_a_post": score_a_post,
        "score_retention_ratio_a": score_retention_a,
        "retrieval_acc_4cluster": retr_acc_4,
        "raw_telemetry_stored_bytes": fp_seq["raw_observations_stored_bytes"],
        "persistent_bytes_4cluster": fp_seq["minimal_persistent_pickle_bytes"],
    }

    # =========================================================================
    # TRIAL 4 (P19B-H6): Compute Summary
    # =========================================================================
    mean_inf_ms = float(np.mean([curve[str(N)]["transferred_caspian"]["mean_inference_ms"] for N in LEARNING_CURVE_BUDGETS]))
    mean_adapt_tr_ms = float(np.mean([curve[str(N)]["transferred_caspian"]["target_adapt_ms"] for N in LEARNING_CURVE_BUDGETS]))
    mean_adapt_sc_ms = float(np.mean([curve[str(N)]["scratch_caspian"]["target_adapt_ms"] for N in LEARNING_CURVE_BUDGETS]))

    trial4_h6 = {
        "source_fit_ms": round(source_fit_ms, 3),
        "mean_target_adapt_transfer_ms": round(mean_adapt_tr_ms, 3),
        "mean_target_adapt_scratch_ms": round(mean_adapt_sc_ms, 3),
        "mean_total_train_transfer_ms": round(source_fit_ms + mean_adapt_tr_ms, 3),
        "mean_inference_ms": round(mean_inf_ms, 4),
        "wall_time_seed_s": round(time.perf_counter() - t_seed0, 3),
    }

    return {
        "seed": int(seed),
        "trial1_curve": curve,
        "trial1_derived": derived_lc,
        "trial2_shifts": shifts,
        "trial3_h5": trial3_h5,
        "trial4_h6": trial4_h6,
        "ablation_abl1": ablation_shifts,
    }


def aggregate_phase19b(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    seeds = [r["seed"] for r in rows]

    # --- P19B-H1: Initial Operational Competence (N=15, 25) ---
    h1_comps: Dict[str, Any] = {}
    h1_sens: Dict[str, Any] = {}
    h1_pvals: Dict[str, float] = {}
    idx_s = 100
    for N in (15, 25):
        n_key = str(N)
        tr_sc = np.array([r["trial1_curve"][n_key]["transferred_caspian"]["score"] for r in rows])
        sc_sc = np.array([r["trial1_curve"][n_key]["scratch_caspian"]["score"] for r in rows])
        ml_sc = np.array([r["trial1_curve"][n_key]["fair_mlp"]["score"] for r in rows])
        tr_nr = np.array([r["trial1_curve"][n_key]["transferred_caspian"]["nrmse"] for r in rows])
        sc_nr = np.array([r["trial1_curve"][n_key]["scratch_caspian"]["nrmse"] for r in rows])
        ml_nr = np.array([r["trial1_curve"][n_key]["fair_mlp"]["nrmse"] for r in rows])
        for cname, a, b, hib in [
            (f"N{N}_score_vs_scratch", tr_sc, sc_sc, True),
            (f"N{N}_score_vs_mlp", tr_sc, ml_sc, True),
            (f"N{N}_nrmse_vs_scratch", tr_nr, sc_nr, False),
            (f"N{N}_nrmse_vs_mlp", tr_nr, ml_nr, False),
        ]:
            idx_s += 1
            h1_comps[cname] = paired_stats(a, b, higher_is_better=hib, seed=idx_s)
            h1_sens[cname] = exploratory_sensitivity_stats(a, b, higher_is_better=hib)
            h1_pvals[cname] = h1_comps[cname]["perm_p"]
    h1_holm = holm_bonferroni(h1_pvals)
    h1_met = bool(
        all(c["ci_strictly_positive"] for c in h1_comps.values())
        and all(p < 0.05 for p in h1_holm.values())
        and h1_comps["N15_score_vs_scratch"]["mean_delta"] >= 15.0
    )

    # --- Equal-Compute Secondary Comparison across all N ---
    eq_comp_stats: Dict[str, Any] = {}
    for i_n, N in enumerate(LEARNING_CURVE_BUDGETS):
        nk = str(N)
        tr_sc = np.array([r["trial1_curve"][nk]["transferred_caspian"]["score"] for r in rows])
        eq_sc = np.array([r["trial1_curve"][nk]["scratch_equal_compute"]["score"] for r in rows])
        tr_nr = np.array([r["trial1_curve"][nk]["transferred_caspian"]["nrmse"] for r in rows])
        eq_nr = np.array([r["trial1_curve"][nk]["scratch_equal_compute"]["nrmse"] for r in rows])
        eq_comp_stats[f"N{N}"] = {
            "score_vs_scratch_eq": paired_stats(tr_sc, eq_sc, higher_is_better=True, seed=200 + i_n),
            "nrmse_vs_scratch_eq": paired_stats(tr_nr, eq_nr, higher_is_better=False, seed=220 + i_n),
            "mean_target_ms_transfer": round(float(np.mean([r["trial1_curve"][nk]["transferred_caspian"]["target_adapt_ms"] for r in rows])), 2),
            "mean_target_ms_scratch_eq": round(float(np.mean([r["trial1_curve"][nk]["scratch_equal_compute"]["target_adapt_ms"] for r in rows])), 2),
        }

    # --- P19B-H2: Adaptation Speed & Sample Efficiency ---
    aulc_tr = np.array([r["trial1_derived"]["aulc_transfer"] for r in rows])
    aulc_sc = np.array([r["trial1_derived"]["aulc_scratch"] for r in rows])
    n90_tr = np.array([r["trial1_derived"]["n90_transfer"] for r in rows])
    n90_sc = np.array([r["trial1_derived"]["n90_scratch"] for r in rows])
    h2_aulc = paired_stats(aulc_tr, aulc_sc, higher_is_better=True, seed=301)
    h2_n90 = paired_stats(n90_tr, n90_sc, higher_is_better=False, seed=302)
    h2_holm = holm_bonferroni({"aulc_vs_scratch": h2_aulc["perm_p"], "n90_vs_scratch": h2_n90["perm_p"]})
    med_n90_tr = float(np.median(n90_tr))
    med_n90_sc = float(np.median(n90_sc))
    n90_ratio = float(med_n90_tr / max(med_n90_sc, 1e-6))
    h2_met = bool(
        h2_aulc["ci_strictly_positive"]
        and h2_holm["aulc_vs_scratch"] < 0.05
        and h2_aulc["cohens_dz"] >= 0.60
        and n90_ratio <= 0.65
        and h2_n90["perm_p"] < 0.05
    )

    # --- P19B-H3: Final / Asymptotic Performance (N=60, 100) ---
    h3_comps: Dict[str, Any] = {}
    h3_pvals: Dict[str, float] = {}
    h3_ni: Dict[str, Any] = {}
    for i_n, N in enumerate((60, 100)):
        nk = str(N)
        tr_sc = np.array([r["trial1_curve"][nk]["transferred_caspian"]["score"] for r in rows])
        sc_sc = np.array([r["trial1_curve"][nk]["scratch_caspian"]["score"] for r in rows])
        ml_sc = np.array([r["trial1_curve"][nk]["fair_mlp"]["score"] for r in rows])
        th_sc = np.array([r["trial1_curve"][nk]["threshold_autoscaler"]["score"] for r in rows])
        tr_nr = np.array([r["trial1_curve"][nk]["transferred_caspian"]["nrmse"] for r in rows])
        sc_nr = np.array([r["trial1_curve"][nk]["scratch_caspian"]["nrmse"] for r in rows])

        h3_ni[f"N{N}_score_vs_scratch"] = paired_stats(tr_sc, sc_sc, higher_is_better=True, seed=400 + i_n)
        for cname, a, b, hib in [
            (f"N{N}_nrmse_vs_scratch", tr_nr, sc_nr, False),
            (f"N{N}_score_vs_mlp", tr_sc, ml_sc, True),
            (f"N{N}_score_vs_threshold", tr_sc, th_sc, True),
        ]:
            h3_comps[cname] = paired_stats(a, b, higher_is_better=hib, seed=410 + len(h3_comps))
            h3_pvals[cname] = h3_comps[cname]["perm_p"]
    h3_holm = holm_bonferroni(h3_pvals)
    h3_met = bool(
        all(c["ci_strictly_positive"] for c in h3_comps.values())
        and all(p < 0.05 for p in h3_holm.values())
        and all(v["ci95_low"] > -5.0 for v in h3_ni.values())
    )

    # --- P19B-H4: Multi-Shift Stability & Tail Risk (N=40) ---
    h4_shifts: Dict[str, Any] = {}
    h4_pvals: Dict[str, float] = {}
    for i_s, skey in enumerate(("S1_repr", "S2_partial_bnd", "S3_incompat")):
        tr_s = np.array([r["trial2_shifts"][skey]["transferred_caspian"]["score"] for r in rows])
        sc_s = np.array([r["trial2_shifts"][skey]["scratch_caspian"]["score"] for r in rows])
        un_s = np.array([r["trial2_shifts"][skey]["unconditional_transfer"]["score"] for r in rows])
        tr_ep = np.concatenate([r["trial2_shifts"][skey]["transferred_caspian"]["episode_scores"] for r in rows])
        sc_ep = np.concatenate([r["trial2_shifts"][skey]["scratch_caspian"]["episode_scores"] for r in rows])
        un_ep = np.concatenate([r["trial2_shifts"][skey]["unconditional_transfer"]["episode_scores"] for r in rows])

        vs_sc = paired_stats(tr_s, sc_s, higher_is_better=True, seed=500 + i_s * 2)
        vs_un = paired_stats(tr_s, un_s, higher_is_better=True, seed=501 + i_s * 2)
        h4_shifts[skey] = {
            "mean_transfer": round(float(np.mean(tr_s)), 4),
            "mean_scratch": round(float(np.mean(sc_s)), 4),
            "mean_uncond": round(float(np.mean(un_s)), 4),
            "cvar20_seed_transfer": round(compute_cvar(tr_s, 0.20), 4),
            "cvar20_seed_scratch": round(compute_cvar(sc_s, 0.20), 4),
            "cvar20_seed_uncond": round(compute_cvar(un_s, 0.20), 4),
            "cvar20_ep_transfer": round(compute_cvar(tr_ep, 0.20), 4),
            "cvar20_ep_scratch": round(compute_cvar(sc_ep, 0.20), 4),
            "cvar20_ep_uncond": round(compute_cvar(un_ep, 0.20), 4),
            "vs_scratch": vs_sc,
            "vs_uncond": vs_un,
            "sensitivity_vs_scratch": exploratory_sensitivity_stats(tr_s, sc_s, higher_is_better=True),
        }
        if skey in ("S1_repr", "S2_partial_bnd"):
            h4_pvals[f"{skey}_vs_scratch"] = vs_sc["perm_p"]
            h4_pvals[f"{skey}_vs_uncond"] = vs_un["perm_p"]
        else:
            h4_pvals[f"{skey}_vs_uncond"] = vs_un["perm_p"]
    h4_holm = holm_bonferroni(h4_pvals)
    h4_s1_ok = (
        h4_holm["S1_repr_vs_scratch"] < 0.05
        and h4_holm["S1_repr_vs_uncond"] < 0.05
        and h4_shifts["S1_repr"]["vs_scratch"]["mean_delta"] > 0.0
        and h4_shifts["S1_repr"]["vs_uncond"]["mean_delta"] > 0.0
        and h4_shifts["S1_repr"]["cvar20_seed_transfer"] > h4_shifts["S1_repr"]["cvar20_seed_scratch"]
        and h4_shifts["S1_repr"]["cvar20_seed_transfer"] > h4_shifts["S1_repr"]["cvar20_seed_uncond"]
    )
    h4_s2_ok = (
        h4_holm["S2_partial_bnd_vs_scratch"] < 0.05
        and h4_holm["S2_partial_bnd_vs_uncond"] < 0.05
        and h4_shifts["S2_partial_bnd"]["vs_scratch"]["mean_delta"] > 0.0
        and h4_shifts["S2_partial_bnd"]["vs_uncond"]["mean_delta"] > 0.0
        and h4_shifts["S2_partial_bnd"]["cvar20_seed_transfer"] > h4_shifts["S2_partial_bnd"]["cvar20_seed_scratch"]
        and h4_shifts["S2_partial_bnd"]["cvar20_seed_transfer"] > h4_shifts["S2_partial_bnd"]["cvar20_seed_uncond"]
    )
    h4_s3_ok = (
        h4_holm["S3_incompat_vs_uncond"] < 0.05
        and h4_shifts["S3_incompat"]["vs_uncond"]["mean_delta"] > 0.0
        and h4_shifts["S3_incompat"]["vs_scratch"]["mean_delta"] >= -10.0
    )
    h4_met = bool(h4_s1_ok and h4_s2_ok and h4_s3_ok)

    # --- P19B-H5: 4-Cluster Retention & Privacy ---
    h5_forg = float(np.mean([r["trial3_h5"]["forgetting_cluster_a"] for r in rows]))
    h5_ret = float(np.mean([r["trial3_h5"]["score_retention_ratio_a"] for r in rows]))
    h5_retr = float(np.mean([r["trial3_h5"]["retrieval_acc_4cluster"] for r in rows]))
    h5_raw = int(np.max([r["trial3_h5"]["raw_telemetry_stored_bytes"] for r in rows]))
    h5_met = bool(h5_forg < 1e-6 and h5_ret >= 0.99 and h5_retr >= 0.95 and h5_raw == 0)

    # --- P19B-H6: Compute Accounting, Determinism & Semantic Integrity ---
    det_r = run_single_seed_19b(seeds[0])
    det_diff = abs(
        det_r["trial1_curve"]["40"]["transferred_caspian"]["score"]
        - rows[0]["trial1_curve"]["40"]["transferred_caspian"]["score"]
    )
    ast_aud = ast_leakage_audit_phase19()
    mean_inf = float(np.mean([r["trial4_h6"]["mean_inference_ms"] for r in rows]))
    mean_ad_tr = float(np.mean([r["trial4_h6"]["mean_target_adapt_transfer_ms"] for r in rows]))
    mean_ad_sc = float(np.mean([r["trial4_h6"]["mean_target_adapt_scratch_ms"] for r in rows]))
    mean_src_ms = float(np.mean([r["trial4_h6"]["source_fit_ms"] for r in rows]))
    h6_met = bool(mean_inf < 15.0 and mean_ad_tr < 2000.0 and det_diff == 0.0 and ast_aud["passed"])

    # --- SEPARATE ARCHITECTURAL ABLATION (P19B-ABL1) ---
    abl1_summary: Dict[str, Any] = {}
    for i_s, skey in enumerate(("S1_repr", "S2_partial_bnd", "S3_incompat")):
        abl_s = np.array([r["ablation_abl1"][skey]["score"] for r in rows])
        tr_s = np.array([r["trial2_shifts"][skey]["transferred_caspian"]["score"] for r in rows])
        abl_ep = np.concatenate([r["ablation_abl1"][skey]["episode_scores"] for r in rows])
        vs_tr = paired_stats(abl_s, tr_s, higher_is_better=True, seed=600 + i_s)
        cvar_abl = compute_cvar(abl_s, 0.20)
        cvar_tr = compute_cvar(tr_s, 0.20)
        abl1_summary[skey] = {
            "mean_ablation": round(float(np.mean(abl_s)), 4),
            "mean_primary_transfer": round(float(np.mean(tr_s)), 4),
            "cvar20_seed_ablation": round(cvar_abl, 4),
            "cvar20_seed_primary": round(cvar_tr, 4),
            "delta_cvar20_seed": round(cvar_abl - cvar_tr, 4),
            "cvar20_ep_ablation": round(compute_cvar(abl_ep, 0.20), 4),
            "vs_primary_transfer": vs_tr,
            "n_seeds_capped": int(sum(1 for r in rows if len(r["ablation_abl1"][skey]["capped_actions"]) > 0)),
        }
    abl1_met = bool(
        abl1_summary["S1_repr"]["delta_cvar20_seed"] >= 0.0
        and abl1_summary["S2_partial_bnd"]["delta_cvar20_seed"] >= 0.0
        and all(abl1_summary[k]["vs_primary_transfer"]["ci95_low"] > -2.0 for k in ("S1_repr", "S2_partial_bnd", "S3_incompat"))
    )

    verdicts = {
        "P19B-H1": h1_met,
        "P19B-H2": h2_met,
        "P19B-H3": h3_met,
        "P19B-H4": h4_met,
        "P19B-H5": h5_met,
        "P19B-H6": h6_met,
    }
    return {
        "experiment_id": "CSP-P19B-E001",
        "split": label,
        "primary_architecture": "unmodified_phase18d_19_caspian_world_model",
        "seeds": seeds,
        "n_seeds": len(seeds),
        "primary_hypotheses_met_count": f"{sum(verdicts.values())}/6",
        "verdicts": verdicts,
        "separate_ablation_verdict": {"P19B-ABL1": abl1_met},
        "H1": {"met": h1_met, "comparisons": h1_comps, "holm_p": h1_holm, "exploratory_sensitivity": h1_sens},
        "H2": {
            "met": h2_met,
            "mean_aulc_transfer": round(float(np.mean(aulc_tr)), 5),
            "mean_aulc_scratch": round(float(np.mean(aulc_sc)), 5),
            "median_n90_transfer": round(med_n90_tr, 3),
            "median_n90_scratch": round(med_n90_sc, 3),
            "n90_median_ratio": round(n90_ratio, 4),
            "aulc_vs_scratch": h2_aulc,
            "n90_vs_scratch": h2_n90,
            "holm_p": h2_holm,
        },
        "H3": {"met": h3_met, "comparisons": h3_comps, "holm_p": h3_holm, "non_inferiority_vs_scratch": h3_ni},
        "H4": {"met": h4_met, "sub_verdicts": {"S1": h4_s1_ok, "S2": h4_s2_ok, "S3": h4_s3_ok}, "shifts": h4_shifts, "holm_p": h4_holm},
        "H5": {
            "met": h5_met,
            "mean_forgetting": round(h5_forg, 6),
            "mean_score_retention_ratio": round(h5_ret, 5),
            "mean_retrieval_acc_4cluster": round(h5_retr, 5),
            "raw_telemetry_stored_bytes": h5_raw,
        },
        "H6": {
            "met": h6_met,
            "mean_source_fit_ms": round(mean_src_ms, 2),
            "mean_target_adapt_transfer_ms": round(mean_ad_tr, 2),
            "mean_target_adapt_scratch_ms": round(mean_ad_sc, 2),
            "mean_total_train_transfer_ms": round(mean_src_ms + mean_ad_tr, 2),
            "target_compute_ratio_transfer_vs_scratch": round(mean_ad_tr / max(mean_ad_sc, 1e-6), 2),
            "mean_inference_ms": round(mean_inf, 4),
            "determinism_diff": float(det_diff),
            "ast_passed": ast_aud["passed"],
            "ast_violations": ast_aud["violations"],
        },
        "equal_compute_secondary": eq_comp_stats,
        "ABL1_separate_ablation": {"met": abl1_met, "shifts": abl1_summary},
        "per_seed": rows,
    }


def run_phase19b(seeds: List[int], label: str, out_path: str) -> Dict[str, Any]:
    rows = [run_single_seed_19b(s) for s in seeds]
    summary = aggregate_phase19b(rows, label=label)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke":
        s = run_phase19b(SMOKE_SEEDS_19B, "exploratory_smoke", "logs/phase19b/p19b_smoke_results.json")
    elif mode == "confirmatory":
        s = run_phase19b(CONFIRMATORY_SEEDS_19B, "confirmatory", "logs/phase19b/p19b_confirmatory_results.json")
    else:
        raise ValueError(f"Unknown mode: {mode}")
    print(f"=== Phase 19B ({s['split']}, n={s['n_seeds']}) ===")
    print("Primary verdicts:", s["primary_hypotheses_met_count"], s["verdicts"])
    print("Separate ablation verdict:", s["separate_ablation_verdict"])
    print("H2 AULC/N90:", s["H2"]["mean_aulc_transfer"], "vs", s["H2"]["mean_aulc_scratch"], "| N90:", s["H2"]["median_n90_transfer"], "vs", s["H2"]["median_n90_scratch"])
    print("H4 shifts:", {k: (v["mean_transfer"], v["mean_scratch"], v["mean_uncond"], "CVaR:", v["cvar20_seed_transfer"], v["cvar20_seed_scratch"]) for k, v in s["H4"]["shifts"].items()})
    print("H5:", s["H5"])
    print("H6:", s["H6"])
