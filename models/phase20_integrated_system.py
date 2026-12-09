"""Phase 20 — Integrated System Validation & Post-Transfer Runtime Circuit Breaker
(models/phase20_integrated_system.py).

Composes Project Caspian's validated pure-NumPy components into a single auditable façade:
  - CaspianWorldModel (Bayesian dynamics engrams + persistent multi-world memory)
  - Frozen Phase 19G TransferDecisionEngine (default transfer authority)
  - Optional CaspianMinUCDE (strictly opt-in research comparison arm)
  - PostTransferCircuitBreaker (online CUSUM Mahalanobis residual watchdog for runtime rollback)

STRICT GOVERNANCE:
  - Pure NumPy/SciPy, strictly neutral telemetry (Semantic Firewall compliant).
  - ZERO modifications to frozen Phase 19G (dcc4d68) or Phase 19H baselines.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from models.caspian_min_ucd_e import CaspianMinUCDE, HurdleStratumPlattCalibrator
from models.probabilistic_diagnostics import engram_to_dyn_dict
from models.transfer_decision import TransferDecisionEngine
from models.world_model import BayesianDynamicsEngram, CaspianWorldModel


# ---------------------------------------------------------------------------
# 1. Post-Transfer Runtime Residual Circuit Breaker (Sequential CUSUM)
# ---------------------------------------------------------------------------

@dataclass
class CircuitBreakerState:
    status: str                  # "NOMINAL" | "TRIPPED_FALLBACK_RECONSTRUCT"
    tripped: bool
    reason: str
    steps_monitored: int
    step_tripped: Optional[int]
    cusum_stat: float
    peak_cusum: float
    mean_norm_sq_err: float
    history_u: List[float] = field(default_factory=list)


class PostTransferCircuitBreaker:
    """Online sequential one-sided CUSUM monitor over normalized Mahalanobis residuals.

    For a correctly specified K-dimensional Gaussian transition model,
        u_t = (1 / K) * ||L_a^{-1} (z_{t+1} - z_hat_{t+1})||^2
    satisfies E[u_t] = 1.0 and Var(u_t) = 2 / K.
    The one-sided CUSUM statistic
        S_t = max(0, S_{t-1} + (u_t - mu_ref - slack))
    stays near 0 on clean nominal trajectories and trips cleanly (S_t > threshold) under
    sustained post-transfer concept drift, poisoned dynamics, or stealth boundary faults.
    """

    def __init__(self, mu_ref: float = 1.0, slack: float = 1.5, threshold: float = 18.0, var_floor: float = 1e-4):
        self.mu_ref = float(mu_ref)
        self.slack = float(slack)
        self.threshold = float(threshold)
        self.var_floor = float(var_floor)
        self.reset()

    def reset(self) -> None:
        self._cusum: float = 0.0
        self._peak: float = 0.0
        self._steps: int = 0
        self._tripped: bool = False
        self._step_tripped: Optional[int] = None
        self._reason: str = "nominal"
        self._u_hist: List[float] = []

    def step(
        self,
        z_t: np.ndarray,
        action: int,
        z_next: np.ndarray,
        dyn: BayesianDynamicsEngram,
    ) -> CircuitBreakerState:
        """Observe one live transition (z_t, a_t, z_next) and update circuit-breaker state."""
        self._steps += 1
        zt = np.asarray(z_t, dtype=float).reshape(-1)
        zn = np.asarray(z_next, dtype=float).reshape(-1)
        a = int(action)
        K = zt.shape[0]

        if not (np.all(np.isfinite(zt)) and np.all(np.isfinite(zn))) or a < 0 or a >= dyn.theta_trans.shape[0]:
            self._tripped = True
            self._step_tripped = self._step_tripped or self._steps
            self._reason = "non_finite_or_invalid_live_telemetry"
            return self.state()

        psi = np.concatenate([[1.0], zt])
        z_pred_unc = zt + psi @ dyn.theta_trans[a]
        # Clip-aware prediction in box coordinates (prevents false trips on nominal wall contacts!)
        u_pred = np.clip(z_pred_unc @ dyn.U_box, dyn.z_min, dyn.z_max)
        z_pred = u_pred @ dyn.U_box.T
        r = zn - z_pred
        S_a = 0.5 * (dyn.sigma_cov_trans[a] + dyn.sigma_cov_trans[a].T) + self.var_floor * np.eye(K)
        try:
            L_a = np.linalg.cholesky(S_a)
            w_r = np.linalg.solve(L_a, r)
            u_t = float(np.dot(w_r, w_r) / float(K))
        except np.linalg.LinAlgError:
            self._tripped = True
            self._step_tripped = self._step_tripped or self._steps
            self._reason = "singular_predictive_covariance"
            return self.state()

        if not math.isfinite(u_t):
            self._tripped = True
            self._step_tripped = self._step_tripped or self._steps
            self._reason = "non_finite_residual_statistic"
            return self.state()

        self._u_hist.append(u_t)
        self._cusum = max(0.0, self._cusum + (u_t - self.mu_ref - self.slack))
        self._peak = max(self._peak, self._cusum)
        if (not self._tripped) and self._cusum > self.threshold:
            self._tripped = True
            self._step_tripped = self._steps
            self._reason = f"cusum_exceeded_{self._cusum:.2f}_gt_{self.threshold:.2f}"
        return self.state()

    def monitor_batch(
        self,
        Z_t: np.ndarray,
        A_t: np.ndarray,
        Z_next: np.ndarray,
        dyn: BayesianDynamicsEngram,
    ) -> CircuitBreakerState:
        """Monitor a sequential batch of live transitions."""
        Z = np.asarray(Z_t, dtype=float)
        Zn = np.asarray(Z_next, dtype=float)
        act = np.asarray(A_t, dtype=int).reshape(-1)
        for i in range(len(act)):
            self.step(Z[i], int(act[i]), Zn[i], dyn)
        return self.state()

    def state(self) -> CircuitBreakerState:
        mean_u = float(np.mean(self._u_hist)) if self._u_hist else 0.0
        return CircuitBreakerState(
            status="TRIPPED_FALLBACK_RECONSTRUCT" if self._tripped else "NOMINAL",
            tripped=bool(self._tripped),
            reason=self._reason,
            steps_monitored=self._steps,
            step_tripped=self._step_tripped,
            cusum_stat=round(self._cusum, 4),
            peak_cusum=round(self._peak, 4),
            mean_norm_sq_err=round(mean_u, 4),
            history_u=[round(v, 4) for v in self._u_hist],
        )


# ---------------------------------------------------------------------------
# 2. Integrated Phase 20 System Façade
# ---------------------------------------------------------------------------

@dataclass
class IntegratedAdaptationResult:
    engine_mode: str
    world_label: str
    target_engram_id: int
    decision_action: str
    reason: str
    engram_count: int
    circuit_breaker_status: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class CaspianIntegratedSystem:
    """Unified Phase 20 system façade integrating world modeling, persistent memory,
    transfer diagnostics (Frozen Phase 19G default or opt-in MinUCD-E), and post-transfer
    runtime circuit-breaker monitoring.
    """

    VALID_MODES = ("phase19g_default", "minucd_e_optin")

    def __init__(
        self,
        in_dim: int = 8,
        n_latent: int = 4,
        n_actions: int = 5,
        seed: int = 0,
        engine_mode: str = "phase19g_default",
        cb_slack: float = 1.5,
        cb_threshold: float = 18.0,
    ):
        if engine_mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported engine_mode={engine_mode!r}; expected one of {self.VALID_MODES}.")
        self.engine_mode = engine_mode
        self.seed = int(seed)
        self.world_model = CaspianWorldModel(
            in_dim=in_dim, n_latent=n_latent, n_actions=n_actions,
            seed=self.seed, boundary_aware=True, basis_sync=True, transfer_mode="uncertainty_guided",
        )
        self.engine_19g = TransferDecisionEngine(
            decoupled_tr_adapt=True, identity_first_align=True, use_probabilistic_diagnostics=True,
            prob_iterative_em=True, prob_propagate_uncertainty=True, prob_em_max_iters=2,
            prob_em_conv_stop=True, prob_constraint_mode="combined", prob_dirichlet_alpha=1.02,
        )
        self.engine_minucd_e = CaspianMinUCDE(icm_n_boot=250) if engine_mode == "minucd_e_optin" else None
        self.circuit_breaker = PostTransferCircuitBreaker(slack=cb_slack, threshold=cb_threshold)
        self.engram_registry: Dict[str, int] = {}
        self.source_engram_id: Optional[int] = None

    def learn_source_world(
        self,
        world_label: str,
        X_t: np.ndarray,
        A_t: np.ndarray,
        X_next: np.ndarray,
        dE: np.ndarray,
    ) -> int:
        """Ingest source operational telemetry into persistent Bayesian world-model memory."""
        eid = self.world_model.observe_transitions(X_t, A_t, X_next, dE)
        self.engram_registry[str(world_label)] = eid
        if self.source_engram_id is None:
            self.source_engram_id = eid
        return eid

    def adapt_to_target_world(
        self,
        world_label: str,
        X_t: np.ndarray,
        A_t: np.ndarray,
        X_next: np.ndarray,
        dE: np.ndarray,
        source_eid: Optional[int] = None,
    ) -> IntegratedAdaptationResult:
        """Adapt from persistent source engram to a new target world using frozen Phase 19G
        default transfer engine, preserving source engram in persistent memory.
        """
        src_id = self.source_engram_id if source_eid is None else int(source_eid)
        if src_id is None:
            raise RuntimeError("No source world learned yet; call learn_source_world() first.")

        # Adapt via frozen Phase 19G engine without mutating the stored source engram
        wm_tgt, eid_tgt, rep = self.engine_19g.diagnose_and_execute(
            self.world_model, src_id, X_t, A_t, X_next, dE
        )
        # Register adapted target engram into persistent world_model memory cleanly
        new_id = max(self.world_model.dynamics.keys()) + 1
        self.world_model.dynamics[new_id] = wm_tgt.dynamics[eid_tgt]
        self.engram_registry[str(world_label)] = new_id

        self.circuit_breaker.reset()
        return IntegratedAdaptationResult(
            engine_mode=self.engine_mode,
            world_label=str(world_label),
            target_engram_id=new_id,
            decision_action=str(rep.decision),
            reason=str(getattr(rep, "reason", "phase19g_decision")),
            engram_count=len(self.world_model.dynamics),
            circuit_breaker_status=self.circuit_breaker.state().status,
            metadata={"source_eid": src_id},
        )

    def monitor_post_transfer(
        self,
        engram_id: int,
        X_t: np.ndarray,
        A_t: np.ndarray,
        X_next: np.ndarray,
    ) -> CircuitBreakerState:
        """Run online post-transfer residual circuit-breaker on live target telemetry."""
        Z_t = self.world_model.encode(X_t, eid=engram_id)
        Z_next = self.world_model.encode(X_next, eid=engram_id)
        dyn = self.world_model.dynamics[engram_id]
        return self.circuit_breaker.monitor_batch(Z_t, A_t, Z_next, dyn)

    def evaluate_one_step_rmse(
        self,
        engram_id: int,
        X_t: np.ndarray,
        A_t: np.ndarray,
        X_next: np.ndarray,
    ) -> float:
        """Compute 1-step latent prediction RMSE for continual-memory retention checks."""
        Z_t = self.world_model.encode(X_t, eid=engram_id)
        Z_next = self.world_model.encode(X_next, eid=engram_id)
        act = np.asarray(A_t, dtype=int).reshape(-1)
        dyn = self.world_model.dynamics[engram_id]
        Psi = np.hstack([np.ones((len(act), 1), dtype=float), Z_t])
        preds = np.zeros_like(Z_next)
        for a in np.unique(act):
            ia = np.where(act == a)[0]
            preds[ia] = Z_t[ia] + Psi[ia] @ dyn.theta_trans[a]
        return float(math.sqrt(float(np.mean((Z_next - preds) ** 2))))
