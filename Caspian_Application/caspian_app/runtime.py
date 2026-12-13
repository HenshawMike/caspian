"""High-level application runtime for Caspian world-model transfer and live monitoring."""
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from caspian_app.telemetry import TelemetryBatch
from models.phase20_integrated_system import (
    CaspianIntegratedSystem,
    CircuitBreakerState,
    IntegratedAdaptationResult,
)
from models.planner import AutonomousPlanner


class CaspianAppRuntime:
    """Stateful application runtime for learning, safe transfer, and live drift guarding.

    Stores only compact learned engrams (0 bytes of raw telemetry retained) and
    supports saving/loading to disk between CLI invocations.
    """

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
        self.system = CaspianIntegratedSystem(
            in_dim=in_dim,
            n_latent=n_latent,
            n_actions=n_actions,
            seed=seed,
            engine_mode=engine_mode,
            cb_slack=cb_slack,
            cb_threshold=cb_threshold,
        )
        self.in_dim = int(in_dim)
        self.n_latent = int(n_latent)
        self.n_actions = int(n_actions)
        self.world_models: Dict[str, tuple[Any, int]] = {}

    def learn(self, world_label: str, batch: TelemetryBatch) -> Dict[str, Any]:
        """Learn a baseline source world engram from numerical telemetry."""
        eid = self.system.learn_source_world(world_label, batch.X_t, batch.A_t, batch.X_next, batch.dE)
        self.world_models[str(world_label)] = (self.system.world_model, eid)
        rmse = self.system.evaluate_one_step_rmse(eid, batch.X_t, batch.A_t, batch.X_next)
        return {
            "world_label": world_label,
            "engram_id": eid,
            "steps_ingested": batch.n_steps,
            "one_step_rmse": round(rmse, 6),
            "engram_count": len(self.system.world_model.dynamics),
        }

    def adapt(
        self,
        world_label: str,
        batch: TelemetryBatch,
        source_label: Optional[str] = None,
    ) -> IntegratedAdaptationResult:
        """Evaluate transfer safety and adapt from a stored source engram to a new target world."""
        src_eid: Optional[int] = None
        if source_label is not None:
            if source_label not in self.system.engram_registry:
                raise KeyError(
                    f"Unknown source_label={source_label!r}; available: {sorted(self.system.engram_registry)}"
                )
            src_eid = self.system.engram_registry[source_label]
        src_id = self.system.source_engram_id if src_eid is None else int(src_eid)
        if src_id is None:
            raise RuntimeError("No source world learned yet; call learn() first.")

        wm_tgt, eid_tgt, rep = self.system.engine_19g.diagnose_and_execute(
            self.system.world_model, src_id, batch.X_t, batch.A_t, batch.X_next, batch.dE
        )
        new_id = max(self.system.world_model.dynamics.keys()) + 1
        self.system.world_model.dynamics[new_id] = wm_tgt.dynamics[eid_tgt]
        self.system.engram_registry[str(world_label)] = new_id
        self.world_models[str(world_label)] = (wm_tgt, eid_tgt)
        self.system.circuit_breaker.reset()
        return IntegratedAdaptationResult(
            engine_mode=self.system.engine_mode,
            world_label=str(world_label),
            target_engram_id=new_id,
            decision_action=str(rep.decision),
            reason=str(getattr(rep, "reason", "phase19g_decision")),
            engram_count=len(self.system.world_model.dynamics),
            circuit_breaker_status=self.system.circuit_breaker.state().status,
            metadata={"source_eid": src_id},
        )

    def monitor(self, world_label: str, batch: TelemetryBatch, reset: bool = True) -> CircuitBreakerState:
        """Run the clip-aware CUSUM PostTransferCircuitBreaker on live telemetry."""
        if world_label not in self.system.engram_registry:
            raise KeyError(
                f"Unknown world_label={world_label!r}; available: {sorted(self.system.engram_registry)}"
            )
        eid = self.system.engram_registry[world_label]
        if reset:
            self.system.circuit_breaker.reset()
        return self.system.monitor_post_transfer(eid, batch.X_t, batch.A_t, batch.X_next)

    def recommend(
        self,
        world_label: str,
        x_t: List[float] | np.ndarray,
        horizon: int = 3,
        beta_uncertainty: float = 1.0,
    ) -> Dict[str, Any]:
        """Recommend an action via risk-aware multi-step rollouts (AutonomousPlanner).

        If the post-transfer circuit breaker is currently tripped, blocks transfer
        recommendations and returns SAFE_FALLBACK_REQUIRED.
        """
        if world_label not in self.system.engram_registry:
            raise KeyError(
                f"Unknown world_label={world_label!r}; available: {sorted(self.system.engram_registry)}"
            )
        obs = np.asarray(x_t, dtype=np.float64).reshape(-1)
        if obs.shape[0] != self.in_dim or not np.all(np.isfinite(obs)):
            raise ValueError(f"Expected finite observation vector of length {self.in_dim}; got shape {obs.shape}.")

        eid = self.system.engram_registry[world_label]
        cb = self.system.circuit_breaker.state()
        if cb.tripped:
            return {
                "world_label": world_label,
                "engram_id": eid,
                "status": "SAFE_FALLBACK_REQUIRED",
                "circuit_breaker_tripped": True,
                "reason": cb.reason,
                "recommended_action": None,
                "actions": [],
            }

        wm_for_plan, plan_eid = getattr(self, "world_models", {}).get(
            world_label, (self.system.world_model, eid)
        )
        planner = AutonomousPlanner(
            wm_for_plan,
            horizon=max(1, min(int(horizon), 4)),
            beta_uncertainty=float(beta_uncertainty),
        )
        best_action, info = planner.plan_action(obs, eid=plan_eid)
        actions_arr = np.arange(self.n_actions, dtype=int)
        step_pred = wm_for_plan.predict_step(
            np.tile(obs, (self.n_actions, 1)), actions_arr, eid=plan_eid
        )
        per_action = []
        for a in range(self.n_actions):
            per_action.append(
                {
                    "action": a,
                    "plan_score": round(float(info["first_action_scores"][a]), 4),
                    "expected_de": round(float(step_pred["de_mean"][a]), 4),
                    "uncertainty": round(float(step_pred["de_std"][a]), 4),
                }
            )
        return {
            "world_label": world_label,
            "engram_id": eid,
            "status": "NOMINAL",
            "circuit_breaker_tripped": False,
            "recommended_action": int(best_action),
            "best_sequence": info["best_sequence"],
            "best_score": round(float(info["best_score"]), 4),
            "predicted_step0_de": round(float(info["predicted_step0_de"]), 4),
            "predicted_step0_std": round(float(info["predicted_step0_std"]), 4),
            "actions": per_action,
        }

    def status(self) -> Dict[str, Any]:
        """Return a summary of stored engrams and circuit-breaker state."""
        cb = self.system.circuit_breaker.state()
        return {
            "engine_mode": self.system.engine_mode,
            "in_dim": self.in_dim,
            "n_latent": self.n_latent,
            "n_actions": self.n_actions,
            "source_engram_id": self.system.source_engram_id,
            "worlds": dict(self.system.engram_registry),
            "engram_count": len(self.system.world_model.dynamics),
            "circuit_breaker_status": cb.status,
            "peak_cusum": cb.peak_cusum,
        }

    def save(self, state_path: str | Path) -> Path:
        """Persist compact engram state to disk (contains 0 bytes of raw telemetry)."""
        p = Path(state_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        return p

    @classmethod
    def load(cls, state_path: str | Path) -> "CaspianAppRuntime":
        """Load a previously saved CaspianAppRuntime state from disk."""
        p = Path(state_path)
        if not p.exists():
            raise FileNotFoundError(f"State file not found: {p}")
        with p.open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected CaspianAppRuntime in {p}, got {type(obj).__name__}.")
        return obj
