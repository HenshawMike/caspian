"""High-level application runtime for Caspian world-model transfer and live monitoring."""
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from caspian_app.telemetry import TelemetryBatch
from models.phase20_integrated_system import (
    CaspianIntegratedSystem,
    CircuitBreakerState,
    IntegratedAdaptationResult,
)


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

    def learn(self, world_label: str, batch: TelemetryBatch) -> Dict[str, Any]:
        """Learn a baseline source world engram from numerical telemetry."""
        eid = self.system.learn_source_world(world_label, batch.X_t, batch.A_t, batch.X_next, batch.dE)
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
        return self.system.adapt_to_target_world(
            world_label, batch.X_t, batch.A_t, batch.X_next, batch.dE, source_eid=src_eid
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
