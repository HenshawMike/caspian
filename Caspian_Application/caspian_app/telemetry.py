"""CSV and JSON telemetry loader and validator for Caspian Application.

Supported formats:
1. CSV with columns:
   - `x_0, x_1, ..., x_{D-1}` (current observation vector X_t)
   - `action` (discrete integer action A_t in 0..n_actions-1)
   - `x_next_0, x_next_1, ..., x_next_{D-1}` (next observation vector X_next)
   - `dE` (scalar outcome delta, optional for live monitoring)
2. JSON object with keys `X_t`, `A_t`, `X_next`, and optional `dE`.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from caspian_app.firewall import assert_semantic_purity, check_column_names


@dataclass
class TelemetryBatch:
    X_t: np.ndarray
    A_t: np.ndarray
    X_next: np.ndarray
    dE: np.ndarray

    @property
    def n_steps(self) -> int:
        return int(self.X_t.shape[0])

    @property
    def in_dim(self) -> int:
        return int(self.X_t.shape[1])


def _validate_arrays(X_t: np.ndarray, A_t: np.ndarray, X_next: np.ndarray, dE: np.ndarray) -> TelemetryBatch:
    X_t = np.asarray(X_t, dtype=np.float64)
    X_next = np.asarray(X_next, dtype=np.float64)
    A_t = np.asarray(A_t, dtype=np.int64).reshape(-1)
    dE = np.asarray(dE, dtype=np.float64).reshape(-1)

    if X_t.ndim != 2 or X_next.ndim != 2:
        raise ValueError(f"X_t and X_next must be 2D arrays; got {X_t.shape} and {X_next.shape}.")
    if X_t.shape != X_next.shape:
        raise ValueError(f"X_t shape {X_t.shape} does not match X_next shape {X_next.shape}.")
    n = X_t.shape[0]
    if len(A_t) != n or len(dE) != n:
        raise ValueError(f"Length mismatch: X_t={n}, A_t={len(A_t)}, dE={len(dE)}.")
    if n == 0:
        raise ValueError("Telemetry batch is empty.")
    if not (np.all(np.isfinite(X_t)) and np.all(np.isfinite(X_next)) and np.all(np.isfinite(dE))):
        raise ValueError("Non-finite values (NaN/Inf) found in telemetry batch.")
    if np.any(A_t < 0):
        raise ValueError("Action indices A_t must be non-negative integers.")
    return TelemetryBatch(X_t=X_t, A_t=A_t, X_next=X_next, dE=dE)


def load_telemetry(path: str | Path) -> TelemetryBatch:
    """Load and Semantic-Firewall-audit a CSV or JSON telemetry file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Telemetry file not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        assert_semantic_purity(raw, path=p.name)
        X_t = np.asarray(raw["X_t"], dtype=np.float64)
        X_next = np.asarray(raw["X_next"], dtype=np.float64)
        A_t = np.asarray(raw["A_t"], dtype=np.int64)
        dE = np.asarray(raw.get("dE", np.zeros(len(A_t), dtype=np.float64)), dtype=np.float64)
        return _validate_arrays(X_t, A_t, X_next, dE)

    if suffix == ".csv":
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError(f"CSV file has no header: {p}")
            check_column_names(reader.fieldnames)
            x_cols = sorted(
                [c for c in reader.fieldnames if c.startswith("x_") and not c.startswith("x_next_")],
                key=lambda s: int(s.split("_")[1]),
            )
            xn_cols = sorted(
                [c for c in reader.fieldnames if c.startswith("x_next_")],
                key=lambda s: int(s.split("_")[2]),
            )
            if not x_cols or len(x_cols) != len(xn_cols):
                raise ValueError(f"Expected matching x_i and x_next_i columns in {p}; got {x_cols} vs {xn_cols}.")
            if "action" not in reader.fieldnames:
                raise ValueError(f"Missing required 'action' column in {p}.")
            has_de = "dE" in reader.fieldnames

            X_rows, Xn_rows, A_rows, dE_rows = [], [], [], []
            for row in reader:
                X_rows.append([float(row[c]) for c in x_cols])
                Xn_rows.append([float(row[c]) for c in xn_cols])
                A_rows.append(int(row["action"]))
                dE_rows.append(float(row["dE"]) if has_de else 0.0)
        return _validate_arrays(np.asarray(X_rows), np.asarray(A_rows), np.asarray(Xn_rows), np.asarray(dE_rows))

    raise ValueError(f"Unsupported telemetry format {suffix!r}; use .csv or .json.")


def save_telemetry_csv(
    path: str | Path,
    X_t: np.ndarray,
    A_t: np.ndarray,
    X_next: np.ndarray,
    dE: Optional[np.ndarray] = None,
) -> Path:
    """Write a telemetry batch to the standard Caspian CSV schema."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    X_t = np.asarray(X_t, dtype=np.float64)
    X_next = np.asarray(X_next, dtype=np.float64)
    A_t = np.asarray(A_t, dtype=np.int64).reshape(-1)
    dE_arr = np.zeros(len(A_t), dtype=np.float64) if dE is None else np.asarray(dE, dtype=np.float64).reshape(-1)

    d = X_t.shape[1]
    headers = [f"x_{i}" for i in range(d)] + ["action"] + [f"x_next_{i}" for i in range(d)] + ["dE"]
    check_column_names(headers)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i in range(len(A_t)):
            row = [f"{v:.6f}" for v in X_t[i]] + [int(A_t[i])] + [f"{v:.6f}" for v in X_next[i]] + [f"{dE_arr[i]:.6f}"]
            writer.writerow(row)
    return p
