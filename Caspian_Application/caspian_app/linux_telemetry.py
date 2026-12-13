"""Live Linux kernel telemetry collector using /proc (zero external dependencies).

Reads 8 strictly numeric system metrics per sample:
  x_0: CPU user fraction [0, 1]
  x_1: CPU system fraction [0, 1]
  x_2: CPU iowait fraction [0, 1]
  x_3: Memory used fraction [0, 1]
  x_4: Page cache + buffers fraction [0, 1]
  x_5: 1-minute load average / CPU count
  x_6: 5-minute load average / CPU count
  x_7: log1p(context_switches_per_sec) / 15.0

All channels remain unlabeled numeric indices (x_0..x_7) to preserve Caspian's
Semantic Firewall.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

from caspian_app.telemetry import TelemetryBatch


@dataclass
class _RawProcSnapshot:
    timestamp: float
    cpu_user: int
    cpu_sys: int
    cpu_iowait: int
    cpu_total: int
    ctxt: int
    mem_used_frac: float
    mem_cache_frac: float
    load1_norm: float
    load5_norm: float


def _read_proc_snapshot() -> _RawProcSnapshot:
    now = time.perf_counter()
    n_cpus = max(1, os.cpu_count() or 1)

    cpu_user = cpu_sys = cpu_iowait = cpu_total = ctxt = 0
    for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
        if line.startswith("cpu "):
            parts = [int(v) for v in line.split()[1:]]
            # user, nice, system, idle, iowait, irq, softirq, steal
            cpu_user = parts[0] + parts[1]
            cpu_sys = parts[2] + (parts[5] if len(parts) > 5 else 0) + (parts[6] if len(parts) > 6 else 0)
            cpu_iowait = parts[4] if len(parts) > 4 else 0
            cpu_total = sum(parts)
        elif line.startswith("ctxt "):
            ctxt = int(line.split()[1])

    mem: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            mem[parts[0].rstrip(":")] = int(parts[1])
    mem_total = max(1, mem.get("MemTotal", 1))
    mem_avail = mem.get("MemAvailable", mem.get("MemFree", 0))
    mem_used_frac = max(0.0, min(1.0, 1.0 - (mem_avail / mem_total)))
    mem_cache_frac = max(0.0, min(1.0, (mem.get("Buffers", 0) + mem.get("Cached", 0)) / mem_total))

    load_parts = Path("/proc/loadavg").read_text(encoding="utf-8").split()
    load1_norm = float(load_parts[0]) / n_cpus
    load5_norm = float(load_parts[1]) / n_cpus

    return _RawProcSnapshot(
        timestamp=now,
        cpu_user=cpu_user,
        cpu_sys=cpu_sys,
        cpu_iowait=cpu_iowait,
        cpu_total=cpu_total,
        ctxt=ctxt,
        mem_used_frac=mem_used_frac,
        mem_cache_frac=mem_cache_frac,
        load1_norm=load1_norm,
        load5_norm=load5_norm,
    )


def _snapshot_to_vector(prev: _RawProcSnapshot, curr: _RawProcSnapshot) -> np.ndarray:
    dt = max(1e-4, curr.timestamp - prev.timestamp)
    d_tot = max(1, curr.cpu_total - prev.cpu_total)
    u_frac = max(0.0, min(1.0, (curr.cpu_user - prev.cpu_user) / d_tot))
    s_frac = max(0.0, min(1.0, (curr.cpu_sys - prev.cpu_sys) / d_tot))
    io_frac = max(0.0, min(1.0, (curr.cpu_iowait - prev.cpu_iowait) / d_tot))
    ctxt_rate = max(0.0, (curr.ctxt - prev.ctxt) / dt)
    ctxt_scaled = math.log1p(ctxt_rate) / 15.0
    return np.array(
        [
            u_frac,
            s_frac,
            io_frac,
            curr.mem_used_frac,
            curr.mem_cache_frac,
            curr.load1_norm,
            curr.load5_norm,
            ctxt_scaled,
        ],
        dtype=np.float64,
    )


def _cpu_stress_burst(duration_sec: float = 0.12) -> None:
    """Short self-contained CPU math burst used only when --inject-stress-at is requested."""
    end = time.perf_counter() + max(0.02, duration_sec)
    acc = 0.0
    while time.perf_counter() < end:
        for i in range(1, 4000):
            acc += math.sqrt(i) * 1e-4
    _ = acc


class LinuxTelemetryCollector:
    """Samples real Linux /proc transitions (X_t, action=0, X_next, dE)."""

    def __init__(self, interval_sec: float = 0.2):
        self.interval_sec = max(0.05, float(interval_sec))
        self._last_snap: Optional[_RawProcSnapshot] = None
        self._last_vec: Optional[np.ndarray] = None

    def prime(self) -> np.ndarray:
        """Take two initial snapshots to produce the first rate-based state vector X_0."""
        s0 = _read_proc_snapshot()
        time.sleep(self.interval_sec)
        s1 = _read_proc_snapshot()
        self._last_snap = s1
        self._last_vec = _snapshot_to_vector(s0, s1)
        return self._last_vec.copy()

    def next_transition(self, stress_burst: bool = False) -> Tuple[np.ndarray, int, np.ndarray, float]:
        """Collect one live transition (X_t, 0, X_next, dE)."""
        if self._last_snap is None or self._last_vec is None:
            self.prime()
        assert self._last_snap is not None and self._last_vec is not None

        x_t = self._last_vec.copy()
        if stress_burst:
            _cpu_stress_burst(self.interval_sec * 0.85)
            time.sleep(max(0.01, self.interval_sec * 0.15))
        else:
            time.sleep(self.interval_sec)

        curr = _read_proc_snapshot()
        x_next = _snapshot_to_vector(self._last_snap, curr)
        # Neutral scalar health delta: penalize sharp CPU + load spikes
        dE = float(-(x_next[0] + x_next[1] + x_next[2] + 0.5 * x_next[5]) + (x_t[0] + x_t[1] + x_t[2] + 0.5 * x_t[5]))

        self._last_snap = curr
        self._last_vec = x_next
        return x_t, 0, x_next, dE

    def collect_batch(
        self,
        n_steps: int,
        on_step: Optional[Callable[[int, np.ndarray, np.ndarray], None]] = None,
    ) -> TelemetryBatch:
        """Record n_steps consecutive live Linux transitions."""
        X_rows, A_rows, Xn_rows, dE_rows = [], [], [], []
        self.prime()
        for step in range(1, n_steps + 1):
            xt, a, xn, de = self.next_transition()
            X_rows.append(xt)
            A_rows.append(a)
            Xn_rows.append(xn)
            dE_rows.append(de)
            if on_step is not None:
                on_step(step, xt, xn)
        return TelemetryBatch(
            X_t=np.asarray(X_rows, dtype=np.float64),
            A_t=np.asarray(A_rows, dtype=np.int64),
            X_next=np.asarray(Xn_rows, dtype=np.float64),
            dE=np.asarray(dE_rows, dtype=np.float64),
        )
