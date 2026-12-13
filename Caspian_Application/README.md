# Caspian Application

Caspian Application is the standalone runtime SDK and CLI extracted from Project Caspian (Phases 0 to 20). It contains only the frozen pure-NumPy runtime models (`models/`) and an application wrapper (`caspian_app/`) for ingesting numerical CSV/JSON telemetry, checking cross-environment transfer safety, and guarding live rollouts with a clip-aware CUSUM circuit breaker.

All research scripts, historical logs, and Layer B reports remain in the companion `Project_Caspian` research repository.

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

Only `numpy` and `scipy` are required at runtime.

## Quickstart

Run the bundled end-to-end demo on the sample CSV telemetry files:

```bash
.venv/bin/caspian demo
```

Or run the step-by-step lifecycle on CSV or JSON telemetry:

```bash
# 1. Learn a source world engram (stores ~20 KB engram, 0 bytes of raw telemetry)
.venv/bin/caspian learn --data examples/sample_telemetry/source_cluster_a.csv --world cluster_a --state state.pkl --overwrite

# 2. Check transfer safety and adapt to a shifted target world
.venv/bin/caspian adapt --data examples/sample_telemetry/target_shifted.csv --world cluster_b --source cluster_a --state state.pkl

# 3. Guard live telemetry against post-transfer drift
.venv/bin/caspian monitor --data examples/sample_telemetry/live_clean.csv --world cluster_a --state state.pkl
.venv/bin/caspian monitor --data examples/sample_telemetry/live_drift.csv --world cluster_a --state state.pkl --fail-on-trip

# 4. Inspect stored worlds and circuit-breaker state
.venv/bin/caspian status --state state.pkl
```

## Live Linux system monitoring

On Linux, Caspian can read real kernel telemetry directly from `/proc/stat`, `/proc/meminfo`, and `/proc/loadavg` with zero extra dependencies. Each sample collects 8 unlabeled numerical channels (CPU user/system/iowait fractions, memory used and cache fractions, normalized 1-minute and 5-minute load averages, and log-scaled context switches per second).

```bash
# Learn your machine's live baseline and watch for real-time dynamics drift
.venv/bin/caspian watch-linux --baseline-steps 40 --watch-steps 25 --interval 0.2 --state linux_state.pkl

# Optional: inject a local CPU spike at step 12 to test the circuit breaker live
.venv/bin/caspian watch-linux --baseline-steps 40 --watch-steps 25 --interval 0.2 --inject-stress-at 12

# Record live Linux telemetry to a standard Caspian CSV file
.venv/bin/caspian record-linux --steps 60 --interval 0.2 --out linux_baseline.csv
```

## Telemetry schema

CSV files use neutral numeric columns:
- `x_0, x_1, ..., x_{D-1}`: current observation vector $X_t$
- `action`: discrete integer action $A_t \ge 0$
- `x_next_0, x_next_1, ..., x_next_{D-1}`: next observation vector $X_{t+1}$
- `dE`: scalar outcome delta (optional for `monitor`)

JSON files use an object with keys `X_t`, `A_t`, `X_next`, and optional `dE`.

Every loaded CSV header and JSON payload passes the Semantic Firewall (`caspian_app/firewall.py`). Any forbidden semantic token (`food`, `hazard`, `reward`, `beneficial`, `harmful`, `goal`, `threat`, and related labels) raises `SemanticFirewallViolation`.

## Python SDK example

```python
from caspian_app import CaspianAppRuntime, load_telemetry

src = load_telemetry("examples/sample_telemetry/source_cluster_a.csv")
tgt = load_telemetry("examples/sample_telemetry/target_shifted.csv")
live = load_telemetry("examples/sample_telemetry/live_drift.csv")

rt = CaspianAppRuntime(in_dim=src.in_dim, n_latent=4, n_actions=5, seed=0)
rt.learn("cluster_a", src)
decision = rt.adapt("cluster_b", tgt, source_label="cluster_a")
breaker = rt.monitor("cluster_a", live)
print(decision.decision_action, breaker.status, breaker.step_tripped)
```

## Repository structure

```text
Caspian_Application/
├── caspian_app/
│   ├── firewall.py      # Runtime Semantic Firewall for CSV/JSON payloads
│   ├── telemetry.py     # CSV and JSON telemetry loader/validator
│   ├── runtime.py       # CaspianAppRuntime (learn, adapt, monitor, save/load)
│   └── cli.py           # CLI entrypoint (`caspian`)
├── models/              # 12 frozen pure-NumPy runtime files copied bit-for-bit from Project_Caspian
├── examples/
│   └── sample_telemetry/
└── tests/
    └── test_caspian_app.py
```

## Tests

```bash
.venv/bin/pytest -q
```
