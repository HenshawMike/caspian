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

## Real financial OHLCV regime-break detection

Caspian includes a financial CSV adapter (`caspian_app/finance_telemetry.py`) that converts any standard `Date,Open,High,Low,Close,Volume` CSV into 6 stationary, unlabeled numerical channels (1-bar and 5-bar log returns, intraday high-low range, open-to-close body, 10-bar rolling volatility, and 20-bar log volume ratio) standardized strictly on the baseline window with zero future lookahead.

Two real historical datasets from Yahoo Finance are bundled under `examples/real_finance/` (`spy_2018_2020.csv` and `btc_2019_2021.csv`):

```bash
# Calm 2019 control (stays NOMINAL across 127 trading days, peak CUSUM = 6.71)
.venv/bin/caspian watch-finance --csv examples/real_finance/spy_2018_2020.csv \
  --train-start 2018-01-01 --train-end 2019-06-30 \
  --watch-start 2019-07-01 --watch-end 2019-12-31

# Real 2020 COVID crash (stays NOMINAL through Jan-Feb, trips on 2020-02-25, peak CUSUM = 1341.55)
.venv/bin/caspian watch-finance --csv examples/real_finance/spy_2018_2020.csv \
  --train-start 2018-01-01 --train-end 2019-12-31 \
  --watch-start 2020-01-01 --watch-end 2020-04-30 --fail-on-trip

# Convert any OHLCV CSV into the standard Caspian telemetry format
.venv/bin/caspian finance-convert --csv examples/real_finance/btc_2019_2021.csv --out btc_caspian.csv
```

## Minimalist desktop & web app (Electron + React + TypeScript + Tailwind CSS)

Run Caspian as a standalone native desktop app (automatically starts the local FastAPI backend on port `8010` and shuts it down on close):

```bash
cd Caspian_Application
./run_desktop.sh
```

To pin **CASPIAN** to your Linux application launcher:

```bash
cp Caspian_Application/caspian.desktop ~/.local/share/applications/
```

Or run the web dev server (`http://localhost:5173`):

```bash
cd Caspian_Application
./run_dashboard.sh
```

Both modes include four tabs:
- **Vault & Gate:** Learn source worlds, test transfer safety (`ADAPT` vs `REJECT`), inspect `state.pkl` engrams.
- **Action Planner:** Run `AutonomousPlanner` on any stored world engram to recommend discrete actions with uncertainty bounds (automatically locked when the circuit breaker is tripped).
- **Linux Live:** Real-time `/proc` telemetry and CUSUM circuit breaker stream with a 1-click CPU spike trigger.
- **Finance Lab:** Real `SPY` (2019 calm vs 2020 COVID crash) and `BTC` regime-break charts plus custom OHLCV CSV uploads.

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
