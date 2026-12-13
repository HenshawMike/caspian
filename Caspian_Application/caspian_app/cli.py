"""Command-line interface for Caspian Application.

Usage:
    caspian learn   --data examples/sample_telemetry/source_cluster_a.csv --world cluster_a --state state.pkl
    caspian adapt   --data examples/sample_telemetry/target_shifted.csv   --world cluster_b --state state.pkl
    caspian monitor --data examples/sample_telemetry/live_clean.csv       --world cluster_a --state state.pkl
    caspian status  --state state.pkl
    caspian demo
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from caspian_app.runtime import CaspianAppRuntime
from caspian_app.telemetry import load_telemetry


def _cmd_learn(args: argparse.Namespace) -> int:
    batch = load_telemetry(args.data)
    n_actions = args.n_actions if args.n_actions is not None else max(int(batch.A_t.max()) + 1, 5)
    state_p = Path(args.state)
    if state_p.exists() and not args.overwrite:
        rt = CaspianAppRuntime.load(state_p)
    else:
        rt = CaspianAppRuntime(
            in_dim=batch.in_dim,
            n_latent=args.n_latent,
            n_actions=n_actions,
            seed=args.seed,
            engine_mode=args.engine_mode,
        )
    res = rt.learn(args.world, batch)
    rt.save(state_p)
    res["state_path"] = str(state_p)
    res["state_bytes"] = state_p.stat().st_size
    print(json.dumps(res, indent=2))
    return 0


def _cmd_adapt(args: argparse.Namespace) -> int:
    rt = CaspianAppRuntime.load(args.state)
    batch = load_telemetry(args.data)
    res = rt.adapt(args.world, batch, source_label=args.source)
    rt.save(args.state)
    out = asdict(res)
    out["state_path"] = str(args.state)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_monitor(args: argparse.Namespace) -> int:
    rt = CaspianAppRuntime.load(args.state)
    batch = load_telemetry(args.data)
    st = rt.monitor(args.world, batch, reset=not args.no_reset)
    out = {
        "world": args.world,
        "status": st.status,
        "tripped": st.tripped,
        "reason": st.reason,
        "steps_monitored": st.steps_monitored,
        "step_tripped": st.step_tripped,
        "cusum_stat": st.cusum_stat,
        "peak_cusum": st.peak_cusum,
        "mean_norm_sq_err": st.mean_norm_sq_err,
    }
    print(json.dumps(out, indent=2))
    return 2 if (args.fail_on_trip and st.tripped) else 0


def _cmd_status(args: argparse.Namespace) -> int:
    rt = CaspianAppRuntime.load(args.state)
    out = rt.status()
    out["state_path"] = str(args.state)
    out["state_bytes"] = Path(args.state).stat().st_size
    print(json.dumps(out, indent=2))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    sample_dir = Path(args.sample_dir)
    src = load_telemetry(sample_dir / "source_cluster_a.csv")
    tgt = load_telemetry(sample_dir / "target_shifted.csv")
    noniso = load_telemetry(sample_dir / "target_noniso.csv")
    clean = load_telemetry(sample_dir / "live_clean.csv")
    drift = load_telemetry(sample_dir / "live_drift.csv")

    rt = CaspianAppRuntime(in_dim=src.in_dim, n_latent=4, n_actions=5, seed=77701)
    r_learn = rt.learn("cluster_a", src)
    r_adapt = rt.adapt("cluster_b_shifted", tgt, source_label="cluster_a")
    r_noniso = rt.adapt("cluster_c_noniso", noniso, source_label="cluster_a")
    st_clean = rt.monitor("cluster_a", clean, reset=True)
    st_drift = rt.monitor("cluster_a", drift, reset=True)

    summary = {
        "learn_source": r_learn,
        "adapt_shifted": {"action": r_adapt.decision_action, "engram_id": r_adapt.target_engram_id},
        "adapt_noniso": {"action": r_noniso.decision_action, "engram_id": r_noniso.target_engram_id},
        "monitor_clean": {"status": st_clean.status, "tripped": st_clean.tripped, "peak_cusum": st_clean.peak_cusum},
        "monitor_drift": {
            "status": st_drift.status,
            "tripped": st_drift.tripped,
            "step_tripped": st_drift.step_tripped,
            "peak_cusum": st_drift.peak_cusum,
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="caspian", description="Caspian Application CLI")
    sub = p.add_subparsers(dest="command", required=True)

    p_learn = sub.add_parser("learn", help="Learn a source world engram from CSV/JSON telemetry")
    p_learn.add_argument("--data", required=True, help="Path to CSV or JSON telemetry file")
    p_learn.add_argument("--world", required=True, help="Name of the source world engram")
    p_learn.add_argument("--state", default="caspian_state.pkl", help="Path to saved runtime state")
    p_learn.add_argument("--n-latent", type=int, default=4)
    p_learn.add_argument("--n-actions", type=int, default=None)
    p_learn.add_argument("--seed", type=int, default=0)
    p_learn.add_argument("--engine-mode", default="phase19g_default", choices=["phase19g_default", "minucd_e_optin"])
    p_learn.add_argument("--overwrite", action="store_true", help="Start a fresh runtime state file")
    p_learn.set_defaults(func=_cmd_learn)

    p_adapt = sub.add_parser("adapt", help="Evaluate transfer safety and adapt to a new target world")
    p_adapt.add_argument("--data", required=True, help="Path to target CSV or JSON telemetry file")
    p_adapt.add_argument("--world", required=True, help="Name of the target world engram")
    p_adapt.add_argument("--source", default=None, help="Source world label (defaults to first learned world)")
    p_adapt.add_argument("--state", default="caspian_state.pkl", help="Path to saved runtime state")
    p_adapt.set_defaults(func=_cmd_adapt)

    p_mon = sub.add_parser("monitor", help="Run post-transfer CUSUM drift monitor on live telemetry")
    p_mon.add_argument("--data", required=True, help="Path to live CSV or JSON telemetry file")
    p_mon.add_argument("--world", required=True, help="Name of the active world engram")
    p_mon.add_argument("--state", default="caspian_state.pkl", help="Path to saved runtime state")
    p_mon.add_argument("--no-reset", action="store_true", help="Continue existing CUSUM accumulator")
    p_mon.add_argument("--fail-on-trip", action="store_true", help="Exit with code 2 if circuit breaker trips")
    p_mon.set_defaults(func=_cmd_monitor)

    p_st = sub.add_parser("status", help="Inspect stored engrams and circuit-breaker status")
    p_st.add_argument("--state", default="caspian_state.pkl", help="Path to saved runtime state")
    p_st.set_defaults(func=_cmd_status)

    p_demo = sub.add_parser("demo", help="Run end-to-end demo on bundled sample telemetry CSVs")
    p_demo.add_argument("--sample-dir", default="examples/sample_telemetry")
    p_demo.set_defaults(func=_cmd_demo)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
