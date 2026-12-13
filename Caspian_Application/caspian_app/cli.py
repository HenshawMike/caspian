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

import numpy as np

from caspian_app.finance_telemetry import build_finance_window, load_ohlcv_csv
from caspian_app.linux_telemetry import LinuxTelemetryCollector
from caspian_app.runtime import CaspianAppRuntime
from caspian_app.telemetry import TelemetryBatch, load_telemetry, save_telemetry_csv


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


def _cmd_recommend(args: argparse.Namespace) -> int:
    rt = CaspianAppRuntime.load(args.state)
    obs = [float(v.strip()) for v in args.obs.split(",") if v.strip()]
    res = rt.recommend(args.world, obs, horizon=args.horizon, beta_uncertainty=args.beta)
    print(json.dumps(res, indent=2))
    return 2 if res.get("circuit_breaker_tripped") else 0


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


def _cmd_record_linux(args: argparse.Namespace) -> int:
    collector = LinuxTelemetryCollector(interval_sec=args.interval)
    batch = collector.collect_batch(args.steps)
    out_p = save_telemetry_csv(args.out, batch.X_t, batch.A_t, batch.X_next, batch.dE)
    print(
        json.dumps(
            {
                "recorded_steps": batch.n_steps,
                "in_dim": batch.in_dim,
                "interval_sec": args.interval,
                "out_path": str(out_p),
            },
            indent=2,
        )
    )
    return 0


def _cmd_watch_linux(args: argparse.Namespace) -> int:
    collector = LinuxTelemetryCollector(interval_sec=args.interval)
    state_p = Path(args.state)

    if args.baseline_steps > 0 or not state_p.exists():
        n_base = max(20, args.baseline_steps)
        print(f"[caspian] Learning live Linux baseline ({n_base} steps @ {args.interval:.2f}s)...", flush=True)
        base_batch = collector.collect_batch(n_base)
        rt = CaspianAppRuntime(
            in_dim=base_batch.in_dim,
            n_latent=args.n_latent,
            n_actions=1,
            seed=args.seed,
            cb_slack=args.cb_slack,
            cb_threshold=args.cb_threshold,
        )
        learn_res = rt.learn(args.world, base_batch)
        rt.save(state_p)
        print(
            f"[caspian] Baseline learned: world={args.world} rmse={learn_res['one_step_rmse']:.4f} "
            f"state={state_p} ({state_p.stat().st_size} B)",
            flush=True,
        )
    else:
        rt = CaspianAppRuntime.load(state_p)
        collector.prime()
        print(f"[caspian] Loaded baseline state={state_p} for world={args.world}", flush=True)

    rt.system.circuit_breaker.reset()
    eid = rt.system.engram_registry[args.world]
    tripped_any = False

    print(f"[caspian] Watching live Linux telemetry ({args.watch_steps} steps)...", flush=True)
    for step in range(1, args.watch_steps + 1):
        do_stress = args.inject_stress_at is not None and step >= args.inject_stress_at
        xt, a, xn, de = collector.next_transition(stress_burst=do_stress)
        st = rt.monitor(
            args.world,
            TelemetryBatch(
                X_t=xt.reshape(1, -1),
                A_t=np.array([a], dtype=np.int64),
                X_next=xn.reshape(1, -1),
                dE=np.array([de], dtype=np.float64),
            ),
            reset=False,
        )
        tag = " [STRESS]" if do_stress else ""
        print(
            f"  step={step:03d}{tag} | cpu_u={xn[0]:.2f} cpu_s={xn[1]:.2f} mem={xn[3]:.2f} load1={xn[5]:.2f} "
            f"| cusum={st.cusum_stat:6.2f} peak={st.peak_cusum:6.2f} | {st.status}",
            flush=True,
        )
        if st.tripped:
            tripped_any = True

    final = rt.system.circuit_breaker.state()
    print(
        json.dumps(
            {
                "world": args.world,
                "engram_id": eid,
                "steps_watched": final.steps_monitored,
                "status": final.status,
                "tripped": final.tripped,
                "step_tripped": final.step_tripped,
                "peak_cusum": final.peak_cusum,
            },
            indent=2,
        )
    )
    return 2 if (args.fail_on_trip and tripped_any) else 0


def _cmd_finance_convert(args: argparse.Namespace) -> int:
    series = load_ohlcv_csv(args.csv)
    win = build_finance_window(series, start_date=args.start, end_date=args.end)
    out_p = save_telemetry_csv(args.out, win.batch.X_t, win.batch.A_t, win.batch.X_next, win.batch.dE)
    print(
        json.dumps(
            {
                "source_csv": args.csv,
                "out_csv": str(out_p),
                "transitions": win.batch.n_steps,
                "in_dim": win.batch.in_dim,
                "first_date": win.dates[0],
                "last_date": win.dates[-1],
            },
            indent=2,
        )
    )
    return 0


def _cmd_watch_finance(args: argparse.Namespace) -> int:
    series = load_ohlcv_csv(args.csv)
    train_win = build_finance_window(series, start_date=args.train_start, end_date=args.train_end)
    watch_win = build_finance_window(
        series,
        start_date=args.watch_start,
        end_date=args.watch_end,
        mu=train_win.mu,
        std=train_win.std,
    )

    rt = CaspianAppRuntime(
        in_dim=train_win.batch.in_dim,
        n_latent=args.n_latent,
        n_actions=1,
        seed=args.seed,
        cb_slack=args.cb_slack,
        cb_threshold=args.cb_threshold,
    )
    learn_res = rt.learn(args.world, train_win.batch)
    if args.state:
        rt.save(args.state)

    rt.system.circuit_breaker.reset()
    first_trip_date: Optional[str] = None
    first_trip_step: Optional[int] = None
    alerts: List[dict] = []

    for i in range(watch_win.batch.n_steps):
        st = rt.monitor(
            args.world,
            TelemetryBatch(
                X_t=watch_win.batch.X_t[i : i + 1],
                A_t=watch_win.batch.A_t[i : i + 1],
                X_next=watch_win.batch.X_next[i : i + 1],
                dE=watch_win.batch.dE[i : i + 1],
            ),
            reset=False,
        )
        if st.tripped and first_trip_date is None:
            first_trip_date = watch_win.dates[i]
            first_trip_step = i + 1
        if args.verbose or (st.tripped and len(alerts) < 5):
            alerts.append(
                {
                    "step": i + 1,
                    "date": watch_win.dates[i],
                    "log_return_pct": round(float(watch_win.raw_returns[i]) * 100.0, 2),
                    "cusum": st.cusum_stat,
                    "status": st.status,
                }
            )

    final = rt.system.circuit_breaker.state()
    out = {
        "world": args.world,
        "csv": args.csv,
        "train_range": f"{train_win.dates[0]} to {train_win.dates[-1]} ({train_win.batch.n_steps} bars)",
        "train_one_step_rmse": learn_res["one_step_rmse"],
        "watch_range": f"{watch_win.dates[0]} to {watch_win.dates[-1]} ({watch_win.batch.n_steps} bars)",
        "status": final.status,
        "tripped": final.tripped,
        "first_trip_date": first_trip_date,
        "first_trip_step": first_trip_step,
        "peak_cusum": final.peak_cusum,
        "sample_events": alerts,
    }
    print(json.dumps(out, indent=2))
    return 2 if (args.fail_on_trip and final.tripped) else 0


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

    p_rec_act = sub.add_parser("recommend", help="Recommend an action for a current observation via AutonomousPlanner")
    p_rec_act.add_argument("--state", default="caspian_state.pkl", help="Path to saved runtime state")
    p_rec_act.add_argument("--world", required=True, help="World label inside state file")
    p_rec_act.add_argument("--obs", required=True, help="Comma-separated observation vector (e.g. '0.1,-0.2,...')")
    p_rec_act.add_argument("--horizon", type=int, default=3)
    p_rec_act.add_argument("--beta", type=float, default=1.0)
    p_rec_act.set_defaults(func=_cmd_recommend)

    p_demo = sub.add_parser("demo", help="Run end-to-end demo on bundled sample telemetry CSVs")
    p_demo.add_argument("--sample-dir", default="examples/sample_telemetry")
    p_demo.set_defaults(func=_cmd_demo)

    p_rec = sub.add_parser("record-linux", help="Record live Linux /proc telemetry to a Caspian CSV file")
    p_rec.add_argument("--steps", type=int, default=60)
    p_rec.add_argument("--interval", type=float, default=0.2)
    p_rec.add_argument("--out", default="linux_telemetry.csv")
    p_rec.set_defaults(func=_cmd_record_linux)

    p_watch = sub.add_parser("watch-linux", help="Learn live Linux baseline and monitor for real-time drift")
    p_watch.add_argument("--world", default="linux_host")
    p_watch.add_argument("--state", default="linux_state.pkl")
    p_watch.add_argument("--baseline-steps", type=int, default=40, help="Baseline steps to learn (0 to reuse saved state)")
    p_watch.add_argument("--watch-steps", type=int, default=25, help="Live monitoring steps")
    p_watch.add_argument("--interval", type=float, default=0.2, help="Sampling interval in seconds")
    p_watch.add_argument("--n-latent", type=int, default=4)
    p_watch.add_argument("--seed", type=int, default=0)
    p_watch.add_argument("--cb-slack", type=float, default=1.5)
    p_watch.add_argument("--cb-threshold", type=float, default=18.0)
    p_watch.add_argument("--inject-stress-at", type=int, default=None, help="Optional step to inject a real CPU load spike")
    p_watch.add_argument("--fail-on-trip", action="store_true", help="Exit with code 2 if circuit breaker trips")
    p_watch.set_defaults(func=_cmd_watch_linux)

    p_fconv = sub.add_parser("finance-convert", help="Convert a standard OHLCV CSV into Caspian telemetry CSV")
    p_fconv.add_argument("--csv", required=True, help="Input OHLCV CSV (Date,Open,High,Low,Close,Volume)")
    p_fconv.add_argument("--out", required=True, help="Output Caspian CSV path")
    p_fconv.add_argument("--start", default=None, help="Optional start date YYYY-MM-DD")
    p_fconv.add_argument("--end", default=None, help="Optional end date YYYY-MM-DD")
    p_fconv.set_defaults(func=_cmd_finance_convert)

    p_fwatch = sub.add_parser("watch-finance", help="Learn a historical market baseline and detect regime breaks")
    p_fwatch.add_argument("--csv", required=True, help="Input OHLCV CSV")
    p_fwatch.add_argument("--world", default="market_baseline")
    p_fwatch.add_argument("--train-start", default=None)
    p_fwatch.add_argument("--train-end", required=True)
    p_fwatch.add_argument("--watch-start", required=True)
    p_fwatch.add_argument("--watch-end", default=None)
    p_fwatch.add_argument("--state", default=None, help="Optional path to save learned state")
    p_fwatch.add_argument("--n-latent", type=int, default=4)
    p_fwatch.add_argument("--seed", type=int, default=0)
    p_fwatch.add_argument("--cb-slack", type=float, default=1.5)
    p_fwatch.add_argument("--cb-threshold", type=float, default=18.0)
    p_fwatch.add_argument("--verbose", action="store_true")
    p_fwatch.add_argument("--fail-on-trip", action="store_true")
    p_fwatch.set_defaults(func=_cmd_watch_finance)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
