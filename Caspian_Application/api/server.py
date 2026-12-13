"""Thin FastAPI backend for Caspian Mission Control UI."""
from __future__ import annotations

import asyncio
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from caspian_app.finance_telemetry import build_finance_window, load_ohlcv_csv
from caspian_app.firewall import SemanticFirewallViolation
from caspian_app.linux_telemetry import LinuxTelemetryCollector
from caspian_app.runtime import CaspianAppRuntime
from caspian_app.telemetry import TelemetryBatch, load_telemetry

APP_ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = APP_ROOT / "state.pkl"
SAMPLE_DIR = APP_ROOT / "examples" / "sample_telemetry"
FINANCE_DIR = APP_ROOT / "examples" / "real_finance"

PRESET_TELEMETRY = {
    "source_cluster_a": SAMPLE_DIR / "source_cluster_a.csv",
    "target_shifted": SAMPLE_DIR / "target_shifted.csv",
    "target_noniso": SAMPLE_DIR / "target_noniso.csv",
    "live_clean": SAMPLE_DIR / "live_clean.csv",
    "live_drift": SAMPLE_DIR / "live_drift.csv",
}

PRESET_FINANCE = {
    "spy_2018_2020": FINANCE_DIR / "spy_2018_2020.csv",
    "btc_2019_2021": FINANCE_DIR / "btc_2019_2021.csv",
}

app = FastAPI(title="Caspian Mission Control API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_linux_stress_remaining = 0


def _load_or_init_runtime() -> Optional[CaspianAppRuntime]:
    if STATE_PATH.exists():
        return CaspianAppRuntime.load(STATE_PATH)
    return None


async def _load_uploaded_or_preset(file: Optional[UploadFile], preset: Optional[str]) -> TelemetryBatch:
    if preset:
        if preset not in PRESET_TELEMETRY:
            raise HTTPException(status_code=400, detail=f"Unknown preset {preset!r}")
        return load_telemetry(PRESET_TELEMETRY[preset])
    if file is None:
        raise HTTPException(status_code=400, detail="Provide either an uploaded file or a preset name.")
    suffix = Path(file.filename or "upload.csv").suffix.lower() or ".csv"
    data = await file.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            return load_telemetry(tmp.name)
        except SemanticFirewallViolation as e:
            raise HTTPException(status_code=422, detail=f"Semantic Firewall violation: {e}") from e
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e)) from e


@app.get("/api/status")
def get_status() -> Dict[str, Any]:
    rt = _load_or_init_runtime()
    if rt is None:
        return {
            "initialized": False,
            "state_path": str(STATE_PATH),
            "state_bytes": 0,
            "worlds": {},
            "engram_count": 0,
            "in_dim": 8,
            "n_actions": 5,
            "engine_mode": "phase19g_default",
            "circuit_breaker_status": "NOMINAL",
            "peak_cusum": 0.0,
            "semantic_firewall": "ACTIVE (0 violations)",
        }
    st = rt.status()
    st["initialized"] = True
    st["state_path"] = str(STATE_PATH)
    st["state_bytes"] = STATE_PATH.stat().st_size
    st["semantic_firewall"] = "ACTIVE (0 violations)"
    return st


@app.post("/api/learn")
async def api_learn(
    world_label: str = Form("cluster_a"),
    preset: Optional[str] = Form(None),
    overwrite: bool = Form(True),
    file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    batch = await _load_uploaded_or_preset(file, preset)
    n_actions = max(int(batch.A_t.max()) + 1, 5) if batch.A_t.max() > 0 else 1
    if STATE_PATH.exists() and not overwrite:
        rt = CaspianAppRuntime.load(STATE_PATH)
    else:
        rt = CaspianAppRuntime(in_dim=batch.in_dim, n_latent=4, n_actions=n_actions, seed=0)
    res = rt.learn(world_label, batch)
    rt.save(STATE_PATH)
    res["state_bytes"] = STATE_PATH.stat().st_size
    res["worlds"] = dict(rt.system.engram_registry)
    return res


@app.post("/api/adapt")
async def api_adapt(
    world_label: str = Form("cluster_b"),
    source_label: Optional[str] = Form(None),
    preset: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    rt = _load_or_init_runtime()
    if rt is None:
        raise HTTPException(status_code=400, detail="No source world learned yet. Run Learn first.")
    batch = await _load_uploaded_or_preset(file, preset)
    try:
        res = rt.adapt(world_label, batch, source_label=source_label or None)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    rt.save(STATE_PATH)
    out = asdict(res)
    out["state_bytes"] = STATE_PATH.stat().st_size
    out["worlds"] = dict(rt.system.engram_registry)
    return out


class RecommendRequest(BaseModel):
    world_label: str
    x_t: List[float]
    horizon: int = 3
    beta_uncertainty: float = 1.0


@app.post("/api/recommend")
def api_recommend(req: RecommendRequest) -> Dict[str, Any]:
    rt = _load_or_init_runtime()
    if rt is None:
        raise HTTPException(status_code=400, detail="No learned state found.")
    try:
        return rt.recommend(req.world_label, req.x_t, horizon=req.horizon, beta_uncertainty=req.beta_uncertainty)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.get("/api/sample-row")
def api_sample_row(preset: str = "source_cluster_a", index: int = 0) -> Dict[str, Any]:
    if preset not in PRESET_TELEMETRY:
        raise HTTPException(status_code=400, detail=f"Unknown preset {preset!r}")
    batch = load_telemetry(PRESET_TELEMETRY[preset])
    idx = index % batch.n_steps
    return {
        "preset": preset,
        "index": idx,
        "x_t": [round(float(v), 5) for v in batch.X_t[idx]],
        "in_dim": batch.in_dim,
    }


@app.post("/api/monitor")
async def api_monitor(
    world_label: str = Form("cluster_a"),
    preset: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    rt = _load_or_init_runtime()
    if rt is None:
        raise HTTPException(status_code=400, detail="No learned state found.")
    batch = await _load_uploaded_or_preset(file, preset)
    try:
        rt.system.circuit_breaker.reset()
        trace = []
        for i in range(batch.n_steps):
            st = rt.monitor(
                world_label,
                TelemetryBatch(
                    X_t=batch.X_t[i : i + 1],
                    A_t=batch.A_t[i : i + 1],
                    X_next=batch.X_next[i : i + 1],
                    dE=batch.dE[i : i + 1],
                ),
                reset=False,
            )
            trace.append({"step": i + 1, "cusum": st.cusum_stat, "status": st.status})
        rt.save(STATE_PATH)
        final = rt.system.circuit_breaker.state()
        return {
            "world_label": world_label,
            "status": final.status,
            "tripped": final.tripped,
            "step_tripped": final.step_tripped,
            "peak_cusum": final.peak_cusum,
            "threshold": rt.system.circuit_breaker.threshold,
            "trace": trace,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/breaker/reset")
def api_breaker_reset() -> Dict[str, Any]:
    rt = _load_or_init_runtime()
    if rt is not None:
        rt.system.circuit_breaker.reset()
        rt.save(STATE_PATH)
    return {"status": "NOMINAL", "tripped": False}


@app.post("/api/finance/watch")
async def api_finance_watch(
    preset: Optional[str] = Form("spy_2018_2020"),
    train_start: Optional[str] = Form("2018-01-01"),
    train_end: str = Form("2019-12-31"),
    watch_start: str = Form("2020-01-01"),
    watch_end: Optional[str] = Form("2020-04-30"),
    file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    try:
        if file is not None:
            data = await file.read()
            with tempfile.NamedTemporaryFile(suffix=".csv", delete=True) as tmp:
                tmp.write(data)
                tmp.flush()
                series = load_ohlcv_csv(tmp.name)
            label = file.filename or "uploaded.csv"
        else:
            if preset not in PRESET_FINANCE:
                raise HTTPException(status_code=400, detail=f"Unknown finance preset {preset!r}")
            series = load_ohlcv_csv(PRESET_FINANCE[preset])
            label = preset

        train_win = build_finance_window(series, start_date=train_start or None, end_date=train_end)
        watch_win = build_finance_window(
            series,
            start_date=watch_start,
            end_date=watch_end or None,
            mu=train_win.mu,
            std=train_win.std,
        )
        rt = CaspianAppRuntime(in_dim=train_win.batch.in_dim, n_latent=4, n_actions=1, seed=0)
        learn_res = rt.learn(label, train_win.batch)
        rt.system.circuit_breaker.reset()

        trace = []
        first_trip_date: Optional[str] = None
        first_trip_step: Optional[int] = None
        for i in range(watch_win.batch.n_steps):
            st = rt.monitor(
                label,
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
            trace.append(
                {
                    "step": i + 1,
                    "date": watch_win.dates[i],
                    "return_pct": round(float(watch_win.raw_returns[i]) * 100.0, 2),
                    "cusum": st.cusum_stat,
                    "status": st.status,
                }
            )
        final = rt.system.circuit_breaker.state()
        return {
            "dataset": label,
            "train_range": f"{train_win.dates[0]} to {train_win.dates[-1]} ({train_win.batch.n_steps} bars)",
            "watch_range": f"{watch_win.dates[0]} to {watch_win.dates[-1]} ({watch_win.batch.n_steps} bars)",
            "train_rmse": learn_res["one_step_rmse"],
            "status": final.status,
            "tripped": final.tripped,
            "first_trip_date": first_trip_date,
            "first_trip_step": first_trip_step,
            "peak_cusum": final.peak_cusum,
            "threshold": rt.system.circuit_breaker.threshold,
            "trace": trace,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/linux/stress")
def api_linux_stress(ticks: int = 6) -> Dict[str, Any]:
    global _linux_stress_remaining
    _linux_stress_remaining = max(1, min(int(ticks), 20))
    return {"scheduled_stress_ticks": _linux_stress_remaining}


@app.get("/api/linux/stream")
async def api_linux_stream(baseline_steps: int = 25, interval: float = 0.25) -> StreamingResponse:
    async def event_gen():
        global _linux_stress_remaining
        collector = LinuxTelemetryCollector(interval_sec=max(0.1, min(interval, 1.0)))
        yield f"data: {json.dumps({'phase': 'learning', 'message': f'Learning {baseline_steps}-step Linux baseline...'})}\n\n"
        base_batch = await asyncio.to_thread(collector.collect_batch, max(20, baseline_steps))
        rt = CaspianAppRuntime(in_dim=base_batch.in_dim, n_latent=4, n_actions=1, seed=0)
        learn_res = rt.learn("linux_live", base_batch)
        rt.system.circuit_breaker.reset()
        yield f"data: {json.dumps({'phase': 'ready', 'rmse': learn_res['one_step_rmse'], 'threshold': 18.0})}\n\n"

        step = 0
        while True:
            step += 1
            do_stress = _linux_stress_remaining > 0
            if do_stress:
                _linux_stress_remaining -= 1
            xt, a, xn, de = await asyncio.to_thread(collector.next_transition, do_stress)
            st = rt.monitor(
                "linux_live",
                TelemetryBatch(
                    X_t=xt.reshape(1, -1),
                    A_t=np.array([a], dtype=np.int64),
                    X_next=xn.reshape(1, -1),
                    dE=np.array([de], dtype=np.float64),
                ),
                reset=False,
            )
            payload = {
                "phase": "watch",
                "step": step,
                "stress": do_stress,
                "cpu_u": round(float(xn[0]) * 100.0, 1),
                "cpu_s": round(float(xn[1]) * 100.0, 1),
                "mem": round(float(xn[3]) * 100.0, 1),
                "load1": round(float(xn[5]), 3),
                "cusum": st.cusum_stat,
                "peak_cusum": st.peak_cusum,
                "status": st.status,
                "tripped": st.tripped,
            }
            yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# Serve built React production UI (`ui/dist`) for the standalone desktop app
UI_DIST = APP_ROOT / "ui" / "dist"
if (UI_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(UI_DIST / "assets")), name="assets")


@app.get("/{full_path:path}")
def serve_ui(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found")
    candidate = UI_DIST / full_path
    if full_path and candidate.is_file():
        return FileResponse(str(candidate))
    index_file = UI_DIST / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file))
    raise HTTPException(status_code=404, detail="UI not built yet; run 'cd ui && npm run build'.")
