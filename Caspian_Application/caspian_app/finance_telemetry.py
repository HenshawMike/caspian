"""Financial OHLCV CSV adapter for Caspian Application (zero external dependencies).

Converts any standard Date,Open,High,Low,Close,Volume CSV (Yahoo Finance, Stooq,
Binance, TradingView, etc.) into 6 stationary, unlabeled numerical channels:
  x_0: 1-bar log return
  x_1: 5-bar log return
  x_2: intraday high-low range fraction (High - Low) / Close
  x_3: open-to-close body fraction (Close - Open) / Open
  x_4: 10-bar rolling realized volatility
  x_5: log volume ratio relative to 20-bar rolling average

Standardization is fit strictly on the baseline window (zero future lookahead).
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from caspian_app.telemetry import TelemetryBatch


@dataclass
class OHLCVSeries:
    dates: List[str]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray


@dataclass
class FinanceWindow:
    dates: List[str]
    raw_returns: np.ndarray
    batch: TelemetryBatch
    mu: np.ndarray
    std: np.ndarray


def load_ohlcv_csv(path: str | Path) -> OHLCVSeries:
    """Load a standard OHLCV CSV file (case-insensitive headers)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"OHLCV CSV not found: {p}")

    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"OHLCV CSV has no header: {p}")
        col_map = {c.strip().lower(): c for c in reader.fieldnames}
        for req in ("date", "open", "high", "low", "close"):
            if req not in col_map:
                raise ValueError(f"Missing required column {req!r} in {p}; found {reader.fieldnames}")
        vol_col = col_map.get("volume")

        dates, o, h, l, c, v = [], [], [], [], [], []
        for row in reader:
            try:
                ov = float(row[col_map["open"]])
                hv = float(row[col_map["high"]])
                lv = float(row[col_map["low"]])
                cv = float(row[col_map["close"]])
                vv = float(row[vol_col]) if vol_col and row[vol_col] not in ("", None) else 0.0
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(x) for x in (ov, hv, lv, cv, vv)) or ov <= 0 or cv <= 0:
                continue
            dates.append(str(row[col_map["date"]]).strip())
            o.append(ov)
            h.append(hv)
            l.append(lv)
            c.append(cv)
            v.append(max(0.0, vv))

    if len(dates) < 25:
        raise ValueError(f"Need at least 25 valid OHLCV bars in {p}; got {len(dates)}.")
    return OHLCVSeries(
        dates=dates,
        open=np.asarray(o, dtype=np.float64),
        high=np.asarray(h, dtype=np.float64),
        low=np.asarray(l, dtype=np.float64),
        close=np.asarray(c, dtype=np.float64),
        volume=np.asarray(v, dtype=np.float64),
    )


def compute_stationary_features(series: OHLCVSeries) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Compute 6 stationary features starting at bar index 20 (zero lookahead)."""
    n = len(series.dates)
    c = series.close
    o = series.open
    h = series.high
    l = series.low
    v = series.volume

    log_ret1 = np.zeros(n, dtype=np.float64)
    log_ret1[1:] = np.log(c[1:] / c[:-1])

    log_ret5 = np.zeros(n, dtype=np.float64)
    log_ret5[5:] = np.log(c[5:] / c[:-5])

    hl_range = (h - l) / c
    oc_body = (c - o) / o

    feats = []
    out_dates = []
    raw_rets = []
    for i in range(20, n):
        vol10 = float(np.std(log_ret1[i - 9 : i + 1]))
        mean_v20 = float(np.mean(v[i - 19 : i + 1]))
        log_v_ratio = math.log((v[i] + 1.0) / (mean_v20 + 1.0))
        feats.append([log_ret1[i], log_ret5[i], hl_range[i], oc_body[i], vol10, log_v_ratio])
        out_dates.append(series.dates[i])
        raw_rets.append(float(log_ret1[i]))

    return out_dates, np.asarray(feats, dtype=np.float64), np.asarray(raw_rets, dtype=np.float64)


def build_finance_window(
    series: OHLCVSeries,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    mu: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
) -> FinanceWindow:
    """Slice a date range into standardized (X_t, 0, X_next, dE) transitions.

    If `mu` and `std` are omitted, they are fit strictly on the sliced window.
    Pass the baseline `(mu, std)` when constructing a watch/evaluation window
    to guarantee zero future lookahead.
    """
    dates, feats, raw_rets = compute_stationary_features(series)
    idx = [
        i
        for i, dt in enumerate(dates)
        if (start_date is None or dt >= start_date) and (end_date is None or dt <= end_date)
    ]
    if len(idx) < 2:
        raise ValueError(f"Date slice [{start_date}, {end_date}] has fewer than 2 bars (got {len(idx)}).")

    f_sub = feats[idx]
    d_sub = [dates[i] for i in idx]
    r_sub = raw_rets[idx]

    if mu is None or std is None:
        mu_fit = np.mean(f_sub, axis=0)
        std_fit = np.maximum(np.std(f_sub, axis=0), 1e-6)
    else:
        mu_fit = np.asarray(mu, dtype=np.float64)
        std_fit = np.maximum(np.asarray(std, dtype=np.float64), 1e-6)

    z = (f_sub - mu_fit) / std_fit
    X_t = z[:-1]
    X_next = z[1:]
    A_t = np.zeros(len(X_t), dtype=np.int64)
    dE = r_sub[1:]  # Next-bar realized log return

    return FinanceWindow(
        dates=d_sub[1:],
        raw_returns=r_sub[1:],
        batch=TelemetryBatch(X_t=X_t, A_t=A_t, X_next=X_next, dE=dE),
        mu=mu_fit,
        std=std_fit,
    )
