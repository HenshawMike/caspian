"""Unit and end-to-end tests for Caspian Application SDK and CLI."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from caspian_app.cli import main as cli_main
from caspian_app.firewall import SemanticFirewallViolation, assert_semantic_purity
from caspian_app.runtime import CaspianAppRuntime
from caspian_app.telemetry import load_telemetry, save_telemetry_csv

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "examples" / "sample_telemetry"


def test_01_semantic_firewall_blocks_forbidden_labels(tmp_path: Path):
    with pytest.raises(SemanticFirewallViolation):
        assert_semantic_purity({"reward": 1.0, "x_0": 0.2})

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("x_0,reward,action,x_next_0\n0.1,1.0,0,0.2\n", encoding="utf-8")
    with pytest.raises(SemanticFirewallViolation):
        load_telemetry(bad_csv)


def test_02_csv_and_json_telemetry_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(123)
    X = rng.normal(size=(10, 4))
    A = rng.integers(0, 3, size=10)
    Xn = X + 0.1 * rng.normal(size=(10, 4))
    dE = rng.normal(size=10)

    csv_p = save_telemetry_csv(tmp_path / "t.csv", X, A, Xn, dE)
    b_csv = load_telemetry(csv_p)
    assert b_csv.n_steps == 10 and b_csv.in_dim == 4
    assert np.allclose(b_csv.X_t, X, atol=1e-5)

    json_p = tmp_path / "t.json"
    json_p.write_text(
        json.dumps({"X_t": X.tolist(), "A_t": A.tolist(), "X_next": Xn.tolist(), "dE": dE.tolist()}),
        encoding="utf-8",
    )
    b_json = load_telemetry(json_p)
    assert b_json.n_steps == 10 and np.allclose(b_json.X_next, Xn)


def test_03_sdk_learn_adapt_monitor_and_persistence(tmp_path: Path):
    src = load_telemetry(SAMPLE_DIR / "source_cluster_a.csv")
    tgt = load_telemetry(SAMPLE_DIR / "target_shifted.csv")
    noniso = load_telemetry(SAMPLE_DIR / "target_noniso.csv")
    clean = load_telemetry(SAMPLE_DIR / "live_clean.csv")
    drift = load_telemetry(SAMPLE_DIR / "live_drift.csv")

    rt = CaspianAppRuntime(in_dim=src.in_dim, n_latent=4, n_actions=5, seed=77701)
    r_learn = rt.learn("cluster_a", src)
    assert r_learn["engram_count"] == 1

    r_shift = rt.adapt("cluster_b", tgt, source_label="cluster_a")
    assert r_shift.engram_count == 2

    r_noniso = rt.adapt("cluster_c", noniso, source_label="cluster_a")
    assert r_noniso.decision_action in ("REJECT", "RECONSTRUCT", "ABSTAIN")

    state_p = rt.save(tmp_path / "state.pkl")
    rt2 = CaspianAppRuntime.load(state_p)
    assert set(rt2.status()["worlds"].keys()) == {"cluster_a", "cluster_b", "cluster_c"}

    st_clean = rt2.monitor("cluster_a", clean, reset=True)
    assert st_clean.tripped is False
    assert st_clean.status == "NOMINAL"

    st_drift = rt2.monitor("cluster_a", drift, reset=True)
    assert st_drift.tripped is True
    assert st_drift.status == "TRIPPED_FALLBACK_RECONSTRUCT"


def test_04_cli_end_to_end(tmp_path: Path):
    state_p = str(tmp_path / "cli_state.pkl")
    assert cli_main(["learn", "--data", str(SAMPLE_DIR / "source_cluster_a.csv"), "--world", "cluster_a", "--state", state_p, "--overwrite"]) == 0
    assert cli_main(["adapt", "--data", str(SAMPLE_DIR / "target_shifted.csv"), "--world", "cluster_b", "--source", "cluster_a", "--state", state_p]) == 0
    assert cli_main(["monitor", "--data", str(SAMPLE_DIR / "live_clean.csv"), "--world", "cluster_a", "--state", state_p, "--fail-on-trip"]) == 0
    assert cli_main(["monitor", "--data", str(SAMPLE_DIR / "live_drift.csv"), "--world", "cluster_a", "--state", state_p, "--fail-on-trip"]) == 2
    assert cli_main(["status", "--state", state_p]) == 0
    assert cli_main(["demo", "--sample-dir", str(SAMPLE_DIR)]) == 0


def test_05_linux_proc_telemetry_record_and_watch(tmp_path: Path):
    if not Path("/proc/stat").exists():
        pytest.skip("Linux /proc filesystem not available")

    csv_p = tmp_path / "linux_live.csv"
    assert cli_main(["record-linux", "--steps", "8", "--interval", "0.05", "--out", str(csv_p)]) == 0
    batch = load_telemetry(csv_p)
    assert batch.n_steps == 8 and batch.in_dim == 8
    assert np.all(np.isfinite(batch.X_t)) and np.all(np.isfinite(batch.X_next))

    state_p = tmp_path / "linux_state.pkl"
    rc = cli_main([
        "watch-linux",
        "--world", "linux_test",
        "--state", str(state_p),
        "--baseline-steps", "20",
        "--watch-steps", "5",
        "--interval", "0.05",
    ])
    assert rc == 0
    assert state_p.exists()
    rt = CaspianAppRuntime.load(state_p)
    assert "linux_test" in rt.status()["worlds"]


def test_06_real_finance_spy_calm_vs_covid_crash(tmp_path: Path):
    spy_csv = Path(__file__).resolve().parent.parent / "examples" / "real_finance" / "spy_2018_2020.csv"
    assert spy_csv.exists()

    # Convert OHLCV CSV to Caspian telemetry CSV
    conv_csv = tmp_path / "spy_caspian.csv"
    assert cli_main(["finance-convert", "--csv", str(spy_csv), "--out", str(conv_csv), "--start", "2019-01-01", "--end", "2019-06-30"]) == 0
    b = load_telemetry(conv_csv)
    assert b.in_dim == 6 and b.n_steps > 50

    # Calm 2019 control stays NOMINAL (exit code 0 with --fail-on-trip)
    rc_calm = cli_main([
        "watch-finance",
        "--csv", str(spy_csv),
        "--world", "spy_calm",
        "--train-start", "2018-01-01",
        "--train-end", "2019-06-30",
        "--watch-start", "2019-07-01",
        "--watch-end", "2019-12-31",
        "--fail-on-trip",
    ])
    assert rc_calm == 0

    # Real 2020 COVID crash trips circuit breaker (exit code 2 with --fail-on-trip)
    rc_crash = cli_main([
        "watch-finance",
        "--csv", str(spy_csv),
        "--world", "spy_2020",
        "--train-start", "2018-01-01",
        "--train-end", "2019-12-31",
        "--watch-start", "2020-01-01",
        "--watch-end", "2020-04-30",
        "--fail-on-trip",
    ])
    assert rc_crash == 2
