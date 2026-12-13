"""Backend FastAPI tests for Caspian Mission Control API."""
from __future__ import annotations

from fastapi.testclient import TestClient

from api.server import app

client = TestClient(app)


def test_api_learn_adapt_recommend_monitor_finance():
    # 1. Learn Cluster A
    r_learn = client.post("/api/learn", data={"world_label": "cluster_a", "preset": "source_cluster_a", "overwrite": "true"})
    assert r_learn.status_code == 200
    assert r_learn.json()["engram_count"] == 1

    # 2. Adapt shifted target -> ADAPT
    r_adapt = client.post(
        "/api/adapt",
        data={"world_label": "cluster_b", "source_label": "cluster_a", "preset": "target_shifted"},
    )
    assert r_adapt.status_code == 200
    assert r_adapt.json()["engram_count"] == 2

    # 3. Sample observation + Recommend Action
    r_row = client.get("/api/sample-row?preset=source_cluster_a&index=5")
    assert r_row.status_code == 200
    x_t = r_row.json()["x_t"]

    r_rec = client.post("/api/recommend", json={"world_label": "cluster_b", "x_t": x_t, "horizon": 3})
    assert r_rec.status_code == 200
    rec = r_rec.json()
    assert rec["status"] == "NOMINAL"
    assert rec["recommended_action"] in (0, 1, 2, 3, 4)
    assert len(rec["actions"]) == 5

    # 4. Monitor drift -> trips breaker, then Recommend locks out
    r_drift = client.post("/api/monitor", data={"world_label": "cluster_a", "preset": "live_drift"})
    assert r_drift.status_code == 200
    assert r_drift.json()["tripped"] is True

    r_rec_locked = client.post("/api/recommend", json={"world_label": "cluster_a", "x_t": x_t, "horizon": 3})
    assert r_rec_locked.status_code == 200
    assert r_rec_locked.json()["status"] == "SAFE_FALLBACK_REQUIRED"
    assert r_rec_locked.json()["recommended_action"] is None

    # Reset breaker cleanly
    assert client.post("/api/breaker/reset").status_code == 200

    # 5. Real S&P 500 2020 COVID crash
    r_fin = client.post(
        "/api/finance/watch",
        data={
            "preset": "spy_2018_2020",
            "train_start": "2018-01-01",
            "train_end": "2019-12-31",
            "watch_start": "2020-01-01",
            "watch_end": "2020-04-30",
        },
    )
    assert r_fin.status_code == 200
    fin = r_fin.json()
    assert fin["tripped"] is True
    assert fin["first_trip_date"] == "2020-02-25"

    # 6. Built React UI served at /
    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "CASPIAN" in r_ui.text
