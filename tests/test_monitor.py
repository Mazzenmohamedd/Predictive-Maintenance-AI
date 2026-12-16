import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config
import predict
from api import monitor, database

needs_data = pytest.mark.skipif(not (config.DATA_DIR / "FD001").exists(), reason="run download_data.py first")


@pytest.fixture
def fresh_monitor(tmp_path, monkeypatch):
    """A temporary database and no run going; stops whatever run the test started."""
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test_monitor.db")
    monitor._stop_event.clear()
    monitor._state.update({"running": False, "run_id": None, "dataset": None, "model": None,
                           "speed": None, "engines": {}, "error": None})
    yield
    monitor.stop_monitor()
    if monitor._thread and monitor._thread.is_alive():
        monitor._thread.join(timeout=30)
    monitor._stop_event.clear()
    monitor._state.update({"running": False, "run_id": None, "engines": {}, "error": None})


@pytest.fixture
def setup_monitor(fresh_monitor, monkeypatch):
    """Fake engine data: 2 engines of 2 cycles, so the logic is tested without the models
    (and without the precomputed RUL file, so the fake predictions below are used)."""
    monkeypatch.setattr(predict, "load_precomputed", lambda: None)
    monkeypatch.setattr(
        predict,
        "engine_ids",
        lambda dataset: [1, 2],
    )

    monkeypatch.setattr(
        predict,
        "engine_windows",
        lambda dataset, engine: np.zeros(
            (2, config.WINDOW_SIZE, 3),
            dtype=np.float32,
        ),
    )


def wait_until_stopped(timeout=5):
    """Wait until the monitoring background thread finishes."""
    start = time.time()

    while time.time() - start < timeout:
        if not monitor.get_status()["running"]:
            return True
        time.sleep(0.05)

    return False


def test_start_monitor(setup_monitor, monkeypatch):
    monkeypatch.setattr(
        predict,
        "predict_windows",
        lambda batch, dataset, model: np.full(len(batch), 100.0),
    )

    result = monitor.start_monitor("FD001", "gru", 100)

    assert result["running"] is True
    assert result["run_id"] is not None

    assert wait_until_stopped()

    status = monitor.get_status()

    assert status["running"] is False
    assert len(status["engines"]) == 2
    assert status["counts"]["Healthy"] == 2
    assert status["error"] is None


def test_cannot_start_two_monitors(setup_monitor, monkeypatch):
    monkeypatch.setattr(
        predict,
        "predict_windows",
        lambda batch, dataset, model: np.full(len(batch), 100.0),
    )

    monitor.start_monitor("FD001", "gru", 0.01)

    with pytest.raises(RuntimeError):
        monitor.start_monitor("FD001", "gru", 1)


def test_stop_monitor(setup_monitor, monkeypatch):
    monkeypatch.setattr(
        predict,
        "predict_windows",
        lambda batch, dataset, model: np.full(len(batch), 100.0),
    )

    monitor.start_monitor("FD001", "gru", 0.01)

    result = monitor.stop_monitor()

    assert result["running"] is True
    assert wait_until_stopped()

    assert monitor.get_status()["running"] is False


def test_monitor_creates_alerts(setup_monitor, monkeypatch):
    monkeypatch.setattr(
        predict,
        "predict_windows",
        lambda batch, dataset, model: np.full(len(batch), 10.0),
    )

    monitor.start_monitor("FD001", "gru", 100)

    assert wait_until_stopped()

    events = monitor.get_events()

    assert len(events) == 2
    assert all(event["status"] == "Critical" for event in events)


def test_invalid_dataset(setup_monitor):
    with pytest.raises(ValueError):
        monitor.start_monitor("INVALID", "gru", 1)


def test_invalid_model(setup_monitor):
    with pytest.raises(ValueError):
        monitor.start_monitor("FD001", "invalid", 1)


def test_invalid_speed(setup_monitor):
    with pytest.raises(ValueError):
        monitor.start_monitor("FD001", "gru", 0)


def test_run_is_recorded_in_the_database(setup_monitor, monkeypatch):
    monkeypatch.setattr(predict, "predict_windows", lambda batch, dataset, model: np.full(len(batch), 100.0))
    run_id = monitor.start_monitor("FD001", "gru", 100)["run_id"]
    assert wait_until_stopped()
    conn = database.connect()
    run = dict(conn.execute("SELECT * FROM monitor_runs WHERE id = ?", (run_id,)).fetchone())
    assert run["dataset"] == "FD001" and run["stopped_at"] is not None
    rows = database.get_rows(conn, "predictions")
    assert len(rows) == 4 and all(r["run_id"] == run_id for r in rows)     # 2 engines x 2 cycles


def test_an_old_database_gets_the_new_columns(tmp_path):
    import sqlite3
    old = sqlite3.connect(tmp_path / "old.db")
    old.execute("CREATE TABLE alerts (id INTEGER PRIMARY KEY AUTOINCREMENT, time TEXT, dataset TEXT, "
                "engine INTEGER, cycle INTEGER, model TEXT, rul REAL, status TEXT)")
    old.execute("INSERT INTO alerts (dataset, engine, status) VALUES ('FD001', 3, 'Warning')")
    old.commit()
    old.close()
    conn = database.connect(tmp_path / "old.db")
    row = dict(conn.execute("SELECT * FROM alerts").fetchone())
    assert row["engine"] == 3 and row["acknowledged"] == 0 and row["run_id"] is None


# ---------- through the API ----------

@pytest.fixture
def client(fresh_monitor):
    from fastapi.testclient import TestClient
    from api import main
    return TestClient(main.app)


def test_alerts_can_be_acknowledged(client):
    conn = database.connect()
    for engine, status in [(1, "Warning"), (2, "Critical"), (3, "Critical")]:
        database.save_prediction(conn, {"dataset": "FD001", "engine": engine, "cycle": 1, "model": "gru",
                                        "rul": 20.0, "status": status})
    database.save_prediction(conn, {"dataset": "FD002", "engine": 1, "cycle": 1, "model": "gru",
                                    "rul": 20.0, "status": "Critical"})
    assert client.get("/alerts/summary", params={"dataset": "FD001"}).json() == {
        "Warning": {"seen": 0, "unseen": 1}, "Critical": {"seen": 0, "unseen": 2}}

    critical = client.get("/alerts", params={"dataset": "FD001", "engine": 2}).json()[0]
    r = client.patch(f"/alerts/{critical['id']}")
    assert r.status_code == 200 and r.json() == {"id": critical["id"], "acknowledged": True}
    assert client.get("/alerts", params={"engine": 2, "dataset": "FD001"}).json()[0]["acknowledged"] == 1
    assert client.get("/alerts/summary", params={"dataset": "FD001"}).json()["Critical"] == {"seen": 1, "unseen": 1}
    assert client.get("/alerts/summary").json()["Critical"] == {"seen": 1, "unseen": 2}    # all datasets

    assert client.patch("/alerts/9999").status_code == 404

    ids = [a["id"] for a in client.get("/alerts").json()]                 # mark many at once
    assert client.patch("/alerts", json={"ids": ids + [9999]}).json() == {"acknowledged": len(ids)}
    assert client.get("/alerts/summary").json() == {"Warning": {"seen": 1, "unseen": 0},
                                                    "Critical": {"seen": 3, "unseen": 0}}
    assert client.get("/alerts/summary", params={"dataset": "FD003"}).status_code == 404


def test_monitor_endpoints_check_their_input(client):
    assert client.post("/monitor/start", json={"dataset": "FD003"}).status_code == 404
    assert client.post("/monitor/start", json={"dataset": "FD001", "model": "xgb"}).status_code == 422
    assert client.post("/monitor/start", json={"dataset": "FD001", "speed": 0}).status_code == 422
    assert client.get("/monitor/events", params={"since_id": -1}).status_code == 422
    assert client.post("/monitor/stop").json()["running"] is False


@needs_data
def test_real_run_ends_at_the_fleet_prediction(client):
    """The acceptance test of the task: a full FD001 run with the real model ends with the same RUL as
    /fleet for every engine, and makes exactly one alert per status change."""
    run_id = client.post("/monitor/start", json={"dataset": "FD001", "speed": 10_000}).json()["run_id"]
    assert client.post("/monitor/start", json={"dataset": "FD001"}).status_code == 409
    assert client.get("/datasets").status_code == 200                 # the API still answers meanwhile
    assert wait_until_stopped(timeout=300)

    status = client.get("/monitor/status").json()
    assert status["error"] is None and status["run_id"] == run_id
    fleet = {e["engine"]: e for e in predict.predict_fleet("FD001")}
    assert len(status["engines"]) == len(fleet) == sum(status["counts"].values())
    for e in status["engines"]:
        assert e["cycle"] == e["last_cycle"] == fleet[e["engine"]]["cycles"]
        assert e["rul"] == pytest.approx(fleet[e["engine"]]["rul"], abs=0.05)

    # replay the saved predictions: an alert is due when a non-Healthy status differs from the last alert
    conn = database.connect()
    rows = conn.execute("SELECT engine, status FROM predictions WHERE run_id = ? ORDER BY engine, cycle",
                        (run_id,)).fetchall()
    assert len(rows) == sum(e["cycles"] for e in fleet.values())     # one prediction per engine per cycle
    expected, last_alert = 0, {}
    for row in rows:
        if row["status"] != "Healthy" and last_alert.get(row["engine"]) != row["status"]:
            expected += 1
            last_alert[row["engine"]] = row["status"]
    events = client.get("/monitor/events").json()
    assert expected > 0 and len(events) == expected
    assert client.get("/monitor/events", params={"since_id": events[-1]["id"]}).json() == []


@needs_data
def test_real_run_can_be_stopped_and_restarted(client):
    first = client.post("/monitor/start", json={"dataset": "FD001", "speed": 5}).json()["run_id"]
    time.sleep(0.5)
    client.post("/monitor/stop")
    assert wait_until_stopped(timeout=30)
    cycles = [e["cycle"] for e in client.get("/monitor/status").json()["engines"]]
    assert 0 < max(cycles) < 20                                       # stopped early, not at the end

    second = client.post("/monitor/start", json={"dataset": "FD001", "speed": 5}).json()["run_id"]
    assert second != first
    client.post("/monitor/stop")
    assert wait_until_stopped(timeout=30)
