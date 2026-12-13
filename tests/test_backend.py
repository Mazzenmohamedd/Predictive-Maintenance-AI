import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config
import predict
from api import database

needs_data = pytest.mark.skipif(not (config.DATA_DIR / "FD001").exists(), reason="run download_data.py first")


def fake_prediction(status, cycle=1, rul=50.0, engine=1):
    return {"dataset": "FD001", "engine": engine, "cycle": cycle, "model": "gru", "rul": rul, "status": status}


# ---------- health status ----------

@pytest.mark.parametrize("rul, status", [(0, "Critical"), (config.CRITICAL_RUL, "Critical"),
                                         (config.CRITICAL_RUL + 0.1, "Warning"), (config.WARNING_RUL, "Warning"),
                                         (config.WARNING_RUL + 0.1, "Healthy"), (125, "Healthy")])
def test_health_status_thresholds(rul, status):
    assert predict.health_status(rul) == status


# ---------- database ----------

def test_every_prediction_is_saved(tmp_path):
    conn = database.connect(tmp_path / "test.db")
    for cycle in range(1, 4):
        database.save_prediction(conn, fake_prediction("Healthy", cycle))
    assert len(database.get_rows(conn, "predictions")) == 3
    assert database.get_rows(conn, "alerts") == []          # Healthy never creates an alert


def test_alert_only_when_the_status_changes(tmp_path):
    conn = database.connect(tmp_path / "test.db")
    statuses = ["Healthy", "Warning", "Warning", "Warning", "Critical", "Critical"]
    new = [database.save_prediction(conn, fake_prediction(s, cycle)) for cycle, s in enumerate(statuses, 1)]
    assert new == [False, True, False, False, True, False]
    alerts = database.get_rows(conn, "alerts")
    assert [a["status"] for a in alerts] == ["Critical", "Warning"]   # newest first
    assert alerts[0]["dataset"] == "FD001" and alerts[0]["cycle"] == 5


def test_rows_can_be_filtered(tmp_path):
    conn = database.connect(tmp_path / "test.db")
    database.save_prediction(conn, fake_prediction("Critical", engine=1))
    database.save_prediction(conn, fake_prediction("Warning", engine=2))
    assert len(database.get_rows(conn, "alerts", engine=2)) == 1
    assert len(database.get_rows(conn, "alerts", status="Critical")) == 1
    assert database.get_rows(conn, "alerts", dataset="FD004") == []


# ---------- API ----------

@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from api.main import app
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")   # never touch the real database
    return TestClient(app)


@needs_data
def test_lists_datasets_and_engines(client):
    assert client.get("/datasets").json() == config.DATASETS
    engines = client.get("/datasets/FD001/engines").json()
    assert len(engines) == 100 and engines[0] == {"engine": 1, "cycles": 31}


@needs_data
def test_predict_returns_rul_and_matching_status(client):
    r = client.get("/datasets/FD002/engines/3/predict", params={"cycle": 60, "model": "lstm"})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "lstm" and body["cycle"] == 60
    assert 0 <= body["rul"] <= 150
    assert body["status"] == predict.health_status(body["rul"])
    assert len(client.get("/predictions").json()) == 1      # it was saved


@needs_data
def test_bad_requests_give_clear_errors(client):
    assert client.get("/datasets/FD003/engines").status_code == 404
    assert client.get("/datasets/FD001/engines/999/predict").status_code == 404
    assert client.get("/datasets/FD001/engines/1/predict", params={"cycle": 500}).status_code == 422
    assert client.get("/datasets/FD001/engines/1/predict", params={"model": "xgb"}).status_code == 422


@needs_data
def test_sensors_are_raw_readings(client):
    body = client.get("/datasets/FD001/engines/1/sensors").json()
    assert len(body["readings"]) == 31
    assert body["readings"][0]["cycle"] == 1
    assert body["readings"][0][body["sensors"][0]] > 1     # raw values, not scaled to 0-1


@needs_data
def test_predict_from_a_window(client):
    n = len(client.get("/datasets/FD001/engines/1/sensors").json()["sensors"])
    window = predict.window_at("FD001", 1, 31).tolist()
    r = client.post("/datasets/FD001/predict", json={"window": window})
    assert r.status_code == 200
    assert r.json()["rul"] == client.get("/datasets/FD001/engines/1/predict").json()["rul"]
    bad = client.post("/datasets/FD001/predict", json={"window": [[0.5] * n] * 10})
    assert bad.status_code == 422


@needs_data
def test_simulation_creates_alerts_as_the_engine_wears_out(client):
    # FD001 engine 31 ends with a true RUL of 8, so it should end up Critical
    last = {e["engine"]: e["cycles"] for e in client.get("/datasets/FD001/engines").json()}[31]
    for cycle in range(1, last + 1, 5):
        client.get("/datasets/FD001/engines/31/predict", params={"cycle": cycle})
    statuses = [a["status"] for a in client.get("/alerts", params={"engine": 31}).json()]
    assert "Critical" in statuses
    assert all(a != b for a, b in zip(statuses, statuses[1:]))   # no repeated alert in a row


@needs_data
def test_api_reproduces_the_test_results(client):
    """Last-cycle predictions of all FD001 test engines through the API give the same RMSE as comparison.csv."""
    errors = []
    for e in client.get("/datasets/FD001/engines").json():
        body = client.get(f"/datasets/FD001/engines/{e['engine']}/predict").json()
        errors.append(body["rul"] - body["true_rul"])
    table = pd.DataFrame(client.get("/comparison", params={"dataset": "FD001"}).json())
    expected = table[(table["Model"] == "GRU") & (table["Split"] == "test")]["RMSE"].iloc[0]
    assert np.sqrt(np.mean(np.square(errors))) == pytest.approx(expected, abs=0.01)
