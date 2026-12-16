"""The whole chain on every dataset, with the real models:
data -> windows -> model -> RUL -> status -> API -> database -> alert, plus the CSV upload and the report."""
import io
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


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from api import main
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")   # never touch the real database
    monkeypatch.setattr(main, "saved_fleets", set())
    return TestClient(main.app)


def raw_engine_csv(dataset, engine):
    """An engine's raw readings as a user would upload them (C-MAPSS columns, settings included)."""
    raw = pd.read_parquet(config.DATA_DIR / dataset / "test.parquet")
    return raw[raw["unit_id"] == engine].drop(columns=["RUL", "dataset", "split"]).to_csv(index=False)


def upload(client, dataset, csv, **params):
    return client.post(f"/datasets/{dataset}/predict-file", params=params,
                       files={"file": ("engine.csv", csv.encode(), "text/csv")})


@needs_data
@pytest.mark.parametrize("dataset", config.DATASETS)
def test_healthy_then_critical_gives_exactly_one_alert(client, dataset):
    # an engine that starts Healthy and ends Critical
    engine = next(e["engine"] for e in predict.predict_fleet(dataset) if e["status"] == "Critical"
                  and predict.predict_engine(dataset, e["engine"], 1)["status"] == "Healthy")
    first = client.get(f"/datasets/{dataset}/engines/{engine}/predict", params={"cycle": 1}).json()
    last = client.get(f"/datasets/{dataset}/engines/{engine}/predict").json()
    assert (first["status"], first["new_alert"]) == ("Healthy", False)
    assert (last["status"], last["new_alert"]) == ("Critical", True)
    alerts = client.get("/alerts", params={"dataset": dataset, "engine": engine}).json()
    assert [(a["status"], a["cycle"]) for a in alerts] == [("Critical", last["cycle"])]
    assert len(client.get("/predictions", params={"dataset": dataset}).json()) == 2


@needs_data
@pytest.mark.parametrize("dataset", config.DATASETS)
@pytest.mark.parametrize("model", ["gru", "lstm"])
def test_fleet_reproduces_comparison_csv(client, dataset, model):
    fleet = client.get(f"/datasets/{dataset}/fleet", params={"model": model}).json()
    rmse = np.sqrt(np.mean([(e["rul"] - e["true_rul"]) ** 2 for e in fleet]))
    table = pd.DataFrame(client.get("/comparison", params={"dataset": dataset}).json())
    expected = table[(table["Model"] == model.upper()) & (table["Split"] == "test")]["RMSE"].iloc[0]
    assert rmse == pytest.approx(expected, abs=0.01)


@needs_data
@pytest.mark.parametrize("dataset", config.DATASETS)
def test_csv_upload_gives_the_same_rul_as_predict(client, dataset):
    ids = predict.engine_ids(dataset)
    for engine, model in [(ids[0], "gru"), (ids[len(ids) // 2], "lstm"), (ids[-1], "gru")]:
        r = upload(client, dataset, raw_engine_csv(dataset, engine), model=model)
        assert r.status_code == 200, r.text
        expected = client.get(f"/datasets/{dataset}/engines/{engine}/predict", params={"model": model}).json()
        body = r.json()
        assert (body["engine"], body["cycle"], body["model"]) == (engine, expected["cycle"], model)
        assert body["rul"] == pytest.approx(expected["rul"], abs=0.01)
        assert body["status"] == expected["status"]


@needs_data
def test_csv_upload_short_history_is_padded_like_predict(client):
    raw = pd.read_csv(io.StringIO(raw_engine_csv("FD002", 5))).head(20)    # fewer cycles than WINDOW_SIZE
    body = upload(client, "FD002", raw.to_csv(index=False)).json()
    assert body["rul"] == pytest.approx(predict.predict_engine("FD002", 5, 20)["rul"], abs=0.01)


@needs_data
def test_bad_csv_files_give_422(client):
    good = pd.read_csv(io.StringIO(raw_engine_csv("FD001", 1)))
    two_engines = pd.concat([good, good.assign(unit_id=2)])
    text_value = good.astype({"T30": object})
    text_value.loc[0, "T30"] = "broken"
    bad = {"empty file": "", "header only": good.head(0).to_csv(index=False),
           "missing sensor": good.drop(columns=["T30"]).to_csv(index=False),
           "two engines": two_engines.to_csv(index=False),
           "text value": text_value.to_csv(index=False),
           "repeated cycle": pd.concat([good, good.tail(1)]).to_csv(index=False)}
    for name, csv in bad.items():
        r = upload(client, "FD001", csv)
        assert r.status_code == 422, name
    assert upload(client, "FD003", good.to_csv(index=False)).status_code == 404
    assert upload(client, "FD001", good.to_csv(index=False), model="xgb").status_code == 422


@needs_data
def test_maintenance_report_uses_the_current_fleet_prediction(client):
    """Even with nothing saved before, and after other predictions were saved, the report shows every
    engine at its last cycle, most urgent first."""
    client.get("/datasets/FD002/engines/1/predict", params={"cycle": 1, "model": "lstm"})   # an old, early row
    r = client.get("/reports/maintenance", params={"dataset": "FD002", "model": "lstm"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert "maintenance_FD002_lstm.csv" in r.headers["content-disposition"]
    report = pd.read_csv(io.StringIO(r.text))
    fleet = pd.DataFrame(predict.predict_fleet("FD002", "lstm")).set_index("engine")

    assert list(report.columns) == ["engine", "cycles", "predicted_rul", "status", "action", "alerts"]
    assert len(report) == len(fleet)
    assert report["predicted_rul"].is_monotonic_increasing
    for row in report.itertuples():
        assert row.cycles == fleet.loc[row.engine, "cycles"]
        assert row.predicted_rul == pytest.approx(fleet.loc[row.engine, "rul"], abs=0.01)
        assert row.status == fleet.loc[row.engine, "status"]
        expected = {"Critical": "maintain now", "Healthy": "no action"}.get(row.status)
        assert row.action == expected if expected else row.action.startswith("plan within ")
    assert report.set_index("engine").loc[1, "cycles"] > 1     # not the saved cycle-1 prediction


@needs_data
def test_maintenance_report_counts_alerts(client):
    conn = database.connect()
    for cycle, status in enumerate(["Warning", "Critical", "Warning"], 1):
        database.save_prediction(conn, {"dataset": "FD001", "engine": 7, "cycle": cycle, "model": "gru",
                                        "rul": 40.0, "status": status})
    report = pd.read_csv(io.StringIO(client.get("/reports/maintenance", params={"dataset": "FD001"}).text))
    alerts = report.set_index("engine")["alerts"]
    assert alerts[7] == 3 and alerts.drop(7).eq(0).all()
    assert client.get("/reports/maintenance", params={"dataset": "FD003"}).status_code == 404
