import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
import config
import health
import predict

needs_data = pytest.mark.skipif(not (config.DATA_DIR / "FD001").exists(), reason="run download_data.py first")


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from api import main
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(main, "saved_fleets", set())
    return TestClient(main.app)


# ---------- prediction helpers ----------

@needs_data
def test_engine_windows_match_window_at():
    windows = predict.engine_windows("FD001", 34)
    for cycle in [1, 10, 49, 50, 51, len(windows)]:
        assert np.allclose(windows[cycle - 1], predict.window_at("FD001", 34, cycle))


@needs_data
def test_fleet_prediction_matches_the_test_results():
    fleet = pd.DataFrame(predict.predict_fleet("FD001"))
    assert len(fleet) == 100
    rmse = np.sqrt(np.mean((fleet["rul"] - fleet["true_rul"]) ** 2))
    table = pd.read_csv(ROOT / "results" / "comparison.csv")
    expected = table[(table["Dataset"] == "FD001") & (table["Model"] == "GRU") & (table["Split"] == "test")]["RMSE"]
    assert rmse == pytest.approx(expected.iloc[0], abs=0.01)


# ---------- part drift ----------

def test_every_part_has_known_sensors():
    for part, sensors in health.COMPONENTS.items():
        assert part in health.COMPONENT_NAMES
        assert all(s in health.SENSORS for s in sensors)


@needs_data
def test_drift_is_a_percentage_and_starts_at_zero():
    drift = health.component_drift("FD001", 34)
    for values in drift.values():
        assert len(values) == 203
        assert min(values) >= 0 and max(values) <= 100
        assert max(values[:health.BASELINE_CYCLES]) == 0      # reference cycles


@needs_data
def test_worn_engines_drift_more_than_healthy_ones():
    fleet = sorted(predict.predict_fleet("FD001"), key=lambda e: e["rul"])
    end_drift = lambda e: np.mean([v[-1] for v in health.component_drift("FD001", e["engine"]).values()])
    assert np.mean([end_drift(e) for e in fleet[:5]]) > 50 > np.mean([end_drift(e) for e in fleet[-5:]])


# ---------- new endpoints ----------

@needs_data
def test_components_endpoint(client):
    body = client.get("/components").json()
    assert [c["id"] for c in body["components"]] == list(health.COMPONENTS)
    assert body["sensors"]["T30"]["unit"] == "°R"
    # fault modes are dataset context: HPC everywhere, plus the fan in FD004
    assert body["fault_modes"]["FD001"] == ["HPC"] and body["fault_modes"]["FD004"] == ["HPC", "Fan"]
    assert all(m in health.COMPONENTS for modes in body["fault_modes"].values() for m in modes)


@needs_data
def test_fleet_endpoint_saves_once(client):
    first = client.get("/datasets/FD001/fleet").json()
    assert len(first) == 100 and {e["status"] for e in first} <= {"Healthy", "Warning", "Critical"}
    alerts = len(client.get("/alerts", params={"limit": 1000}).json())
    assert alerts == sum(e["status"] != "Healthy" for e in first)
    client.get("/datasets/FD001/fleet")                       # second call: nothing new saved
    assert len(client.get("/alerts", params={"limit": 1000}).json()) == alerts


@needs_data
def test_trajectory_endpoint(client):
    body = client.get("/datasets/FD004/engines/58/trajectory", params={"model": "lstm"}).json()
    n = len(body["cycles"])
    assert n == len(body["rul"]) == len(body["status"]) == len(body["true_rul"])
    assert all(len(v) == n for v in body["components"].values())
    assert body["model"] == "lstm"
    assert client.get("/datasets/FD004/engines/999/trajectory").status_code == 404


@needs_data
def test_scaled_sensors_include_the_condition(client):
    body = client.get("/datasets/FD002/engines/1/sensors", params={"scaled": True}).json()
    readings = pd.DataFrame(body["readings"])
    assert "condition" in readings and readings["condition"].nunique() > 1
    assert readings[body["sensors"]].abs().max().max() < 2          # scaled, not raw


# ---------- dashboard pages ----------

def use_test_client(client, monkeypatch):
    """Send the dashboard's API calls to the in-process API (no server needed)."""
    import api_client

    def request(method, path, params=None, json=None, files=None, text=False):
        params = {k: v for k, v in (params or {}).items() if v is not None}
        response = client.request(method, path, params=params, json=json, files=files)
        assert response.status_code == 200, response.text
        return response.text if text else response.json()
    monkeypatch.setattr(api_client, "request", request)


def run_page(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "pages" / f"{page}.py"), default_timeout=120)
    at.session_state["dataset"], at.session_state["model"] = "FD001", "gru"
    return at.run()


@needs_data
@pytest.mark.parametrize("page", ["overview", "simulator", "sensors", "monitor", "upload"])
def test_page_runs_without_errors(page, client, monkeypatch):
    """Run every page once against the real API code."""
    use_test_client(client, monkeypatch)
    at = run_page(page)
    assert not at.exception, at.exception


@pytest.fixture
def no_run():
    """No monitoring run before or after the test."""
    from api import monitor

    def stop():
        monitor.stop_monitor()
        if monitor._thread and monitor._thread.is_alive():
            monitor._thread.join(timeout=60)
        monitor._state.update({"running": False, "run_id": None, "engines": {}, "error": None})
    stop()
    yield
    stop()


@needs_data
def test_monitor_page_starts_and_shows_a_run(client, monkeypatch, no_run):
    import time
    from api import monitor
    use_test_client(client, monkeypatch)
    at = run_page("monitor")
    assert any("No run yet" in m.value for m in at.markdown)

    at.button[0].click().run()                                 # Start
    assert not at.exception, at.exception
    assert monitor.get_status()["running"] and monitor.get_status()["dataset"] == "FD001"
    time.sleep(1.5)
    at.run()
    assert not at.exception, at.exception
    assert at.get("progress") and len(at.get("plotly_chart")) >= 1
    assert any("Running FD001" in m.value for m in at.markdown)

    stop = next(b for b in at.button if b.label == "Stop")
    stop.click().run()
    assert not at.exception, at.exception


@needs_data
def test_upload_page_predicts_a_sample(client, monkeypatch):
    use_test_client(client, monkeypatch)
    at = run_page("upload")
    assert any("Upload a file or use a sample" in m.value for m in at.markdown)
    next(b for b in at.button if b.label == "Use this sample").click().run()   # first FD001 sample: engine 34
    assert not at.exception, at.exception
    expected = predict.predict_engine("FD001", 34)
    page = " ".join(m.value for m in at.markdown)
    assert f'<div class="value">{expected["rul"]:.0f}</div>' in page and "Maintain now" in page
    assert len(at.get("plotly_chart")) == 1


def test_every_sample_file_has_the_expected_columns():
    for path in (ROOT / "samples").glob("*.csv"):
        df = pd.read_csv(path)
        assert df["unit_id"].nunique() == 1 and df["cycle"].is_unique, path.name
        assert {"setting_1", "setting_2", "setting_3", "T30", "Ps30"} <= set(df.columns), path.name
