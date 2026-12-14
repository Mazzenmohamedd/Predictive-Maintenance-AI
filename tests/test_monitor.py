
import time

import numpy as np
import pytest

import config
import predict
from api import monitor, database


@pytest.fixture
def setup_monitor(tmp_path, monkeypatch):
    """Use a temporary database and fake engine data."""
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test_monitor.db")

    monitor._state.update({
        "running": False,
        "run_id": None,
        "dataset": None,
        "model": None,
        "speed": None,
        "engines": {},
        "error": None,
    })

    monitor._stop_event.clear()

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

    yield

    monitor.stop_monitor()

    if monitor._thread and monitor._thread.is_alive():
        monitor._thread.join(timeout=5)

    monitor._stop_event.clear()

    with monitor._lock:
        monitor._state.update({
            "running": False,
            "run_id": None,
            "engines": {},
            "error": None,
        })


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
