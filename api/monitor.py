
"""Background live monitoring for NASA C-MAPSS engines."""

import threading
import time
from datetime import datetime

import numpy as np

import config
import predict
from api import database


_lock = threading.Lock()
_stop_event = threading.Event()
_thread = None

_state = {
    "running": False,
    "run_id": None,
    "dataset": None,
    "model": None,
    "speed": None,
    "engines": {},
    "error": None,
}


def _finish_run(run_id):
    """Record the time when a monitoring run finishes."""
    conn = database.connect()
    try:
        conn.execute(
            "UPDATE monitor_runs SET stopped_at = ? WHERE id = ?",
            (datetime.now().isoformat(timespec="seconds"), run_id),
        )
        conn.commit()
    finally:
        conn.close()

    with _lock:
        if _state["run_id"] == run_id:
            _state["running"] = False


def _monitor_worker(dataset, model, speed, run_id, windows):
    """Predict all active engines in batches, one cycle at a time."""
    try:
        engine_ids = sorted(windows)
        max_cycles = max(len(windows[e]) for e in engine_ids)

        for cycle_index in range(max_cycles):
            if _stop_event.is_set():
                break

            active_engines = [
                e for e in engine_ids
                if cycle_index < len(windows[e])
            ]

            if not active_engines:
                break

            batch = np.stack([
                windows[e][cycle_index] for e in active_engines
            ])

            ruls = predict.predict_windows(batch, dataset, model)
            conn = database.connect()

            try:
                for engine, rul in zip(active_engines, ruls):
                    cycle = cycle_index + 1
                    rul = float(np.asarray(rul).reshape(-1)[0])
                    status = predict.health_status(rul)

                    prediction = {
                        "dataset": dataset,
                        "engine": engine,
                        "cycle": cycle,
                        "model": model,
                        "rul": round(rul, 2),
                        "status": status,
                        "run_id": run_id,
                    }

                    database.save_prediction(conn, prediction)

                    with _lock:
                        _state["engines"][engine].update({
                            "cycle": cycle,
                            "last_cycle": len(windows[engine]),
                            "rul": round(rul, 2),
                            "status": status,
                        })
            finally:
                conn.close()

            if cycle_index + 1 < max_cycles:
                if _stop_event.wait(1.0 / speed):
                    break

    except Exception as error:
        with _lock:
            _state["error"] = str(error)

    finally:
        _finish_run(run_id)


def start_monitor(dataset, model="gru", speed=1):
    """Start a new monitoring run."""
    global _thread

    if dataset not in config.DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")

    if model not in ("lstm", "gru"):
        raise ValueError("Model must be lstm or gru")

    if speed <= 0:
        raise ValueError("Speed must be greater than zero")

    with _lock:
        if _state["running"]:
            raise RuntimeError("Monitoring is already running")

        engine_ids = predict.engine_ids(dataset)

        # Prepare all engine windows before starting the background thread.
        windows = {
            engine: predict.engine_windows(dataset, engine)
            for engine in engine_ids
        }

        conn = database.connect()
        try:
            cursor = conn.execute(
                """INSERT INTO monitor_runs
                (dataset, model, speed, started_at)
                VALUES (?, ?, ?, ?)""",
                (
                    dataset,
                    model,
                    speed,
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )
            run_id = cursor.lastrowid
            conn.commit()
        finally:
            conn.close()

        _stop_event.clear()

        _state.update({
            "running": True,
            "run_id": run_id,
            "dataset": dataset,
            "model": model,
            "speed": speed,
            "error": None,
            "engines": {
                engine: {
                    "engine": engine,
                    "cycle": 0,
                    "last_cycle": len(windows[engine]),
                    "rul": None,
                    "status": "Not started",
                }
                for engine in engine_ids
            },
        })

        _thread = threading.Thread(
            target=_monitor_worker,
            args=(dataset, model, speed, run_id, windows),
            daemon=True,
        )
        _thread.start()

    return {"run_id": run_id, "running": True}


def stop_monitor():
    """Request the current monitoring run to stop."""
    with _lock:
        if not _state["running"]:
            return {"running": False, "message": "No active monitoring run"}

        _stop_event.set()
        return {"running": True, "message": "Stop requested"}


def get_status():
    """Return current run information and per-engine status."""
    with _lock:
        engines = list(_state["engines"].values())

        counts = {
            "Healthy": 0,
            "Warning": 0,
            "Critical": 0,
        }

        for engine in engines:
            if engine["status"] in counts:
                counts[engine["status"]] += 1

        return {
            "running": _state["running"],
            "run_id": _state["run_id"],
            "dataset": _state["dataset"],
            "model": _state["model"],
            "speed": _state["speed"],
            "engines": engines,
            "counts": counts,
            "error": _state["error"],
        }


def get_events(since_id=0):
    """Return alerts created after the supplied alert ID."""
    with _lock:
        run_id = _state["run_id"]

    if run_id is None:
        return []

    conn = database.connect()
    try:
        rows = conn.execute(
            """SELECT * FROM alerts
            WHERE id > ? AND run_id = ?
            ORDER BY id ASC""",
            (since_id, run_id),
        ).fetchall()

        return [dict(row) for row in rows]
    finally:
        conn.close()