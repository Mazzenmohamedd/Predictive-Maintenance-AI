"""Live fleet monitoring: replay every test engine of a dataset from its first cycle, as if the sensors
sent one new reading per engine every 1/speed seconds. Each reading's predicted RUL is saved and creates an
alert when the engine's status changes (database.save_prediction).

The test engines' readings are recorded, so their predicted RUL at every cycle is known in advance
(predict.rul_trajectories, precomputed by export_models.py): the replay reads it instead of running the
models for the whole fleet at every cycle, and so it can go at any speed with the same numbers.

It runs in a background thread so the API keeps answering other requests. One run at a time."""
import threading

import config
import predict
from api import database

_lock = threading.Lock()          # guards _state, read by the API while the thread writes it
_stop_event = threading.Event()
_thread = None

_state = {"running": False, "run_id": None, "dataset": None, "model": None, "speed": None,
          "engines": {}, "error": None}


def _run(dataset, model, speed, run_id, ruls):
    """Cycle by cycle: save the predicted RUL of every engine that still has a reading, wait 1/speed seconds."""
    conn = database.connect()
    try:
        engines = sorted(ruls)
        n_cycles = max(len(r) for r in ruls.values())
        for i in range(n_cycles):
            if _stop_event.is_set():
                break
            updates = {}
            for engine in [e for e in engines if i < len(ruls[e])]:   # engines that have not reached their end
                rul = round(float(ruls[engine][i]), 2)
                p = {"dataset": dataset, "engine": engine, "cycle": i + 1, "model": model,
                     "rul": rul, "status": predict.health_status(rul), "run_id": run_id}
                database.save_prediction(conn, p, commit=False)
                updates[engine] = {"cycle": i + 1, "rul": rul, "status": p["status"]}
            conn.commit()                                            # once per cycle, not per engine
            with _lock:
                for engine, update in updates.items():
                    _state["engines"][engine].update(update)
            if i + 1 < n_cycles and _stop_event.wait(1 / speed):   # wait, unless stop is pressed meanwhile
                break
    except Exception as error:   # keep the reason for the dashboard instead of dying silently
        with _lock:
            _state["error"] = str(error)
    finally:
        database.finish_run(conn, run_id)
        conn.close()
        with _lock:
            _state["running"] = False


def start_monitor(dataset, model=config.API_MODEL, speed=1.0):
    """Start a run and return its id. RuntimeError if one is already running, ValueError on bad input."""
    global _thread
    if dataset not in config.DATASETS:
        raise ValueError(f"unknown dataset {dataset}")
    if model not in predict.MODEL_NAMES:
        raise ValueError(f"model must be one of {predict.MODEL_NAMES}")
    if speed <= 0:
        raise ValueError("speed must be more than 0 cycles per second")

    with _lock:
        if _state["running"]:
            raise RuntimeError("a monitoring run is already going, stop it first")
        ruls = predict.rul_trajectories(dataset, model)   # {engine: predicted RUL at every cycle}
        conn = database.connect()
        try:
            run_id = database.start_run(conn, dataset, model, speed)
        finally:
            conn.close()
        _stop_event.clear()
        _state.update({"running": True, "run_id": run_id, "dataset": dataset, "model": model,
                       "speed": speed, "error": None,
                       "engines": {e: {"engine": e, "cycle": 0, "last_cycle": len(r), "rul": None,
                                       "status": "Not started"} for e, r in ruls.items()}})
        _thread = threading.Thread(target=_run, args=(dataset, model, speed, run_id, ruls), daemon=True)
        _thread.start()
    return {"run_id": run_id, "running": True}


def stop_monitor():
    with _lock:
        if not _state["running"]:
            return {"running": False, "message": "no monitoring run is going"}
        _stop_event.set()
    return {"running": True, "message": "stop requested, the run ends after the current cycle"}


def get_status():
    """The current (or last) run: every engine's cycle, RUL and status, and counts per status."""
    with _lock:
        engines = [dict(e) for e in _state["engines"].values()]
        counts = {s: sum(e["status"] == s for e in engines) for s in ("Healthy", "Warning", "Critical")}
        return {**{k: _state[k] for k in ("running", "run_id", "dataset", "model", "speed", "error")},
                "engines": engines, "counts": counts}


def get_events(since_id=0):
    """Alerts of the current run with an id above `since_id`, oldest first."""
    with _lock:
        run_id = _state["run_id"]
    if run_id is None:
        return []
    conn = database.connect()
    try:
        rows = conn.execute("SELECT * FROM alerts WHERE run_id = ? AND id > ? ORDER BY id",
                            (run_id, since_id))
        return [dict(row) for row in rows]
    finally:
        conn.close()
