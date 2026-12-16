"""MaintAI backend. Run from the project folder:

    uvicorn api.main:app --reload

Interactive docs: http://127.0.0.1:8000/docs
"""
import io
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import config
import health
import predict
from api import database, monitor

app = FastAPI(title="MaintAI API", description="RUL prediction for NASA C-MAPSS engines")

ModelName = Literal["lstm", "gru"]
Status = Literal["Healthy", "Warning", "Critical"]


def get_db():
    conn = database.connect()
    try:
        yield conn
    finally:
        conn.close()


def check_dataset(dataset):
    if dataset not in config.DATASETS:
        raise HTTPException(404, f"unknown dataset {dataset}, use one of {config.DATASETS}")


def check_engine(dataset, engine):
    check_dataset(dataset)
    if engine not in predict.engine_ids(dataset):
        raise HTTPException(404, f"engine {engine} not in {dataset}")


@app.get("/")
def root():
    return {"name": "MaintAI API", "docs": "/docs"}


@app.get("/datasets")
def list_datasets():
    return config.DATASETS


@app.get("/settings")
def settings():
    """Values the dashboard needs: window size, RUL cap and health thresholds."""
    return {"window_size": config.WINDOW_SIZE, "rul_cap": config.RUL_CAP,
            "critical_rul": config.CRITICAL_RUL, "warning_rul": config.WARNING_RUL,
            "default_model": config.API_MODEL}


@app.get("/datasets/{dataset}/engines")
def list_engines(dataset: str):
    """Test engines of a dataset with how many cycles each one has."""
    check_dataset(dataset)
    test_df, _, _ = predict.load_test_data(dataset)
    cycles = test_df.groupby("unit_id")["cycle"].max()
    return [{"engine": int(e), "cycles": int(c)} for e, c in cycles.items()]


@app.get("/datasets/{dataset}/engines/{engine}/sensors")
def engine_sensors(dataset: str, engine: int, scaled: bool = False):
    """Sensor readings of an engine, one row per cycle, with its operating condition.
    Raw values by default (for charts); scaled=true gives the values the model sees."""
    check_engine(dataset, engine)
    raw_df, scaled_df, sensor_cols = predict.load_test_data(dataset)
    df = scaled_df if scaled else raw_df
    rows = df[df["unit_id"] == engine].sort_values("cycle")
    return {"dataset": dataset, "engine": engine, "sensors": sensor_cols, "scaled": scaled,
            "readings": rows[["cycle", "condition"] + sensor_cols].to_dict(orient="records")}


@app.get("/components")
def components():
    """Engine parts, the sensors that measure each one, and what every sensor is."""
    return {"components": [{"id": c, "name": health.COMPONENT_NAMES[c], "sensors": s}
                           for c, s in health.COMPONENTS.items()],
            "sensors": {s: {"name": n, "unit": u} for s, (n, u) in health.SENSORS.items()},
            "fault_modes": {d: health.FAULT_MODES[d] for d in config.DATASETS}}


saved_fleets = set()   # (dataset, model) already written to the database since the server started


@app.get("/datasets/{dataset}/fleet")
def fleet(dataset: str, model: ModelName = config.API_MODEL, conn=Depends(get_db)):
    """Every test engine at its last cycle: predicted RUL, status and true RUL.
    The first call for a dataset and model also saves these predictions (and their alerts)."""
    check_dataset(dataset)
    engines = predict.predict_fleet(dataset, model)
    if (dataset, model) not in saved_fleets:
        for e in engines:
            database.save_prediction(conn, {**e, "dataset": dataset, "model": model, "cycle": e["cycles"]})
        saved_fleets.add((dataset, model))
    return engines


@app.get("/datasets/{dataset}/engines/{engine}/trajectory")
def engine_trajectory(dataset: str, engine: int, model: ModelName = config.API_MODEL):
    """Predicted RUL, status, true RUL and part drift at every cycle of an engine (for the simulator).
    Not saved: it is a replay of the engine's whole life."""
    check_engine(dataset, engine)
    return health.trajectory(dataset, engine, model)


@app.get("/datasets/{dataset}/engines/{engine}/predict")
def predict_engine(dataset: str, engine: int, cycle: int | None = None,
                   model: ModelName = config.API_MODEL, conn=Depends(get_db)):
    """Predict the engine's RUL at `cycle` (default: its last cycle) and save it.
    A Warning/Critical result also creates an alert when the engine's status changes."""
    check_engine(dataset, engine)
    try:
        result = predict.predict_engine(dataset, engine, cycle, model)
    except ValueError as error:
        raise HTTPException(422, str(error))
    result["new_alert"] = database.save_prediction(conn, result)
    return result


class WindowIn(BaseModel):
    window: list[list[float]]    # WINDOW_SIZE rows x n_sensors, scaled like the training data
    model: ModelName = config.API_MODEL


@app.post("/datasets/{dataset}/predict")
def predict_window(dataset: str, body: WindowIn):
    """Predict from a window you send yourself (not saved, there is no engine)."""
    check_dataset(dataset)
    _, _, sensor_cols = predict.load_test_data(dataset)
    expected = (config.WINDOW_SIZE, len(sensor_cols))
    shape = (len(body.window), len(body.window[0]) if body.window else 0)
    if shape != expected or any(len(row) != expected[1] for row in body.window):
        raise HTTPException(422, f"window must be {expected[0]} rows x {expected[1]} sensors ({sensor_cols})")
    rul = predict.predict_rul(body.window, dataset, body.model)
    return {"dataset": dataset, "model": body.model, "rul": round(rul, 2), "status": predict.health_status(rul)}


@app.post("/datasets/{dataset}/predict-file")
async def predict_file(dataset: str, file: UploadFile = File(...), model: ModelName = config.API_MODEL):
    """Predict from a CSV of one engine's raw readings (C-MAPSS columns: unit_id, cycle, the 3 settings
    and the sensors). It is prepared like the test data, so a test engine gives the same RUL as /predict.
    Not saved: the engine is not one of ours."""
    check_dataset(dataset)
    _, _, sensor_cols = predict.load_test_data(dataset)
    columns = ["unit_id", "cycle"] + config.SETTING_COLS + sensor_cols
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        raise HTTPException(422, "the file is empty or not a CSV")
    missing = [c for c in columns if c not in df.columns]
    if df.empty or missing:
        raise HTTPException(422, f"missing columns: {missing}" if missing else "the CSV has no rows")
    df = df[columns].apply(pd.to_numeric, errors="coerce")
    if df.isna().any().any():
        raise HTTPException(422, "the CSV has empty or non-numeric values")
    if df["unit_id"].nunique() != 1:
        raise HTTPException(422, "the CSV must hold the readings of exactly one engine")
    if df["cycle"].duplicated().any():
        raise HTTPException(422, "every cycle must appear only once")

    rul = predict.predict_rul(predict.window_from_raw(df, dataset), dataset, model)
    return {"dataset": dataset, "engine": int(df["unit_id"].iloc[0]), "cycle": int(df["cycle"].max()),
            "model": model, "rul": round(rul, 2), "status": predict.health_status(rul)}


@app.get("/comparison")
def comparison(dataset: str | None = None):
    """XGBoost vs LSTM vs GRU metrics from results/comparison.csv."""
    table = pd.read_csv(config.BASE_DIR / "results" / "comparison.csv")
    if dataset is not None:
        check_dataset(dataset)
        table = table[table["Dataset"] == dataset]
    return table.to_dict(orient="records")


@app.get("/predictions")
def predictions(dataset: str | None = None, engine: int | None = None, limit: int = 100, conn=Depends(get_db)):
    return database.get_rows(conn, "predictions", dataset, engine, limit=limit)


@app.get("/alerts")
def alerts(dataset: str | None = None, engine: int | None = None, status: Status | None = None,
           limit: int = 100, conn=Depends(get_db)):
    return database.get_rows(conn, "alerts", dataset, engine, status, limit)


@app.get("/alerts/summary")
def alerts_summary(dataset: str | None = None, conn=Depends(get_db)):
    """How many Warning and Critical alerts were seen (acknowledged) and how many were not."""
    if dataset is not None:
        check_dataset(dataset)
    return database.alert_summary(conn, dataset)


class AlertIdsIn(BaseModel):
    ids: list[int]


@app.patch("/alerts")
def acknowledge_alerts(body: AlertIdsIn, conn=Depends(get_db)):
    """Mark several alerts as seen in one call (the dashboard's "mark all as seen")."""
    return {"acknowledged": database.acknowledge_alerts(conn, body.ids)}


@app.patch("/alerts/{alert_id}")
def acknowledge_alert(alert_id: int, conn=Depends(get_db)):
    """Mark an alert as seen."""
    if not database.acknowledge_alert(conn, alert_id):
        raise HTTPException(404, f"alert {alert_id} not found")
    return {"id": alert_id, "acknowledged": True}


# ---------- live fleet monitoring (see api/monitor.py) ----------

class MonitorStartIn(BaseModel):
    dataset: str
    model: ModelName = config.API_MODEL
    speed: float = 1.0    # cycles per second


@app.post("/monitor/start")
def start_monitoring(body: MonitorStartIn):
    """Replay every test engine of a dataset from its first cycle, predicting and saving each new reading.
    409 if a run is already going."""
    check_dataset(body.dataset)
    try:
        return monitor.start_monitor(body.dataset, body.model, body.speed)
    except RuntimeError as error:
        raise HTTPException(409, str(error))
    except ValueError as error:
        raise HTTPException(422, str(error))


@app.post("/monitor/stop")
def stop_monitoring():
    return monitor.stop_monitor()


@app.get("/monitor/status")
def monitoring_status():
    """The current (or last) run: every engine's cycle, RUL and status, and how many are in each status."""
    return monitor.get_status()


@app.get("/monitor/events")
def monitoring_events(since_id: int = 0):
    """Alerts of the current run with an id above `since_id` (the dashboard polls this)."""
    if since_id < 0:
        raise HTTPException(422, "since_id must be zero or more")
    return monitor.get_events(since_id)


# ---------- maintenance report ----------

def maintenance_action(rul, status):
    if status == "Critical":
        return "maintain now"
    if status == "Warning":
        return f"plan within {max(1, int(rul - config.CRITICAL_RUL))} cycles"   # before it turns Critical
    return "no action"


@app.get("/reports/maintenance")
def maintenance_report(dataset: str, model: ModelName = config.API_MODEL, conn=Depends(get_db)):
    """CSV of every test engine at its last cycle, most urgent (lowest RUL) first, with what to do
    and how many alerts the engine has had."""
    check_dataset(dataset)
    alert_counts = database.alert_counts(conn, dataset, model)
    rows = [{"engine": e["engine"], "cycles": e["cycles"], "predicted_rul": e["rul"], "status": e["status"],
             "action": maintenance_action(e["rul"], e["status"]), "alerts": alert_counts.get(e["engine"], 0)}
            for e in predict.predict_fleet(dataset, model)]
    csv = pd.DataFrame(rows).sort_values("predicted_rul").to_csv(index=False)
    return StreamingResponse(iter([csv]), media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="maintenance_{dataset}_{model}.csv"'})
