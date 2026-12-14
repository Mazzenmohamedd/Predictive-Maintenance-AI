"""MaintAI backend. Run from the project folder:

    uvicorn api.main:app --reload

Interactive docs: http://127.0.0.1:8000/docs
"""
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel

import config
import health
import predict
from api import database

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
