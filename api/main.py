
"""MaintAI backend. Run from the project folder:

    uvicorn api.main:app --reload

Interactive docs: http://127.0.0.1:8000/docs
"""


from typing import Literal
import io
import numpy as np
import joblib
from fastapi import Depends, FastAPI, HTTPException, UploadFile, File
import pandas as pd
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import config
import health
import predict
from api import database, monitor



app = FastAPI(
    title="MaintAI API",
    description="RUL prediction for NASA C-MAPSS engines"
)

ModelName = Literal["lstm", "gru"]
Status = Literal["Healthy", "Warning", "Critical"]


class MonitorStartIn(BaseModel):
    dataset: str
    model: ModelName = config.API_MODEL
    speed: float = 1.0


def get_db():
    conn = database.connect()
    try:
        yield conn
    finally:
        conn.close()


def check_dataset(dataset):
    if dataset not in config.DATASETS:
        raise HTTPException(
            404,
            f"unknown dataset {dataset}, use one of {config.DATASETS}"
        )


def check_engine(dataset, engine):
    check_dataset(dataset)
    if engine not in predict.engine_ids(dataset):
        raise HTTPException(404, f"engine {engine} not in {dataset}")


# ---------- Basic endpoints ----------

@app.get("/")
def root():
    return {"name": "MaintAI API", "docs": "/docs"}


@app.get("/datasets")
def list_datasets():
    return config.DATASETS


@app.get("/settings")
def settings():
    """Values the dashboard needs."""
    return {
        "window_size": config.WINDOW_SIZE,
        "rul_cap": config.RUL_CAP,
        "critical_rul": config.CRITICAL_RUL,
        "warning_rul": config.WARNING_RUL,
        "default_model": config.API_MODEL
    }


# ---------- Engines and sensors ----------

@app.get("/datasets/{dataset}/engines")
def list_engines(dataset: str):
    """Test engines with their cycle counts."""
    check_dataset(dataset)

    test_df, _, _ = predict.load_test_data(dataset)
    cycles = test_df.groupby("unit_id")["cycle"].max()

    return [
        {"engine": int(e), "cycles": int(c)}
        for e, c in cycles.items()
    ]


@app.get("/datasets/{dataset}/engines/{engine}/sensors")
def engine_sensors(dataset: str, engine: int, scaled: bool = False):
    """Return sensor readings for an engine."""
    check_engine(dataset, engine)

    raw_df, scaled_df, sensor_cols = predict.load_test_data(dataset)
    df = scaled_df if scaled else raw_df

    rows = df[df["unit_id"] == engine].sort_values("cycle")

    return {
        "dataset": dataset,
        "engine": engine,
        "sensors": sensor_cols,
        "scaled": scaled,
        "readings": rows[
            ["cycle", "condition"] + sensor_cols
        ].to_dict(orient="records")
    }


# ---------- Engine components ----------

@app.get("/components")
def components():
    """Engine parts, sensors and fault modes."""
    return {
        "components": [
            {
                "id": c,
                "name": health.COMPONENT_NAMES[c],
                "sensors": s
            }
            for c, s in health.COMPONENTS.items()
        ],
        "sensors": {
            s: {"name": n, "unit": u}
            for s, (n, u) in health.SENSORS.items()
        },
        "fault_modes": {
            d: health.FAULT_MODES[d]
            for d in config.DATASETS
        }
    }


# ---------- Fleet ----------

saved_fleets = set()


@app.get("/datasets/{dataset}/fleet")
def fleet(
    dataset: str,
    model: ModelName = config.API_MODEL,
    conn=Depends(get_db)
):
    """Return predictions for every engine at its last cycle."""
    check_dataset(dataset)

    engines = predict.predict_fleet(dataset, model)

    if (dataset, model) not in saved_fleets:
        for e in engines:
            database.save_prediction(
                conn,
                {
                    **e,
                    "dataset": dataset,
                    "model": model,
                    "cycle": e["cycles"]
                }
            )

        saved_fleets.add((dataset, model))

    return engines


# ---------- Engine trajectory ----------

@app.get("/datasets/{dataset}/engines/{engine}/trajectory")
def engine_trajectory(
    dataset: str,
    engine: int,
    model: ModelName = config.API_MODEL
):
    """Return predicted RUL and health trajectory."""
    check_engine(dataset, engine)

    return health.trajectory(dataset, engine, model)


# ---------- Single engine prediction ----------

@app.get("/datasets/{dataset}/engines/{engine}/predict")
def predict_engine(
    dataset: str,
    engine: int,
    cycle: int | None = None,
    model: ModelName = config.API_MODEL,
    conn=Depends(get_db)
):
    """Predict RUL for one engine and save the result."""
    check_engine(dataset, engine)

    try:
        result = predict.predict_engine(
            dataset, engine, cycle, model
        )
    except ValueError as error:
        raise HTTPException(422, str(error))

    result["new_alert"] = database.save_prediction(conn, result)

    return result


# ---------- Prediction from uploaded CSV ----------

@app.post("/datasets/{dataset}/predict-file")
async def predict_file(
    dataset: str,
    file: UploadFile = File(...)
):
    check_dataset(dataset)

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(422, "CSV file is empty")

        df = pd.read_csv(io.BytesIO(contents))

        if df.empty:
            raise HTTPException(422, "CSV file is empty")

        # Required original columns
        required_cols = (
            ["unit_id", "cycle"]
            + config.SETTING_COLS
        )

        # Get sensor columns from the training pipeline
        train_df, _, sensor_cols = predict.load_test_data(dataset)

        required_cols += sensor_cols

        missing = [
            col for col in required_cols
            if col not in df.columns
        ]

        if missing:
            raise HTTPException(
                422,
                f"Missing columns: {missing}"
            )

        # One engine only
        engine_ids = df["unit_id"].dropna().unique()

        if len(engine_ids) != 1:
            raise HTTPException(
                422,
                "CSV must contain data for exactly one engine"
            )

        # Validate numeric data
        df = df[required_cols].copy()

        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        if df[required_cols].isna().any().any():
            raise HTTPException(
                422,
                "CSV contains missing or non-numeric values"
            )

        df = df.sort_values("cycle")

        if df["cycle"].duplicated().any():
            raise HTTPException(
                422,
                "Duplicate cycle values are not allowed"
            )

        # Load saved preprocessing artifacts
        artifact_dir = config.ARTIFACTS_DIR / dataset

        kmeans = joblib.load(
            artifact_dir / "conditions_kmeans.pkl"
        )

        scalers = joblib.load(
            artifact_dir / "scalers.pkl"
        )

        # Assign operating conditions
        from data_loading import assign_conditions, apply_condition_scalers

        df = assign_conditions(df, kmeans)

        # Apply the same saved condition scalers
        df = apply_condition_scalers(
            df,
            scalers,
            sensor_cols
        )

        readings = df[sensor_cols].values

        # Keep the latest WINDOW_SIZE readings
        readings = readings[-config.WINDOW_SIZE:]

        # Pad short histories like the training pipeline
        if len(readings) < config.WINDOW_SIZE:
            padding = np.repeat(
                readings[:1],
                config.WINDOW_SIZE - len(readings),
                axis=0
            )
            readings = np.vstack([padding, readings])

        rul = predict.predict_rul(
            readings,
            dataset,
            config.API_MODEL
        )

        return {
            "dataset": dataset,
            "engine": int(engine_ids[0]),
            "cycle": int(df["cycle"].max()),
            "model": config.API_MODEL,
            "rul": round(rul, 2),
            "status": predict.health_status(rul)
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(422, f"Could not process CSV: {error}")

# ---------- Prediction from a custom window ----------

class WindowIn(BaseModel):
    window: list[list[float]]
    model: ModelName = config.API_MODEL


@app.post("/datasets/{dataset}/predict")
def predict_window(dataset: str, body: WindowIn):
    """Predict RUL from a custom sensor window."""
    check_dataset(dataset)

    _, _, sensor_cols = predict.load_test_data(dataset)

    expected = (config.WINDOW_SIZE, len(sensor_cols))

    shape = (
        len(body.window),
        len(body.window[0]) if body.window else 0
    )

    if (
        shape != expected
        or any(len(row) != expected[1] for row in body.window)
    ):
        raise HTTPException(
            422,
            f"window must be {expected[0]} rows x "
            f"{expected[1]} sensors ({sensor_cols})"
        )

    rul = predict.predict_rul(
        body.window, dataset, body.model
    )

    return {
        "dataset": dataset,
        "model": body.model,
        "rul": round(rul, 2),
        "status": predict.health_status(rul)
    }


# ---------- Model comparison ----------

@app.get("/comparison")
def comparison(dataset: str | None = None):
    """XGBoost vs LSTM vs GRU metrics."""
    table = pd.read_csv(
        config.BASE_DIR / "results" / "comparison.csv"
    )

    if dataset is not None:
        check_dataset(dataset)
        table = table[table["Dataset"] == dataset]

    return table.to_dict(orient="records")


# ---------- Predictions history ----------

@app.get("/predictions")
def predictions(
    dataset: str | None = None,
    engine: int | None = None,
    limit: int = 100,
    conn=Depends(get_db)
):
    return database.get_rows(
        conn, "predictions", dataset, engine, limit=limit
    )


# ---------- Alerts ----------

@app.get("/alerts")
def alerts(
    dataset: str | None = None,
    engine: int | None = None,
    status: Status | None = None,
    limit: int = 100,
    conn=Depends(get_db)
):
    return database.get_rows(
        conn, "alerts", dataset, engine, status, limit
    )
    
@app.patch("/alerts/{alert_id}")
def acknowledge_alert(alert_id: int, conn=Depends(get_db)):
    """Mark an alert as acknowledged."""
    cursor = conn.execute(
        "UPDATE alerts SET acknowledged = 1 WHERE id = ?",
        (alert_id,)
    )
    conn.commit()

    if cursor.rowcount == 0:
        raise HTTPException(404, "Alert not found")

    return {"message": "Alert acknowledged", "alert_id": alert_id}


@app.get("/alerts/summary")
def alerts_summary(
    dataset: str | None = None,
    conn=Depends(get_db)
):
    """Return acknowledged and unacknowledged alert counts."""
    query = """
        SELECT
            status,
            acknowledged,
            COUNT(*) AS count
        FROM alerts
    """
    params = []

    if dataset:
        query += " WHERE dataset = ?"
        params.append(dataset)

    query += " GROUP BY status, acknowledged"

    rows = conn.execute(query, params).fetchall()

    summary = {
        "Warning": {"seen": 0, "unseen": 0},
        "Critical": {"seen": 0, "unseen": 0},
    }

    for row in rows:
        status = row["status"]
        if status in summary:
            key = "seen" if row["acknowledged"] else "unseen"
            summary[status][key] = row["count"]

    return summary



# ---------- Live Monitoring ----------

@app.post("/monitor/start")
def start_monitoring(body: MonitorStartIn):
    """Start background monitoring for all engines in a dataset."""
    check_dataset(body.dataset)

    try:
        return monitor.start_monitor(
            body.dataset,
            body.model,
            body.speed
        )

    except RuntimeError as error:
        raise HTTPException(409, str(error))

    except ValueError as error:
        raise HTTPException(422, str(error))


@app.post("/monitor/stop")
def stop_monitoring():
    """Stop the current monitoring run."""
    return monitor.stop_monitor()


@app.get("/monitor/status")
def monitoring_status():
    """Return current monitoring state and engine statuses."""
    return monitor.get_status()


@app.get("/monitor/events")
def monitoring_events(since_id: int = 0):
    """Return new alerts from the current monitoring run."""
    if since_id < 0:
        raise HTTPException(
            422,
            "since_id must be zero or greater"
        )

    return monitor.get_events(since_id)

# ---------- Maintenance Report ----------

@app.get("/reports/maintenance")
def maintenance_report(
    dataset: str,
    model: ModelName = config.API_MODEL,
    conn=Depends(get_db)
):
    """Download maintenance recommendations as CSV."""

    check_dataset(dataset)

    rows = conn.execute(
        """
        SELECT engine, cycle, rul, status
        FROM predictions
        WHERE dataset = ? AND model = ?
        ORDER BY id DESC
        """,
        (dataset, model)
    ).fetchall()

    latest = {}

    for row in rows:
        if row["engine"] not in latest:
            latest[row["engine"]] = dict(row)

    report = []

    for engine, row in latest.items():
        status = row["status"]

        if status == "Critical":
            action = "Immediate maintenance"
        elif status == "Warning":
            action = "Schedule maintenance"
        else:
            action = "Continue monitoring"

        alert_count = conn.execute(
            """
            SELECT COUNT(*)
            FROM alerts
            WHERE dataset = ? AND model = ? AND engine = ?
            """,
            (dataset, model, engine)
        ).fetchone()[0]

        report.append({
            "engine": engine,
            "cycles": row["cycle"],
            "predicted_rul": row["rul"],
            "status": status,
            "action": action,
            "alerts": alert_count
        })

    report.sort(key=lambda item: item["predicted_rul"])

    df = pd.DataFrame(
        report,
        columns=[
            "engine", "cycles", "predicted_rul",
            "status", "action", "alerts"
        ]
    )

    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition":
                f'attachment; filename="maintenance_{dataset}_{model}.csv"'
        }
    )

