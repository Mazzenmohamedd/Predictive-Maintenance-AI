"""Prediction for the backend: load a saved model and turn a window of sensor readings into a RUL.
The models run with onnxruntime from the files export_models.py writes, so the server needs no torch
(training and compare.py still use torch).

    from predict import predict_rul, health_status, predict_engine
    rul = predict_rul(window, "FD001")        # window: (WINDOW_SIZE, n_sensors), scaled like windows.py
    health_status(rul)                        # "Healthy" / "Warning" / "Critical"
    predict_engine("FD001", engine=3, cycle=120)
"""
from functools import lru_cache

import joblib
import numpy as np
import onnxruntime
import pandas as pd

import config
from data_loading import apply_condition_scalers, assign_conditions, load_and_clean, split_and_scale

MODEL_NAMES = ["lstm", "gru"]
MODELS_DIR = config.BASE_DIR / "models"
PRECOMPUTED = config.BASE_DIR / "results" / "precomputed_rul.parquet"   # written by export_models.py


@lru_cache(maxsize=None)   # load every model only once
def load_model(dataset, model_name=config.API_MODEL):
    """The saved 5-seed ensemble as one ONNX model: it averages the seeds and clips at 0 itself."""
    return onnxruntime.InferenceSession(str(MODELS_DIR / f"{model_name}_{dataset}.onnx"),
                                        providers=["CPUExecutionProvider"])


def predict_windows(windows, dataset, model_name=config.API_MODEL, batch_size=512):
    """Many windows at once: (n, WINDOW_SIZE, n_sensors) -> n predicted RULs (average of the ensemble)."""
    windows = np.asarray(windows, dtype=np.float32)
    model = load_model(dataset, model_name)
    return np.concatenate([model.run(None, {"window": windows[start:start + batch_size]})[0]
                           for start in range(0, len(windows), batch_size)])


def predict_rul(window, dataset, model_name=config.API_MODEL):
    """window: (WINDOW_SIZE, n_sensors) of scaled readings -> predicted RUL (average of the ensemble)."""
    return float(predict_windows(np.asarray(window)[None], dataset, model_name)[0])   # a batch of one


def health_status(rul):
    if rul <= config.CRITICAL_RUL:
        return "Critical"
    if rul <= config.WARNING_RUL:
        return "Warning"
    return "Healthy"


@lru_cache(maxsize=None)   # prepare each dataset only once
def load_test_data(dataset):
    """Test engines of a dataset: the raw readings (for charts) and the scaled ones (for the model),
    prepared exactly like in training."""
    train_df, test_df, sensor_cols = load_and_clean(dataset)
    _, _, scaled_df = split_and_scale(train_df, test_df, sensor_cols, dataset)
    return test_df, scaled_df, sensor_cols


def engine_ids(dataset):
    test_df, _, _ = load_test_data(dataset)
    return sorted(int(e) for e in test_df["unit_id"].unique())


def last_window(readings):
    """The last WINDOW_SIZE rows of scaled readings. Shorter histories are padded by repeating
    their first reading, like the test windows in windows.py."""
    readings = np.asarray(readings)[-config.WINDOW_SIZE:]
    if len(readings) < config.WINDOW_SIZE:
        pad = np.repeat(readings[:1], config.WINDOW_SIZE - len(readings), axis=0)
        readings = np.vstack([pad, readings])
    return readings


def window_at(dataset, engine, cycle):
    """The window of an engine at `cycle`: its last WINDOW_SIZE cycles up to there."""
    _, scaled_df, sensor_cols = load_test_data(dataset)
    engine_df = scaled_df[scaled_df["unit_id"] == engine].sort_values("cycle")
    return last_window(engine_df[engine_df["cycle"] <= cycle][sensor_cols].values)


@lru_cache(maxsize=None)
def load_preprocessing(dataset):
    """The operating-condition KMeans and per-condition scalers used for the test data."""
    load_test_data(dataset)   # fits and saves them exactly like in training
    folder = config.ARTIFACTS_DIR / dataset
    return joblib.load(folder / "conditions_kmeans.pkl"), joblib.load(folder / "scalers.pkl")


def window_from_raw(raw_df, dataset):
    """Raw readings of one engine (C-MAPSS columns incl. the 3 settings) -> the model's window,
    prepared like the test data: same operating conditions, same scalers, same padding."""
    _, _, sensor_cols = load_test_data(dataset)
    kmeans, scalers = load_preprocessing(dataset)
    df = apply_condition_scalers(assign_conditions(raw_df, kmeans), scalers, sensor_cols)
    return last_window(df.sort_values("cycle")[sensor_cols].values)


def predict_engine(dataset, engine, cycle=None, model_name=config.API_MODEL):
    """Predict an engine's RUL at a given cycle (default: its last cycle)."""
    _, scaled_df, _ = load_test_data(dataset)
    engine_df = scaled_df[scaled_df["unit_id"] == engine]
    if engine_df.empty:
        raise ValueError(f"engine {engine} not in {dataset}")
    last_cycle = int(engine_df["cycle"].max())
    cycle = last_cycle if cycle is None else cycle
    if not 1 <= cycle <= last_cycle:
        raise ValueError(f"cycle must be between 1 and {last_cycle}")

    rul = predict_rul(window_at(dataset, engine, cycle), dataset, model_name)
    true_rul = float(engine_df.loc[engine_df["cycle"] == cycle, "RUL"].iloc[0])   # capped at 125
    return {"dataset": dataset, "engine": engine, "cycle": cycle, "last_cycle": last_cycle,
            "model": model_name, "rul": round(rul, 2), "status": health_status(rul),
            "true_rul": true_rul}


def engine_windows(dataset, engine):
    """The window at every cycle of an engine: (n_cycles, WINDOW_SIZE, n_sensors).
    Same result as window_at() for each cycle, built in one go (cycles run 1, 2, 3, ...)."""
    _, scaled_df, sensor_cols = load_test_data(dataset)
    readings = scaled_df[scaled_df["unit_id"] == engine].sort_values("cycle")[sensor_cols].values
    padded = np.vstack([np.repeat(readings[:1], config.WINDOW_SIZE - 1, axis=0), readings])
    return np.stack([padded[i:i + config.WINDOW_SIZE] for i in range(len(readings))])


@lru_cache(maxsize=None)
def predict_fleet(dataset, model_name=config.API_MODEL):
    """Every test engine of a dataset at its last cycle, predicted in one batch."""
    ids = engine_ids(dataset)
    windows = np.stack([window_at(dataset, e, 10**6) for e in ids])   # a cycle past the end = last cycle
    ruls = predict_windows(windows, dataset, model_name)
    _, scaled_df, _ = load_test_data(dataset)
    last = scaled_df.sort_values("cycle").groupby("unit_id").last()
    return [{"engine": e, "cycles": int(last.loc[e, "cycle"]), "rul": round(float(r), 2),
             "status": health_status(r), "true_rul": float(last.loc[e, "RUL"])} for e, r in zip(ids, ruls)]


@lru_cache(maxsize=None)
def load_precomputed():
    return pd.read_parquet(PRECOMPUTED) if PRECOMPUTED.exists() else None


def rul_trajectories(dataset, model_name=config.API_MODEL):
    """Predicted RUL at every cycle of every test engine: {engine: array, one value per cycle}.
    Read from results/precomputed_rul.parquet (export_models.py) when it is there, so replaying the whole
    fleet costs nothing; otherwise predicted now, which takes about half a minute per dataset on a CPU."""
    table = load_precomputed()
    if table is not None and (table["dataset"] == dataset).any():
        rows = table[table["dataset"] == dataset].sort_values(["engine", "cycle"])
        return {int(e): part[model_name].to_numpy() for e, part in rows.groupby("engine")}
    return {e: predict_windows(engine_windows(dataset, e), dataset, model_name) for e in engine_ids(dataset)}
