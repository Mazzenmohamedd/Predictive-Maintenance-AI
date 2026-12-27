from functools import lru_cache

import numpy as np

import config
import predict
from data_loading import load_and_clean, split_and_scale

COMPONENTS = {
    "Fan": ["Nf", "NRf", "BPR"],
    "LPC": ["T24"],
    "HPC": ["T30", "P30", "Ps30", "Nc", "NRc"],
    "Combustor": ["phi"],
    "HPT": ["htBleed", "W31"],
    "LPT": ["T50", "W32"],
}
COMPONENT_NAMES = {
    "Fan": "Fan",
    "LPC": "Low-pressure compressor",
    "HPC": "High-pressure compressor",
    "Combustor": "Combustor",
    "HPT": "High-pressure turbine",
    "LPT": "Low-pressure turbine",
}
SENSORS = {
    "T24": ("Total temperature at LPC outlet", "°R"),
    "T30": ("Total temperature at HPC outlet", "°R"),
    "T50": ("Total temperature at LPT outlet", "°R"),
    "P30": ("Total pressure at HPC outlet", "psia"),
    "Nf": ("Physical fan speed", "rpm"),
    "Nc": ("Physical core speed", "rpm"),
    "Ps30": ("Static pressure at HPC outlet", "psia"),
    "phi": ("Ratio of fuel flow to Ps30", "pps/psi"),
    "NRf": ("Corrected fan speed", "rpm"),
    "NRc": ("Corrected core speed", "rpm"),
    "BPR": ("Bypass ratio", ""),
    "htBleed": ("Bleed enthalpy", ""),
    "W31": ("HPT coolant bleed", "lbm/s"),
    "W32": ("LPT coolant bleed", "lbm/s"),
}
FAULT_MODES = {
    "FD001": ["HPC"],
    "FD002": ["HPC"],
    "FD003": ["HPC", "Fan"],
    "FD004": ["HPC", "Fan"],
}
BASELINE_CYCLES = 30
RECENT_CYCLES = 20


@lru_cache(maxsize=None)
def failure_shift(dataset):
    train_df, test_df, sensor_cols = load_and_clean(dataset)
    tr_df, _, _ = split_and_scale(train_df, test_df, sensor_cols, dataset)
    shifts = []
    for _, engine in tr_df.groupby("unit_id"):
        values = engine.sort_values("cycle")[sensor_cols].values
        shifts.append(values[-RECENT_CYCLES:].mean(axis=0) - values[:BASELINE_CYCLES].mean(axis=0))
    return dict(zip(sensor_cols, np.median(shifts, axis=0)))


def component_drift(dataset, engine):
    _, scaled_df, sensor_cols = predict.load_test_data(dataset)
    values = scaled_df[scaled_df["unit_id"] == engine].sort_values("cycle")[sensor_cols]
    recent = values.rolling(RECENT_CYCLES, min_periods=1).mean()
    baseline = values.iloc[:BASELINE_CYCLES].mean()
    shift = failure_shift(dataset)
    sensor_drift = {s: np.clip(np.abs(recent[s] - baseline[s]) / abs(shift[s]), 0, 1) if abs(shift[s]) > 1e-3
                    else np.zeros(len(values)) for s in sensor_cols}
    drift = {part: 100 * np.mean([sensor_drift[s] for s in sensors], axis=0) for part, sensors in COMPONENTS.items()}
    for part in drift:
        drift[part][:BASELINE_CYCLES] = 0
    return {part: np.round(d, 1).tolist() for part, d in drift.items()}


@lru_cache(maxsize=None)
def trajectory(dataset, engine, model_name=config.API_MODEL):
    _, scaled_df, _ = predict.load_test_data(dataset)
    engine_df = scaled_df[scaled_df["unit_id"] == engine].sort_values("cycle")
    ruls = predict.predict_windows(predict.engine_windows(dataset, engine), dataset, model_name)
    return {"dataset": dataset, "engine": engine, "model": model_name,
            "cycles": engine_df["cycle"].astype(int).tolist(),
            "rul": np.round(ruls, 2).tolist(),
            "status": [predict.health_status(r) for r in ruls],
            "true_rul": engine_df["RUL"].astype(float).tolist(),
            "components": component_drift(dataset, engine)}
