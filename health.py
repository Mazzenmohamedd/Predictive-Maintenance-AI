"""How far each engine part has drifted from its healthy state, for the 3D view.

The models predict one number, the RUL; they do not say which part is wearing out.
This module adds a simple, separate indicator for the dashboard: each part of the
engine is linked to the C-MAPSS sensors that measure it, and its "drift" is how far
those sensors have moved from the engine's own first 30 cycles, compared with how far
they typically move by the time an engine fails (measured on the training engines).

    0%   = the sensors look like they did at the start of the engine's life
    100% = they have moved as much as a typical training engine's sensors at failure

It is a heuristic for visualisation, not a model output and not a diagnosis.
"""
from functools import lru_cache

import numpy as np

import config
import predict
from data_loading import load_and_clean, split_and_scale

# engine parts from front to back, with the sensors that measure them (C-MAPSS documentation)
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
SENSORS = {   # name, unit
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
# fault modes simulated in each dataset (C-MAPSS readme, Saxena et al. 2008). The data does not say
# which mode a given engine has, so the dashboard shows this as dataset context, not per-engine diagnosis.
FAULT_MODES = {
    "FD001": ["HPC"],
    "FD002": ["HPC"],
    "FD003": ["HPC", "Fan"],
    "FD004": ["HPC", "Fan"],
}
BASELINE_CYCLES = 30   # an engine's first cycles = its healthy reference (no drift is shown before that)
RECENT_CYCLES = 20     # average the latest cycles to smooth out sensor noise


@lru_cache(maxsize=None)
def failure_shift(dataset):
    """How much each scaled sensor moves between the first cycles and failure, on the training engines
    (median over engines)."""
    train_df, test_df, sensor_cols = load_and_clean(dataset)
    tr_df, _, _ = split_and_scale(train_df, test_df, sensor_cols, dataset)
    shifts = []
    for _, engine in tr_df.groupby("unit_id"):
        values = engine.sort_values("cycle")[sensor_cols].values
        shifts.append(values[-RECENT_CYCLES:].mean(axis=0) - values[:BASELINE_CYCLES].mean(axis=0))
    return dict(zip(sensor_cols, np.median(shifts, axis=0)))


def component_drift(dataset, engine):
    """Drift (0-100%) of every part at every cycle of an engine: {part: [drift at cycle 1, 2, ...]}."""
    _, scaled_df, sensor_cols = predict.load_test_data(dataset)
    values = scaled_df[scaled_df["unit_id"] == engine].sort_values("cycle")[sensor_cols]
    recent = values.rolling(RECENT_CYCLES, min_periods=1).mean()
    baseline = values.iloc[:BASELINE_CYCLES].mean()                 # the engine's own healthy reference
    shift = failure_shift(dataset)
    # size of the move, whatever its direction: some sensors (e.g. core speed) rise in one engine and fall
    # in another, and FD004's two fault modes push some sensors in opposite directions
    sensor_drift = {s: np.clip(np.abs(recent[s] - baseline[s]) / abs(shift[s]), 0, 1) if abs(shift[s]) > 1e-3
                    else np.zeros(len(values)) for s in sensor_cols}
    drift = {part: 100 * np.mean([sensor_drift[s] for s in sensors], axis=0) for part, sensors in COMPONENTS.items()}
    for part in drift:
        drift[part][:BASELINE_CYCLES] = 0    # still measuring the reference
    return {part: np.round(d, 1).tolist() for part, d in drift.items()}


@lru_cache(maxsize=None)
def trajectory(dataset, engine, model_name=config.API_MODEL):
    """Everything the simulator plays back, for every cycle of an engine."""
    _, scaled_df, _ = predict.load_test_data(dataset)
    engine_df = scaled_df[scaled_df["unit_id"] == engine].sort_values("cycle")
    ruls = predict.predict_windows(predict.engine_windows(dataset, engine), dataset, model_name)
    return {"dataset": dataset, "engine": engine, "model": model_name,
            "cycles": engine_df["cycle"].astype(int).tolist(),
            "rul": np.round(ruls, 2).tolist(),
            "status": [predict.health_status(r) for r in ruls],
            "true_rul": engine_df["RUL"].astype(float).tolist(),
            "components": component_drift(dataset, engine)}
