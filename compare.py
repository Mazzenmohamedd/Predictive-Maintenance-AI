"""Compare XGBoost, LSTM and GRU on every dataset.

Writes results/comparison.csv (val and test metrics from evaluate.py) and the
actual vs predicted plots in results/plots/. Needs the saved models:
models/lstm_*.pt and models/gru_*.pt (train.py) and artifacts/xgboost/xgb_*.json
(the XGBoost notebook).

    python compare.py
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # only save images, never open a window
import matplotlib.pyplot as plt
import xgboost as xgb
from torch.utils.data import DataLoader

import config
import train
from data_loading import load_and_clean, split_and_scale
from windows import EngineDataset, make_train_windows, make_test_windows
sys.path.insert(0, str(config.BASE_DIR / "evaluation"))
from evaluate import evaluate

RESULTS_DIR = config.BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
MODEL_NAMES = ["XGBoost", "LSTM", "GRU"]
COLORS = {"XGBoost": "#257de0", "LSTM": "#f47230", "GRU": "#00b894"}
STYLES = {"XGBoost": "-", "LSTM": "--", "GRU": "-."}   # second cue next to colour
N_ENGINES = 4   # validation engines drawn in the per-engine plot


# same features as in models/XGBoostBaseline.ipynb: last value, mean and slope of each sensor
def summary_features(X):
    last = X[:, -1, :]
    mean = X.mean(axis=1)
    t = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
    slope = (t[None, :, None] * (X - mean[:, None, :])).sum(axis=1) / (t ** 2).sum()
    return np.hstack([last, mean, slope])


def load_models(dataset):
    """Returns one predict function per model: windows (n, window, features) -> RUL (n,)."""
    lstm = train.load_ensemble(train.MODELS_DIR / f"lstm_{dataset}.pt")
    gru = train.load_ensemble(train.MODELS_DIR / f"gru_{dataset}.pt")
    booster = xgb.XGBRegressor()
    booster.load_model(config.ARTIFACTS_DIR / "xgboost" / f"xgb_{dataset}.json")

    def torch_predict(models):
        def f(X):
            loader = DataLoader(EngineDataset(X, np.zeros(len(X))), batch_size=256)
            return train.predict_ensemble(models, loader)
        return f

    return {"XGBoost": lambda X: np.clip(booster.predict(summary_features(X)), 0, None),
            "LSTM": torch_predict(lstm),
            "GRU": torch_predict(gru)}


def plot_test_scatter(dataset, y_test, preds, path):
    """Predicted vs actual RUL of every test engine, one panel per model."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharex=True, sharey=True)
    for ax, name in zip(axes, MODEL_NAMES):
        rmse = np.sqrt(np.mean((preds[name] - y_test) ** 2))
        ax.plot([0, config.RUL_CAP], [0, config.RUL_CAP], color="#9c9c9c", lw=1, label="perfect")
        ax.scatter(y_test, preds[name], s=18, color=COLORS[name], alpha=0.8,
                   edgecolor="white", linewidth=0.5)
        ax.set_title(f"{name}  (RMSE {rmse:.2f})")
        ax.set_xlabel("actual RUL")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("predicted RUL")
    fig.suptitle(f"{dataset} test engines: points above the grey line are late predictions (riskier)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_engines(dataset, val_df, sensor_cols, models, path):
    """RUL over the whole life of a few validation engines: actual vs each model."""
    lives = val_df.groupby("unit_id")["cycle"].max().sort_values()
    picks = lives.index[np.linspace(0, len(lives) - 1, N_ENGINES).astype(int)]   # short to long lives
    fig, axes = plt.subplots(1, N_ENGINES, figsize=(4 * N_ENGINES, 4), sharey=True)
    for ax, unit in zip(axes, picks):
        engine = val_df[val_df["unit_id"] == unit]
        X, y = make_train_windows(engine, sensor_cols, config.WINDOW_SIZE)
        cycles = engine.sort_values("cycle")["cycle"].values[config.WINDOW_SIZE - 1:]
        ax.plot(cycles, y, color="#191919", lw=2.5, label="actual")
        for name in MODEL_NAMES:
            ax.plot(cycles, models[name](X), color=COLORS[name], linestyle=STYLES[name], lw=1.8, label=name)
        ax.set_title(f"engine {unit} ({lives[unit]} cycles)")
        ax.set_xlabel("cycle")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("RUL")
    axes[-1].legend(loc="upper right")
    fig.suptitle(f"{dataset} validation engines: predicted RUL along the engine's life")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def compare(dataset):
    train_df, test_df, sensor_cols = load_and_clean(dataset)
    _, val_df, te_df = split_and_scale(train_df, test_df, sensor_cols, dataset)
    X_val, _ = make_train_windows(val_df, sensor_cols, config.WINDOW_SIZE)
    X_test, y_test = make_test_windows(te_df, sensor_cols, config.WINDOW_SIZE)
    models = load_models(dataset)

    tables, test_preds = [], {}
    for name in MODEL_NAMES:
        test_preds[name] = models[name](X_test)
        table = evaluate(models[name](X_val), test_preds[name], dataset)
        table.insert(1, "Model", name)
        tables.append(table)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_test_scatter(dataset, y_test, test_preds, PLOTS_DIR / f"{dataset}_test_actual_vs_predicted.png")
    plot_engines(dataset, val_df, sensor_cols, models, PLOTS_DIR / f"{dataset}_engines_actual_vs_predicted.png")
    return pd.concat(tables, ignore_index=True)


if __name__ == "__main__":
    results = pd.concat([compare(d) for d in config.DATASETS], ignore_index=True)
    results.to_csv(RESULTS_DIR / "comparison.csv", index=False)
    print(results[results["Split"] == "test"].to_string(index=False))
