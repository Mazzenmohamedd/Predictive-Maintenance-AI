import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, for config / windows
import config
from data_loading import load_and_clean, split_and_scale
from windows import make_train_windows, make_test_windows
from metrics import calculate_metrics


@lru_cache(maxsize=None)   # load each dataset only once, even if evaluate() is called many times
def get_targets(dataset):
    """True RUL of the validation and test windows, in the same order every model uses."""
    train_df, test_df, sensor_cols = load_and_clean(dataset)
    _, val_df, te_df = split_and_scale(train_df, test_df, sensor_cols, dataset)
    _, y_val = make_train_windows(val_df, sensor_cols, config.WINDOW_SIZE)
    _, y_test = make_test_windows(te_df, sensor_cols, config.WINDOW_SIZE)
    return y_val, y_test


def evaluate(val_pred, test_pred, dataset):
    """Takes a model's predictions and the dataset name, returns the metrics table:
    one row for validation and one for test."""
    y_val, y_test = get_targets(dataset)
    rows = []
    for split, y_true, y_pred in [("val", y_val, val_pred), ("test", y_test, test_pred)]:
        metrics = calculate_metrics(y_true, y_pred)
        rows.append({"Dataset": dataset, "Split": split,
                     **{name: round(value, 2) for name, value in metrics.items()}})
    return pd.DataFrame(rows)
