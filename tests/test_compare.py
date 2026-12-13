import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config
import compare

needs_models = pytest.mark.skipif(
    not (config.DATA_DIR / "FD001").exists()
    or not (config.ARTIFACTS_DIR / "xgboost" / "xgb_FD001.json").exists(),
    reason="needs the data (download_data.py) and the XGBoost models (run the notebook)")


def test_summary_features_slope_matches_polyfit():
    X = np.random.rand(3, config.WINDOW_SIZE, 2)
    slope = compare.summary_features(X)[:, 4:]          # last 2 columns = slopes
    t = np.arange(config.WINDOW_SIZE)
    expected = [[np.polyfit(t, X[i, :, j], 1)[0] for j in range(2)] for i in range(3)]
    assert np.allclose(slope, expected)


@needs_models
def test_comparison_table_has_every_model_and_split(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "PLOTS_DIR", tmp_path)   # don't overwrite the real plots
    table = compare.compare("FD001")
    assert len(table) == 6                                # 3 models x (val, test)
    assert set(table["Model"]) == {"XGBoost", "LSTM", "GRU"}
    assert len(list(tmp_path.glob("*.png"))) == 2


@needs_models
def test_xgboost_numbers_match_the_notebook(tmp_path, monkeypatch):
    # same model + same features -> same test metrics as the notebook saved
    monkeypatch.setattr(compare, "PLOTS_DIR", tmp_path)
    table = compare.compare("FD001")
    ours = table[(table["Model"] == "XGBoost") & (table["Split"] == "test")].iloc[0]
    notebook = pd.read_csv(ROOT / "evaluation" / "xgboost_results" / "xgb_metrics.csv")
    theirs = notebook[(notebook["Dataset"] == "FD001") & (notebook["Split"] == "test")].iloc[0]
    assert ours["RMSE"] == pytest.approx(theirs["RMSE"], abs=0.01)
