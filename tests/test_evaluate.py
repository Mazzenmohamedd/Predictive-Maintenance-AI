import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))
import config
from metrics import calculate_metrics
from evaluate import evaluate, get_targets

needs_data = pytest.mark.skipif(not (config.DATA_DIR / "FD001").exists(),
                                reason="run download_data.py first")


def test_metrics_on_known_numbers():
    # one prediction 13 too early, one 10 too late
    m = calculate_metrics(np.array([100, 100]), np.array([87, 110]))
    assert m["MAE"] == pytest.approx(11.5)
    assert m["RMSE"] == pytest.approx(np.sqrt((13**2 + 10**2) / 2))
    assert m["NASA Score"] == pytest.approx((np.e - 1) + (np.e - 1))   # e^(13/13)-1 + e^(10/10)-1


def test_nasa_score_punishes_late_more_than_early():
    early = calculate_metrics([100], [90])["NASA Score"]
    late = calculate_metrics([100], [110])["NASA Score"]
    assert late > early


@needs_data
def test_perfect_predictions_give_zero_error():
    y_val, y_test = get_targets("FD001")
    table = evaluate(y_val, y_test, "FD001")
    assert list(table["Split"]) == ["val", "test"]
    assert (table[["MAE", "RMSE", "NASA Score"]] == 0).all().all()


@needs_data
def test_targets_are_capped_and_one_per_test_engine():
    y_val, y_test = get_targets("FD001")
    assert y_val.max() <= config.RUL_CAP and y_test.max() <= config.RUL_CAP
    assert len(y_test) == 100   # FD001 has 100 test engines


@needs_data
def test_wrong_number_of_predictions_raises():
    y_val, y_test = get_targets("FD001")
    with pytest.raises(ValueError):
        evaluate(y_val, y_test[:-1], "FD001")
