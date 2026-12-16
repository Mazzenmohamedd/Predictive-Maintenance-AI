"""The files export_models.py writes: the ONNX models must give the same RUL as the torch ensembles,
and the precomputed RUL must be what the models predict now (else run python export_models.py again)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config
import predict

needs_data = pytest.mark.skipif(not (config.DATA_DIR / "FD001").exists(), reason="run download_data.py first")


@needs_data
@pytest.mark.parametrize("dataset", config.DATASETS)
@pytest.mark.parametrize("name", predict.MODEL_NAMES)
def test_onnx_model_matches_the_torch_ensemble(dataset, name):
    import torch
    import train
    windows = predict.engine_windows(dataset, predict.engine_ids(dataset)[0])
    models = train.load_ensemble(train.MODELS_DIR / f"{name}_{dataset}.pt")
    with torch.no_grad():
        X = torch.tensor(windows, dtype=torch.float32).to(train.DEVICE)
        expected = np.clip(np.mean([m.eval()(X).cpu().numpy() for m in models], axis=0), 0, None)
    assert np.allclose(predict.predict_windows(windows, dataset, name), expected, atol=0.01)


@needs_data
@pytest.mark.parametrize("dataset", config.DATASETS)
def test_precomputed_rul_is_what_the_models_predict(dataset):
    table = pd.read_parquet(predict.PRECOMPUTED)
    table = table[table["dataset"] == dataset]
    cycles = predict.load_test_data(dataset)[0].groupby("unit_id")["cycle"].max()
    assert table.groupby("engine")["cycle"].max().to_dict() == cycles.to_dict()   # every engine, every cycle
    ids = predict.engine_ids(dataset)
    for engine in [ids[0], ids[-1]]:
        rows = table[table["engine"] == engine].sort_values("cycle")
        windows = predict.engine_windows(dataset, engine)
        for name in predict.MODEL_NAMES:
            assert np.allclose(rows[name], predict.predict_windows(windows, dataset, name), atol=0.01)


@needs_data
def test_rul_trajectories_read_the_file_or_predict(monkeypatch):
    from_file = predict.rul_trajectories("FD001", "gru")
    monkeypatch.setattr(predict, "load_precomputed", lambda: None)    # as if the file were missing
    computed = predict.rul_trajectories("FD001", "gru")
    assert sorted(from_file) == sorted(computed) == predict.engine_ids("FD001")
    for engine in [1, 34]:
        assert np.allclose(from_file[engine], computed[engine], atol=0.01)
