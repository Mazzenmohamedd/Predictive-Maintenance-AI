import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import train
from models import LSTMModel, GRUModel
from windows import EngineDataset


def make_loader(n=64, window=config.WINDOW_SIZE, n_features=14):
    X = np.random.rand(n, window, n_features).astype(np.float32)
    y = (X[:, -1, 0] * config.RUL_CAP).astype(np.float32)   # simple target the model can learn
    return DataLoader(EngineDataset(X, y), batch_size=16, shuffle=False)


@pytest.mark.parametrize("Model", [LSTMModel, GRUModel])
def test_output_shape(Model):
    model = Model(n_features=14)
    X = torch.rand(8, config.WINDOW_SIZE, 14)
    assert model(X).shape == (8,)          # one RUL value per window


def test_predict_is_never_negative():
    model = LSTMModel(n_features=14).to(train.DEVICE)
    preds = train.predict(model, make_loader())
    assert preds.shape == (64,)
    assert (preds >= 0).all()


@pytest.mark.parametrize("Model", [LSTMModel, GRUModel])
def test_training_lowers_the_loss(Model):
    torch.manual_seed(0)
    loader = make_loader()
    model = Model(n_features=14).to(train.DEVICE)
    history = train.train_model(model, loader, loader, lr=1e-2, max_epochs=20, patience=20)
    assert history["val_rmse"][-1] < history["val_rmse"][0]


def test_early_stopping_keeps_the_best_epoch():
    torch.manual_seed(0)
    loader = make_loader()
    model = LSTMModel(n_features=14).to(train.DEVICE)
    history = train.train_model(model, loader, loader, lr=1e-2, max_epochs=20, patience=3)
    y = loader.dataset.y.numpy()
    rmse_after = np.sqrt(np.mean((train.predict(model, loader) - y) ** 2))
    # the restored model gives the best validation RMSE seen during training
    assert np.isclose(rmse_after, min(history["val_rmse"]), atol=1e-3)


def test_saved_ensemble_loads_and_predicts_the_same(tmp_path):
    settings = {"hidden_size": 16, "num_layers": 1, "dropout": 0.0}
    models = [GRUModel(14, **settings).to(train.DEVICE) for _ in range(3)]
    path = tmp_path / "gru_test.pt"
    torch.save({"model": "gru", "state_dicts": [m.state_dict() for m in models],
                "n_features": 14, "model_settings": settings}, path)

    loaded = train.load_ensemble(path)
    loader = make_loader()
    assert len(loaded) == 3
    assert np.allclose(train.predict_ensemble(models, loader), train.predict_ensemble(loaded, loader))


def test_ensemble_is_the_average_of_the_models():
    models = [LSTMModel(14).to(train.DEVICE) for _ in range(3)]
    loader = make_loader()
    each = [train.predict(m, loader) for m in models]
    assert np.allclose(train.predict_ensemble(models, loader), np.mean(each, axis=0))
