import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import train
from models import LSTMModel
from windows import EngineDataset


def make_loader(n=64, window=config.WINDOW_SIZE, n_features=14):
    X = np.random.rand(n, window, n_features).astype(np.float32)
    y = (X[:, -1, 0] * config.RUL_CAP).astype(np.float32)   # simple target the model can learn
    return DataLoader(EngineDataset(X, y), batch_size=16, shuffle=False)


def test_lstm_output_shape():
    model = LSTMModel(n_features=14)
    X = torch.rand(8, config.WINDOW_SIZE, 14)
    assert model(X).shape == (8,)          # one RUL value per window


def test_predict_is_never_negative():
    model = LSTMModel(n_features=14).to(train.DEVICE)
    preds = train.predict(model, make_loader())
    assert preds.shape == (64,)
    assert (preds >= 0).all()


def test_training_lowers_the_loss():
    torch.manual_seed(0)
    loader = make_loader()
    model = LSTMModel(n_features=14).to(train.DEVICE)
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


def test_saved_model_loads_and_predicts_the_same(tmp_path):
    model = LSTMModel(n_features=14, hidden_size=16, num_layers=1, dropout=0.0)
    path = tmp_path / "lstm_test.pt"
    torch.save({"state_dict": model.state_dict(), "n_features": 14,
                "lstm_settings": {"hidden_size": 16, "num_layers": 1, "dropout": 0.0}}, path)

    ckpt = torch.load(path, map_location="cpu")
    loaded = LSTMModel(ckpt["n_features"], **ckpt["lstm_settings"])
    loaded.load_state_dict(ckpt["state_dict"])

    X = torch.rand(4, config.WINDOW_SIZE, 14)
    model.eval(); loaded.eval()
    assert torch.allclose(model(X), loaded(X))
