import sys
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

import config
from windows import get_dataloaders
from models import LSTMModel
sys.path.insert(0, str(config.BASE_DIR / "evaluation"))
from evaluate import evaluate

LSTM_SETTINGS = {"hidden_size": 64, "num_layers": 2, "dropout": 0.2}
TRAIN_SETTINGS = {"lr": 1e-3, "max_epochs": 100, "patience": 10}

MODELS_DIR = config.BASE_DIR / "models"
RESULTS_DIR = config.BASE_DIR / "evaluation" / "lstm_results"

# use the GPU if there is one (e.g. on Colab), otherwise the CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def predict(model, loader):
    model.eval()
    preds = []
    with torch.no_grad():
        for X, _ in loader:
            preds.append(model(X.to(DEVICE)).cpu().numpy())
    return np.clip(np.concatenate(preds), 0, None)


def train_model(model, train_loader, val_loader, lr, max_epochs, patience):
    """Works for any model that maps a window to one RUL value. Returns the loss history."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    history = {"train_rmse": [], "val_rmse": []}
    best_val, best_state, bad_epochs = float("inf"), None, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            n += len(y)

        train_rmse = np.sqrt(total / n)
        y_val = val_loader.dataset.y.numpy()
        val_rmse = np.sqrt(np.mean((predict(model, val_loader) - y_val) ** 2))
        history["train_rmse"].append(train_rmse)
        history["val_rmse"].append(val_rmse)
        print(f"epoch {epoch:3d} | train RMSE {train_rmse:6.2f} | val RMSE {val_rmse:6.2f}")

        # early stopping: keep the best epoch, stop after `patience` epochs without improvement
        if val_rmse < best_val:
            best_val, best_state, bad_epochs = val_rmse, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stopping, best val RMSE {best_val:.2f}")
                break

    model.load_state_dict(best_state)
    return history


def plot_loss(history, title, path):
    plt.figure(figsize=(7, 4))
    plt.plot(history["train_rmse"], label="train")
    plt.plot(history["val_rmse"], label="validation")
    plt.xlabel("epoch")
    plt.ylabel("RMSE")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def run(dataset):
    torch.manual_seed(config.RANDOM_SEED)
    train_loader, val_loader, test_loader = get_dataloaders(dataset)
    n_features = train_loader.dataset.X.shape[2]

    model = LSTMModel(n_features, **LSTM_SETTINGS).to(DEVICE)
    print(f"training {dataset} on {DEVICE}")
    history = train_model(model, train_loader, val_loader, **TRAIN_SETTINGS)

    # save the model together with the settings used to build it
    torch.save({"state_dict": model.state_dict(), "n_features": n_features,
                "lstm_settings": LSTM_SETTINGS, "train_settings": TRAIN_SETTINGS},
               MODELS_DIR / f"lstm_{dataset}.pt")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_loss(history, f"LSTM {dataset}", RESULTS_DIR / f"lstm_{dataset}_loss.png")

    return evaluate(predict(model, val_loader), predict(model, test_loader), dataset)


if __name__ == "__main__":
    datasets = sys.argv[1:] or config.DATASETS   # e.g. python train.py FD001
    results = pd.concat([run(d) for d in datasets], ignore_index=True)
    results.to_csv(RESULTS_DIR / "lstm_metrics.csv", index=False)
    print(results.to_string(index=False))
