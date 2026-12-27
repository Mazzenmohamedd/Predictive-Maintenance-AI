import sys
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from windows import get_dataloaders
from models import LSTMModel, GRUModel
sys.path.insert(0, str(config.BASE_DIR / "evaluation"))
from evaluate import evaluate

MODELS = {"lstm": LSTMModel, "gru": GRUModel}
MODEL_SETTINGS = {"hidden_size": 64, "num_layers": 2, "dropout": 0.2}
TRAIN_SETTINGS = {"lr": 1e-3, "max_epochs": 100, "patience": 10}
SEEDS = [42, 43, 44, 45, 46]

MODELS_DIR = config.BASE_DIR / "models"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def predict(model, loader):
    model.eval()
    preds = []
    with torch.no_grad():
        for X, _ in loader:
            preds.append(model(X.to(DEVICE)).cpu().numpy())
    return np.clip(np.concatenate(preds), 0, None)


def predict_ensemble(models, loader):
    return np.mean([predict(model, loader) for model in models], axis=0)


def load_ensemble(path):
    ckpt = torch.load(path, map_location=DEVICE)
    models = []
    for state_dict in ckpt["state_dicts"]:
        model = MODELS[ckpt["model"]](ckpt["n_features"], **ckpt["model_settings"]).to(DEVICE)
        model.load_state_dict(state_dict)
        models.append(model)
    return models


def train_model(model, train_loader, val_loader, lr, max_epochs, patience):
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

        if val_rmse < best_val:
            best_val, best_state, bad_epochs = val_rmse, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stopping, best val RMSE {best_val:.2f}")
                break

    model.load_state_dict(best_state)
    return history


def plot_loss(histories, title, path):
    plt.figure(figsize=(7, 4))
    for seed, history in zip(SEEDS, histories):
        line, = plt.plot(history["val_rmse"], label=f"val (seed {seed})")
        plt.plot(history["train_rmse"], color=line.get_color(), linestyle="--", alpha=0.5)
    plt.xlabel("epoch")
    plt.ylabel("RMSE")
    plt.title(title + "  (dashed = train)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def results_dir(model_name):
    return config.BASE_DIR / "evaluation" / f"{model_name}_results"


def run(model_name, dataset):
    train_loader, val_loader, test_loader = get_dataloaders(dataset)
    n_features = train_loader.dataset.X.shape[2]

    models, histories = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = MODELS[model_name](n_features, **MODEL_SETTINGS).to(DEVICE)
        print(f"training {model_name} on {dataset}, seed {seed} ({DEVICE})")
        histories.append(train_model(model, train_loader, val_loader, **TRAIN_SETTINGS))
        models.append(model)

    torch.save({"model": model_name, "state_dicts": [m.state_dict() for m in models], "seeds": SEEDS,
                "n_features": n_features, "model_settings": MODEL_SETTINGS, "train_settings": TRAIN_SETTINGS},
               MODELS_DIR / f"{model_name}_{dataset}.pt")
    results_dir(model_name).mkdir(parents=True, exist_ok=True)
    plot_loss(histories, f"{model_name.upper()} {dataset}",
              results_dir(model_name) / f"{model_name}_{dataset}_loss.png")

    return evaluate(predict_ensemble(models, val_loader), predict_ensemble(models, test_loader), dataset)


if __name__ == "__main__":
    args = sys.argv[1:]
    model_name = args.pop(0) if args and args[0] in MODELS else "lstm"
    datasets = args or config.DATASETS
    results = pd.concat([run(model_name, d) for d in datasets], ignore_index=True)
    results.to_csv(results_dir(model_name) / f"{model_name}_metrics.csv", index=False)
    print(results.to_string(index=False))
