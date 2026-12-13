# Predictive Maintenance AI (NASA C-MAPSS)

## Data

We use the cleaned C-MAPSS version on Hugging Face:
https://huggingface.co/datasets/SoyVitou/NASA-C-MAPSS-Turbofan-Engine

Download the `processed/` folder and put it in `data/` so the paths look like this:

```
data/processed/FD001/train.parquet
data/processed/FD001/test.parquet
data/processed/FD002/...
data/processed/FD004/...
```

Or just run (on Colab add `!` before it):

```bash
python download_data.py
```

## Usage

```python
from windows import get_dataloaders
train_loader, val_loader, test_loader = get_dataloaders("FD002")
```

Every dataset gives `X = (n_windows, 50, 14)` and `y = (n_windows,)`.


## XGBoost Baseline

`models/XGBoostBaseline.ipynb` trains one XGBoost regressor per dataset (FD001, FD002, FD004) as a classical reference for the deep learning models.

- Each sensor in the window is summarised by its last value, mean and slope (14 x 3 = 42 features).
- RUL is capped at 125 for train, validation **and test**, so every model is scored the same way.
- Early stopping on the validation set (lr 0.05, max_depth 4, up to 4000 trees).

Test results (val and test are saved to `evaluation/xgboost_results/xgb_metrics.csv`):

| Dataset | MAE | RMSE | NASA Score |
|---|---|---|---|
| FD001 | 9.49 | 12.86 | 263.10 |
| FD002 | 9.93 | 13.89 | 807.57 |
| FD004 | 10.55 | 14.99 | 1119.27 |

XGBoost does best on FD001 (one operating condition) and is weaker on FD002 and FD004 (six operating conditions), where sequence models are expected to do better.

Run the notebook top to bottom. Models are saved to `artifacts/xgboost/` (not committed).

## Evaluation

All models are scored with the same function, `evaluation/evaluate.py`:

```python
from evaluate import evaluate
table = evaluate(val_pred, test_pred, "FD001")   # predictions for the val and test windows
```

It loads the true RUL of the dataset's validation and test windows (in the order `windows.py` builds them) and returns a table with one row per split: `Dataset, Split, MAE, RMSE, NASA Score`. The metrics themselves are in `evaluation/metrics.py`. The validation NASA score is a sum over thousands of windows, so it is much larger than the test score (one window per engine) and should only be compared between models, not with the test score.

Tests: `pytest tests/test_evaluate.py`.

## LSTM

`models.py` has the LSTM (2 layers, hidden size 64, dropout 0.2). `train.py` trains any model with early stopping (patience 10), keeps the best epoch and draws the loss curve. It uses the GPU when there is one.

```bash
python train.py            # FD001, FD002 and FD004
python train.py FD001      # one dataset
```

Tests: `pytest tests/test_lstm.py`. Val and test metrics come from `evaluate.py`. The report section is in `reports/lstm_section.md`.

Models are saved to `models/lstm_FD00X.pt` (with their settings), results and loss plots to `evaluation/lstm_results/`. To load a model on a machine without a GPU use `torch.load(path, map_location="cpu")`.

Test results:

| Dataset | MAE | RMSE | NASA Score |
|---|---|---|---|
| FD001 | 9.36 | 13.82 | 401.30 |
| FD002 | 9.27 | 12.63 | 716.28 |
| FD004 | 10.01 | 14.21 | 983.70 |

The LSTM beats XGBoost on FD002 and FD004 (six operating conditions) and is worse on FD001 (one condition), where the XGBoost summary features are already enough.

## Window size

We tried windows of 30, 40 and 50 cycles (LSTM with 3 seeds each, and XGBoost). To compare them fairly, every window size was scored on the same validation windows (windows ending at cycle 50 or later). Window 50 was best for both models on all three datasets, so `config.WINDOW_SIZE = 50`. With 50, test engines shorter than 50 cycles are padded (7 in FD001, 24 in FD002, 20 in FD004).
