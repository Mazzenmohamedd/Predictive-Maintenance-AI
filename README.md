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

Every dataset gives `X = (n_windows, 30, 14)` and `y = (n_windows,)`.


## XGBoost Baseline

`models/XGBoostBaseline.ipynb` trains one XGBoost regressor per dataset (FD001, FD002, FD004) as a classical reference for the deep learning models.

- Each sensor in the window is summarised by its last value, mean and slope (14 x 3 = 42 features).
- RUL is capped at 125 for train, validation **and test**, so every model is scored the same way.
- Early stopping on the validation set (lr 0.05, max_depth 4, up to 4000 trees).

Test results (also saved to `evaluation/xgboost_results/xgb_test_metrics.csv`):

| Dataset | MAE | RMSE | NASA Score |
|---|---|---|---|
| FD001 | 9.13 | 12.06 | 217.49 |
| FD002 | 10.02 | 13.58 | 772.84 |
| FD004 | 11.35 | 16.15 | 1393.76 |

XGBoost does best on FD001 (one operating condition) and is weaker on FD002 and FD004 (six operating conditions), where sequence models are expected to do better.

Run the notebook top to bottom. Models are saved to `artifacts/xgboost/` (not committed).
