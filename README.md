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

On Colab:

```python
from huggingface_hub import snapshot_download
snapshot_download("SoyVitou/NASA-C-MAPSS-Turbofan-Engine", repo_type="dataset",
                  allow_patterns="processed/*", local_dir="data")
```

## Usage

```python
from windows import get_dataloaders
train_loader, val_loader, test_loader = get_dataloaders("FD002")
```

Every dataset gives `X = (n_windows, 30, 14)` and `y = (n_windows,)`.


## XGBoost Baseline

`models/XGBoostBaseline.ipynb` trains one XGBoost regressor per dataset (FD001, FD002, FD004) as a classical reference for the deep learning models.

- Windows are flattened into 420 features.
- Train/validation RUL is capped at 125; the test RUL is kept uncapped.
- Early stopping on the validation set (lr 0.05, max_depth 4, up to 4000 trees).

Test results:


| Dataset | MAE | RMSE | NASA Score |
|---|---|---|---|
| FD001 | 11.30 | 14.71 | 324.51 |
| FD002 | 18.08 | 27.38 | 10865.56 |
| FD004 | 20.54 | 27.80 | 5359.58 |


XGBoost works well on FD001 (one operating condition) but degrades on FD002 and FD004 (six operating conditions), where sequence models are expected to do better. Part of that error is unavoidable, since the true test RUL reaches 194-195 while training is capped at 125.

Run the notebook top to bottom. Models are saved to `models/xgboost_results/` and metrics to `evaluation/xgboost_results/`.
