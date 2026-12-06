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
