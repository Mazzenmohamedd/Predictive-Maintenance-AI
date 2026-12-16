# GRU, tuning and model comparison (member 5)

## Goal

1. Build a GRU with the same interface as the LSTM and train it on FD001, FD002 and FD004 with the same `train.py`.
2. Run organised experiments and record them, deciding on validation only.
3. Compare XGBoost, LSTM and GRU on every dataset in one table (`results/comparison.csv`) and with actual vs predicted plots.

## Model (`models.py`)

The GRU takes the same input and gives the same output as the LSTM, so `train.py`, `evaluate.py`, `compare.py` and the backend use both in the same way.

- **Input:** one window of 50 cycles x 14 sensors, scaled per operating condition.
- **Output:** one RUL value (cycles), capped at 125.

| Part | Setting |
|---|---|
| GRU layers | 2 |
| Hidden size | 64 |
| Dropout (between GRU layers) | 0.2 |
| Output | Linear layer on the last time step, predicting RUL / 125 |

A GRU cell has two gates (reset and update) where an LSTM cell has three and a separate cell state, so it has about a quarter fewer weights for the same hidden size. This cell is the only difference between the two models.

## Training (`train.py`)

- Same as the LSTM: MSE loss, Adam with learning rate 0.001, batch size 64, early stopping on validation RMSE with patience 10, keeping the best epoch.
- Train / validation split by engine (80 / 20).
- Ensemble of 5 runs (seeds 42-46) per dataset. The prediction is their average. All 5 are saved in `models/gru_FD00X.pt` with their settings.
- Loss curves (one per seed) and the metrics are in `evaluation/gru_results/`.

```bash
python train.py gru          # GRU on FD001, FD002 and FD004
python train.py gru FD004    # one dataset
```

## Experiments

All decisions were made on **validation RMSE**. Test results are shown for the record only.

### 1. Settings: learning rate, hidden size, dropout, window size

These were tuned first on the LSTM (see `reports/lstm_section.md`):

- Learning rate, hidden size and dropout: all settings tried were within 0.3 validation RMSE of each other, less than the change from one seed to another, so the base setting (lr 0.001, hidden 64, dropout 0.2) was kept.
- Window size: 50 cycles was clearly best on all three datasets (and for XGBoost), so `config.WINDOW_SIZE = 50`.

The GRU uses the same settings, so the two sequence models are compared on equal terms. We did not tune the GRU separately (see Limitations).

### 2. Ensemble and learning-rate scheduler

The biggest source of noise was the random seed: one training run moves the test RMSE by up to about 0.6. We compared, for both models:

- one run (seed 42),
- the average of 5 runs (seeds 42-46),
- the same 5 runs with a learning-rate scheduler (ReduceLROnPlateau, factor 0.5, patience 3).

| Model | Dataset | Val RMSE, one run | Val RMSE, ensemble | Val RMSE, ensemble + scheduler | Test RMSE, one run | Test RMSE, ensemble |
|---|---|---|---|---|---|---|
| LSTM | FD001 | 12.01 | 11.82 | **11.67** | 13.82 | **13.09** |
| LSTM | FD002 | 14.26 | **13.67** | 13.76 | **12.63** | 12.71 |
| LSTM | FD004 | 12.75 | **12.52** | 12.55 | 14.21 | **13.57** |
| GRU | FD001 | 11.56 | 11.34 | **11.30** | 13.34 | **13.16** |
| GRU | FD002 | 13.67 | **13.46** | 13.47 | 12.62 | **12.45** |
| GRU | FD004 | 12.62 | **12.33** | **12.33** | 13.89 | **13.56** |

- **Ensemble:** it improved validation RMSE in all 6 cases, and test RMSE in 5 of 6, so it is used for both models.
- **Scheduler:** it was better in 2 cases, worse in 3 and equal in 1 on validation, always by 0.15 RMSE or less. It did not help, probably because early stopping already keeps the best epoch, so it was left out.

## Results

### GRU (`evaluation/gru_results/gru_metrics.csv`)

| Dataset | Split | MAE | RMSE | NASA score |
|---|---|---|---|---|
| FD001 | val | 8.18 | 11.34 | 6075 |
| FD001 | test | 9.39 | 13.16 | 311 |
| FD002 | val | 9.78 | 13.46 | 23953 |
| FD002 | test | 9.06 | 12.45 | 663 |
| FD004 | val | 8.23 | 12.33 | 25708 |
| FD004 | test | 9.38 | 13.56 | 866 |

The validation NASA score is a sum over thousands of windows, while the test score is one window per engine, so the two cannot be compared with each other, only between models.

### Comparison (`results/comparison.csv`)

`compare.py` loads the saved XGBoost, LSTM and GRU models, scores all of them with the same `evaluate.py` and writes one row per dataset, model and split. Test set:

| Dataset | Metric | XGBoost | LSTM | GRU |
|---|---|---|---|---|
| FD001 | MAE | 9.49 | **9.22** | 9.39 |
| FD001 | RMSE | **12.86** | 13.09 | 13.16 |
| FD001 | NASA | **263** | 304 | 311 |
| FD002 | MAE | 9.93 | 9.30 | **9.06** |
| FD002 | RMSE | 13.89 | 12.71 | **12.45** |
| FD002 | NASA | 808 | 674 | **663** |
| FD004 | MAE | 10.55 | 9.72 | **9.38** |
| FD004 | RMSE | 14.99 | 13.57 | **13.56** |
| FD004 | NASA | 1119 | **829** | 866 |

### Plots (`results/plots/`)

- `FD00X_test_actual_vs_predicted.png`: predicted vs actual RUL of every test engine, one panel per model. Points above the grey line are late predictions, the risky ones.
- `FD00X_engines_actual_vs_predicted.png`: predicted RUL along the whole life of 4 validation engines (short to long life), each model against the true RUL.

What they show:

- All three models follow the true RUL closely in the last ~50 cycles before failure, which is where maintenance decisions are made.
- Errors are largest early in life, while the true RUL is still flat at the 125 cap and the sensors barely change. Test engines whose true RUL is at the cap are often predicted too low (down to about 70-80), which is the safe direction.
- XGBoost's curve is more jagged; the LSTM and GRU ensembles are smoother.

## Discussion

- **Sequence models win where the operating conditions vary.** On FD002 and FD004 (six conditions, and two fault modes in FD004) both the LSTM and the GRU beat XGBoost by 1.2 to 1.4 RMSE.
- **XGBoost is still best on FD001** (one condition): its summary features (last value, mean and slope of each sensor) are already enough there. The ensemble reduced the LSTM's gap to it from 0.96 to 0.23 RMSE.
- **The LSTM and the GRU are about equal.** Their RMSE differs by 0.01 to 0.26, smaller than the change from one seed to another. The GRU has the better MAE and RMSE on FD002 and FD004; the LSTM has the better NASA score on FD004 and is slightly better on FD001.
- **The GRU is the backend's default model** (`config.API_MODEL = 'gru'`) because it is best or equal-best on the two harder datasets. `?model=lstm` switches any endpoint to the LSTM.

## Limitations

- The GRU reuses the settings tuned on the LSTM. Given how small the differences between settings were for the LSTM, a separate search is unlikely to change the ranking, but it was not done.
- Learning rate, hidden size and dropout were each changed one at a time on the LSTM, not as a full grid. The number of layers stayed at 2 and was not varied.
- The test sets are small (100 to 259 engines), so differences of a few tenths of RMSE between models are not reliable.
- The ensemble makes training and prediction 5 times slower than one model.

## Tests

- `tests/test_models.py` runs the shape and training checks on **both** models (output shape, training lowers the loss), plus: predictions are never negative, early stopping keeps the best epoch, a saved GRU ensemble loads back with the same predictions, and the ensemble prediction is the average of its models.
- `tests/test_compare.py` checks that the summary features' slope matches `numpy.polyfit`, that `comparison.csv` has every dataset, model and split, and that the XGBoost numbers match the notebook.
