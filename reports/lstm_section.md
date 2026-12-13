# LSTM model (member 4)

## Goal

Predict the Remaining Useful Life (RUL) of an engine from a window of its most recent sensor readings, and check whether a sequence model does better than the XGBoost baseline.

## Input and output

- **Input:** one window of 50 cycles x 14 sensors, scaled per operating condition (from `windows.py`).
- **Output:** one RUL value (cycles). Train, validation and test RUL are capped at 125.

## Model (`models.py`)

| Part | Setting |
|---|---|
| LSTM layers | 2 |
| Hidden size | 64 |
| Dropout (between LSTM layers) | 0.2 |
| Output | Linear layer on the last time step |

The last layer predicts RUL / 125 and the result is multiplied by 125. Without this the model got stuck predicting the average RUL for every engine (validation RMSE stayed at about 41.8 on FD001); predicting a value near 0-1 is much easier to learn.

## Training (`train.py`)

- Loss: MSE. Optimizer: Adam, learning rate 0.001, batch size 64.
- Early stopping on validation RMSE with patience 10; the weights from the best epoch are kept.
- Train / validation split is by engine (80 / 20), so windows of the same engine never appear in both.
- One model per dataset, saved to `models/lstm_FD00X.pt` together with its settings. Loss curves are in `evaluation/lstm_results/`.
- Trained on an NVIDIA RTX 4060 GPU (the code also runs on CPU or Colab).

## Experiments

### 1. Learning rate, hidden size and dropout

Window 30, one run per setting, chosen on validation RMSE only:

| Setting | Mean validation RMSE (3 datasets) |
|---|---|
| Base (lr 0.001, hidden 64, dropout 0.2) | **14.68** |
| lr 0.0003 | 14.71 |
| lr 0.0003, hidden 128 | 14.73 |
| lr 0.0003, dropout 0.4 | 14.95 |

All four are within 0.3 of each other. Running the same base setting twice changed the FD001 test RMSE by 0.6, so none of these changes is a real improvement. We kept the base setting.

### 2. Window size

Windows of 30, 40 and 50 cycles, LSTM with 3 seeds each. Every window size was scored on the same validation windows (only windows ending at cycle 50 or later); otherwise a longer window would be scored on a different, easier validation set.

| Dataset | Window 30 | Window 40 | Window 50 |
|---|---|---|---|
| FD001 | 14.17 ± 0.10 | 12.55 ± 0.15 | **11.81 ± 0.07** |
| FD002 | 16.39 ± 0.08 | 15.14 ± 0.03 | **14.17 ± 0.33** |
| FD004 | 15.27 ± 0.21 | 13.81 ± 0.06 | **12.84 ± 0.19** |

*Validation RMSE, mean ± std over 3 seeds.*

Window 50 is best on all three datasets, by much more than the seed-to-seed spread, and it was also best for XGBoost. The whole project now uses `WINDOW_SIZE = 50`. The cost: test engines shorter than 50 cycles are padded by repeating their first reading (7 engines in FD001, 24 in FD002, 20 in FD004).

## Results

Test set, window 50 for both models, both scored with `evaluation/evaluate.py`:

| Dataset | XGBoost RMSE | LSTM RMSE | XGBoost NASA | LSTM NASA |
|---|---|---|---|---|
| FD001 | **12.86** | 13.82 | **263** | 401 |
| FD002 | 13.89 | **12.63** | 808 | **716** |
| FD004 | 14.99 | **14.21** | 1119 | **984** |

| Dataset | LSTM MAE |
|---|---|
| FD001 | 9.36 |
| FD002 | 9.27 |
| FD004 | 10.01 |

## Discussion

- The LSTM is better than XGBoost on **FD002 and FD004**, the datasets with six operating conditions (and two fault modes in FD004), where the order of the readings matters more.
- On **FD001** (one operating condition) the LSTM is **worse** than XGBoost. The XGBoost summary features (last value, mean and slope of each sensor) already capture what is needed there.
- A longer window helped more than any other change we tried.
- The final numbers come from one training run (seed 42). Repeating training with other seeds changes the test RMSE by up to about 0.6, so differences smaller than that should not be read as one model being better.

## Limitations and next steps

- Results from a single seed; averaging several seeds (an ensemble) should make them more stable.
- A learning-rate scheduler may calm the noisy validation curve.

## Tests

`tests/test_lstm.py` checks that:

- The model returns one value per window.
- Predictions are never negative.
- Training lowers the loss.
- Early stopping restores the best epoch.
- A saved model loads back and gives the same predictions.
