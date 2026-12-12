import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

  
# Calculate MAE
def calculate_mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)

  
#Calculate RMSE
def calculate_rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

  
# Calculate NASA Score
def calculate_nasa_score(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    d = y_pred - y_true

    scores = np.where(
        d < 0,
        np.exp(-d / 13.0) - 1.0,
        np.exp(d / 10.0) - 1.0
    )

    return float(np.sum(scores))

 
# Combine All Metrics
def calculate_metrics(y_true, y_pred):

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    return {
        "MAE": calculate_mae(y_true, y_pred),
        "RMSE": calculate_rmse(y_true, y_pred),
        "NASA Score": calculate_nasa_score(y_true, y_pred)
    }

