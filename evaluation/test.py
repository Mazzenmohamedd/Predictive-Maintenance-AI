from metrics import calculate_metrics
import numpy as np

# Test with Known Values
y_true = np.array([100, 100])
y_pred = np.array([87, 110])

results = calculate_metrics(y_true, y_pred)

for metric, value in results.items():
    print(f"{metric}: {value:.4f}")


""" 
Expected Output
MAE: 11.5000
RMSE: 11.5974
NASA Score: 3.4366
"""