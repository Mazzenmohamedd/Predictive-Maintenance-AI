from metrics import calculate_metrics
import numpy as np

y_true = np.array([100, 100])
y_pred = np.array([87, 110])

results = calculate_metrics(y_true, y_pred)

for metric, value in results.items():
    print(f"{metric}: {value:.4f}")
