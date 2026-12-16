"""Run once after training (python train.py ...). It writes the two files the API uses, so the server
needs no torch:

1. models/{model}_{dataset}.onnx: each saved 5-seed ensemble as one ONNX graph. It averages the seeds
   and clips at 0, exactly like the torch ensemble, and runs with onnxruntime.
2. results/precomputed_rul.parquet: the predicted RUL at every cycle of every test engine. Live monitoring
   replays it instead of predicting the whole fleet again at every cycle.

    python export_models.py
"""
import pandas as pd
import torch

import config
import predict
import train


class Ensemble(torch.nn.Module):
    """The seeds of one ensemble in one graph: their average, clipped at 0."""
    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, window):
        return torch.clamp(torch.stack([model(window) for model in self.models]).mean(0), min=0)


# 1. export every ensemble
for dataset in config.DATASETS:
    n_sensors = len(predict.load_test_data(dataset)[2])
    for name in predict.MODEL_NAMES:
        models = [model.cpu().eval() for model in train.load_ensemble(train.MODELS_DIR / f"{name}_{dataset}.pt")]
        torch.onnx.export(Ensemble(models), (torch.zeros(1, config.WINDOW_SIZE, n_sensors),),
                          str(predict.MODELS_DIR / f"{name}_{dataset}.onnx"), dynamo=False, opset_version=17,
                          input_names=["window"], output_names=["rul"],
                          dynamic_axes={"window": {0: "batch"}, "rul": {0: "batch"}})
        print(f"exported models/{name}_{dataset}.onnx")

# 2. predict every cycle of every test engine with the exported models
tables = []
for dataset in config.DATASETS:
    for engine in predict.engine_ids(dataset):
        windows = predict.engine_windows(dataset, engine)
        table = pd.DataFrame({"dataset": dataset, "engine": engine, "cycle": range(1, len(windows) + 1)})
        for name in predict.MODEL_NAMES:
            table[name] = predict.predict_windows(windows, dataset, name).round(2)
        tables.append(table)
pd.concat(tables).to_parquet(predict.PRECOMPUTED, index=False)
print(f"saved {predict.PRECOMPUTED.relative_to(config.BASE_DIR)}")
