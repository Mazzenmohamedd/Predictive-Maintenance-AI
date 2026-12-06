import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import config
from data_loading import load_and_clean, split_and_scale

class EngineDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def make_train_windows(df, feature_cols, window_size):
    X, y = [], []
    for uid in df["unit_id"].unique():
        sub = df[df["unit_id"] == uid].sort_values("cycle")
        feats, ruls = sub[feature_cols].values, sub["RUL"].values
        for i in range(len(sub) - window_size + 1):
            X.append(feats[i : i + window_size])
            y.append(ruls[i + window_size - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

def make_test_windows(df, feature_cols, window_size):
    X, y = [], []
    for uid in df["unit_id"].unique():
        sub = df[df["unit_id"] == uid].sort_values("cycle")
        feats, ruls = sub[feature_cols].values, sub["RUL"].values
        if len(sub) >= window_size:
            X.append(feats[-window_size:])
        else:
            pad = np.repeat(feats[0:1], window_size - len(sub), axis=0)
            X.append(np.vstack([pad, feats]))
        y.append(ruls[-1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

def get_dataloaders(dataset_name, batch_size=config.BATCH_SIZE):
    train_df, test_df, sensor_cols = load_and_clean(dataset_name)
    tr_df, val_df, te_df = split_and_scale(train_df, test_df, sensor_cols, dataset_name)
    X_train, y_train = make_train_windows(tr_df, sensor_cols, config.WINDOW_SIZE)
    X_val, y_val = make_train_windows(val_df, sensor_cols, config.WINDOW_SIZE)
    X_test, y_test = make_test_windows(te_df, sensor_cols, config.WINDOW_SIZE)
    tr_loader = DataLoader(EngineDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(EngineDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(EngineDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    return tr_loader, val_loader, te_loader
