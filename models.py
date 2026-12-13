import torch.nn as nn
import config


class LSTMModel(nn.Module):
    """Input: window (batch, window_size, n_features) -> output: one RUL value per window (batch,)"""

    def __init__(self, n_features, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)          # out: (batch, window_size, hidden_size)
        last = out[:, -1, :]           # keep the last time step only
        # the layer predicts RUL / 125 (a small number near 0-1, easier to learn), then we scale it back
        return self.fc(last).squeeze(-1) * config.RUL_CAP


class GRUModel(nn.Module):
    """Same interface as LSTMModel, with a GRU layer instead of an LSTM (fewer weights, no cell state)."""

    def __init__(self, n_features, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        last = out[:, -1, :]
        return self.fc(last).squeeze(-1) * config.RUL_CAP
