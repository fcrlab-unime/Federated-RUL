"""
src/model.py
────────────
LSTM-based model for battery capacity forecasting.
"""

from __future__ import annotations

import torch.nn as nn


class BatteryRNN(nn.Module):
    """
    LSTM encoder + MLP head for multi-step capacity forecasting.

    Parameters
    ----------
    input_size  : number of input features (1 = univariate capacity series)
    hidden_size : LSTM hidden state dimension
    num_layers  : stacked LSTM layers
    dropout     : dropout probability (applied in LSTM and MLP head)
    output_size : forecast horizon (m_future)
    """

    def __init__(
        self,
        input_size:  int = 1,
        hidden_size: int = 64,
        num_layers:  int = 2,
        dropout:     float = 0.2,
        output_size: int = 5,
    ):
        super().__init__()
        self.rnn = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_size),
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])


def build_model(cfg: dict, device) -> BatteryRNN:
    """Instantiate a BatteryRNN from a config dict and move it to *device*."""
    return BatteryRNN(
        input_size=1,
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        output_size=cfg["m_future"],
    ).to(device)
