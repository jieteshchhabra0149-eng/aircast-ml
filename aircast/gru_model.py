"""Compact causal-convolution/attention GRU for direct multi-horizon forecasts."""

import torch
from torch import nn
from torch.nn import functional as F


class GRUForecaster(nn.Module):
    """Encode an observed history and directly predict all requested horizons.

    Parameters
    ----------
    n_features : int
        Number of numerical features per historical timestep.
    sequence_length : int
        Expected history length (hours for AirCast).
    n_targets : int, default=2
        Number of forecast horizons. Outputs use the runner's normalized
        target space, not PM2.5 physical units.

    Input/output shapes are [batch, sequence_length, n_features]
    and [batch, n_targets], respectively.
    """

    def __init__(
        self, n_features: int, sequence_length: int, n_targets: int = 2
    ) -> None:
        super().__init__()
        if min(n_features, sequence_length, n_targets) < 1:
            raise ValueError("n_features, sequence_length and n_targets must be positive")

        self.n_features = n_features
        self.sequence_length = sequence_length
        self.n_targets = n_targets

        feature_width, hidden_width = 32, 48

        # A left-padded 3-tap convolution captures short-term changes without
        # using measurements to the right of each historical timestep.
        self.input_projection = nn.Linear(n_features, feature_width)
        self.local_conv = nn.Conv1d(feature_width, feature_width, kernel_size=3)
        self.local_norm = nn.LayerNorm(feature_width)
        self.gru = nn.GRU(feature_width, hidden_width, batch_first=True)

        # A learned attention distribution over all GRU states complements
        # the last hidden state when an earlier event is predictive.
        self.attention = nn.Sequential(
            nn.Linear(hidden_width, 24), nn.Tanh(), nn.Linear(24, 1)
        )
        self.fusion_gate = nn.Linear(hidden_width * 2, hidden_width)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_width),
            nn.Linear(hidden_width, 32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, n_targets),
        )

    def _local_features(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.input_projection(x)
        causal = self.local_conv(F.pad(projected.transpose(1, 2), (2, 0)))
        causal = F.gelu(causal.transpose(1, 2))
        return self.local_norm(projected + causal)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.sequence_length, self.n_features):
            raise ValueError(
                f"Expected [batch, {self.sequence_length}, {self.n_features}], "
                f"got {tuple(x.shape)}"
            )

        states, _ = self.gru(self._local_features(x))
        weights = torch.softmax(self.attention(states).squeeze(-1), dim=1)
        context = torch.sum(states * weights.unsqueeze(-1), dim=1)
        final = states[:, -1, :]

        gate = torch.sigmoid(self.fusion_gate(torch.cat((final, context), dim=-1)))
        fused = gate * final + (1.0 - gate) * context
        return self.head(fused)
