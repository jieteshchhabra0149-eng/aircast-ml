"""Compact patch Transformer for multi-horizon time-series regression.

Input sequences are oldest-to-newest, ending at the forecast origin. All
attention therefore operates on observed history, not future measurements.
The caller is responsible for fitting transforms on training data only.
"""
import torch
from torch import nn


class TransformerForecaster(nn.Module):
    """Encode chronological four-hour patches and predict all horizons jointly."""

    PATCH_SIZE = 4
    EMBED_DIM = 32

    def __init__(self, n_features: int, sequence_length: int, n_targets: int = 2):
        super().__init__()
        for name, value in (
            ("n_features", n_features),
            ("sequence_length", sequence_length),
            ("n_targets", n_targets),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        self.n_features = n_features
        self.sequence_length = sequence_length
        self.n_patches = (sequence_length + self.PATCH_SIZE - 1) // self.PATCH_SIZE
        self.left_padding = self.n_patches * self.PATCH_SIZE - sequence_length

        # Each timestep has a validity flag. The optional left-padding rows
        # contain zeros and valid=0, distinguishing them from real zero values.
        patch_width = self.PATCH_SIZE * (n_features + 1)
        self.patch_embedding = nn.Linear(patch_width, self.EMBED_DIM)
        self.position_embedding = nn.Parameter(
            torch.empty(1, self.n_patches, self.EMBED_DIM)
        )
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.EMBED_DIM,
            nhead=4,
            dim_feedforward=96,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=2, enable_nested_tensor=False
        )
        self.output_norm = nn.LayerNorm(self.EMBED_DIM)

        # A recent-state readout complements the whole-history mean. This head
        # preserves near-origin information without expanding attention to
        # every original hourly timestep.
        self.head = nn.Sequential(
            nn.Linear(2 * self.EMBED_DIM, self.EMBED_DIM),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.EMBED_DIM, n_targets),
        )

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        valid = x.new_ones((*x.shape[:2], 1))
        x = torch.cat((x, valid), dim=-1)
        if self.left_padding:
            padding = x.new_zeros((x.size(0), self.left_padding, x.size(-1)))
            x = torch.cat((padding, x), dim=1)
        return x.reshape(x.size(0), self.n_patches, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.sequence_length, self.n_features):
            raise ValueError(
                f"Expected [batch, {self.sequence_length}, {self.n_features}], "
                f"got {tuple(x.shape)}."
            )

        patches = self.patch_embedding(self._patchify(x)) + self.position_embedding
        encoded = self.output_norm(self.encoder(patches))
        context = torch.cat((encoded[:, -1, :], encoded.mean(dim=1)), dim=-1)
        return self.head(context)
