"""Small from-scratch shared RGB encoder, two contexts, and terrain fusion."""

import numpy as np
import torch
from torch import nn


class Ranker(nn.Module):
    def __init__(self, terrain_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 8, 5, stride=2, padding=2),
            nn.GroupNorm(2, 8),
            nn.SiLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(48 + terrain_dim, 24), nn.SiLU(), nn.Dropout(0.4), nn.Linear(24, 1)
        )

    def forward(self, image, terrain):
        batch = image.shape[0]
        encoded = self.encoder(image.reshape(batch * 2, 3, 96, 96)).reshape(batch, 48)
        return self.head(torch.cat([encoded, terrain], dim=1)).squeeze(1)


def fit_scaler(terrain, indices):
    values = np.array(terrain[indices], dtype=np.float32)
    med = []
    for column in values.T:
        good = column[np.isfinite(column)]
        med.append(float(np.median(good)) if len(good) else 0.0)
    filled = np.where(np.isfinite(values), values, np.array(med))
    return dict(
        median=med,
        mean=filled.mean(axis=0).tolist(),
        scale=np.maximum(filled.std(axis=0), 1e-6).tolist(),
    )


def scale_features(values, scaler):
    values = np.asarray(values, dtype=np.float32)
    return (
        (np.where(np.isfinite(values), values, scaler["median"]) - scaler["mean"]) / scaler["scale"]
    ).astype(np.float32)


def image_input(values):
    # Fixed digital-number scaling; identical at training and CPU inference.
    return (values.float() / 255.0 - 0.5) / 0.25
