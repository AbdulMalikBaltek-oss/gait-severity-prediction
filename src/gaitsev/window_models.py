"""Neural networks on stride windows: a small 1D CNN and a ResNet on gait maps."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import FEATURES
from .model import MEAN, STD, build_model
from .windows import swap_sides


class GaitMapNet(nn.Module):
    """Shows a window to an ImageNet ResNet as a heat map: features down, strides across."""

    def __init__(self, arch: str, pretrained: bool, size: int):
        super().__init__()
        self.size = size
        self.backbone = build_model(arch, pretrained)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        image = (x.clamp(-3, 3) + 3) / 6
        image = F.interpolate(image.unsqueeze(1), size=(self.size, self.size), mode="nearest")
        image = (image.expand(-1, 3, -1, -1) - MEAN.to(x.device)) / STD.to(x.device)
        return self.backbone(image)


def small_cnn() -> nn.Module:
    layers, channels = [], len(FEATURES)
    for width in (32, 64):
        layers += [nn.Conv1d(channels, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
                   nn.MaxPool1d(2)]
        channels = width
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(channels, 1)
    )


class WindowNet:
    """Trains with L1 loss and keeps the weights with the lowest validation MAE."""

    def __init__(self, kind: str, config: dict, seed: int):
        self.config, self.seed = config, seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        if kind == "map":
            self.model = GaitMapNet(config["arch"], config["pretrained"], config["image_size"])
        elif kind == "cnn":
            self.model = small_cnn()
        else:
            raise ValueError(f"Unknown network: {kind}")
        self.model.to(self.device)

    def _scale(self, x: np.ndarray) -> torch.Tensor:
        # A few strides are extreme (turns, stumbles); cap them so they cannot dominate.
        return torch.from_numpy(((x - self.x_mean) / self.x_std).clip(-5, 5)).float()

    def fit(self, x_train, y_train, x_val, y_val) -> WindowNet:
        c = self.config
        self.x_mean = x_train.mean((0, 2), keepdims=True)
        self.x_std = x_train.std((0, 2), keepdims=True) + 1e-6
        self.y_mean, self.y_std = float(np.mean(y_train)), float(np.std(y_train)) or 1.0
        x = self._scale(x_train)
        y = torch.from_numpy((y_train - self.y_mean) / self.y_std).float()
        optimiser = torch.optim.AdamW(
            self.model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"]
        )
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, c["epochs"])
        generator = torch.Generator().manual_seed(self.seed)
        best, best_state = float("inf"), None
        for _ in range(c["epochs"]):
            self.model.train()
            for batch in torch.randperm(len(x), generator=generator).split(c["batch_size"]):
                if len(batch) < 2:
                    continue
                inputs = x[batch]
                mirror = torch.rand(len(batch), 1, 1, generator=generator) < 0.5
                inputs = torch.where(mirror, swap_sides(inputs), inputs)
                inputs = inputs + 0.05 * torch.randn(inputs.shape, generator=generator)
                output = self.model(inputs.to(self.device)).squeeze(1)
                loss = F.l1_loss(output, y[batch].to(self.device))
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            schedule.step()
            val_mae = float(np.mean(np.abs(self.predict(x_val) - y_val)))
            if val_mae < best:
                best, best_state = val_mae, copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        self.model.eval()
        out = [
            self.model(batch.to(self.device)).squeeze(1).cpu()
            for batch in self._scale(x).split(self.config["batch_size"] * 2)
        ]
        return torch.cat(out).numpy() * self.y_std + self.y_mean
