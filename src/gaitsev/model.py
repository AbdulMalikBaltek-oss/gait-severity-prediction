"""ResNet transfer learning on QR images."""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_model(arch: str = "resnet50", pretrained: bool = True) -> nn.Module:
    """ImageNet ResNet with the classifier replaced by a single regression output."""
    constructor, weights = ARCHS[arch]
    model = constructor(weights=weights if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def augment_batch(images: torch.Tensor) -> torch.Tensor:
    """Random flip, rotation up to 15 degrees, zoom and brightness, drawn per image."""
    n, device = len(images), images.device
    angle = (torch.rand(n, device=device) * 2 - 1) * math.radians(15)
    zoom = 1 / (0.9 + 0.2 * torch.rand(n, device=device))
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = zoom * torch.cos(angle) * flip
    theta[:, 0, 1] = -zoom * torch.sin(angle)
    theta[:, 1, 0] = zoom * torch.sin(angle) * flip
    theta[:, 1, 1] = zoom * torch.cos(angle)
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    images = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
    brightness = 0.8 + 0.4 * torch.rand(n, 1, 1, 1, device=device)
    return (images * brightness).clamp(0, 1)


def to_input(modules: torch.Tensor, size: int, augment: bool = False) -> torch.Tensor:
    """Turn uint8 QR modules into normalised three-channel images."""
    images = modules.float().div(255).unsqueeze(1)
    images = F.interpolate(images, size=(size, size), mode="nearest")
    if augment:
        images = augment_batch(images)
    images = images.expand(-1, 3, -1, -1)
    return (images - MEAN.to(images.device)) / STD.to(images.device)


class SeverityNet:
    """Trains with L1 loss and keeps the weights with the lowest validation MAE."""

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(config["seed"])
        self.model = build_model(config["arch"], config["pretrained"]).to(self.device)
        self.history: list[dict[str, float]] = []

    def fit(self, x_train, y_train, x_val, y_val) -> SeverityNet:
        c = self.config
        self.mean, self.std = float(np.mean(y_train)), float(np.std(y_train)) or 1.0
        x = torch.from_numpy(x_train)
        y = torch.from_numpy((np.asarray(y_train) - self.mean) / self.std).float()
        optimiser = torch.optim.SGD(self.model.parameters(), lr=c["lr"], momentum=c["momentum"])
        schedule = torch.optim.lr_scheduler.StepLR(optimiser, c["lr_step"], c["lr_gamma"])
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        generator = torch.Generator().manual_seed(c["seed"])
        best, best_state = float("inf"), None
        for epoch in range(c["epochs"]):
            self.model.train()
            total = seen = 0
            for batch in torch.randperm(len(x), generator=generator).split(c["batch_size"]):
                if len(batch) < 2:  # batch norm needs at least two images
                    continue
                images = to_input(x[batch].to(self.device), c["image_size"], c["augment"])
                with torch.autocast(self.device.type, enabled=use_amp):
                    output = self.model(images).squeeze(1)
                loss = F.l1_loss(output.float(), y[batch].to(self.device))
                optimiser.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimiser)
                scaler.update()
                total += loss.item() * len(batch)
                seen += len(batch)
            schedule.step()
            val_mae = float(np.mean(np.abs(self.predict(x_val) - y_val)))
            self.history.append(
                {"epoch": epoch + 1, "train_mae": total / seen * self.std, "val_mae": val_mae}
            )
            print(f"    epoch {epoch + 1:2d}  train MAE {total / seen * self.std:.3f}"
                  f"  val MAE {val_mae:.3f}", flush=True)
            if val_mae < best:
                best, best_state = val_mae, copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        self.model.eval()
        size = self.config["image_size"]
        out = [
            self.model(to_input(batch.to(self.device), size)).squeeze(1).cpu()
            for batch in torch.from_numpy(x).split(self.config["batch_size"] * 2)
        ]
        return torch.cat(out).numpy() * self.std + self.mean
