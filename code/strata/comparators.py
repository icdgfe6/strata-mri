from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import ArrayLike
from sklearn.linear_model import LogisticRegression
from torch import Tensor, nn

from .endpoints import Endpoint
from .records import TOKENS, FloatArray, Lesion


class TemporalComparator(nn.Module):
    def __init__(self, width: int, depth: int, heads: int, dropout: float) -> None:
        super().__init__()
        if width % heads or width % 2:
            raise ValueError("Width must admit attention heads and sine-cosine pairs")
        self.project = nn.Linear(len(TOKENS), width)
        visit = torch.arange(3, dtype=torch.float32)[:, None]
        frequency = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
        position = torch.empty(3, width)
        position[:, 0::2] = torch.sin(visit * frequency)
        position[:, 1::2] = torch.cos(visit * frequency)
        self.position: Tensor
        self.register_buffer("position", position)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Linear(width, 1)

    def forward(self, tokens: Tensor, valid: Tensor) -> Tensor:
        if tokens.size(1) > 3 or not bool(valid.any(1).all()):
            raise ValueError("Temporal comparator requires one to three valid visits")
        ordinal = valid.long().cumsum(1) - 1
        last = (
            torch.arange(valid.size(1), device=tokens.device)
            .expand_as(valid)
            .masked_fill(~valid, -1)
            .max(1)
            .values
        )
        ordinal = ordinal.clamp_min(0)
        ordinal.scatter_(1, last[:, None], 2)
        embedded = self.project(tokens) + self.position[ordinal]
        hidden = self.encoder(embedded, src_key_padding_mask=~valid)
        logits: Tensor = self.head(hidden[torch.arange(len(last), device=tokens.device), last])
        return logits.squeeze(-1)


class VolumeBottleneck(nn.Module):
    expansion = 4

    def __init__(self, channels: int, mid: int, stride: int) -> None:
        super().__init__()
        out = mid * self.expansion
        self.reduce = nn.Sequential(
            nn.Conv3d(channels, mid, 1, bias=False), nn.BatchNorm3d(mid), nn.ReLU()
        )
        self.spatial = nn.Sequential(
            nn.Conv3d(mid, mid, 3, stride=stride, padding=1, bias=False), nn.BatchNorm3d(mid), nn.ReLU()
        )
        self.expand = nn.Sequential(nn.Conv3d(mid, out, 1, bias=False), nn.BatchNorm3d(out))
        if stride != 1 or channels != out:
            self.shortcut = nn.Sequential(
                nn.Conv3d(channels, out, 1, stride=stride, bias=False), nn.BatchNorm3d(out)
            )
        else:
            self.shortcut = nn.Sequential(nn.Identity())

    def forward(self, x: Tensor) -> Tensor:
        return torch.relu(self.expand(self.spatial(self.reduce(x))) + self.shortcut(x))


class VolumeResNet50(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels not in (1, 3):
            raise ValueError("Expected final visit or three concatenated visits")
        self.stem = nn.Sequential(
            nn.Conv3d(channels, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(3, stride=2, padding=1),
        )
        stages = []
        width = 64
        for i, (mid, count) in enumerate(zip((64, 128, 256, 512), (3, 4, 6, 3), strict=True)):
            group = []
            for j in range(count):
                stride = 2 if i > 0 and j == 0 else 1
                group.append(VolumeBottleneck(width, mid, stride))
                width = mid * VolumeBottleneck.expansion
            stages.append(nn.Sequential(*group))
        self.stages = nn.Sequential(*stages)
        self.head = nn.Linear(width, 1)

    def forward(self, x: Tensor) -> Tensor:
        volume = self.stages(self.stem(x))
        logits: Tensor = self.head(volume.mean(dim=(2, 3, 4)))
        return logits.squeeze(-1)


@dataclass(frozen=True)
class KineticRule:
    washout: float
    residual_size: float
    width_washout: float
    width_size: float

    @staticmethod
    def measure(cases: Sequence[Lesion]) -> tuple[FloatArray, FloatArray]:
        index = TOKENS.index("late_washout")
        initial = np.array([row.values[0, 0] for row in cases])
        terminal = np.array([row.values[-1, 0] for row in cases])
        if len(initial) == 0 or np.any(initial <= 0) or np.any(terminal < 0):
            raise ValueError("Size rule requires a measurable baseline lesion")
        return np.array([row.values[-1, index] for row in cases]), np.cbrt(terminal / initial)

    def scores(self, washout: FloatArray, size: FloatArray) -> FloatArray:
        from scipy.special import expit

        margins = np.minimum(
            (self.washout - washout) / self.width_washout, (self.residual_size - size) / self.width_size
        )
        return np.asarray(expit(margins), dtype=np.float64)

    @classmethod
    def select(cls, cases: Sequence[Lesion]) -> KineticRule:
        if any(row.split != "development" for row in cases):
            raise ValueError("Threshold search requires development cases")
        washout, size = cls.measure(cases)
        truth = [row.outcome for row in cases]
        levels = np.arange(0.1, 1, 0.1)
        width = max(float(np.std(washout)), 1e-8)
        diameter = max(float(np.std(size)), 1e-8)
        candidates = [
            cls(w, s, width, diameter)
            for w in np.quantile(washout, levels)
            for s in np.quantile(size, levels)
        ]
        return max(
            candidates,
            key=lambda rule: Endpoint.paired(truth, rule.scores(washout, size)).discriminate(),
        )


@dataclass
class RadiomicSelection:
    columns: np.ndarray
    center: FloatArray
    scale: FloatArray
    coefficient: FloatArray
    intercept: float
    frequency: FloatArray

    @classmethod
    def fit(
        cls,
        features: ArrayLike,
        truth: ArrayLike,
        patients: Sequence[str],
        repeats: int = 100,
        inverse_penalty: float = 1.0,
        minimum_frequency: float = 0.6,
        seed: int = 37,
    ) -> RadiomicSelection:
        array = np.asarray(features, dtype=float)
        y = np.asarray(truth)
        if array.ndim != 2 or not np.isfinite(array).all() or y.shape != (len(array),):
            raise ValueError("Invalid mask-guided radiomic feature matrix")
        if len(patients) != len(y) or set(y.tolist()) != {0, 1}:
            raise ValueError("Expected clustered binary pathology")
        if repeats < 2 or inverse_penalty <= 0 or not 0 < minimum_frequency <= 1:
            raise ValueError("Invalid stability-selection parameters")
        center = np.median(array, axis=0)
        width = np.subtract(*np.percentile(array, (75, 25), axis=0))
        scale = np.where(width > 0, width, 1.0)
        normalized = (array - center) / scale
        ids, labels = np.unique(patients, return_inverse=True)
        take = max(2, math.ceil(len(ids) / 2))
        if len(ids) < take:
            raise ValueError("Need multiple independent patients")
        rng = np.random.default_rng(seed)
        hits = np.zeros(array.shape[1])
        usable = 0
        for _ in range(repeats):
            selected = rng.choice(len(ids), size=take, replace=False)
            subset = np.isin(labels, selected)
            if np.unique(y[subset]).size < 2:
                continue
            fit = LogisticRegression(
                solver="liblinear", l1_ratio=1, C=inverse_penalty, max_iter=1000, random_state=seed
            )
            fit.fit(normalized[subset], y[subset])
            hits += fit.coef_[0] != 0
            usable += 1
        if usable == 0:
            raise ValueError("No mixed-class stability draw")
        frequency = hits / usable
        columns = np.flatnonzero(frequency >= minimum_frequency)
        if not len(columns):
            raise ValueError("No stable features met the selection criterion")
        fit.fit(normalized[:, columns], y)
        return cls(columns, center, scale, fit.coef_[0].copy(), float(fit.intercept_[0]), frequency)

    def score(self, features: ArrayLike) -> FloatArray:
        from scipy.special import expit

        values = np.asarray(features, dtype=float)
        if values.ndim != 2 or values.shape[1:] != self.center.shape or not np.isfinite(values).all():
            raise ValueError("Radiomic features differ from fitted schema")
        x = (values[:, self.columns] - self.center[self.columns]) / self.scale[self.columns]
        return np.asarray(expit(x @ self.coefficient + self.intercept), dtype=np.float64)
