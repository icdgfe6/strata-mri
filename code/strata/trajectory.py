from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .records import TOKENS
from .settings import Schedule


@dataclass(frozen=True)
class Scan:
    logits: Tensor
    steps: tuple[Tensor, ...]
    valid: Tensor


class SelectiveLayer(nn.Module):
    def __init__(self, cfg: Schedule, intermediate: bool = True) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(cfg.width)
        self.gate = nn.Linear(cfg.width, 1)
        self.input = nn.Linear(cfg.width, cfg.state, bias=False)
        self.output = nn.Linear(cfg.state, cfg.width, bias=False) if intermediate else None
        self.log_decay = nn.Parameter(torch.zeros(cfg.state))
        self.dropout = nn.Dropout(cfg.dropout)
        self.selective = cfg.selective
        nn.init.normal_(self.gate.weight, std=0.5)

    def forward(self, stream: Tensor, valid: Tensor, initial: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        features = self.norm(stream)
        if self.selective:
            step = F.softplus(self.gate(features))
        else:
            step = F.softplus(self.gate.bias).expand(*stream.shape[:2], 1)
        inputs = self.input(features)
        state = initial
        history = []
        decay = -self.log_decay.exp()
        for i in range(stream.size(1)):
            time = step[:, i, :]
            proposed = torch.exp(time * decay) * state + time * inputs[:, i, :]
            state = torch.where(valid[:, i, None], proposed, state)
            history.append(state)
        updated = (
            stream
            if self.output is None
            else stream + self.dropout(self.output(torch.stack(history, dim=1)))
        )
        return updated, state, step.squeeze(-1)


class SiteMemory(nn.Module):
    def __init__(self, cfg: Schedule) -> None:
        super().__init__()
        self.direction = nn.Parameter(torch.randn(cfg.width) / math.sqrt(cfg.width))
        self.initial = nn.Parameter(torch.empty(cfg.capacity, cfg.blocks, cfg.state))
        nn.init.normal_(self.initial, std=0.02)
        self.means: Tensor
        self.counts: Tensor
        self.register_buffer("means", torch.zeros(cfg.capacity, cfg.width))
        self.register_buffer("counts", torch.zeros(cfg.capacity, dtype=torch.int64))

    def affinity(self, embeddings: Tensor) -> Tensor:
        shifts = embeddings.unsqueeze(-2) - self.means
        return torch.sigmoid(shifts @ self.direction)

    def choose(self, site_center: Tensor) -> int:
        occupied = self.counts > 0
        if not bool(occupied.any()):
            return 0
        scores = self.affinity(site_center).masked_fill(~occupied, -1)
        best = int(torch.argmax(scores))
        if scores[best] > 0.5 or bool(occupied.all()):
            return best
        return int(torch.where(~occupied)[0][0])

    @torch.no_grad()
    def absorb(self, slot: int, center: Tensor, count: int) -> None:
        if count < 1:
            raise ValueError("No observations in site center")
        previous = self.counts[slot].item()
        self.means[slot].lerp_(center, count / (count + previous))
        self.counts[slot] += count

    def start(self, embedding: Tensor, slot: int) -> Tensor:
        strength = self.affinity(embedding)[:, slot]
        return strength[:, None, None] * self.initial[slot]


class Trajectory(nn.Module):
    def __init__(self, cfg: Schedule) -> None:
        super().__init__()
        self.cfg = cfg.validate()
        self.embed = nn.Sequential(
            nn.Linear(len(TOKENS), cfg.width), nn.GELU(), nn.Linear(cfg.width, cfg.width)
        )
        self.layers = nn.ModuleList([SelectiveLayer(cfg, i + 1 < cfg.blocks) for i in range(cfg.blocks)])
        self.memory = SiteMemory(cfg)
        self.readout = nn.Linear(cfg.state, 1)

    def observations(self, tokens: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        if tokens.ndim != 3 or valid.shape != tokens.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("Invalid visit axes or mask")
        if torch.any(~valid.any(1)):
            raise ValueError("Every lesion needs at least one visit")
        if self.cfg.last_only:
            positions = torch.arange(tokens.size(1), device=tokens.device)
            last = torch.where(valid, positions, -1).amax(dim=1)
            tokens = tokens[torch.arange(tokens.size(0), device=tokens.device), last, None]
            valid = torch.ones_like(tokens[:, :, 0], dtype=torch.bool)
        return self.embed(tokens), valid

    def forward(self, tokens: Tensor, valid: Tensor, slot: int = 0) -> Scan:
        stream, valid = self.observations(tokens, valid)
        first = valid.int().argmax(dim=1)
        baseline = stream[torch.arange(stream.size(0), device=stream.device), first]
        starts = self.memory.start(baseline, slot)
        steps = []
        final = starts[:, -1, :]
        for index, layer in enumerate(self.layers):
            stream, final, step = layer(stream, valid, starts[:, index, :])
            steps.append(step)
        return Scan(self.readout(final).squeeze(-1), tuple(steps), valid)
