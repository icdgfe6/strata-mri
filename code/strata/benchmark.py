from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .accrual import Partition, set_seed
from .comparators import TemporalComparator
from .endpoints import Endpoint
from .records import VisitBatch
from .settings import Schedule
from .trajectory import Trajectory


class Backbone(nn.Module):
    def __init__(self, cfg: Schedule, temporal: bool) -> None:
        super().__init__()
        self.network = (
            TemporalComparator(cfg.width, cfg.blocks, 4, cfg.dropout)
            if temporal
            else Trajectory(replace(cfg, capacity=1))
        )

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        if isinstance(self.network, Trajectory):
            return self.network.forward(x, mask).logits
        result: Tensor = self.network(x, mask)
        return result


@dataclass(frozen=True)
class StoredStudy:
    values: Tensor
    outcome: Tensor
    score: Tensor


class PerSiteBuffer:
    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.records: list[StoredStudy] = []

    @torch.no_grad()
    def retain(self, model: Backbone, cohort: Partition) -> None:
        model.eval()
        selected: list[StoredStudy] = []
        seen = 0
        for batch in cohort.stream():
            logits = model(batch.tokens, batch.valid)
            for i, outcome in enumerate(batch.outcome):
                place = seen if seen < self.capacity else int(self.rng.integers(0, seen + 1))
                seen += 1
                if place >= self.capacity:
                    continue
                item = StoredStudy(
                    batch.tokens[i, batch.valid[i]].detach().cpu().clone(),
                    outcome.detach().cpu().clone(),
                    logits[i].detach().cpu().clone(),
                )
                if place == len(selected):
                    selected.append(item)
                else:
                    selected[place] = item
        self.records.extend(selected)

    def sample(self, size: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        indices = self.rng.choice(len(self.records), min(size, len(self.records)), replace=False)
        samples = [self.records[i] for i in indices]
        values = nn.utils.rnn.pad_sequence([s.values for s in samples], batch_first=True)
        mask = (
            torch.arange(values.size(1))[None] < torch.tensor([len(s.values) for s in samples])[:, None]
        )
        return (
            values.to(device),
            mask.to(device),
            torch.stack([s.outcome for s in samples]).to(device),
            torch.stack([s.score for s in samples]).to(device),
        )


class Importance:
    def __init__(self, model: nn.Module) -> None:
        self.anchor = {name: p.detach().clone() for name, p in model.named_parameters()}
        self.diagonal = {name: torch.zeros_like(p) for name, p in model.named_parameters()}
        self.work = {name: torch.zeros_like(p) for name, p in model.named_parameters()}

    def cost(self, model: nn.Module) -> Tensor:
        terms = [
            torch.sum(self.diagonal[name] * (p - self.anchor[name]).square())
            for name, p in model.named_parameters()
        ]
        return torch.stack(terms).sum()

    def integrate(
        self, before: dict[str, Tensor], task_grad: dict[str, Tensor], model: nn.Module
    ) -> None:
        for name, p in model.named_parameters():
            self.work[name] -= task_grad[name] * (p.detach() - before[name])

    def finish_si(self, model: nn.Module, damping: float = 0.1) -> None:
        for name, p in model.named_parameters():
            displacement = (p.detach() - self.anchor[name]).square()
            self.diagonal[name] += self.work[name].clamp_min(0) / (damping + displacement)
            self.work[name].zero_()
            self.anchor[name].copy_(p.detach())

    def finish_ewc(self, model: Backbone, cohort: Partition) -> None:
        model.eval()
        params = dict(model.named_parameters())
        for batch in cohort.stream():
            logits = model(batch.tokens, batch.valid)
            terms = F.binary_cross_entropy_with_logits(logits, batch.outcome, reduction="none")
            for i, term in enumerate(terms):
                grads = torch.autograd.grad(
                    term, tuple(params.values()), retain_graph=i < len(terms) - 1, allow_unused=True
                )
                for name, grad in zip(params, grads, strict=True):
                    if grad is not None:
                        self.diagonal[name] += grad.detach().square() / len(cohort.rows)
        self.anchor = {name: p.detach().clone() for name, p in params.items()}


class ComparatorStudy:
    methods = ("finetune", "distill", "ewc", "si", "replay", "dark_replay", "pooled", "transformer")

    def __init__(self, cfg: Schedule, method: str, device: torch.device) -> None:
        if method not in self.methods:
            raise ValueError("Unknown sequence comparator")
        self.cfg = cfg
        self.method = method
        self.device = device
        set_seed(cfg.seed)
        self.model = Backbone(cfg, method == "transformer").to(device)
        self.importance = Importance(self.model) if method in ("ewc", "si") else None
        self.buffer = PerSiteBuffer(200, cfg.seed) if method in ("replay", "dark_replay") else None
        self.teacher: Backbone | None = None
        self.pooled: list[Partition] = []
        self.rng = np.random.default_rng(cfg.seed)

    def rehearse(self, batch: VisitBatch) -> Tensor:
        zero = batch.outcome.new_zeros(())
        if not self.buffer or not self.buffer.records:
            return zero
        values, mask, outcome, target = self.buffer.sample(len(batch.outcome), self.device)
        logits = self.model(values, mask)
        if self.method == "dark_replay":
            return F.mse_loss(logits, target)
        return F.binary_cross_entropy_with_logits(logits, outcome)

    def train_batch(self, batch: VisitBatch, optimizer: torch.optim.Optimizer) -> float:
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = self.model(batch.tokens, batch.valid)
        task = F.binary_cross_entropy_with_logits(logits, batch.outcome)
        before, gradients = {}, {}
        if self.method == "si":
            params = dict(self.model.named_parameters())
            before = {name: p.detach().clone() for name, p in params.items()}
            grads = torch.autograd.grad(
                task, tuple(params.values()), retain_graph=True, allow_unused=True
            )
            gradients = {
                name: torch.zeros_like(params[name]) if g is None else g.detach()
                for name, g in zip(params, grads, strict=True)
            }
        objective = task + self.rehearse(batch)
        if self.teacher is not None:
            with torch.no_grad():
                target = (self.teacher(batch.tokens, batch.valid) / 2).sigmoid()
            objective += 4 * F.binary_cross_entropy_with_logits(logits / 2, target)
        if self.importance is not None:
            objective += self.cfg.strength * self.importance.cost(self.model)
        torch.autograd.backward(objective)
        optimizer.step()
        if self.method == "si" and self.importance is not None:
            self.importance.integrate(before, gradients, self.model)
        return float(objective.detach())

    def visit(self, partition: Partition, last: bool) -> list[float]:
        if self.method == "pooled":
            self.pooled.append(partition)
            self.model = Backbone(self.cfg, False).to(self.device)
        train_sets = self.pooled or [partition]
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.rate, weight_decay=self.cfg.decay
        )
        epochs = []
        for _ in range(self.cfg.epochs):
            streams = [p.stream(self.rng) for p in train_sets]
            weighted, n = 0.0, 0
            while streams:
                i = int(self.rng.integers(len(streams)))
                batch = next(streams[i], None)
                if batch is None:
                    streams.pop(i)
                else:
                    weighted += self.train_batch(batch, optimizer) * len(batch.outcome)
                    n += len(batch.outcome)
            epochs.append(weighted / n)
        if not last:
            if self.buffer is not None:
                self.buffer.retain(self.model, partition)
            if self.method == "distill":
                self.teacher = copy.deepcopy(self.model).eval().requires_grad_(False)
            if self.importance is not None:
                if self.method == "si":
                    self.importance.finish_si(self.model)
                else:
                    self.importance.finish_ewc(self.model, partition)
        return epochs

    @torch.no_grad()
    def evaluate(self, partition: Partition) -> float:
        self.model.eval()
        truth, scores = [], []
        for batch in partition.stream():
            truth.extend(batch.outcome.tolist())
            scores.extend(self.model(batch.tokens, batch.valid).sigmoid().tolist())
        return Endpoint.paired(truth, scores).discriminate()
