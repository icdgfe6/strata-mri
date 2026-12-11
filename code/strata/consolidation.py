from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor
from torch.nn import functional as F

from .records import VisitBatch
from .replicas import Shard, collective_sum
from .trajectory import SelectiveLayer, Trajectory


@torch.no_grad()
def site_center(model: Trajectory, stream: Iterable[VisitBatch]) -> tuple[Tensor, int]:
    total = model.memory.means.new_zeros(model.cfg.width)
    count = 0
    for batch in stream:
        values, valid = model.observations(batch.tokens, batch.valid)
        total += values[valid].sum(dim=0)
        count += int(valid.sum())
    if count == 0:
        raise ValueError("No visits in training partition")
    return total / count, count


def direction_weight(parameter: Tensor, name: str, reliance: Tensor, model: Trajectory) -> Tensor:
    fields = name.split(".")
    index = int(fields[1]) if fields[0] == "layers" else -1
    vector = reliance[index] if index >= 0 else reliance.mean(dim=0)
    if name.endswith("input.weight") or name.endswith("gate.weight"):
        weight = vector[None, :]
    elif name.endswith("output.weight"):
        weight = vector[:, None]
    elif parameter.ndim and parameter.shape[0] == model.cfg.width:
        weight = vector.view((-1,) + (1,) * (parameter.ndim - 1))
    elif parameter.shape[-1:] == (model.cfg.width,):
        weight = vector
    else:
        weight = vector.mean()
    return weight.clamp_min(model.cfg.floor)


@dataclass
class Guard:
    anchor: dict[str, Tensor]
    stiffness: dict[str, Tensor]

    @classmethod
    def capture(cls, model: Trajectory, stream: Iterable[VisitBatch], slot: int) -> Guard:
        model.eval()
        params = dict(model.named_parameters())
        fisher = {k: torch.zeros_like(p) for k, p in params.items()}
        totals = torch.zeros(len(model.layers), device=model.readout.weight.device)
        visits = 0
        lesions = 0
        for batch in stream:
            output = model(batch.tokens, batch.valid, slot)
            for layer, step in enumerate(output.steps):
                totals[layer] += step.detach()[output.valid].sum()
            visits += int(output.valid.sum())
            losses = F.binary_cross_entropy_with_logits(output.logits, batch.outcome, reduction="none")
            if model.cfg.fisher:
                for i, loss in enumerate(losses):
                    gradients = torch.autograd.grad(
                        loss, tuple(params.values()), retain_graph=i + 1 < len(losses), allow_unused=True
                    )
                    for (name, _), grad in zip(params.items(), gradients, strict=True):
                        if grad is not None:
                            fisher[name].addcmul_(grad.detach(), grad.detach())
            lesions += len(losses)
        if not visits:
            raise ValueError("Empty site cannot define a guard")
        gates = torch.stack(
            [cast(SelectiveLayer, layer).gate.weight.detach().flatten().abs() for layer in model.layers]
        )
        reliance = (totals / visits)[:, None] * gates
        anchor = {k: p.detach().clone() for k, p in params.items()}
        for name, value in fisher.items():
            if model.cfg.fisher:
                value.div_(lesions)
            else:
                value.fill_(1)
            value.mul_(direction_weight(params[name], name, reliance, model))
        return cls(anchor, fisher)

    def penalty(self, model: Trajectory) -> Tensor:
        total = model.readout.weight.new_zeros(())
        for name, parameter in model.named_parameters():
            total = total + torch.sum(self.stiffness[name] * torch.square(parameter - self.anchor[name]))
        return total


def acquisition_directions(
    logits: Tensor, nuisance: Tensor, parameters: tuple[Tensor, ...], shard: Shard | None = None
) -> Tensor | None:
    centered = nuisance.detach() - nuisance.detach().mean(dim=0)
    left, singular, _ = torch.linalg.svd(centered, full_matrices=False)
    if not singular.numel() or singular[0] == 0:
        return None
    tolerance = torch.finfo(singular.dtype).eps * max(centered.shape) * singular[0]
    directions = []
    active = left[:, singular > tolerance]
    if shard is not None:
        active = shard.weights(active)
    for weight in active.T:
        gradients = torch.autograd.grad(
            logits, parameters, grad_outputs=weight.contiguous(), retain_graph=True, allow_unused=True
        )
        terms = [
            torch.zeros_like(p).flatten() if g is None else g.detach().flatten()
            for p, g in zip(parameters, gradients, strict=True)
        ]
        directions.append(torch.cat(terms))
    return collective_sum(torch.stack(directions))


@torch.no_grad()
def remove_acquisition(parameters: tuple[Tensor, ...], directions: Tensor) -> None:
    pieces = [torch.zeros_like(p).flatten() if p.grad is None else p.grad.flatten() for p in parameters]
    gradient = torch.cat(pieces)
    gram = directions.double() @ directions.double().T
    rhs = directions.double() @ gradient.double()
    solution = torch.linalg.pinv(gram, hermitian=True) @ rhs
    gradient -= (solution @ directions.double()).to(gradient)
    offset = 0
    for parameter in parameters:
        end = offset + parameter.numel()
        if parameter.grad is not None:
            parameter.grad.copy_(gradient[offset:end].view_as(parameter))
        offset = end
