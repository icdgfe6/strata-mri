from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import Tensor

from .records import VisitBatch


@dataclass(frozen=True)
class Shard:
    first: int
    stop: int
    batch_size: int

    @classmethod
    def assign(cls, size: int, rank: int, workers: int) -> Shard:
        if size < 1 or workers < 1 or not 0 <= rank < workers:
            raise ValueError("Invalid synchronous batch partition")
        equal, remainder = divmod(size, workers)
        first = rank * equal + min(rank, remainder)
        count = equal + int(rank < remainder)
        return cls(first, first + count, size)

    @property
    def populated(self) -> bool:
        return self.stop > self.first

    def batch(self, full: VisitBatch) -> VisitBatch:
        key = slice(self.first, self.stop) if self.populated else slice(0, 1)
        return VisitBatch(full.tokens[key], full.valid[key], full.outcome[key], full.nuisance[key])

    def weights(self, left: Tensor) -> Tensor:
        if self.populated:
            return left[self.first : self.stop]
        return torch.zeros_like(left[:1])


def rank_count() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def collective_sum(value: Tensor) -> Tensor:
    if rank_count()[1] > 1:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def collect_gradient(parameters: tuple[Tensor, ...]) -> None:
    if rank_count()[1] == 1:
        return
    active = [p for p in parameters if p.grad is not None]
    gradients = [p.grad for p in active if p.grad is not None]
    sizes = [g.numel() for g in gradients]
    flat = torch.cat([g.flatten() for g in gradients])
    collective_sum(flat)
    with torch.no_grad():
        for grad, combined in zip(gradients, torch.split(flat, sizes), strict=True):
            grad.copy_(combined.view_as(grad))


@contextmanager
def group(requested: torch.device) -> Iterator[torch.device]:
    workers = int(os.environ.get("WORLD_SIZE", "1"))
    if workers == 1 or dist.is_initialized():
        yield requested
        return
    if workers < 1 or not dist.is_available():
        raise ValueError("Distributed training runtime unavailable")
    device = requested
    if requested.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    elif requested.type != "cpu":
        raise ValueError("Multi-process training supports CUDA and CPU")
    dist.init_process_group(
        backend="nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=8)
    )
    try:
        yield device
    finally:
        dist.destroy_process_group()
