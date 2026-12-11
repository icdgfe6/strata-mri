from __future__ import annotations

import os
import random
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .consolidation import Guard, acquisition_directions, remove_acquisition, site_center
from .records import AcquisitionBasis, Lesion, Scale, VisitBatch, analysis_set, batches, read_site
from .replicas import Shard, collect_gradient, collective_sum, rank_count
from .settings import Schedule
from .trajectory import Trajectory


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def state_write(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class Partition:
    rows: Sequence[Lesion]
    scale: Scale
    acquisition: AcquisitionBasis
    size: int
    device: torch.device

    def stream(self, rng: np.random.Generator | None = None) -> Iterator[VisitBatch]:
        return batches(self.rows, self.scale, self.acquisition, self.size, self.device, rng)

    @classmethod
    def current(cls, rows: Sequence[Lesion], cfg: Schedule, device: torch.device) -> Partition:
        training = analysis_set(rows, "train")
        if not training:
            raise ValueError("No complete training lesions at this site")
        return cls(training, Scale.fit(training), AcquisitionBasis.fit(training), cfg.batch, device)


@dataclass(frozen=True)
class StepResult:
    objective: float
    data_loss: float
    penalty: float
    grad_norm: float


def update(
    model: Trajectory,
    batch: VisitBatch,
    slot: int,
    optimizer: torch.optim.Optimizer,
    guard: Guard | None,
) -> StepResult:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    params = tuple(model.parameters())
    rank, workers = rank_count()
    shard = Shard.assign(len(batch.outcome), rank, workers)
    local = shard.batch(batch)
    output = model(local.tokens, local.valid, slot)
    task = F.binary_cross_entropy_with_logits(output.logits, local.outcome, reduction="sum")
    task = task * int(shard.populated) / shard.batch_size
    penalty = task.new_zeros(()) if guard is None else guard.penalty(model)
    loss = task + model.cfg.strength * penalty / workers
    if collective_sum((~torch.isfinite(loss)).long()).item():
        raise FloatingPointError("Nonfinite training objective")
    basis = (
        acquisition_directions(output.logits, batch.nuisance, params, shard)
        if model.cfg.projection
        else None
    )
    torch.autograd.backward(loss)
    collect_gradient(params)
    if basis is not None:
        remove_acquisition(params, basis)
    squared = [p.grad.detach().square().sum() for p in params if p.grad is not None]
    norm = torch.sqrt(torch.stack(squared).sum())
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite gradient")
    optimizer.step()
    observed = collective_sum(task.detach().clone())
    return StepResult(
        float(observed + model.cfg.strength * penalty.detach()),
        float(observed),
        float(penalty.detach()),
        float(norm),
    )


def random_state() -> dict[str, Any]:
    algorithm, keys, position, gaussian, cached = np.random.get_state(legacy=True)
    return {
        "python": random.getstate(),
        "numpy": [
            algorithm,
            torch.from_numpy(np.asarray(keys, dtype=np.int64)),
            position,
            gaussian,
            cached,
        ],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_random(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    algorithm, keys, position, gaussian, cached = state["numpy"]
    np.random.set_state((algorithm, keys.numpy().astype(np.uint32), position, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


@dataclass
class SequenceRun:
    model: Trajectory
    device: torch.device
    finished: int
    slots: list[int]

    @classmethod
    def start(cls, cfg: Schedule, device: torch.device) -> SequenceRun:
        set_seed(cfg.seed)
        return cls(Trajectory(cfg).to(device), device, 0, [])

    @classmethod
    def load(cls, path: Path, device: torch.device) -> SequenceRun:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["format"] != 1:
            raise ValueError("Unsupported accrual state")
        cfg = Schedule(**saved["schedule"]).validate()
        run = cls.start(cfg, device)
        run.model.load_state_dict(saved["parameters"], strict=True)
        run.finished = int(saved["finished"])
        run.slots = list(saved["slots"])
        if not 0 <= run.finished <= len(cfg.sites) or len(run.slots) != run.finished:
            raise ValueError("Inconsistent accrual cursor")
        restore_random(saved["random"])
        return run

    def save(self, path: Path) -> None:
        state_write(
            path,
            {
                "format": 1,
                "parameters": self.model.state_dict(),
                "schedule": asdict(self.model.cfg),
                "finished": self.finished,
                "slots": self.slots,
                "random": random_state(),
            },
        )

    def train_site(self, partition: Partition, site: str) -> dict[str, Any]:
        cfg = self.model.cfg
        if self.finished >= len(cfg.sites) or cfg.sites[self.finished] != site:
            raise ValueError("Out-of-order site")
        if any(row.site != site or row.split != "train" for row in partition.rows):
            raise ValueError("Only the arriving site's training partition is admissible")
        self.model.eval()
        center, _ = site_center(self.model, partition.stream())
        slot = self.model.memory.choose(center)
        guard = (
            Guard.capture(self.model, partition.stream(), slot)
            if self.finished and cfg.strength
            else None
        )
        rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, self.finished]))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.rate, weight_decay=cfg.decay)
        history = []
        rank, workers = rank_count()
        if workers > 1:
            torch.manual_seed(cfg.seed + self.finished * workers + rank)
        for epoch in range(cfg.epochs):
            total, samples, steps = 0.0, 0, 0
            for batch in partition.stream(rng):
                metrics = update(self.model, batch, slot, optimizer, guard)
                total += metrics.objective * batch.outcome.numel()
                samples += batch.outcome.numel()
                steps += 1
            history.append({"epoch": epoch + 1, "objective": total / samples, "updates": steps})
        self.model.eval()
        center, count = site_center(self.model, partition.stream())
        self.model.memory.absorb(slot, center, count)
        self.finished += 1
        self.slots.append(slot)
        return {"site": site, "slot": slot, "training_lesions": len(partition.rows), "epochs": history}


def train_sequence(
    root: Path, output: Path, cfg: Schedule, device: torch.device, resume: Path | None
) -> list[dict[str, Any]]:
    run = SequenceRun.start(cfg, device) if resume is None else SequenceRun.load(resume, device)
    if run.model.cfg != cfg:
        raise ValueError("Resume settings differ from stored schedule")
    history = []
    for site in cfg.sites[run.finished :]:
        path = output / f"through_{site}.pt"
        if path.exists():
            raise FileExistsError("Accrual boundary already exists")
        partition = Partition.current(read_site(root / f"{site}.train.csv", site), cfg, device)
        history.append(run.train_site(partition, site))
        if rank_count()[0] == 0:
            run.save(path)
        if rank_count()[1] > 1:
            torch.distributed.barrier()
        del partition
    return history


def matched_partitions(
    root: Path, site: str, cfg: Schedule, device: torch.device, split: str
) -> tuple[Partition, Partition]:
    training = read_site(root / f"{site}.train.csv", site)
    other = read_site(root / f"{site}.{split}.csv", site)
    if any(x.split != "train" for x in training) or any(x.split != split for x in other):
        raise ValueError("Mislabeled site partition")
    if {x.patient for x in training} & {x.patient for x in other}:
        raise ValueError("Evaluation includes a training patient")
    train = Partition.current(training, cfg, device)
    subset = analysis_set(other, split)
    if not subset:
        raise ValueError("No complete records for evaluation")
    return train, Partition(subset, train.scale, train.acquisition, cfg.batch, device)
