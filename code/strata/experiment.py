from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .accrual import Partition, SequenceRun, matched_partitions, set_seed, state_write
from .assessment import held_out
from .benchmark import ComparatorStudy
from .clinical import table_rows
from .comparators import KineticRule, RadiomicSelection, VolumeResNet50
from .endpoints import Endpoint, continual_summary
from .records import Lesion, number, read_site
from .settings import Schedule


def benchmark_sequence(root: Path, cfg: Schedule, method: str, device: torch.device) -> dict[str, Any]:
    study = ComparatorStudy(cfg, method, device)
    matrix = np.full((len(cfg.sites), len(cfg.sites)), np.nan)
    history = []
    for i, site in enumerate(cfg.sites):
        train = Partition.current(read_site(root / f"{site}.train.csv", site), cfg, device)
        history.append(study.visit(train, i + 1 == len(cfg.sites)))
        del train
        for j, known in enumerate(cfg.sites[: i + 1]):
            _, evaluation = matched_partitions(root, known, cfg, device, "test")
            matrix[i, j] = study.evaluate(evaluation)
    return {
        "method": method,
        "objective": history,
        "post_accrual_auroc": [list(row[: i + 1]) for i, row in enumerate(matrix)],
        "retained_buffer_lesions": len(study.buffer.records) if study.buffer else 0,
        "pooled_training_lesions": sum(len(p.rows) for p in study.pooled),
        "continual": continual_summary(matrix) if len(cfg.sites) > 1 else None,
    }


def development_search(
    root: Path, cfg: Schedule, field: str, choices: list[int | float], device: torch.device
) -> dict[str, Any]:
    if field not in {
        "state",
        "width",
        "blocks",
        "rate",
        "batch",
        "epochs",
        "strength",
        "floor",
        "capacity",
        "dropout",
        "decay",
    }:
        raise ValueError("Unknown architecture or training search dimension")
    if not choices or len(set(choices)) != len(choices):
        raise ValueError("Supply distinct candidate settings")
    scores = []
    for value in choices:
        settings = asdict(cfg)
        settings.update({"sites": "AB", field: value})
        candidate = Schedule(**settings).validate()
        run = SequenceRun.start(candidate, device)
        for site in candidate.sites:
            training = Partition.current(read_site(root / f"{site}.train.csv", site), candidate, device)
            run.train_site(training, site)
        values = []
        for i, site in enumerate("AB"):
            _, development = matched_partitions(root, site, candidate, device, "development")
            assessment = held_out(run.model, development, run.slots[i])
            values.append(assessment.endpoint.discriminate())
        scores.append({"value": value, "site_aurocs": values, "mean": float(np.mean(values))})
    best = max(scores, key=lambda row: row["mean"])
    return {"dimension": field, "selected": best["value"], "development": scores}


def kinetic_benchmark(root: Path, cfg: Schedule) -> dict[str, Any]:
    development: list[Lesion] = []
    for site in "AB":
        _, part = matched_partitions(root, site, cfg, torch.device("cpu"), "development")
        development.extend(part.rows)
    rule = KineticRule.select(development)
    results = {}
    for site in cfg.sites:
        _, partition = matched_partitions(root, site, cfg, torch.device("cpu"), "test")
        measurements = rule.measure(partition.rows)
        endpoint = Endpoint.paired([r.outcome for r in partition.rows], rule.scores(*measurements))
        results[site] = endpoint.discriminate()
    return {"selected_rule": asdict(rule), "test_auroc": results}


@dataclass(frozen=True)
class RadiomicMatrix:
    columns: tuple[str, ...]
    values: np.ndarray
    labels: np.ndarray
    patient: tuple[str, ...]
    split: tuple[str, ...]

    @classmethod
    def read(cls, path: Path) -> RadiomicMatrix:
        required = {"site", "patient", "lesion", "split", "fibrosis_only"}
        rows = table_rows(path, required)
        columns = tuple(key for key in rows[0] if key not in required)
        if len(columns) != 1284:
            raise ValueError("Table 16 requires 1284 mask-guided features")
        patient = tuple(repr((r["site"], r["patient"])) for r in rows)
        split = tuple(r["split"] for r in rows)
        if len(set(zip(patient, split))) != len(set(patient)):
            raise ValueError("Radiomic data leak across patient splits")
        if len({(p, r["lesion"]) for p, r in zip(patient, rows, strict=True)}) != len(rows):
            raise ValueError("Duplicate lesion feature vector")
        values = np.array([[number(row[c], c) for c in columns] for row in rows])
        labels = np.array([int(row["fibrosis_only"]) for row in rows])
        if not np.isin(labels, (0, 1)).all():
            raise ValueError("Invalid pathology label")
        return cls(columns, values, labels, patient, split)

    def experiment(self, seed: int, repeats: int) -> dict[str, Any]:
        training = np.array(self.split) == "train"
        test = np.array(self.split) == "test"
        model = RadiomicSelection.fit(
            self.values[training],
            self.labels[training],
            np.asarray(self.patient)[training].tolist(),
            repeats=repeats,
            seed=seed,
        )
        endpoint = Endpoint.paired(self.labels[test], model.score(self.values[test]))
        return {
            "features": [self.columns[i] for i in model.columns],
            "frequency": model.frequency[model.columns].tolist(),
            "train_n": int(training.sum()),
            "test_n": int(test.sum()),
            "auroc": endpoint.discriminate(),
            "auprc": endpoint.precision_recall(),
            "six_bin_ece": endpoint.calibration_error(),
        }


@dataclass(frozen=True)
class VolumeCase:
    source: Path
    patient: str
    lesion: str
    split: str
    truth: int

    def read(self, channels: int) -> torch.Tensor:
        with np.load(self.source, allow_pickle=False) as data:
            volume = np.array(data["enhancement"], dtype=np.float32)
            visits = data["visits"].tolist()
        if volume.ndim != 4 or volume.shape[0] != len(visits) or not np.isfinite(volume).all():
            raise ValueError("Expected registered visit-by-volume enhancement")
        if visits not in ([0, 2], [0, 1, 2]):
            raise ValueError("Unknown visit sequence")
        if channels == 3 and len(visits) != 3:
            raise ValueError("Concatenation comparator requires a complete triplet")
        selected = volume[-1:] if channels == 1 else volume
        return torch.from_numpy(selected)


def volume_study(
    path: Path, destination: Path, channels: int, cfg: Schedule, device: torch.device
) -> dict[str, Any]:
    rows = table_rows(path, {"source", "site", "patient", "lesion", "split", "fibrosis_only"})
    cases = [
        VolumeCase(
            path.parent / r["source"],
            repr((r["site"], r["patient"])),
            r["lesion"],
            r["split"],
            int(r["fibrosis_only"]),
        )
        for r in rows
    ]
    if len({(c.patient, c.split) for c in cases}) != len({c.patient for c in cases}):
        raise ValueError("Volume manifest has patient overlap")
    if any(c.truth not in (0, 1) for c in cases) or len({(c.patient, c.lesion) for c in cases}) != len(
        cases
    ):
        raise ValueError("Invalid or duplicate volume outcomes")
    training = [c for c in cases if c.split == "train"]
    test = [c for c in cases if c.split == "test"]
    if not training or not test:
        raise ValueError("Both train and test volumes are required")
    set_seed(cfg.seed)
    model = VolumeResNet50(channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.rate, weight_decay=cfg.decay)
    rng = np.random.default_rng(cfg.seed)
    for _ in range(cfg.epochs):
        order = rng.permutation(len(training))
        for start in range(0, len(order), cfg.batch):
            group = [training[i] for i in order[start : start + cfg.batch]]
            x = torch.stack([case.read(channels) for case in group]).to(device)
            y = torch.tensor([case.truth for case in group], dtype=x.dtype, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x), y)
            torch.autograd.backward(loss)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        scores = [float(model(case.read(channels)[None].to(device)).sigmoid()) for case in test]
    endpoint = Endpoint.paired([case.truth for case in test], scores)
    state_write(
        destination, {"parameters": model.state_dict(), "schedule": asdict(cfg), "channels": channels}
    )
    return {
        "training_cases": len(training),
        "test_cases": len(test),
        "auroc": endpoint.discriminate(),
        "auprc": endpoint.precision_recall(),
    }
