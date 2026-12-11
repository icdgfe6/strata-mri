from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

TOKENS = (
    "volume_mm3",
    "wash_in_per_min",
    "time_to_peak_min",
    "enhancement_3min",
    "late_washout",
    "margin_sharpness",
    "adc_mm2_s",
    "ring_enhancement",
    "ring_to_lesion",
    "contralateral_enhancement",
    "interval_weeks",
)
ACQUISITION = ("field_t", "contrast_agent", "fat_suppression", "slice_mm")
CLINICAL = ("site", "patient", "lesion", "split", "visit", "fibrosis_only")
COLUMNS = CLINICAL + ACQUISITION + TOKENS
FloatArray = NDArray[np.float64]


def number(raw: str, field: str, optional: bool = False) -> float:
    if optional and not raw.strip():
        return math.nan
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Non-numeric {field}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {field}")
    return value


@dataclass(frozen=True)
class Acquisition:
    field: float
    agent: str
    fat: str
    thickness: float

    @classmethod
    def parse(cls, row: dict[str, str]) -> Acquisition:
        field = number(row["field_t"], "field_t")
        thickness = number(row["slice_mm"], "slice_mm")
        if field <= 0 or thickness <= 0:
            raise ValueError("Acquisition dimensions must be positive")
        agent = row["contrast_agent"].strip()
        fat = row["fat_suppression"].strip()
        if not agent or not fat:
            raise ValueError("Acquisition categories must be given")
        return cls(field, agent, fat, thickness)


@dataclass(frozen=True)
class Lesion:
    site: str
    patient: str
    lesion: str
    split: str
    outcome: int
    visits: tuple[int, ...]
    values: FloatArray
    acquisition: tuple[Acquisition, ...]

    @property
    def complete(self) -> bool:
        return bool(np.isfinite(self.values).all())


def assemble(rows: list[dict[str, str]]) -> Lesion:
    rows.sort(key=lambda r: r["visit"])
    first = rows[0]
    for field in ("site", "patient", "lesion", "split", "fibrosis_only"):
        if len({r[field] for r in rows}) != 1:
            raise ValueError(f"Inconsistent lesion-level {field}")
    visits = tuple(int(r["visit"]) for r in rows)
    if visits not in ((0, 2), (0, 1, 2)):
        raise ValueError("Expected T0 and T2 with optional T1")
    if first["split"] not in ("train", "development", "test"):
        raise ValueError("Unknown split")
    if first["fibrosis_only"] not in ("0", "1"):
        raise ValueError("Pathology outcome must be zero or one")
    values = np.array([[number(r[t], t, optional=t == "adc_mm2_s") for t in TOKENS] for r in rows])
    if values[0, -1] != 0 or np.any(values[1:, -1] <= 0):
        raise ValueError("Invalid elapsed interval")
    return Lesion(
        first["site"],
        first["patient"],
        first["lesion"],
        first["split"],
        int(first["fibrosis_only"]),
        visits,
        values,
        tuple(Acquisition.parse(r) for r in rows),
    )


def read_site(path: Path, site: str) -> list[Lesion]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    assignment: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if (
            reader.fieldnames is None
            or set(reader.fieldnames) != set(COLUMNS)
            or len(reader.fieldnames) != len(COLUMNS)
        ):
            raise ValueError("Visit table schema differs from the eleven-token contract")
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError("Row width differs from header")
            if row["site"] != site:
                raise ValueError("File contains an unexpected site")
            patient, lesion = row["patient"].strip(), row["lesion"].strip()
            if not patient or not lesion:
                raise ValueError("Anonymous grouping keys are required")
            if assignment.setdefault(patient, row["split"]) != row["split"]:
                raise ValueError("Patient appears in multiple splits")
            groups[patient, lesion].append(row)
    if not groups:
        raise ValueError("Empty visit file")
    return [assemble(group) for group in groups.values()]


@dataclass(frozen=True)
class Scale:
    median: FloatArray
    spread: FloatArray

    @classmethod
    def fit(cls, cases: Sequence[Lesion]) -> Scale:
        if not cases or any(x.split != "train" for x in cases):
            raise ValueError("Expected site-local training observations")
        if len({x.site for x in cases}) != 1:
            raise ValueError("Mixed sites during standardisation")
        values = np.concatenate([x.values for x in cases if x.complete])
        low, middle, high = np.percentile(values, [25, 50, 75], axis=0)
        spread = np.where(high > low, high - low, 1.0)
        return cls(middle, spread)

    def transform(self, case: Lesion) -> FloatArray:
        if not case.complete:
            raise ValueError("Primary analysis requires complete tokens")
        return (case.values - self.median) / self.spread


@dataclass(frozen=True)
class AcquisitionBasis:
    agents: tuple[str, ...]
    fat_schemes: tuple[str, ...]
    center: FloatArray
    scale: FloatArray

    @classmethod
    def fit(cls, cases: Sequence[Lesion]) -> AcquisitionBasis:
        if not cases or any(x.split != "train" for x in cases):
            raise ValueError("Nuisance encoding requires training data")
        visits = [a for x in cases for a in x.acquisition]
        agents = tuple(sorted({a.agent for a in visits}))
        schemes = tuple(sorted({a.fat for a in visits}))
        numbers = np.array([(a.field, a.thickness) for a in visits])
        spread = numbers.std(axis=0)
        return cls(agents, schemes, numbers.mean(axis=0), np.where(spread > 0, spread, 1))

    def describe(self, case: Lesion) -> FloatArray:
        rows = []
        for a in case.acquisition:
            numeric = (np.array([a.field, a.thickness]) - self.center) / self.scale
            agent = [float(a.agent == level) for level in self.agents]
            fat = [float(a.fat == level) for level in self.fat_schemes]
            rows.append(np.r_[numeric, agent, fat])
        return np.asarray(np.mean(rows, axis=0), dtype=np.float64)


@dataclass(frozen=True)
class VisitBatch:
    tokens: Tensor
    valid: Tensor
    outcome: Tensor
    nuisance: Tensor


def batches(
    cases: Sequence[Lesion],
    scale: Scale,
    encoding: AcquisitionBasis,
    size: int,
    device: torch.device,
    generator: np.random.Generator | None = None,
) -> Iterator[VisitBatch]:
    if size < 1:
        raise ValueError("Batch size must be positive")
    indices = np.arange(len(cases))
    if generator is not None:
        generator.shuffle(indices)
    for start in range(0, len(cases), size):
        subset = [cases[i] for i in indices[start : start + size]]
        slots = max(len(c.visits) for c in subset)
        tokens = np.zeros((len(subset), slots, len(TOKENS)), dtype=np.float32)
        mask = np.zeros((len(subset), slots), dtype=bool)
        for i, case in enumerate(subset):
            end = len(case.visits)
            tokens[i, :end] = scale.transform(case)
            mask[i, :end] = True
        yield VisitBatch(
            torch.tensor(tokens, device=device),
            torch.tensor(mask, device=device),
            torch.tensor([c.outcome for c in subset], dtype=torch.float32, device=device),
            torch.tensor(
                np.stack([encoding.describe(c) for c in subset]), dtype=torch.float32, device=device
            ),
        )


def analysis_set(cases: Iterable[Lesion], split: str, three_only: bool = False) -> list[Lesion]:
    return [
        x for x in cases if x.split == split and x.complete and (not three_only or len(x.visits) == 3)
    ]
