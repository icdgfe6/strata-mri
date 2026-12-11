from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .accrual import Partition, SequenceRun, matched_partitions
from .clinical import table_rows
from .consolidation import site_center
from .endpoints import vector
from .records import TOKENS, FloatArray
from .trajectory import Trajectory


@dataclass(frozen=True)
class Moments:
    count: int
    mean: float
    deviation: float
    minimum: float
    maximum: float

    @classmethod
    def measure(cls, raw: FloatArray) -> Moments:
        values = vector(raw)
        return cls(
            len(values),
            float(values.mean()),
            float(values.std()),
            float(values.min()),
            float(values.max()),
        )


def histogram_overlap(first: FloatArray, second: FloatArray, bins: int = 32) -> float:
    a, b = vector(first), vector(second)
    if bins < 2:
        raise ValueError("Multiple bins required for overlap")
    low, high = min(a.min(), b.min()), max(a.max(), b.max())
    if high == low:
        return 1.0
    edges = np.linspace(low, high, bins + 1)
    left = np.histogram(a, bins=edges)[0] / len(a)
    right = np.histogram(b, bins=edges)[0] / len(b)
    return float(np.minimum(left, right).sum())


def unit_groups(path: Path, model: Trajectory) -> dict[str, list[tuple[int, int]]]:
    rows = table_rows(path, {"block", "coordinate", "group"})
    labels: dict[str, list[tuple[int, int]]] = defaultdict(list)
    seen = set()
    for row in rows:
        group = row["group"]
        pair = int(row["block"]), int(row["coordinate"])
        if group not in ("kinetic", "acquisition"):
            raise ValueError("Unit annotation must identify a kinetic or acquisition coordinate")
        if (
            pair in seen
            or pair[0] not in range(model.cfg.blocks)
            or pair[1] not in range(model.cfg.width)
        ):
            raise ValueError("Unit labels duplicate or refer outside the model")
        labels[group].append(pair)
        seen.add(pair)
    if set(labels) != {"kinetic", "acquisition"}:
        raise ValueError("Both independently annotated unit groups are required")
    return labels


@torch.no_grad()
def step_profiles(
    model: Trajectory, cohort: Partition, slot: int
) -> tuple[list[dict[str, Any]], FloatArray]:
    model.eval()
    observations: dict[tuple[int, int], list[float]] = defaultdict(list)
    accumulated = np.zeros(model.cfg.blocks)
    n = 0
    for batch in cohort.stream():
        scan = model(batch.tokens, batch.valid, slot)
        for layer, step in enumerate(scan.steps):
            for visit in range(step.shape[1]):
                used = scan.valid[:, visit]
                observations[layer, visit].extend(step[used, visit].cpu().tolist())
            accumulated[layer] += float(step[scan.valid].sum())
        n += int(scan.valid.sum())
    if not n:
        raise ValueError("No observed visits for protection analysis")
    weights = []
    for i, block in enumerate(model.layers):
        gate = block.get_parameter("gate.weight")
        weights.append(accumulated[i] / n * gate.abs().flatten().cpu().numpy())
    rows = []
    for (layer, position), values in observations.items():
        if values:
            rows.append(
                {"block": layer, "sequence_index": position, **asdict(Moments.measure(np.array(values)))}
            )
    return rows, np.stack(weights)


def protection_groups(
    weights: FloatArray, units: dict[str, list[tuple[int, int]]], rng: np.random.Generator, repeats: int
) -> dict[str, Any]:
    if repeats < 1:
        raise ValueError("A shuffled-label comparison requires at least one draw")
    protected = np.array([weights[pair] for pair in units["kinetic"]])
    nuisance = np.array([weights[pair] for pair in units["acquisition"]])
    combined = np.r_[protected, nuisance]
    null = []
    for _ in range(repeats):
        order = combined[rng.permutation(len(combined))]
        null.append(histogram_overlap(order[: len(protected)], order[len(protected) :]))
    return {
        "kinetic": asdict(Moments.measure(protected)),
        "acquisition": asdict(Moments.measure(nuisance)),
        "empirical_overlap": histogram_overlap(protected, nuisance),
        "shuffled_overlap": asdict(Moments.measure(np.array(null))),
    }


@torch.no_grad()
def interval_experiment(
    model: Trajectory, cohort: Partition, slot: int, reference_weeks: float
) -> dict[str, Any]:
    if reference_weeks <= 0 or not np.isfinite(reference_weeks):
        raise ValueError("Positive reference interval required")
    model.eval()
    index = TOKENS.index("interval_weeks")
    scale = cohort.scale.spread[index]
    center = cohort.scale.median[index]
    standardized = (reference_weeks - center) / scale
    actual, equal, deviations = [], [], []
    for batch in cohort.stream():
        counterfactual = batch.tokens.clone()
        post_baseline = batch.valid.clone()
        post_baseline[:, 0] = False
        gaps = counterfactual[:, :, index] * scale + center
        offsets = ((gaps - reference_weeks).abs() * post_baseline).sum(1)
        counterfactual[:, :, index] = torch.where(
            post_baseline, standardized, counterfactual[:, :, index]
        )
        irregular = model(batch.tokens, batch.valid, slot).logits.sigmoid()
        regular = model(counterfactual, batch.valid, slot).logits.sigmoid()
        actual.extend(irregular.cpu().tolist())
        equal.extend(regular.cpu().tolist())
        deviations.extend(offsets.cpu().tolist())
    gaps_array = np.array(deviations)
    difference = np.array(actual) - np.array(equal)
    changed = gaps_array > 1e-7
    ratios = np.abs(difference[changed]) / gaps_array[changed]
    return {
        "reference_weeks": reference_weeks,
        "n": len(actual),
        "gap_deviation": asdict(Moments.measure(gaps_array)),
        "absolute_probability_difference": asdict(Moments.measure(np.abs(difference))),
        "maximum_observed_probability_change_per_week": float(ratios.max()) if ratios.size else None,
    }


def parameter_displacement(
    early: Trajectory, late: Trajectory, cutoff: float, weights: FloatArray
) -> dict[str, Any]:
    if early.cfg != late.cfg or not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("Parameter comparison requires aligned models and a finite floor")
    protected, plastic = [], []
    for i, (left, right) in enumerate(zip(early.layers, late.layers, strict=True)):
        old = left.get_parameter("gate.weight")
        new = right.get_parameter("gate.weight")
        delta = (new.detach() - old.detach()).flatten().cpu().numpy()
        keep = weights[i] >= cutoff
        protected.extend(delta[keep].tolist())
        plastic.extend(delta[~keep].tolist())
    result = {}
    for group, data in (("protected", protected), ("plastic", plastic)):
        array = np.array(data)
        result[group] = {
            "coordinates": len(data),
            "l2": float(np.linalg.norm(array)),
            "rms": float(np.sqrt(np.mean(array**2))) if array.size else None,
        }
    return result


def gate_analysis(
    root: Path,
    path: Path,
    site: str,
    device: torch.device,
    weeks: float,
    groups: Path | None,
    next_boundary: Path | None,
    seed: int,
) -> dict[str, Any]:
    run = SequenceRun.load(path, device)
    trained = run.model.cfg.sites[: run.finished]
    if site not in trained:
        raise ValueError("Gate analysis requires an accrued site")
    training, heldout = matched_partitions(root, site, run.model.cfg, device, "test")
    slot = run.slots[trained.index(site)]
    profile, weights = step_profiles(run.model, training, slot)
    center, count = site_center(run.model, heldout.stream())
    with torch.no_grad():
        affinity = run.model.memory.affinity(center)
    result: dict[str, Any] = {
        "training_steps": profile,
        "heldout_visits": count,
        "original_slot": slot,
        "heldout_affinities": affinity[run.model.memory.counts > 0].cpu().tolist(),
        "interval_sensitivity": interval_experiment(run.model, heldout, slot, weeks),
    }
    if groups is not None:
        labels = unit_groups(groups, run.model)
        result["unit_groups"] = protection_groups(weights, labels, np.random.default_rng(seed), 2000)
    if next_boundary is not None:
        later = SequenceRun.load(next_boundary, device)
        if later.finished <= run.finished or later.slots[: run.finished] != run.slots:
            raise ValueError("Expected a later boundary in the same accrual sequence")
        result["gate_displacement"] = parameter_displacement(
            run.model, later.model, run.model.cfg.floor, weights
        )
    return result
