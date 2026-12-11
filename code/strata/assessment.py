from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import kendalltau

from .accrual import Partition, SequenceRun, matched_partitions
from .endpoints import Endpoint, continual_summary
from .records import TOKENS
from .trajectory import Trajectory


@dataclass(frozen=True)
class Assessment:
    endpoint: Endpoint
    patients: tuple[str, ...]
    lesions: tuple[str, ...]


@torch.no_grad()
def held_out(model: Trajectory, partition: Partition, slot: int) -> Assessment:
    model.eval()
    scores = []
    outcomes = []
    for batch in partition.stream():
        logits = model(batch.tokens, batch.valid, slot).logits
        scores.extend(logits.sigmoid().tolist())
        outcomes.extend(batch.outcome.tolist())
    members = tuple(case.patient for case in partition.rows)
    keys = tuple(case.lesion for case in partition.rows)
    return Assessment(Endpoint.paired(outcomes, scores), members, keys)


def attributable(model: Trajectory, partition: Partition, slot: int) -> dict[str, float]:
    model.eval()
    total = np.zeros(len(TOKENS))
    for batch in partition.stream():
        observed = batch.tokens.detach().requires_grad_(True)
        score = model(observed, batch.valid, slot).logits.sigmoid()
        (gradient,) = torch.autograd.grad(score.sum(), observed)
        contribution = (observed.detach() * gradient.detach()).abs()
        total += contribution[batch.valid].sum(dim=0).cpu().numpy()
    magnitude = total.sum()
    if magnitude <= 0:
        raise ValueError("No variation in token attribution")
    return dict(zip(TOKENS, (100 * total / magnitude).tolist(), strict=True))


def rank_stability(by_site: list[dict[str, float]]) -> float:
    if len(by_site) < 2:
        raise ValueError("At least two sites required")
    pairs = []
    for i, left in enumerate(by_site):
        for right in by_site[:i]:
            a = [left[name] for name in TOKENS]
            b = [right[name] for name in TOKENS]
            coefficient = float(kendalltau(a, b).statistic)
            if not np.isfinite(coefficient):
                raise ValueError("Undefined site ranking")
            pairs.append(coefficient)
    return float(np.mean(pairs))


def assess_boundaries(root: Path, output: Path, sites: str, device: torch.device) -> dict[str, Any]:
    matrix = np.full((len(sites), len(sites)), np.nan)
    reports: dict[str, Any] = {}
    attributions = []
    for step, arrival in enumerate(sites):
        run = SequenceRun.load(output / f"through_{arrival}.pt", device)
        if run.model.cfg.sites != sites or run.finished != step + 1:
            raise ValueError("Boundary belongs to a different sequence")
        for i, site in enumerate(sites[: step + 1]):
            _, partition = matched_partitions(root, site, run.model.cfg, run.device, "test")
            result = held_out(run.model, partition, run.slots[i]).endpoint
            matrix[step, i] = result.discriminate()
            if step == len(sites) - 1:
                report = result.calls(0.62)
                reports[site] = {
                    "n": len(result.y),
                    "auroc": matrix[step, i],
                    "auprc": result.precision_recall(),
                    "ece": result.calibration_error(),
                    "bins": [asdict(b) for b in result.bins()],
                    "confusion": asdict(report),
                    "operating_point": report.rates(),
                }
                attributions.append(attributable(run.model, partition, run.slots[i]))
    return {
        "site_metrics": reports,
        "accrual_matrix": [[float(v) if np.isfinite(v) else None for v in row] for row in matrix],
        "continual": continual_summary(matrix) if len(sites) > 1 else None,
        "attribution": attributions,
        "kendall": rank_stability(attributions) if len(sites) > 1 else None,
    }
