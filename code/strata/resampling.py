from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .endpoints import Endpoint


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    requested: int
    usable: int


class PatientDraws:
    def __init__(self, patients: Sequence[str], repeats: int = 2000, seed: int = 37) -> None:
        if repeats < 2 or not len(patients):
            raise ValueError("Bootstrap requires observations and multiple draws")
        groups: dict[str, list[int]] = {}
        for index, key in enumerate(patients):
            if not key:
                raise ValueError("Missing cluster key")
            groups.setdefault(key, []).append(index)
        self.rows = [np.array(indices, dtype=np.int64) for indices in groups.values()]
        self.count = len(patients)
        self.repeats = repeats
        self.seed = seed

    def __iter__(self) -> Iterator[NDArray[np.int64]]:
        generator = np.random.default_rng(self.seed)
        for _ in range(self.repeats):
            clusters = generator.integers(len(self.rows), size=len(self.rows))
            yield np.concatenate([self.rows[i] for i in clusters])

    def interval(
        self,
        statistic: Callable[[NDArray[np.int64]], float],
        truth: NDArray[np.float64],
        both_classes: bool = True,
    ) -> Interval:
        if truth.shape != (self.count,):
            raise ValueError("Cluster vector and outcome vector differ")
        point = statistic(np.arange(self.count))
        samples = []
        for indices in self:
            if both_classes and np.unique(truth[indices]).size < 2:
                continue
            value = statistic(indices)
            if np.isfinite(value):
                samples.append(value)
        if len(samples) < 2:
            raise ValueError("Insufficient defined bootstrap replicates")
        low, high = np.percentile(samples, [2.5, 97.5])
        return Interval(point, float(low), float(high), self.repeats, len(samples))


def contrast(
    draws: PatientDraws, endpoints: Sequence[Endpoint], coefficients: Sequence[float]
) -> Interval:
    if not endpoints or len(endpoints) != len(coefficients):
        raise ValueError("Expected one coefficient per comparator")
    truth = endpoints[0].y
    if any(not np.array_equal(data.y, truth) for data in endpoints):
        raise ValueError("Comparison must be paired by lesion")

    def statistic(indices: NDArray[np.int64]) -> float:
        return sum(
            weight * endpoint.select(indices).discriminate()
            for weight, endpoint in zip(coefficients, endpoints, strict=True)
        )

    return draws.interval(statistic, truth)
