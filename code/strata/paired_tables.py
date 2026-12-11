from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .endpoints import Endpoint, delong, holm
from .records import FloatArray, number
from .resampling import PatientDraws, contrast


@dataclass(frozen=True)
class ScoreTable:
    keys: tuple[tuple[str, str, str], ...]
    truth: FloatArray
    scores: dict[str, FloatArray]

    @classmethod
    def read(cls, path: Path) -> ScoreTable:
        identifiers = ("site", "patient", "lesion")
        required = {*identifiers, "fibrosis_only"}
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            if not required.issubset(columns) or len(set(columns)) != len(columns):
                raise ValueError("Invalid paired-score table header")
            models = [name for name in columns if name not in required]
            if not models:
                raise ValueError("Expected at least one model")
            keys = []
            truth = []
            scores: dict[str, list[float]] = {name: [] for name in models}
            for row in reader:
                key = (row["site"], row["patient"], row["lesion"])
                if not all(key):
                    raise ValueError("Missing lesion grouping key")
                keys.append(key)
                truth.append(number(row["fibrosis_only"], "fibrosis_only"))
                for name in models:
                    scores[name].append(number(row[name], name))
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate lesion in paired table")
        arrays = {key: Endpoint.paired(truth, raw).p for key, raw in scores.items()}
        return cls(tuple(keys), np.array(truth), arrays)

    def endpoint(self, key: str) -> Endpoint:
        return Endpoint.paired(self.truth, self.scores[key])

    def draws(self, repeats: int, seed: int) -> PatientDraws:
        groups = [repr((site, patient)) for site, patient, _ in self.keys]
        return PatientDraws(groups, repeats, seed)

    def discrimination(
        self, target: str, comparators: list[str], repeats: int, seed: int
    ) -> dict[str, Any]:
        reference = self.endpoint(target)
        draws = self.draws(repeats, seed)
        contrasts = {}
        if len(set(comparators)) != len(comparators) or target in comparators or not comparators:
            raise ValueError("Expected distinct reference and comparators")
        for name in comparators:
            other = self.endpoint(name)
            interval = contrast(draws, (reference, other), (1, -1))
            contrasts[name] = {"auroc_difference": asdict(interval), "delong": delong(reference, other)}
        adjusted = holm([c["delong"]["p"] for c in contrasts.values()])
        for item, value in zip(contrasts.values(), adjusted, strict=True):
            item["delong"]["holm_p"] = float(value)
        return {"n": len(self.truth), "positive": int(self.truth.sum()), "contrasts": contrasts}

    def factorial(
        self, full: str, no_state: str, no_guard: str, neither: str, repeats: int, seed: int
    ) -> dict[str, Any]:
        names = (full, no_state, no_guard, neither)
        if len(set(names)) != 4:
            raise ValueError("Four separately trained factorial cells required")
        interval = contrast(
            self.draws(repeats, seed), [self.endpoint(k) for k in names], [100, -100, -100, 100]
        )
        return asdict(interval)

    def decision_analysis(self, target: str, report: str, repeats: int, seed: int) -> dict[str, Any]:
        draws = self.draws(repeats, seed)
        endpoint, old = self.endpoint(target), self.endpoint(report)
        curve = []
        for percent in range(15, 61, 5):
            pt = percent / 100

            def benefit(i: np.ndarray) -> float:
                return endpoint.select(i).utility(pt)["model"] - old.select(i).utility(pt)["model"]

            delta = draws.interval(benefit, self.truth, both_classes=False)
            curve.append(
                {**endpoint.utility(pt), "documented": old.utility(pt)["model"], "delta": asdict(delta)}
            )
        reclassification = endpoint.compare_reclassification(old.p)
        intervals = {}
        for metric in ("nri", "idi"):

            def effect(index: np.ndarray) -> float:
                return endpoint.select(index).compare_reclassification(old.p[index])[metric]

            intervals[metric] = asdict(draws.interval(effect, self.truth))
        return {
            "reclassification_intervals": intervals,
            "decisions": curve,
            "reclassification": reclassification,
            "per_100": endpoint.calls(0.62).per_hundred(),
        }

    def operating_points(self, target: str) -> dict[str, Any]:
        data = self.endpoint(target)
        curve = []
        for threshold in (0.30, 0.40, 0.50, 0.62, 0.70, 0.80):
            confusion = data.calls(threshold)
            curve.append({"threshold": threshold, **asdict(confusion), **confusion.rates()})
        return {
            "thresholds": curve,
            "calibration": [asdict(b) for b in data.bins()],
            "ece": data.calibration_error(),
            "auroc": data.discriminate(),
            "auprc": data.precision_recall(),
        }
