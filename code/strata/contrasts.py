from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .accrual import SequenceRun, matched_partitions
from .assessment import held_out
from .clinical import table_rows
from .preparation import emit_csv
from .records import number


@dataclass(frozen=True)
class Arm:
    label: str
    states: Path

    @classmethod
    def parse(cls, expression: str) -> Arm:
        label, separator, location = expression.partition("=")
        if (
            not separator
            or not label.isidentifier()
            or label in ("site", "patient", "lesion", "fibrosis_only")
            or not location
        ):
            raise ValueError("Specify a distinct analysis column and training boundary")
        return cls(label, Path(location))


def collect_scores(
    root: Path, arms: list[Arm], sites: str, output: Path, device: torch.device, report: Path | None
) -> dict[str, Any]:
    if not arms or len({arm.label for arm in arms}) != len(arms):
        raise ValueError("At least one uniquely named scored arm is required")
    if len({arm.states.resolve() for arm in arms}) != len(arms):
        raise ValueError("Repeated training artifact in paired comparison")
    if len(set(sites)) != len(sites) or not sites:
        raise ValueError("Select distinct sites")
    merged: dict[tuple[str, str, str], dict[str, str]] = {}
    for arm_index, arm in enumerate(arms):
        run = SequenceRun.load(arm.states, device)
        available = run.model.cfg.sites[: run.finished]
        if not set(sites).issubset(available):
            raise ValueError("Requested sites must have entered every arm")
        observed = set()
        for site in sites:
            _, partition = matched_partitions(root, site, run.model.cfg, device, "test")
            result = held_out(run.model, partition, run.slots[available.index(site)])
            for patient, lesion, y, score in zip(
                result.patients, result.lesions, result.endpoint.y, result.endpoint.p, strict=True
            ):
                key = site, patient, lesion
                if key in observed:
                    raise ValueError("Repeated lesion within scored arm")
                observed.add(key)
                if arm_index == 0:
                    merged[key] = {
                        "site": site,
                        "patient": patient,
                        "lesion": lesion,
                        "fibrosis_only": str(int(y)),
                    }
                elif key not in merged or merged[key]["fibrosis_only"] != str(int(y)):
                    raise ValueError("Pathology or case membership differs across arms")
                merged[key][arm.label] = format(float(score), ".17g")
        if observed != set(merged):
            raise ValueError("Paired evaluation requires the same complete-case population")
    extra = []
    if report is not None:
        if any(arm.label == "documented" for arm in arms):
            raise ValueError("Documented read collides with a model column")
        rows = table_rows(report, {"site", "patient", "lesion", "documented"})
        seen = set()
        for row in rows:
            key = row["site"], row["patient"], row["lesion"]
            if key in seen or key not in merged:
                raise ValueError("Documented impression does not match scored case set")
            rating = number(row["documented"], "documented")
            if not 0 <= rating <= 1:
                raise ValueError("Documented non-viability score must be in the unit interval")
            merged[key]["documented"] = format(rating, ".17g")
            seen.add(key)
        if seen != set(merged):
            raise ValueError("Missing documented read")
        extra.append("documented")
    keys = ("site", "patient", "lesion", "fibrosis_only", *(a.label for a in arms), *extra)
    emit_csv(output, keys, [merged[k] for k in sorted(merged)])
    return {
        "sites": dict(Counter(k[0] for k in merged)),
        "lesions": len(merged),
        "columns": list(keys[4:]),
    }
