from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .clinical import indicator, table_rows
from .endpoints import Endpoint, probability, ratio
from .records import FloatArray, number


@dataclass(frozen=True)
class Encounter:
    site: str
    order: int
    month: int
    scored: bool
    score: float | None
    pathology: int | None
    rcb: int | None
    documented: bool | None
    same_day: bool
    change: str
    latency: float | None
    reason: str

    @classmethod
    def parse(cls, row: dict[str, str]) -> Encounter:
        month, order = int(row["month"]), int(row["order"])
        if month not in range(1, 8) or order < 0:
            raise ValueError("Invalid position in seven-month window")
        scored = indicator(row["scored"])
        site = row["site"]
        if not scored:
            if not row["reason"] or any(row[k] for k in ("score", "change", "latency_s")):
                raise ValueError(
                    "Unscored encounter must give a reason and no score or model-linked change"
                )
            return cls(site, order, month, False, None, None, None, None, False, "", None, row["reason"])
        score = number(row["score"], "score")
        grade = int(row["rcb"])
        change = row["change"]
        if not 0 <= score <= 1 or grade not in range(4):
            raise ValueError("Invalid score or grade")
        if (
            change not in ("none", "biopsy", "wider_excision", "mastectomy")
            or month <= 4
            and change != "none"
        ):
            raise ValueError("Invalid plan-change attribution")
        latency = number(row["latency_s"], "latency_s")
        if latency < 0:
            raise ValueError("Negative latency")
        return cls(
            site,
            order,
            month,
            True,
            score,
            int(indicator(row["fibrosis_only"])),
            grade,
            indicator(row["documented_fibrosis"]),
            indicator(row["same_day"]),
            change,
            latency,
            "",
        )

    def viable_alert(self) -> bool:
        if self.score is None:
            raise ValueError("No score for this encounter")
        return self.score < 0.62


def stability_index(reference: FloatArray, arriving: FloatArray, bins: int = 10) -> float:
    base, new = probability(reference), probability(arriving)
    if bins < 2:
        raise ValueError("Multiple bins required for PSI")
    edges = np.unique(np.quantile(base, np.arange(1, bins) / bins))
    left = np.bincount(np.searchsorted(edges, base, side="right"), minlength=len(edges) + 1)
    right = np.bincount(np.searchsorted(edges, new, side="right"), minlength=len(edges) + 1)
    p = (left + 0.5) / (left.sum() + 0.5 * len(left))
    q = (right + 0.5) / (right.sum() + 0.5 * len(right))
    return float(np.sum((q - p) * np.log(q / p)))


def operations(records: list[Encounter]) -> dict[str, Any]:
    scored = [r for r in records if r.scored]
    alerts = [r for r in scored if r.viable_alert()]
    open_window = [r for r in scored if r.month > 4]
    changed = Counter(r.change for r in open_window if r.change != "none")
    viable = [r for r in scored if r.pathology == 0]
    missed = [r for r in viable if not r.viable_alert()]
    discordant = sum((not r.viable_alert()) != r.documented for r in scored)
    latencies = [r.latency for r in scored if r.latency is not None]
    return {
        "eligible": len(records),
        "scored": len(scored),
        "coverage": ratio(len(scored), len(records)),
        "unscored_reasons": dict(Counter(r.reason for r in records if not r.scored)),
        "viability_alerts": len(alerts),
        "discordant": discordant,
        "same_day_review_alerts": sum(r.same_day for r in alerts),
        "open_scored": len(open_window),
        "changes": dict(changed),
        "open_change_fraction": ratio(sum(changed.values()), len(open_window)),
        "viable_misses": len(missed),
        "viable_miss_fraction": ratio(len(missed), len(viable)),
        "missed_rcb": dict(Counter(r.rcb for r in missed)),
        "latency_quartiles_s": np.percentile(latencies, [25, 50, 75]).tolist() if latencies else None,
    }


def severe_windows(records: list[Encounter], length: int = 50) -> list[dict[str, Any]]:
    if length < 1:
        raise ValueError("Invalid rolling window")
    scored = sorted((r for r in records if r.scored), key=lambda r: r.order)
    if len({r.order for r in scored}) != len(scored):
        raise ValueError("Encounter ordering must be unique within site")
    result = []
    severe = np.array([r.rcb in (2, 3) for r in scored], dtype=int)
    missed = severe * np.array([not r.viable_alert() for r in scored], dtype=int)
    prefix = np.r_[0, np.cumsum(severe)]
    missed_prefix = np.r_[0, np.cumsum(missed)]
    for stop in range(length, len(scored) + 1):
        n = int(prefix[stop] - prefix[stop - length])
        errors = int(missed_prefix[stop] - missed_prefix[stop - length])
        proportion = ratio(errors, n)
        result.append(
            {
                "ending_order": scored[stop - 1].order,
                "severe": n,
                "missed": errors,
                "fraction": proportion,
                "above_threshold": None if proportion is None else proportion > 0.08,
            }
        )
    return result


def monthly(records: list[Encounter], reference: FloatArray) -> list[dict[str, Any]]:
    result = []
    for month in range(1, 8):
        rows = [r for r in records if r.month == month and r.scored]
        if not rows:
            continue
        endpoint = Endpoint.paired(
            np.asarray([r.pathology for r in rows], dtype=float),
            np.asarray([r.score for r in rows], dtype=float),
        )
        psi = stability_index(reference, endpoint.p)
        try:
            intercept, slope = endpoint.calibration_line()
        except ValueError:
            intercept, slope = None, None
        result.append(
            {
                "month": month,
                "n": len(rows),
                "psi": psi,
                "above_psi_threshold": psi > 0.12,
                "slope": slope,
                "intercept": intercept,
                "outside_slope_range": None if slope is None else not 0.85 <= slope <= 1.18,
            }
        )
    return result


def window_report(path: Path, reference: FloatArray) -> dict[str, Any]:
    fields = {
        "site",
        "order",
        "month",
        "scored",
        "score",
        "fibrosis_only",
        "rcb",
        "documented_fibrosis",
        "same_day",
        "change",
        "latency_s",
        "reason",
    }
    records = [Encounter.parse(r) for r in table_rows(path, fields)]
    sites: dict[str, list[Encounter]] = defaultdict(list)
    for row in records:
        sites[row.site].append(row)
    reports = {}
    for site, subset in sites.items():
        reports[site] = {
            "operations": operations(subset),
            "monthly": monthly(subset, reference),
            "rolling": severe_windows(subset),
        }
    return {"overall": operations(records), "sites": reports}
