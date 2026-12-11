from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from .clinical import table_rows
from .records import number


@dataclass(frozen=True, order=True)
class Condition:
    density: float
    tumour_percent: float


@dataclass(frozen=True)
class Assay:
    condition: Condition
    biological: str
    technical: str
    values: dict[str, float]


READOUTS = (
    "gadolinium_nmol_mg",
    "diffusivity",
    "network_area_percent",
    "collagen_ug_mg",
    "wash_in_proxy",
)


def plate(path: Path) -> list[Assay]:
    fields = {"density_mg_ml", "tumour_percent", "biological", "technical", *READOUTS}
    rows = table_rows(path, fields)
    entries = []
    seen = set()
    for row in rows:
        condition = Condition(
            number(row["density_mg_ml"], "density_mg_ml"),
            number(row["tumour_percent"], "tumour_percent"),
        )
        if condition.density not in (1.5, 3.0, 6.0) or condition.tumour_percent not in (0, 30, 70, 100):
            raise ValueError("Unrecognised collagen condition")
        key = condition, row["biological"], row["technical"]
        if key in seen or not all(key[1:]):
            raise ValueError("Missing or duplicated replicate identity")
        seen.add(key)
        values = {name: number(row[name], name) for name in READOUTS}
        if min(values.values()) < 0 or values["network_area_percent"] > 100:
            raise ValueError("Readout outside its physical range")
        entries.append(Assay(*key, values))
    return entries


def condition_means(assays: list[Assay]) -> dict[Condition, dict[str, float]]:
    groups: dict[Condition, dict[str, list[Assay]]] = defaultdict(lambda: defaultdict(list))
    for assay in assays:
        groups[assay.condition][assay.biological].append(assay)
    if len(groups) != 12:
        raise ValueError("Three densities crossed with four fractions are required")
    means = {}
    for condition, replicate in groups.items():
        if len(replicate) != 3 or any(len(rows) != 3 for rows in replicate.values()):
            raise ValueError("Expected three biological and three technical replicates")
        summary = {}
        for readout in READOUTS:
            biological = [np.mean([a.values[readout] for a in rows]) for rows in replicate.values()]
            summary[readout] = float(np.mean(biological))
        means[condition] = summary
    return means


def assay_summary(path: Path) -> dict[str, Any]:
    entries = plate(path)
    means = condition_means(entries)
    conditions = sorted(means)
    rows = [{"density": c.density, "tumour_percent": c.tumour_percent, **means[c]} for c in conditions]
    uptake = [r["gadolinium_nmol_mg"] for r in rows]
    area = [r["network_area_percent"] for r in rows]
    proxy = [r["wash_in_proxy"] for r in rows]
    if min(map(lambda x: len(set(x)), [uptake, area, proxy])) < 2:
        raise ValueError("Constant assay signal cannot identify a rank association")
    density = [c.density for c in conditions]
    ratios = []
    for level in sorted(set(density)):
        cellular = means[Condition(level, 100)]
        stromal = means[Condition(level, 0)]
        if stromal["gadolinium_nmol_mg"] == 0 or cellular["diffusivity"] == 0:
            raise ValueError("Partitioning contrast has a zero denominator")
        ratios.append(
            {
                "density": level,
                "cellular_to_stromal_uptake": cellular["gadolinium_nmol_mg"]
                / stromal["gadolinium_nmol_mg"],
                "stromal_to_cellular_diffusivity": stromal["diffusivity"] / cellular["diffusivity"],
            }
        )
    return {
        "conditions": rows,
        "technical_observations": len(entries),
        "extreme_contrasts": ratios,
        "density_uptake_spearman": float(spearmanr(density, uptake).statistic),
        "network_washin_spearman": float(spearmanr(area, proxy).statistic),
    }
