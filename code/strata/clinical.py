from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from .endpoints import Endpoint, mixed_icc, quadratic_kappa
from .paired_tables import ScoreTable
from .records import number
from .resampling import PatientDraws, contrast


def table_rows(path: Path, required: set[str], *, allow_empty: bool = False) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not required.issubset(header):
            raise ValueError("Clinical table columns do not meet the analysis contract")
        rows = list(reader)
    if (not allow_empty and not rows) or any(
        None in r or any(v is None for v in r.values()) for r in rows
    ):
        raise ValueError("Empty or incomplete clinical table")
    return rows


def indicator(value: str) -> bool:
    if value not in ("0", "1"):
        raise ValueError("Expected binary indicator")
    return value == "1"


@dataclass(frozen=True)
class Pathology:
    patient: str
    site: str
    age: float
    bmi: float
    density: str
    histology: str
    receptors: str
    field: float
    cellularity: float
    fibrosis: float
    dense_inflamed: bool
    motion: int
    rcb: int
    pcr: int
    visits: int
    era: str
    gap: float

    @classmethod
    def parse(cls, row: dict[str, str]) -> Pathology:
        age = number(row["age"], "age")
        bmi = number(row["bmi"], "bmi")
        cellularity = number(row["cellularity_percent"], "cellularity_percent")
        fibrosis = number(row["fibrosis_percent"], "fibrosis_percent")
        if not 0 <= cellularity <= 100 or not 0 <= fibrosis <= 100 or age < 0 or bmi <= 0:
            raise ValueError("Pathology fraction or baseline characteristic outside range")
        density = row["density"]
        rcb = int(row["rcb"])
        visits = int(row["visits"])
        motion = int(row["motion"])
        if (
            density not in "abcd"
            or len(density) != 1
            or rcb not in range(4)
            or visits not in (2, 3)
            or motion < 0
        ):
            raise ValueError("Invalid lesion descriptor")
        return cls(
            row["patient"],
            row["site"],
            age,
            bmi,
            density,
            row["histology"],
            row["receptors"],
            number(row["field_t"], "field_t"),
            cellularity,
            fibrosis,
            indicator(row["dense_inflamed"]),
            motion,
            rcb,
            int(indicator(row["patient_pcr"])),
            visits,
            row["era"],
            number(row["gap_weeks"], "gap_weeks"),
        )

    def subgroups(self) -> list[str]:
        density = "dense" if self.density in ("c", "d") else "non_dense"
        age = "age_under_50" if self.age < 50 else "age_50_and_over"
        bmi = "bmi_under_30" if self.bmi < 30 else "bmi_30_and_over"
        region = {"A": "I", "B": "I", "C": "II", "D": "II", "E": "III", "F": "III"}.get(self.site)
        labels = [
            density,
            age,
            bmi,
            "histology_" + self.histology,
            "receptors_" + self.receptors,
            f"field_{self.field:g}",
            f"visits_{self.visits}",
            "era_" + self.era,
        ]
        if region:
            labels.append("region_" + region)
        return labels

    def failure_stratum(self) -> str:
        if self.histology == "lobular":
            return "lobular"
        if 0 < self.cellularity < 10:
            return "minimal_residual"
        if self.dense_inflamed:
            return "dense_inflamed"
        if self.motion >= 2:
            return "motion"
        return "other"


def pathology_join(path: Path, scores: ScoreTable) -> list[Pathology]:
    fields = {
        "site",
        "patient",
        "lesion",
        "age",
        "bmi",
        "density",
        "histology",
        "receptors",
        "field_t",
        "cellularity_percent",
        "fibrosis_percent",
        "dense_inflamed",
        "motion",
        "rcb",
        "patient_pcr",
        "visits",
        "era",
        "gap_weeks",
    }
    rows = table_rows(path, fields)
    keyed = {(r["site"], r["patient"], r["lesion"]): Pathology.parse(r) for r in rows}
    if len(keyed) != len(rows) or set(keyed) != set(scores.keys):
        raise ValueError("Pathology linkage must be one-to-one on the case set")
    return [keyed[key] for key in scores.keys]


def stratified(data: Endpoint, descriptors: list[Pathology], repeats: int, seed: int) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, descriptor in enumerate(descriptors):
        for label in descriptor.subgroups():
            groups[label].append(index)
        groups["failure_" + descriptor.failure_stratum()].append(index)
    output = {}
    for name, indices in groups.items():
        subset = data.select(indices)
        item: dict[str, Any] = {
            "n": len(indices),
            "positive": subset.positives,
            "operating_point": subset.calls(0.62).rates(),
        }
        if 0 < subset.positives < len(indices):
            identifiers = [repr((descriptors[i].site, descriptors[i].patient)) for i in indices]
            item["auroc"] = asdict(contrast(PatientDraws(identifiers, repeats, seed), [subset], [1]))
        else:
            item["auroc"] = None
        output[name] = item
    return output


def pathology_transfer(
    data: Endpoint, descriptors: list[Pathology], cuts: tuple[float, float, float]
) -> dict[str, Any]:
    if not 0 < cuts[0] < cuts[1] < cuts[2] < 1:
        raise ValueError("Supply three increasing ordinal cutpoints fixed on development data")
    grade = np.digitize(1 - data.p, cuts)
    truth = np.array([d.rcb for d in descriptors])
    fibrosis = np.array([d.fibrosis for d in descriptors])
    if len(set(fibrosis)) < 2 or len(set(data.p)) < 2:
        raise ValueError("Fibrosis-fraction correlation is undefined")
    patient_labels: dict[tuple[str, str], int] = {}
    patient_probability: dict[tuple[str, str], float] = {}
    for descriptor, probability in zip(descriptors, data.p, strict=True):
        key = descriptor.site, descriptor.patient
        if patient_labels.setdefault(key, descriptor.pcr) != descriptor.pcr:
            raise ValueError("Patient pCR label differs between synchronous lesions")
        patient_probability[key] = min(probability, patient_probability.get(key, 1.0))
    endpoint = Endpoint.paired(
        list(patient_labels.values()), [patient_probability[key] for key in patient_labels]
    )
    return {
        "fibrosis_spearman": float(spearmanr(fibrosis, data.p).statistic),
        "rcb_quadratic_kappa": quadratic_kappa(truth, grade, 4),
        "rcb_adjacent_accuracy": float(np.mean(np.abs(grade - truth) <= 1)),
        "patient_count": len(endpoint.y),
        "patient_auroc": endpoint.discriminate(),
        "patient_operating_point": endpoint.calls(0.62).rates(),
    }


def adjudication(path: Path) -> dict[str, Any]:
    columns = {
        "site",
        "patient",
        "lesion",
        "fibrosis_a",
        "fibrosis_b",
        "rcb_a",
        "rcb_b",
        "fraction_a",
        "fraction_b",
        "adjudicated",
    }
    rows = table_rows(path, columns)
    keys = [(r["site"], r["patient"], r["lesion"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate paired pathology read")
    binary_a = [int(indicator(r["fibrosis_a"])) for r in rows]
    binary_b = [int(indicator(r["fibrosis_b"])) for r in rows]
    grade_a = [int(r["rcb_a"]) for r in rows]
    grade_b = [int(r["rcb_b"]) for r in rows]
    ratings = [[number(r[k], k) for k in ("fraction_a", "fraction_b")] for r in rows]
    if np.any(np.asarray(ratings) < 0) or np.any(np.asarray(ratings) > 1):
        raise ValueError("Expected unit fibrosis fractions")
    return {
        "paired_lesions": len(rows),
        "adjudicated": sum(indicator(r["adjudicated"]) for r in rows),
        "binary_kappa": quadratic_kappa(binary_a, binary_b, 2),
        "rcb_kappa": quadratic_kappa(grade_a, grade_b, 4),
        "fraction_icc_consistency": mixed_icc(ratings),
    }


def reader_study(path: Path, repeats: int, seed: int) -> dict[str, Any]:
    required = {
        "site",
        "patient",
        "lesion",
        "reader",
        "fibrosis_only",
        "alone",
        "assisted",
        "model",
        "alone_s",
        "assisted_s",
    }
    rows = table_rows(path, required)
    by_reader: dict[str, dict[tuple[str, str, str], dict[str, str]]] = defaultdict(dict)
    for row in rows:
        key = (row["site"], row["patient"], row["lesion"])
        readings = by_reader[row["reader"]]
        if key in readings:
            raise ValueError("Repeated reader-lesion pair")
        readings[key] = row
    keys = sorted(next(iter(by_reader.values())))
    if any(set(readings) != set(keys) for readings in by_reader.values()):
        raise ValueError("Reader panel is incomplete")
    by_condition: dict[str, list[Endpoint]] = defaultdict(list)
    time: dict[str, list[float]] = defaultdict(list)
    for readings in by_reader.values():
        truth = [int(indicator(readings[key]["fibrosis_only"])) for key in keys]
        for condition in ("alone", "assisted", "model"):
            by_condition[condition].append(
                Endpoint.paired(truth, [number(readings[k][condition], condition) for k in keys])
            )
            if condition != "model":
                time[condition].extend(number(readings[k][condition + "_s"], "seconds") for k in keys)
    if any(
        not np.array_equal(e.y, by_condition["model"][0].y)
        or not np.array_equal(e.p, by_condition["model"][0].p)
        for e in by_condition["model"]
    ):
        raise ValueError("Reference labels and model scores must agree across readers")
    counts = len(by_reader)
    draws = PatientDraws([repr(k[:2]) for k in keys], repeats, seed)
    summary = {}
    for name, endpoints in by_condition.items():
        data = [endpoints[0]] if name == "model" else endpoints
        resampled = contrast(draws, data, [1 / len(data)] * len(data))
        rates = [e.calls(0.62).rates() for e in data]
        summary[name] = {
            "auroc": asdict(resampled),
            "sensitivity": float(np.mean([r["sensitivity"] for r in rates])),
            "specificity": float(np.mean([r["specificity"] for r in rates])),
            "median_seconds": float(np.median(time[name])) if name in time else None,
        }
    arms = by_condition["assisted"] + by_condition["alone"]
    diff = contrast(draws, arms, [1 / counts] * counts + [-1 / counts] * counts)
    combined = contrast(
        draws, by_condition["assisted"] + [by_condition["model"][0]], [1 / counts] * counts + [-1.0]
    )
    agreements: dict[str, float | None] = {}
    for condition in ("assisted", "alone"):
        calls = [reader.p >= 0.62 for reader in by_condition[condition]]
        kappas = []
        for j, right in enumerate(calls):
            for left in calls[:j]:
                if np.unique(np.r_[left, right]).size > 1:
                    kappas.append(quadratic_kappa(left, right, 2))
        agreements[condition] = float(np.mean(kappas)) if kappas else None
    return {
        "assisted_minus_model": asdict(combined),
        "mean_pairwise_reader_kappa": agreements,
        "conditions": summary,
        "readers": counts,
        "lesions": len(keys),
        "assistance_effect": asdict(diff),
    }
