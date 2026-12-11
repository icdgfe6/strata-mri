from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Manuscript:
    pages: tuple[str, ...]

    @classmethod
    def read(cls, path: Path) -> Manuscript:
        result = subprocess.run(
            ["pdftotext", "-layout", str(path), "-"], check=True, capture_output=True
        )
        pages = tuple(page for page in result.stdout.decode("utf-8").split("\f") if page.strip())
        if not pages:
            raise ValueError("Document has no text layer")
        return cls(pages)

    def table(self, n: int) -> str:
        pattern = re.compile(rf"^Table {n} [A-Z]", re.MULTILINE)
        for page in self.pages:
            match = pattern.search(page)
            if match:
                text = page[match.start() :]
                following = re.search(r"\nTable \d+ [A-Z]", text[1:])
                return text[: following.start() + 1] if following else text
        raise ValueError(f"Missing table {n}")

    def pages_for_tables(self) -> dict[str, int]:
        result = {}
        for i, page in enumerate(self.pages, 1):
            for match in re.finditer(r"^Table (\d+) [A-Z]", page, re.MULTILINE):
                result[match.group(1)] = i
        return result


def calibration_arithmetic(doc: Manuscript) -> dict[str, Any]:
    section = doc.table(23)
    pattern = r"^\s*(\d\.\d+)[–-](\d\.\d+)\s+(\d+)\s+(\d\.\d+)\s+(\d\.\d+)\s*$"
    bins = re.findall(pattern, section, re.MULTILINE)
    if len(bins) != 6:
        raise ValueError("Could not identify six supplied calibration rows")
    weights = np.array([int(row[2]) for row in bins])
    scores = np.array([float(row[3]) for row in bins])
    observed = np.array([float(row[4]) for row in bins])
    error = np.abs(observed - scores)
    quoted = re.search(r"Expected calibration error over these bins is (\d\.\d+)", section)
    if quoted is None:
        raise ValueError("Reported error missing from calibration caption")
    figure = float(quoted.group(1))
    calculated = float(np.average(error, weights=weights))
    tolerance = 0.0015
    return {
        "within_rounding_allowance": abs(calculated - figure) <= tolerance,
        "weighted_absolute_bin_error": calculated,
        "max_bin_error": float(error.max()),
        "reported_ece": figure,
        "rounding_allowance": tolerance,
        "total_lesions": int(weights.sum()),
    }


def factorial_arithmetic(doc: Manuscript) -> dict[str, Any]:
    section = doc.table(5)
    names = (
        "Full model",
        "Without the trajectory state \\(pre-operative visit only\\)",
        "Without write protection",
        "Without the trajectory state and without write protection",
    )
    numbers = []
    for pattern in names:
        found = re.search("^" + pattern + r"\s+(0\.\d+)", section, re.MULTILINE)
        if found is None:
            raise ValueError("Missing factorial cell")
        numbers.append(float(found.group(1)))
    full, no_state, no_guard, neither = numbers
    signed = 100 * (full - no_state - no_guard + neither)
    found = re.search(r"Super-additive interaction\s+([\d.]+) pp", section)
    if found is None:
        raise ValueError("Missing interaction summary")
    reported = float(found.group(1))
    return {
        "within_rounding_allowance": abs(signed - reported) < 0.21,
        "reported_pp": reported,
        "signed_difference_of_differences_pp": signed,
        "cell_aurocs": numbers,
    }


def decision_arithmetic(doc: Manuscript) -> dict[str, Any]:
    section = doc.table(8)
    prevalence = re.search(r"Prevalence of the positive class .*? is ([\d.]+) per cent", section)
    if prevalence is None:
        raise ValueError("Missing stated prevalence")
    fraction = float(prevalence.group(1)) / 100
    rows = re.findall(r"^(0\.\d+)\s+[+-][\d.]+\s+[+-][\d.]+\s+([+-][\d.]+)\s*$", section, re.MULTILINE)
    if not rows:
        raise ValueError("Missing decision-curve coordinates")
    comparisons = []
    for raw_pt, raw_all in rows:
        pt = float(raw_pt)
        predicted = fraction - (1 - fraction) * pt / (1 - pt)
        observed = float(raw_all)
        comparisons.append(
            {
                "threshold": pt,
                "calculated": predicted,
                "printed": observed,
                "absolute_gap": abs(predicted - observed),
            }
        )
    worst = max(row["absolute_gap"] for row in comparisons)
    return {
        "within_rounding_allowance": worst < 0.002,
        "max_difference": worst,
        "treat_all": comparisons,
    }


def document_report(path: Path, configuration: Path) -> dict[str, Any]:
    from .printed_tables import confinement, site_totals, threshold_arithmetic, training_settings
    from .settings import Schedule
    from .trajectory import Trajectory

    cfg = Schedule.read(configuration, [])
    parameters = sum(p.numel() for p in Trajectory(cfg).parameters())
    doc = Manuscript.read(path)
    return {
        "pdf_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "pages": len(doc.pages),
        "table_pages": doc.pages_for_tables(),
        "printed_table_arithmetic": {
            "selected_hyperparameters": training_settings(doc.table(11), cfg),
            "site_totals": site_totals(doc.table(12)),
            "threshold_predictive_values": threshold_arithmetic(doc.table(22)),
            "parameter_count": confinement(doc.table(15), parameters),
            "six_bin_error": calibration_arithmetic(doc),
            "factorial_sign": factorial_arithmetic(doc),
            "decision_curve": decision_arithmetic(doc),
        },
    }
