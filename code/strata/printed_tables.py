from __future__ import annotations

import re
from typing import Any

from .settings import Schedule


def training_settings(table: str, schedule: Schedule) -> dict[str, Any]:
    labels = {
        "state dimension": "state",
        "hidden width": "width",
        "blocks": "blocks",
        "kinetic tokens per visit": None,
        "learning rate": "rate",
        "batch size (lesions)": "batch",
        "epochs per site step": "epochs",
        "consolidation strength": "strength",
        "protection floor": "floor",
        "state count": "capacity",
        "dropout": "dropout",
        "weight decay": "decay",
    }
    from .records import TOKENS

    rows = []
    for label, field in labels.items():
        expression = "^" + re.escape(label) + r"\s+([\d.eE+-]+)\s+"
        match = re.search(expression, table, re.MULTILINE)
        if match is None:
            raise ValueError(f"Training row missing from the printed grid: {label}")
        selected = float(match.group(1))
        configured = len(TOKENS) if field is None else getattr(schedule, field)
        rows.append(
            {
                "setting": label,
                "reported": selected,
                "configured": configured,
                "matches_setting": selected == configured,
            }
        )
    matched = all(row["matches_setting"] for row in rows)
    return {"all_match": matched, "selected_settings": rows}


def site_totals(table: str) -> dict[str, Any]:
    pattern = r"^Site ([A-F])\s+([\d,]+)\s+([\d,]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+"
    sites = re.findall(pattern, table, re.MULTILINE)
    if len(sites) != 6 or len({s[0] for s in sites}) != 6:
        raise ValueError("Cannot identify the complete site sequence")
    total = re.search(r"^Total\s+([\d,]+)\s+([\d,]+)\s+[\d.]+\s+([\d,]+)\s+(\d+)", table, re.MULTILINE)
    if total is None:
        raise ValueError("Missing index-cohort total")
    rows = []
    for name, entries, raw in zip(
        ("patients", "lesions", "rcb_0", "rcb_iii"), (1, 2, 4, 5), total.groups(), strict=True
    ):
        observed = sum(int(row[entries].replace(",", "")) for row in sites)
        printed = int(raw.replace(",", ""))
        rows.append(
            {
                "quantity": name,
                "summed_sites": observed,
                "printed": printed,
                "matches_total": observed == printed,
            }
        )
    return {
        "all_match": all(row["matches_total"] for row in rows),
        "columns": rows,
    }


def threshold_arithmetic(table: str) -> dict[str, Any]:
    prevalence = re.search(r"observed prevalence of ([\d.]+) per cent", table)
    if prevalence is None:
        raise ValueError("Missing operating-point prevalence")
    p = float(prevalence.group(1)) / 100
    pattern = r"^([\d.]+)(?: \(deployed\))?\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$"
    rows = []
    for texts in re.findall(pattern, table, re.MULTILINE):
        threshold, sensitivity, specificity, ppv, npv = map(float, texts)
        tp = p * sensitivity
        tn = (1 - p) * specificity
        fp = (1 - p) * (1 - specificity)
        fn = p * (1 - sensitivity)
        expected_ppv = tp / (tp + fp)
        expected_npv = tn / (tn + fn)
        difference = max(abs(expected_ppv - ppv), abs(expected_npv - npv))
        rows.append(
            {
                "threshold": threshold,
                "implied_ppv": expected_ppv,
                "implied_npv": expected_npv,
                "printed_ppv": ppv,
                "printed_npv": npv,
                "within_rounding_allowance": difference < 0.002,
            }
        )
    if len(rows) != 6:
        raise ValueError("Missing operating points")
    return {
        "all_within_rounding_allowance": all(row["within_rounding_allowance"] for row in rows),
        "prevalence": p,
        "rounding_allowance": 0.002,
        "rows": rows,
    }


def confinement(table: str, model_parameters: int) -> dict[str, Any]:
    match = re.search(r"^Parameters, millions\s+([\d.]+)", table, re.MULTILINE)
    if match is None:
        raise ValueError("Parameter count is absent from compute table")
    reported = float(match.group(1))
    if model_parameters <= 0:
        raise ValueError("Expected a measured parameter count")
    precision = len(match.group(1).partition(".")[2])
    rounding = 0.5 * 10 ** (-precision)
    close = abs(model_parameters / 1e6 - reported) < rounding
    return {
        "within_rounding_allowance": close,
        "reported_millions": reported,
        "measured_parameters": model_parameters,
        "reported_dense_diagonal_fp32_bytes": int(reported * 1e6 * 4),
        "measured_dense_diagonal_fp32_bytes": model_parameters * 4,
    }
