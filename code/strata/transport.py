from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .accrual import Partition, SequenceRun
from .assessment import held_out
from .consolidation import site_center
from .endpoints import Endpoint
from .records import AcquisitionBasis, Scale, analysis_set, read_site
from .resampling import PatientDraws, contrast


def reference_scale(root: Path, site: str) -> tuple[Scale, AcquisitionBasis]:
    rows = read_site(root / f"{site}.train.csv", site)
    if any(c.split != "train" for c in rows):
        raise ValueError("Reference transform requires a training-only table")
    return Scale.fit(rows), AcquisitionBasis.fit(rows)


def evaluate_transport(
    run: SequenceRun,
    path: Path,
    site: str,
    scale: Scale,
    basis: AcquisitionBasis,
    repeats: int,
    seed: int,
    three_only: bool,
) -> dict[str, Any]:
    records = read_site(path, site)
    if any(row.split != "test" for row in records):
        raise ValueError("Transfer cohort must contain held-out cases only")
    public_cohort = site in ("P1", "P2", "P3")
    three_only = three_only or public_cohort
    cohort = analysis_set(records, "test", three_only)
    if public_cohort and len({row.outcome for row in cohort}) < 2:
        return {
            "auroc": None,
            "eligible": len(records),
            "complete_cases": len(cohort),
            "positive": sum(row.outcome for row in cohort),
            "three_only": three_only,
        }
    part = Partition(cohort, scale, basis, run.model.cfg.batch, run.device)
    if not cohort:
        raise ValueError("No complete external cases")
    occupied = run.model.memory.counts > 0
    if not occupied.any():
        raise ValueError("At least one state must be established before external validation")
    run.model.eval()
    center, _ = site_center(run.model, part.stream())
    with torch.no_grad():
        scores = run.model.memory.affinity(center).masked_fill(~occupied, -1)
        slot = int(scores.argmax())
    measured = held_out(run.model, part, slot)
    data = measured.endpoint
    draws = PatientDraws(measured.patients, repeats, seed)
    return {
        "eligible": len(records),
        "complete_cases": len(cohort),
        "positive": data.positives,
        "state": slot,
        "three_only": three_only,
        "auroc": asdict(contrast(draws, [data], [1.0])),
        "auprc": data.precision_recall(),
        "ece": data.calibration_error(),
        "point": data.calls(0.62).rates(),
    }


def out_of_site(
    root: Path,
    boundary: Path,
    target_file: Path,
    target_site: str,
    source_site: str,
    device: torch.device,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    run = SequenceRun.load(boundary, device)
    trained = run.model.cfg.sites[: run.finished]
    if target_site in trained or source_site not in trained:
        raise ValueError("Source must be trained and target must be an unseen site")
    scale, encoding = reference_scale(root, source_site)
    if target_site in ("P1", "P2", "P3"):
        return {
            "source_reference": source_site,
            "unseen_cohort": target_site,
            "three_visits": evaluate_transport(
                run, target_file, target_site, scale, encoding, repeats, seed, True
            ),
        }
    return {
        "source_reference": source_site,
        "unseen_cohort": target_site,
        "two_or_three": evaluate_transport(
            run, target_file, target_site, scale, encoding, repeats, seed, False
        ),
        "three_visits": evaluate_transport(
            run, target_file, target_site, scale, encoding, repeats, seed, True
        ),
    }


def compare_perturbations(path: Path, repeats: int, seed: int) -> dict[str, Any]:
    from .clinical import indicator, table_rows
    from .records import number

    rows = table_rows(
        path, {"site", "patient", "lesion", "fibrosis_only", "perturbation", "baseline", "perturbed"}
    )
    conditions: dict[str, list[dict[str, str]]] = defaultdict(list)
    reference: dict[tuple[str, str, str], tuple[bool, float]] = {}
    used = set()
    for row in rows:
        case = (row["site"], row["patient"], row["lesion"])
        label = row["perturbation"]
        key = case, label
        if key in used or not label:
            raise ValueError("Duplicate or unnamed perturbation")
        used.add(key)
        base = (indicator(row["fibrosis_only"]), number(row["baseline"], "baseline"))
        if reference.setdefault(case, base) != base:
            raise ValueError("Perturbations must share pathology and unperturbed score")
        conditions[label].append(row)
    result = {}
    for label, subset in conditions.items():
        truth = [int(indicator(r["fibrosis_only"])) for r in subset]
        reference_score = Endpoint.paired(truth, [number(r["baseline"], "baseline") for r in subset])
        altered = Endpoint.paired(truth, [number(r["perturbed"], "perturbed") for r in subset])
        draws = PatientDraws([repr((r["site"], r["patient"])) for r in subset], repeats, seed)
        change = contrast(draws, [altered, reference_score], [100.0, -100.0])
        result[label] = {
            "lesions": len(subset),
            "baseline": reference_score.discriminate(),
            "perturbed": altered.discriminate(),
            "difference_pp": asdict(change),
        }
    return result
