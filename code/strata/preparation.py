from __future__ import annotations

import csv
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .clinical import table_rows
from .pixels import PhaseSeries
from .records import ACQUISITION, CLINICAL, COLUMNS, assemble, number


def relative_file(root: Path, name: str) -> Path:
    candidate = Path(name)
    if not name or candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("Source references must be relative to the manifest")
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Image reference is outside the input directory")
    return resolved


def emit_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_visits(manifest: Path, destination: Path) -> dict[str, Any]:
    fields = {*CLINICAL, *ACQUISITION, "scan", "week"}
    metadata = table_rows(manifest, fields)
    return prepare_rows(metadata, manifest.parent, destination, None)


def prepare_rows(
    metadata: list[dict[str, str]], scan_root: Path, destination: Path, external: str | None
) -> dict[str, Any]:
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    partitions: dict[tuple[str, str], str] = {}
    for row in metadata:
        site = row["site"]
        if external is not None and (site != external or row["split"] != "test"):
            raise ValueError("Public archive visits belong to their external test cohort")
        if external is None and (len(site) != 1 or site not in "ABCDEF"):
            raise ValueError("Expected anonymous index site A through F")
        if row["split"] not in ("train", "test", "development"):
            raise ValueError("Expected supplied patient-level partition")
        key = (site, row["patient"])
        if partitions.setdefault(key, row["split"]) != row["split"]:
            raise ValueError("Patient assigned to conflicting splits")
        groups[site, row["patient"], row["lesion"]].append(row)
    output: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    exclusions: Counter[str] = Counter()
    for (site, _, _), visits in sorted(groups.items()):
        visits.sort(key=lambda r: int(r["visit"]))
        tokens = []
        previous = None
        for row in visits:
            week = number(row["week"], "week")
            elapsed = 0.0 if previous is None else week - previous
            previous = week
            study = PhaseSeries.read(relative_file(scan_root, row["scan"]))
            values = study.tokens(elapsed)
            fields_only = {name: row[name] for name in CLINICAL + ACQUISITION}
            fields_only.update(
                {k: format(v, ".12g") if np.isfinite(v) else "" for k, v in values.items()}
            )
            tokens.append(fields_only)
        lesion = assemble(tokens)
        if not lesion.complete:
            exclusions["incomplete_adc_lesions"] += 1
        output[site, lesion.split].extend(tokens)
    for site, split in output:
        if (destination / f"{site}.{split}.csv").exists():
            raise FileExistsError("Partition already present")
    for (site, split), rows in output.items():
        emit_csv(destination / f"{site}.{split}.csv", COLUMNS, rows)
    return {
        "lesions": len(groups),
        "patients": len(partitions),
        "visits": len(metadata),
        "analysis_exclusions": dict(exclusions),
        "partitions": len(output),
    }


def check_accrual(root: Path, sites: str) -> dict[str, Any]:
    from .records import read_site

    result = {}
    for site in sites:
        memberships: dict[str, str] = {}
        lesion_keys = set()
        by_split = {}
        for split in ("train", "development", "test"):
            path = root / f"{site}.{split}.csv"
            if not path.is_file():
                continue
            rows = read_site(path, site)
            for lesion in rows:
                if lesion.split != split or memberships.setdefault(lesion.patient, split) != split:
                    raise ValueError("Source split does not isolate patients")
                key = lesion.patient, lesion.lesion
                if key in lesion_keys:
                    raise ValueError("Lesion overlap in cohort")
                lesion_keys.add(key)
            m = len(rows)
            by_split[split] = {
                "lesions": m,
                "patients": len({x.patient for x in rows}),
                "three_visits": sum(len(x.visits) == 3 for x in rows),
                "fibrosis_only": sum(x.outcome for x in rows),
                "complete": sum(x.complete for x in rows),
            }
        if "train" not in by_split:
            raise ValueError("Missing training partition")
        result[site] = by_split
    return result
