from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError

from .clinical import table_rows
from .dicom import assemble_groups
from .records import number


def local_headers(root: Path, fields: list[str]) -> Iterator[tuple[Path, Dataset]]:
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            header = dcmread(path, stop_before_pixels=True, specific_tags=fields)
        except InvalidDicomError:
            continue
        yield path, header


def source_phases(root: Path, reviewed: Path) -> dict[float, list[Path]]:
    rows = table_rows(reviewed, {"series_uid", "selector", "value", "minutes"})
    modes: dict[str, str] = {}
    labels = {}
    tags = {
        "whole_series": "",
        "temporal_position": "TemporalPositionIdentifier",
        "acquisition": "AcquisitionNumber",
        "chronological": "",
    }
    for row in rows:
        uid = row["series_uid"]
        mode = row["selector"]
        if not uid or mode not in tags or modes.setdefault(uid, mode) != mode:
            raise ValueError("Each selected series requires a single phase selection convention")
        value = row["value"].strip()
        if (mode == "whole_series") != (value == ""):
            raise ValueError("Provide a phase value only for an intra-series selection")
        if mode == "chronological" and (not value.isdigit() or int(value) < 1):
            raise ValueError("Chronological phase ranks start at one")
        key = uid, value
        if key in labels:
            raise ValueError("Duplicate reviewed source phase")
        labels[key] = number(row["minutes"], "minutes")
    groups: dict[float, list[Path]] = defaultdict(list)
    sequences: dict[str, dict[tuple[float, ...], list[tuple[datetime, Path]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    encountered = set()
    instances = set()
    requested = [
        "SeriesInstanceUID",
        "SOPInstanceUID",
        "TemporalPositionIdentifier",
        "AcquisitionNumber",
        "AcquisitionDate",
        "AcquisitionTime",
        "ImagePositionPatient",
    ]
    for path, header in local_headers(root, requested):
        uid = str(header.get("SeriesInstanceUID", ""))
        if uid not in modes:
            continue
        instance = str(header.get("SOPInstanceUID", ""))
        if not instance or instance in instances:
            raise ValueError("Missing or duplicated DICOM instance in selected series")
        instances.add(instance)
        mode = modes[uid]
        if mode == "chronological":
            day = str(header.get("AcquisitionDate", ""))
            clock = str(header.get("AcquisitionTime", ""))
            position = np.asarray(header.get("ImagePositionPatient"), dtype=float)
            if (
                len(day) != 8
                or not day.isdigit()
                or len(clock.partition(".")[0]) != 6
                or not clock.partition(".")[0].isdigit()
            ):
                raise ValueError("Chronological grouping requires explicit acquisition date and time")
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("Chronological grouping requires repeated physical slice positions")
            stamp = datetime.strptime(day + clock, "%Y%m%d%H%M%S.%f" if "." in clock else "%Y%m%d%H%M%S")
            sequences[uid][tuple(position.round(3))].append((stamp, path))
            continue
        field = tags[mode]
        if field and header.get(field) is None:
            raise ValueError("Selected DICOM phase tag is absent")
        value = str(header.get(field)) if field else ""
        if (uid, value) in labels:
            encountered.add((uid, value))
            groups[labels[uid, value]].append(path)
    for uid, positions in sequences.items():
        if len({len(v) for v in positions.values()}) != 1:
            raise ValueError("A missing slice prevents chronological phase assignment")
        for sequence in positions.values():
            if len({clock for clock, _ in sequence}) != len(sequence):
                raise ValueError("Indistinguishable acquisition times within one slice position")
            for i, (_, path) in enumerate(sorted(sequence), 1):
                key = uid, str(i)
                if key in labels:
                    encountered.add(key)
                    groups[labels[key]].append(path)
    if set(labels) != encountered:
        raise ValueError("Reviewed phase plan refers to missing source phases")
    return groups


def read_acquisition(
    root: Path,
    reviewed: Path,
    regions: Path,
    output: Path,
    diffusion: Path | None,
    adc_series: str | None = None,
    transform: Path | None = None,
) -> dict[str, Any]:
    if transform is not None and adc_series is None:
        raise ValueError("A DCE-to-ADC transform applies only to native ADC series")
    native = None
    if adc_series is not None:
        selected = [
            p
            for p, h in local_headers(root, ["SeriesInstanceUID"])
            if h.get("SeriesInstanceUID") == adc_series
        ]
        native = selected, transform
    return assemble_groups(source_phases(root, reviewed), regions, output, diffusion, native)
