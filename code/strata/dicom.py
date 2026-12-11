from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .alignment import Grid, affine4
from .clinical import table_rows
from .pixels import binary_mask
from .preparation import relative_file
from .records import FloatArray, number


@dataclass(frozen=True)
class Plane:
    path: Path
    series: str
    study: str
    frame: str
    rows: int
    columns: int
    position: FloatArray
    along_row: FloatArray
    along_column: FloatArray
    spacing: FloatArray
    slope: float
    intercept: float

    @classmethod
    def inspect(cls, path: Path) -> Plane:
        from pydicom import dcmread

        tags = [
            "Modality",
            "StudyInstanceUID",
            "SeriesInstanceUID",
            "FrameOfReferenceUID",
            "Rows",
            "Columns",
            "ImagePositionPatient",
            "ImageOrientationPatient",
            "PixelSpacing",
            "RescaleSlope",
            "RescaleIntercept",
            "NumberOfFrames",
            "SamplesPerPixel",
            "PhotometricInterpretation",
        ]
        data = dcmread(path, stop_before_pixels=True, specific_tags=tags)
        if data.get("Modality") != "MR" or int(data.get("NumberOfFrames", 1)) != 1:
            raise ValueError("Expected single-frame MR slices")
        if (
            int(data.get("SamplesPerPixel", 1)) != 1
            or data.get("PhotometricInterpretation") != "MONOCHROME2"
        ):
            raise ValueError("Expected grayscale MR signal")
        position = np.asarray(data.get("ImagePositionPatient"), dtype=float)
        directions = np.asarray(data.get("ImageOrientationPatient"), dtype=float)
        spacing = np.asarray(data.get("PixelSpacing"), dtype=float)
        if position.shape != (3,) or directions.shape != (6,) or spacing.shape != (2,):
            raise ValueError("Incomplete physical MR geometry")
        if not np.isfinite(np.r_[position, directions, spacing]).all() or min(spacing) <= 0:
            raise ValueError("Invalid physical MR geometry")
        along_column, along_row = directions[:3], directions[3:]
        orientation = np.stack([along_row, along_column])
        if not np.allclose(orientation @ orientation.T, np.eye(2), atol=2e-4):
            raise ValueError("Slice axes must be orthonormal")
        series, frame = str(data.get("SeriesInstanceUID", "")), str(data.get("FrameOfReferenceUID", ""))
        if not series or not frame:
            raise ValueError("MR series and frame identity are required for assembly")
        rows, columns = int(data.Rows), int(data.Columns)
        slope = float(data.get("RescaleSlope", 1))
        intercept = float(data.get("RescaleIntercept", 0))
        if min(rows, columns) < 2 or not np.isfinite([slope, intercept]).all() or slope <= 0:
            raise ValueError("Invalid image size or rescale parameters")
        return cls(
            path,
            series,
            str(data.get("StudyInstanceUID", "")),
            frame,
            rows,
            columns,
            position,
            along_row,
            along_column,
            spacing,
            slope,
            intercept,
        )

    def signal(self) -> FloatArray:
        from pydicom.pixels import pixel_array

        image = pixel_array(self.path)
        if image.shape != (self.rows, self.columns):
            raise ValueError("Decoded signal dimensions differ from geometry")
        return np.asarray(image * self.slope + self.intercept, dtype=np.float64)


@dataclass(frozen=True)
class SliceStack:
    ordered: tuple[Plane, ...]
    affine: FloatArray

    @classmethod
    def collect(cls, paths: list[Path]) -> SliceStack:
        if len(paths) < 2:
            raise ValueError("A three-dimensional acquisition needs multiple slices")
        planes = [Plane.inspect(path) for path in paths]
        first = planes[0]
        for plane in planes[1:]:
            if (plane.study, plane.series, plane.frame) != (first.study, first.series, first.frame):
                raise ValueError("Mixed frame or series in a phase")
            if (plane.rows, plane.columns) != (first.rows, first.columns):
                raise ValueError("Changing matrix size within a phase")
            if not np.allclose(plane.spacing, first.spacing, atol=1e-5):
                raise ValueError("Changing in-plane resolution within a phase")
            if not np.allclose(plane.along_row, first.along_row, atol=2e-4) or not np.allclose(
                plane.along_column, first.along_column, atol=2e-4
            ):
                raise ValueError("Changing orientation within a phase")
        normal = np.cross(first.along_column, first.along_row)
        planes.sort(key=lambda plane: float(plane.position @ normal))
        positions = np.stack([plane.position for plane in planes])
        advances = np.diff(positions, axis=0)
        step = np.median(advances, axis=0)
        if float(step @ normal) < 1e-4 or np.any(advances @ normal < 1e-4):
            raise ValueError("Overlapping slices or mixed phases")
        if not np.allclose(advances, step, atol=0.02, rtol=0.005):
            raise ValueError("Irregularly spaced or missing interior slices")
        if np.linalg.norm(step - (step @ normal) * normal) > 0.02:
            raise ValueError("Oblique shear requires resampling to an orthogonal grid")
        affine = np.eye(4)
        affine[:3, 0] = step
        affine[:3, 1] = first.along_row * first.spacing[0]
        affine[:3, 2] = first.along_column * first.spacing[1]
        affine[:3, 3] = planes[0].position
        return cls(tuple(planes), affine)

    def volume(self) -> Grid:
        signal = np.stack([p.signal() for p in self.ordered])
        return Grid.volume(signal, self.affine)


def registered(region: Path, grid: Grid, name: str) -> np.ndarray:
    with np.load(region, allow_pickle=False) as source:
        affine = affine4(source["affine"])
        if not np.allclose(affine, grid.affine, rtol=0, atol=0.02):
            raise ValueError("Lesion, diffusion and breast masks require DCE physical coordinates")
        value = source[name]
    if name == "adc":
        if value.shape != grid.signal.shape or not np.isfinite(value).all():
            raise ValueError("Invalid registered ADC map")
        return np.asarray(value, dtype=float)
    return binary_mask(value, grid.signal.shape)


def assemble_phases(
    manifest: Path, regions: Path, output: Path, diffusion: Path | None
) -> dict[str, Any]:
    rows = table_rows(manifest, {"file", "minutes"})
    groups: dict[float, list[Path]] = {}
    files = set()
    for row in rows:
        elapsed = number(row["minutes"], "minutes")
        source = relative_file(manifest.parent, row["file"])
        if source in files:
            raise ValueError("DICOM slice repeated across the input manifest")
        files.add(source)
        groups.setdefault(elapsed, []).append(source)
    return assemble_groups(groups, regions, output, diffusion)


def assemble_groups(
    groups: dict[float, list[Path]],
    regions: Path,
    output: Path,
    diffusion: Path | None,
    native_adc: tuple[list[Path], Path | None] | None = None,
) -> dict[str, Any]:
    phases = sorted(t for t in groups if t <= 8)
    if len(phases) < 4 or phases[0] != 0 or phases[-1] < 3:
        raise ValueError("Phase times must match the pre- and post-contrast acquisition protocol")
    stacks = [SliceStack.collect(groups[t]) for t in phases]
    reference = stacks[0].volume()
    volumes = [reference.signal]
    frame = stacks[0].ordered[0].frame
    for stack in stacks[1:]:
        if stack.ordered[0].study != stacks[0].ordered[0].study:
            raise ValueError("DCE phases belong to different studies")
        if stack.ordered[0].frame != frame or not np.allclose(
            stack.affine, reference.affine, atol=0.02, rtol=0
        ):
            raise ValueError("Spatial mismatch between DCE phases")
        image = stack.volume().signal
        if image.shape != reference.signal.shape:
            raise ValueError("Phase coverage differs from baseline")
        volumes.append(image)
    bundle = {
        name: registered(regions, reference, name) for name in ("lesion", "ipsilateral", "contralateral")
    }
    if (bundle["lesion"] & ~bundle["ipsilateral"]).any() or (
        bundle["ipsilateral"] & bundle["contralateral"]
    ).any():
        raise ValueError("Anatomical regions overlap or exclude the tracked lesion")
    if diffusion is not None:
        bundle["adc"] = registered(diffusion, reference, "adc")
        with np.load(diffusion, allow_pickle=False) as supplied:
            if "source_adc_uid" in supplied:
                bundle["source_adc_uid"] = np.asarray(str(supplied["source_adc_uid"].item()))
    if native_adc is not None:
        from .diffusion import registered_adc

        if diffusion is not None:
            raise ValueError("Select one source for the diffusion measurement")
        signal, uid = registered_adc(
            native_adc[0], reference, stacks[0].ordered[0], bundle["lesion"], native_adc[1]
        )
        bundle["adc"] = signal
        bundle["source_adc_uid"] = np.asarray(uid)
    bundle.update(
        {
            "dynamic": np.stack(volumes),
            "spacing_mm": np.linalg.norm(reference.affine[:3, :3], axis=0),
            "minutes": np.asarray(phases),
            "source_study_uid": np.asarray(stacks[0].ordered[0].study),
            "source_series_uids": np.asarray(sorted({stack.ordered[0].series for stack in stacks})),
            "affine": reference.affine,
        }
    )
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, allow_pickle=False, **bundle)
        os.link(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    return {
        "phases": len(volumes),
        "slices_per_phase": reference.signal.shape[0],
        "matrix": list(reference.signal.shape[1:]),
        "adc_available": "adc" in bundle,
    }
