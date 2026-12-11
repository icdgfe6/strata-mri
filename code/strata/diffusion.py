from __future__ import annotations

from pathlib import Path

import numpy as np
from pydicom import dcmread

from .alignment import Grid, Rigid
from .dicom import Plane, SliceStack
from .pixels import Mask
from .records import FloatArray


def adc_factor(path: Path) -> float:
    tags = ["RescaleType", "ImageType", "SeriesDescription", "RealWorldValueMappingSequence"]
    header = dcmread(path, specific_tags=tags, stop_before_pixels=True)
    image_type = [str(s).upper() for s in header.get("ImageType", [])]
    description = str(header.get("SeriesDescription", "")).upper()
    if "ADC" not in image_type and "ADC" not in description:
        raise ValueError("Expected an ADC map")
    if header.get("RealWorldValueMappingSequence"):
        raise ValueError(
            "An explicit real-world value mapping requires a separately verified ADC conversion"
        )
    unit = str(header.get("RescaleType", "")).lower().replace(" ", "").replace("²", "^2")
    factor = {"mm^2/s": 1.0, "mm2/s": 1.0, "10^-3mm^2/s": 0.001, "10^-3mm2/s": 0.001}
    if unit not in factor:
        raise ValueError(
            "Unknown post-rescale ADC unit; supply a registered map in square millimetres per second"
        )
    return factor[unit]


def registered_adc(
    paths: list[Path], reference: Grid, fixed: Plane, lesion: Mask, transform: Path | None
) -> tuple[FloatArray, str]:
    stack = SliceStack.collect(paths)
    first = stack.ordered[0]
    if not fixed.study or first.study != fixed.study:
        raise ValueError("ADC and DCE require the same visit study")
    if transform is None and fixed.frame != first.frame:
        raise ValueError("Different frames of reference require a reviewed DCE-to-ADC rigid transform")
    slices = [p.signal() * adc_factor(p.path) for p in stack.ordered]
    grid = Grid.volume(np.stack(slices), stack.affine)
    mapping = Rigid.read(transform) if transform is not None else Rigid(np.eye(4))
    adc = mapping.pull(reference, grid, 1, np.nan)
    if not np.isfinite(adc[lesion]).all() or np.any(adc[lesion] < 0):
        raise ValueError("Registered diffusion signal does not cover the lesion with valid ADC")
    return adc, first.series
