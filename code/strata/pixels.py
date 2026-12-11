from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .records import TOKENS, FloatArray

Mask = NDArray[np.bool_]


def binary_mask(array: NDArray[np.generic], shape: tuple[int, ...]) -> Mask:
    if array.shape != shape or not np.isin(array, (0, 1)).all():
        raise ValueError("Expected a binary mask in the image grid")
    result = np.asarray(array, dtype=bool)
    if not np.any(result):
        raise ValueError("Empty region")
    return result


@dataclass(frozen=True)
class PhaseSeries:
    dynamic: FloatArray
    minutes: FloatArray
    spacing: FloatArray
    lesion: Mask
    contralateral: Mask
    breast: Mask
    adc: FloatArray | None

    @classmethod
    def read(cls, path: Path) -> PhaseSeries:
        with np.load(path, allow_pickle=False) as source:
            image = np.asarray(source["dynamic"], dtype=np.float64)
            time = np.asarray(source["minutes"], dtype=np.float64)
            spacing = np.asarray(source["spacing_mm"], dtype=np.float64)
            if image.ndim != 4 or any(n < 2 for n in image.shape[1:]):
                raise ValueError("Expected phase, slice, row and column axes")
            if time.shape != image.shape[:1] or len(time) < 4 or time[0] != 0:
                raise ValueError("Expected pre-contrast and at least three post-contrast phases")
            if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
                raise ValueError("Phase times must bracket three minutes within eight minutes")
            inside = time <= 8
            time = time[inside]
            image = image[: len(time)]
            if len(time) < 4 or time[-1] < 3:
                raise ValueError(
                    "Require three measured post-contrast phases within eight minutes bracketing minute three"
                )
            if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
                raise ValueError("Invalid voxel geometry")
            if not np.isfinite(image).all():
                raise ValueError("Image contains missing signal")
            lesion = binary_mask(source["lesion"], image.shape[1:])
            contra = binary_mask(source["contralateral"], image.shape[1:])
            breast = binary_mask(source["ipsilateral"], image.shape[1:])
            if np.any(lesion & ~breast) or np.any(contra & breast):
                raise ValueError("Inconsistent breast masks")
            adc = np.asarray(source["adc"], dtype=np.float64) if "adc" in source else None
            if adc is not None and (adc.shape != lesion.shape or not np.isfinite(adc[lesion]).all()):
                raise ValueError("ADC requires registered finite lesion values")
        return cls(image, time, spacing, lesion, contra, breast, adc)

    def curve(self, region: Mask) -> FloatArray:
        if not np.any(region):
            raise ValueError("No voxels available for pooling")
        signal = self.dynamic[:, region].mean(axis=1)
        if signal[0] <= 0:
            raise ValueError("Relative enhancement requires positive baseline signal")
        return np.asarray(signal / signal[0] - 1, dtype=np.float64)

    def ring(self) -> Mask:
        distance = ndimage.distance_transform_edt(~self.lesion, sampling=self.spacing)
        return np.asarray(self.breast & ~self.lesion & (distance <= 2.0), dtype=bool)

    def sharpness(self, peak: int) -> float:
        border = self.lesion & ~ndimage.binary_erosion(self.lesion)
        baseline = self.dynamic[0, self.lesion].mean()
        gradient = np.gradient(self.dynamic[peak] / baseline, *self.spacing)
        norm = np.sqrt(sum(np.square(component) for component in gradient))
        return float(norm[border].mean())

    def tokens(self, weeks: float) -> dict[str, float]:
        if not np.isfinite(weeks) or weeks < 0:
            raise ValueError("Elapsed weeks must be finite and nonnegative")
        enhancement = self.curve(self.lesion)
        peak = 1 + int(np.argmax(enhancement[1:]))
        at_three = float(np.interp(3, self.minutes, enhancement))
        if enhancement[peak] == 0 or at_three == 0:
            raise ValueError("Enhancement ratio undefined for this lesion")
        ring = float(np.interp(3, self.minutes, self.curve(self.ring())))
        background = float(np.interp(3, self.minutes, self.curve(self.contralateral)))
        adc = np.nan if self.adc is None else self.adc[self.lesion].mean()
        values = (
            self.lesion.sum() * self.spacing.prod(),
            enhancement[1] / self.minutes[1],
            self.minutes[peak],
            at_three,
            (enhancement[peak] - enhancement[-1]) / enhancement[peak],
            self.sharpness(peak),
            adc,
            ring,
            ring / at_three,
            background,
            weeks,
        )
        return dict(zip(TOKENS, map(float, values), strict=True))
