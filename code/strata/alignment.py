from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .pixels import Mask, binary_mask
from .records import FloatArray


def affine4(values: ArrayLike) -> FloatArray:
    affine = np.asarray(values, dtype=float)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Expected finite homogeneous image geometry")
    if not np.allclose(affine[3], [0, 0, 0, 1]):
        raise ValueError("Invalid homogeneous coordinate")
    if abs(np.linalg.det(affine[:3, :3])) < 1e-10:
        raise ValueError("Voxel-to-physical transform is singular")
    return affine


@dataclass(frozen=True)
class Grid:
    signal: FloatArray
    affine: FloatArray

    @classmethod
    def volume(cls, signal: ArrayLike, affine: ArrayLike) -> Grid:
        image = np.asarray(signal, dtype=float)
        if image.ndim != 3 or min(image.shape) < 2 or not np.isfinite(image).all():
            raise ValueError("Expected finite three-dimensional signal")
        return cls(image, affine4(affine))

    @property
    def center(self) -> FloatArray:
        return np.asarray(
            self.affine @ np.r_[(np.array(self.signal.shape) - 1) / 2, 1], dtype=np.float64
        )[:3]

    def level(self, factor: int) -> Grid:
        if factor == 1:
            return self
        if factor < 1:
            raise ValueError("Invalid pyramid factor")
        smoothed = ndimage.gaussian_filter(self.signal, sigma=factor / 2, mode="nearest")
        image = smoothed[::factor, ::factor, ::factor]
        return Grid.volume(image, self.affine @ np.diag([factor, factor, factor, 1]))


@dataclass(frozen=True)
class Rigid:
    fixed_to_moving: FloatArray

    @classmethod
    def from_centers(cls, parameters: ArrayLike, fixed: FloatArray, moving: FloatArray) -> Rigid:
        vector = np.asarray(parameters, dtype=float)
        if vector.shape != (6,) or not np.isfinite(vector).all():
            raise ValueError("Expected three rotation and three displacement components")
        matrix = np.eye(4)
        rotation = Rotation.from_rotvec(vector[:3]).as_matrix()
        matrix[:3, :3] = rotation
        matrix[:3, 3] = moving + vector[3:] - rotation @ fixed
        return cls(matrix)

    @classmethod
    def read(cls, path: Path) -> Rigid:
        matrix = affine4(np.loadtxt(path))
        block = matrix[:3, :3]
        if not np.allclose(block.T @ block, np.eye(3), atol=1e-5) or not np.isclose(
            np.linalg.det(block), 1
        ):
            raise ValueError("Transform contains scale, shear or reflection")
        return cls(matrix)

    def pull(self, fixed: Grid, moving: Grid, order: int, outside: float) -> FloatArray:
        mapping = np.linalg.solve(moving.affine, self.fixed_to_moving @ fixed.affine)
        resampled = ndimage.affine_transform(
            moving.signal,
            mapping[:3, :3],
            offset=mapping[:3, 3],
            output_shape=fixed.signal.shape,
            order=order,
            mode="constant",
            cval=outside,
            prefilter=False,
        )
        return np.asarray(resampled, dtype=np.float64)

    def propagate(self, fixed_mask: Mask, fixed: Grid, moving: Grid) -> Mask:
        mask = binary_mask(fixed_mask, fixed.signal.shape)
        inverse = Rigid(affine4(np.linalg.inv(self.fixed_to_moving)))
        projected = inverse.pull(moving, Grid.volume(mask, fixed.affine), 0, 0)
        return binary_mask(projected, moving.signal.shape)


def information(fixed: FloatArray, warped: FloatArray, bins: int) -> float:
    inside = np.isfinite(warped)
    n = inside.sum()
    if n < max(16, 0.3 * fixed.size):
        return 0.0
    x, y = fixed[inside], warped[inside]
    histogram, _, _ = np.histogram2d(x, y, bins=bins)
    joint = histogram / n
    expectation = joint.sum(axis=0)[None, :] * joint.sum(axis=1)[:, None]
    cells = joint > 0
    value = np.sum(joint[cells] * np.log(joint[cells] / expectation[cells]))
    return float(value * n / fixed.size)


def align_bed(
    fixed: Grid,
    moving: Grid,
    bed: Mask,
    factors: tuple[int, ...] = (4, 2, 1),
    bins: int = 32,
    max_iterations: int = 48,
) -> Rigid:
    bed = binary_mask(bed, fixed.signal.shape)
    if not factors or min(factors) < 1 or bins < 2 or max_iterations < 1:
        raise ValueError("Invalid registration settings")
    location = np.array(ndimage.center_of_mass(bed))
    center = (fixed.affine @ np.r_[location, 1])[:3]
    translation = moving.center - fixed.center
    theta = np.zeros(6)
    dilated = (
        ndimage.distance_transform_edt(~bed, sampling=np.linalg.norm(fixed.affine[:3, :3], axis=0)) <= 15
    )
    for factor in factors:
        if min(*fixed.signal.shape, *moving.signal.shape) <= factor:
            continue
        target, source = fixed.level(factor), moving.level(factor)
        region = dilated[::factor, ::factor, ::factor]

        def cost(vector: FloatArray) -> float:
            transform = Rigid.from_centers(vector, center, center + translation)
            warped = transform.pull(target, source, 1, np.nan)
            return -information(target.signal[region], warped[region], bins)

        bounds = [(-0.45, 0.45)] * 3 + [(-35.0, 35.0)] * 3
        solution = minimize(
            cost, theta, method="Powell", bounds=bounds, options={"maxiter": max_iterations}
        )
        if np.isfinite(solution.fun) and solution.fun < cost(theta):
            theta = solution.x
    return Rigid.from_centers(theta, center, center + translation)


def track_mask(
    baseline: Path,
    followup: Path,
    destination: Path,
    correction: Path | None,
    supplied_transform: Path | None,
) -> None:
    with np.load(baseline, allow_pickle=False) as first, np.load(followup, allow_pickle=False) as later:
        fixed = Grid.volume(first["precontrast"], first["affine"])
        moving = Grid.volume(later["precontrast"], later["affine"])
        baseline_mask = binary_mask(first["lesion"], fixed.signal.shape)
    if correction is not None:
        mask = binary_mask(np.load(correction, allow_pickle=False), moving.signal.shape)
    else:
        transform = (
            Rigid.read(supplied_transform)
            if supplied_transform
            else align_bed(fixed, moving, baseline_mask)
        )
        mask = transform.propagate(baseline_mask, fixed, moving)
    with destination.open("xb") as handle:
        np.save(handle, mask, allow_pickle=False)
