"""Constraint-fitting: uniform scale + translation into a target cube."""

from __future__ import annotations

import math

import numpy as np

from dsfab._config import get_default
from dsfab._exceptions import ConstraintError
from dsfab._types import FitResult


def fit_to_cube(
    points: np.ndarray,
    *,
    target_mm: float | None = None,
) -> FitResult:
    """Compute uniform scale + translation that fits *points* inside a target cube.

    The cube has edge length ``target_mm`` (default: ``config.toml`` ``target_mm``,
    typically 1000.0) and is centred at the origin after the transform.

    Points are centred on their bounding-box midpoint, then scaled uniformly so
    the largest bbox extent equals ``target_mm``.  The returned ``transform`` is a
    (4, 4) float64 homogeneous matrix; apply it to an [N, 4] array (last column
    all-ones) to obtain origin-centred scaled coordinates:

        pts_h = np.column_stack([points, np.ones(len(points))])
        transformed = (result.transform @ pts_h.T).T[:, :3]

    Args:
        points: Shape [N, 3] float array of point coordinates (any units).
        target_mm: Edge length of the target cube in mm.  Must be finite and
            positive.  Defaults to the ``target_mm`` entry in ``config.toml``.

    Returns:
        FitResult with ``scale_factor``, ``transform``, ``source_extents_mm``,
        and ``target_mm``.

    Raises:
        ConstraintError: if ``target_mm`` is not finite or positive; if *points*
            is not shape [N, 3]; if *points* contains non-finite values; if any
            axis has zero extent (flat / collinear input); or if all points are
            identical (max half-extent is zero).
    """
    if target_mm is None:
        target_mm = float(get_default("target_mm"))
    if not math.isfinite(target_mm) or target_mm <= 0.0:
        raise ConstraintError(
            f"target_mm must be finite and positive; got {target_mm!r}"
        )

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 1:
        raise ConstraintError(
            f"points must be shape [N, 3] with N >= 1; got {pts.shape!r}"
        )
    if not np.all(np.isfinite(pts)):
        raise ConstraintError("points contains non-finite values")

    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    extents = hi - lo  # shape (3,) — axis-aligned bounding box

    if np.any(extents == 0.0):
        zero_axes = [ax for ax, e in zip("xyz", extents, strict=True) if e == 0.0]
        raise ConstraintError(
            f"Degenerate input: zero extent on axis {zero_axes}. "
            "Points must span all three dimensions."
        )

    # Centre on the bounding-box midpoint, not the centroid.
    # This maximises the scale factor (= best build-volume utilisation) and
    # places the bbox symmetrically in the target cube.  Using the centroid
    # would produce a smaller scale for skewed distributions.
    centre = (lo + hi) / 2.0
    max_half_extent = float(np.max(extents)) / 2.0

    scale_factor = (target_mm / 2.0) / max_half_extent

    # Build 4×4 homogeneous transform: translate by -centre then scale.
    # Equivalent to: transformed = scale_factor * (pts - centre)
    transform = np.eye(4, dtype=np.float64)
    transform[0, 0] = scale_factor
    transform[1, 1] = scale_factor
    transform[2, 2] = scale_factor
    transform[0, 3] = -scale_factor * float(centre[0])
    transform[1, 3] = -scale_factor * float(centre[1])
    transform[2, 3] = -scale_factor * float(centre[2])

    return FitResult(
        scale_factor=scale_factor,
        transform=transform,
        source_extents_mm=extents,
        target_mm=float(target_mm),
    )
