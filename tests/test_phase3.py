"""Phase 3 tests: fit_to_cube — known scale factors, degenerate inputs, transform."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import dsfab
from dsfab import ConstraintError, FitResult, fit_to_cube

# ---------------------------------------------------------------------------
# Fixed test fixtures
# ---------------------------------------------------------------------------

# Tetrahedron-like layout with known scaling properties:
#   bbox lo=[0,0,0], hi=[6,4,2], midpoint=[3,2,1]
#   max_half_extent = max(6,4,2)/2 = 3  (half of the largest extent)
#   expected scale_factor = 500 / 3 = 1000 / 6
#   expected source_extents_mm = [6, 4, 2]
POINTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [6.0, 0.0, 0.0],
        [0.0, 4.0, 0.0],
        [0.0, 0.0, 2.0],
    ],
    dtype=np.float64,
)

_EXPECTED_SCALE = 500.0 / 3.0  # = 1000/6


# ---------------------------------------------------------------------------
# Version bump
# ---------------------------------------------------------------------------


def test_version_is_at_least_0_0_4() -> None:
    major, minor, patch = (int(p) for p in dsfab.__version__.split("."))
    assert (major, minor, patch) >= (0, 0, 4)


# ---------------------------------------------------------------------------
# Public API presence
# ---------------------------------------------------------------------------


def test_fit_to_cube_in_public_api() -> None:
    assert hasattr(dsfab, "fit_to_cube")
    assert callable(dsfab.fit_to_cube)


# ---------------------------------------------------------------------------
# Return type and field access
# ---------------------------------------------------------------------------


def test_fit_to_cube_returns_fit_result() -> None:
    result = fit_to_cube(POINTS)
    assert isinstance(result, FitResult)


def test_fit_result_scale_factor_is_float() -> None:
    result = fit_to_cube(POINTS)
    assert isinstance(result.scale_factor, float)


def test_fit_result_scale_factor_positive() -> None:
    result = fit_to_cube(POINTS)
    assert result.scale_factor > 0.0


def test_fit_result_transform_shape() -> None:
    result = fit_to_cube(POINTS)
    assert result.transform.shape == (4, 4)


def test_fit_result_transform_dtype() -> None:
    result = fit_to_cube(POINTS)
    assert result.transform.dtype == np.float64


def test_fit_result_source_extents_shape() -> None:
    result = fit_to_cube(POINTS)
    assert result.source_extents_mm.shape == (3,)


def test_fit_result_source_extents_dtype() -> None:
    result = fit_to_cube(POINTS)
    assert result.source_extents_mm.dtype == np.float64


def test_fit_result_target_mm_field() -> None:
    result = fit_to_cube(POINTS, target_mm=800.0)
    assert result.target_mm == 800.0


def test_fit_result_frozen() -> None:
    result = fit_to_cube(POINTS)
    with pytest.raises(FrozenInstanceError):
        result.scale_factor = 1.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Known scale factor and extents (POINTS fixture)
# ---------------------------------------------------------------------------


def test_known_scale_factor() -> None:
    result = fit_to_cube(POINTS)
    assert math.isclose(result.scale_factor, _EXPECTED_SCALE, rel_tol=1e-12)


def test_known_source_extents() -> None:
    result = fit_to_cube(POINTS)
    np.testing.assert_allclose(result.source_extents_mm, [6.0, 4.0, 2.0], atol=1e-12)


def test_scale_factor_halves_with_half_target() -> None:
    r1 = fit_to_cube(POINTS, target_mm=1000.0)
    r2 = fit_to_cube(POINTS, target_mm=500.0)
    assert math.isclose(r2.scale_factor, r1.scale_factor / 2.0, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# Default and custom target_mm
# ---------------------------------------------------------------------------


def test_default_target_mm_is_config_value() -> None:
    result = fit_to_cube(POINTS)
    assert result.target_mm == dsfab.get_default("target_mm")


def test_default_target_mm_is_1000() -> None:
    result = fit_to_cube(POINTS)
    assert result.target_mm == 1000.0


def test_custom_target_mm_round_numbers() -> None:
    result = fit_to_cube(POINTS, target_mm=900.0)
    assert result.target_mm == 900.0
    expected = 450.0 / 3.0  # max_half_extent=3 (half of max extent=6)
    assert math.isclose(result.scale_factor, expected, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# Transform matrix correctness
# ---------------------------------------------------------------------------


def test_transform_last_row_is_identity() -> None:
    result = fit_to_cube(POINTS)
    np.testing.assert_array_equal(result.transform[3], [0.0, 0.0, 0.0, 1.0])


def test_transform_diagonal_equals_scale_factor() -> None:
    result = fit_to_cube(POINTS)
    s = result.scale_factor
    assert result.transform[0, 0] == s
    assert result.transform[1, 1] == s
    assert result.transform[2, 2] == s


def test_transform_translation_column() -> None:
    result = fit_to_cube(POINTS)
    s = result.scale_factor
    # Centre is the bbox midpoint, not the centroid
    lo = POINTS.min(axis=0)
    hi = POINTS.max(axis=0)
    centre = (lo + hi) / 2.0
    np.testing.assert_allclose(
        result.transform[:3, 3], -s * centre, rtol=1e-12
    )


# ---------------------------------------------------------------------------
# Round-trip: apply transform → within target cube
# ---------------------------------------------------------------------------


def _apply_transform(transform: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 4×4 homogeneous transform to [N,3] points, return [N,3]."""
    n = len(pts)
    pts_h = np.column_stack([pts, np.ones(n)])
    return (transform @ pts_h.T).T[:, :3]


def test_round_trip_within_cube() -> None:
    result = fit_to_cube(POINTS)
    transformed = _apply_transform(result.transform, POINTS)
    half = result.target_mm / 2.0
    assert np.all(np.abs(transformed) <= half + 1e-9)


def test_round_trip_max_reaches_half() -> None:
    """The most extreme point should touch exactly target_mm/2."""
    result = fit_to_cube(POINTS)
    transformed = _apply_transform(result.transform, POINTS)
    half = result.target_mm / 2.0
    assert math.isclose(float(np.max(np.abs(transformed))), half, rel_tol=1e-12)


def test_round_trip_custom_target_mm() -> None:
    target = 600.0
    result = fit_to_cube(POINTS, target_mm=target)
    transformed = _apply_transform(result.transform, POINTS)
    assert np.all(np.abs(transformed) <= target / 2.0 + 1e-9)


# ---------------------------------------------------------------------------
# Geometric properties after transform
# ---------------------------------------------------------------------------


def test_aspect_ratio_preserved() -> None:
    """Uniform scaling must preserve all pairwise distance ratios."""
    result = fit_to_cube(POINTS)
    transformed = _apply_transform(result.transform, POINTS)
    n = len(POINTS)
    for i in range(n):
        for j in range(i + 1, n):
            d_before = float(np.linalg.norm(POINTS[i] - POINTS[j]))
            d_after = float(np.linalg.norm(transformed[i] - transformed[j]))
            if d_before > 1e-9:
                ratio = d_after / d_before
                assert math.isclose(ratio, result.scale_factor, rel_tol=1e-9)


def test_deterministic_output() -> None:
    """Two calls with identical input produce numerically identical FitResult."""
    r1 = fit_to_cube(POINTS)
    r2 = fit_to_cube(POINTS)
    assert r1 == r2


# ---------------------------------------------------------------------------
# Degenerate input — must raise ConstraintError
# ---------------------------------------------------------------------------


def test_single_point_raises() -> None:
    single = np.array([[1.0, 2.0, 3.0]])
    with pytest.raises(ConstraintError, match="[Dd]egenerate|zero extent"):
        fit_to_cube(single)


def test_all_identical_points_raises() -> None:
    identical = np.full((5, 3), 7.0)
    with pytest.raises(ConstraintError, match="[Dd]egenerate|zero extent"):
        fit_to_cube(identical)


def test_zero_extent_x_raises() -> None:
    flat = np.array(
        [[3.0, 0.0, 0.0], [3.0, 1.0, 0.0], [3.0, 0.0, 1.0], [3.0, 1.0, 1.0]],
        dtype=np.float64,
    )
    with pytest.raises(ConstraintError, match="[Dd]egenerate|zero extent"):
        fit_to_cube(flat)


def test_zero_extent_y_raises() -> None:
    flat = np.array(
        [[0.0, 5.0, 0.0], [1.0, 5.0, 0.0], [0.0, 5.0, 1.0], [1.0, 5.0, 1.0]],
        dtype=np.float64,
    )
    with pytest.raises(ConstraintError, match="[Dd]egenerate|zero extent"):
        fit_to_cube(flat)


def test_zero_extent_z_raises() -> None:
    flat = np.array(
        [[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 1.0, 2.0], [1.0, 1.0, 2.0]],
        dtype=np.float64,
    )
    with pytest.raises(ConstraintError, match="[Dd]egenerate|zero extent"):
        fit_to_cube(flat)


# ---------------------------------------------------------------------------
# Non-finite input values
# ---------------------------------------------------------------------------


def test_nan_in_points_raises() -> None:
    bad = POINTS.copy()
    bad[0, 0] = math.nan
    with pytest.raises(ConstraintError, match="[Nn]on-finite"):
        fit_to_cube(bad)


def test_inf_in_points_raises() -> None:
    bad = POINTS.copy()
    bad[1, 2] = math.inf
    with pytest.raises(ConstraintError, match="[Nn]on-finite"):
        fit_to_cube(bad)


# ---------------------------------------------------------------------------
# Wrong input shape
# ---------------------------------------------------------------------------


def test_1d_array_raises() -> None:
    with pytest.raises(ConstraintError, match="[Ss]hape"):
        fit_to_cube(np.array([1.0, 2.0, 3.0]))  # type: ignore[arg-type]


def test_wrong_column_count_raises() -> None:
    with pytest.raises(ConstraintError, match="[Ss]hape"):
        fit_to_cube(np.zeros((4, 2)))  # type: ignore[arg-type]


def test_3d_array_raises() -> None:
    with pytest.raises(ConstraintError, match="[Ss]hape"):
        fit_to_cube(np.zeros((4, 3, 1)))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Invalid target_mm values
# ---------------------------------------------------------------------------


def test_zero_target_mm_raises() -> None:
    with pytest.raises(ConstraintError, match="[Ff]inite|positive"):
        fit_to_cube(POINTS, target_mm=0.0)


def test_negative_target_mm_raises() -> None:
    with pytest.raises(ConstraintError, match="[Ff]inite|positive"):
        fit_to_cube(POINTS, target_mm=-500.0)


def test_nan_target_mm_raises() -> None:
    with pytest.raises(ConstraintError, match="[Ff]inite|positive"):
        fit_to_cube(POINTS, target_mm=float("nan"))


def test_inf_target_mm_raises() -> None:
    with pytest.raises(ConstraintError, match="[Ff]inite|positive"):
        fit_to_cube(POINTS, target_mm=float("inf"))
