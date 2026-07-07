"""Phase 4 tests: validate_printability."""

from __future__ import annotations

import math

import numpy as np
import pytest
import trimesh

import dsfab
from dsfab import (
    EXIT_OK,
    EXIT_WATERTIGHT_FAILURE,
    ConstraintError,
    PrintabilityReport,
    validate_printability,
)

# ---------------------------------------------------------------------------
# Mesh fixtures — all properties verified against trimesh 4.12.2
# ---------------------------------------------------------------------------

# Tetrahedron vertices
_V = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [0.5, 0.5, 1.0],
    ],
    dtype=np.float64,
)
# Correctly wound faces: outward-facing normals, is_winding_consistent=True
_F_GOOD = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)


def _watertight() -> trimesh.Trimesh:
    """Watertight, edge-manifold, consistently wound tetrahedron."""
    return trimesh.Trimesh(vertices=_V.copy(), faces=_F_GOOD.copy(), process=False)


def _open_mesh() -> trimesh.Trimesh:
    """Three faces of the tetrahedron: not watertight, still edge-manifold."""
    return trimesh.Trimesh(vertices=_V.copy(), faces=_F_GOOD[:3].copy(), process=False)


def _inconsistent_winding() -> trimesh.Trimesh:
    """One face wound backwards: is_winding_consistent=False."""
    faces = _F_GOOD.copy()
    faces[0] = faces[0, [1, 0, 2]]  # swap first two vertices of face 0
    return trimesh.Trimesh(vertices=_V.copy(), faces=faces, process=False)


def _nonmanifold_mesh() -> trimesh.Trimesh:
    """Edge [0,1] shared by 3 faces: is_manifold=False."""
    v = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0], [0.5, 0, 1]], dtype=float)
    f = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int64)
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


def _tiny_mesh() -> trimesh.Trimesh:
    """Tetrahedron scaled 0.01× — min edge 0.01 mm < 1.0 mm threshold."""
    return trimesh.Trimesh(vertices=_V.copy() * 0.01, faces=_F_GOOD.copy(), process=False)


def _empty_mesh() -> trimesh.Trimesh:
    return trimesh.Trimesh()


# Duck-type with all properties raising
class _BrokenMesh:
    @property
    def is_watertight(self) -> bool:
        raise RuntimeError("boom")

    @property
    def is_winding_consistent(self) -> bool:
        raise RuntimeError("boom")

    @property
    def edges(self) -> np.ndarray:
        raise RuntimeError("boom")

    @property
    def edges_unique_length(self) -> np.ndarray:
        raise RuntimeError("boom")


# ---------------------------------------------------------------------------
# Version bump
# ---------------------------------------------------------------------------


def test_version_is_at_least_0_0_5() -> None:
    major, minor, patch = (int(p) for p in dsfab.__version__.split("."))
    assert (major, minor, patch) >= (0, 0, 5)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def test_validate_printability_in_public_api() -> None:
    assert hasattr(dsfab, "validate_printability")
    assert callable(dsfab.validate_printability)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------


def test_returns_printability_report() -> None:
    assert isinstance(validate_printability(_watertight()), PrintabilityReport)


# ---------------------------------------------------------------------------
# Watertight mesh — all checks pass
# ---------------------------------------------------------------------------


def test_watertight_mesh_is_watertight() -> None:
    assert validate_printability(_watertight()).is_watertight is True


def test_watertight_mesh_is_manifold() -> None:
    assert validate_printability(_watertight()).is_manifold is True


def test_watertight_mesh_winding_consistent() -> None:
    assert validate_printability(_watertight()).winding_consistent is True


def test_watertight_mesh_min_feature_ok() -> None:
    # Shortest edge of unit tetrahedron = 1.0 mm; default threshold = 1.0 mm → passes
    assert validate_printability(_watertight()).min_feature_ok is True


# ---------------------------------------------------------------------------
# Open (non-watertight) mesh
# ---------------------------------------------------------------------------


def test_open_mesh_not_watertight() -> None:
    assert validate_printability(_open_mesh()).is_watertight is False


def test_open_mesh_still_edge_manifold() -> None:
    # Each edge of the 3-face open mesh appears in at most 2 faces
    assert validate_printability(_open_mesh()).is_manifold is True


# ---------------------------------------------------------------------------
# Winding consistency
# ---------------------------------------------------------------------------


def test_inconsistent_winding_reports_false() -> None:
    assert validate_printability(_inconsistent_winding()).winding_consistent is False


# ---------------------------------------------------------------------------
# Non-manifold edge
# ---------------------------------------------------------------------------


def test_nonmanifold_mesh_reports_false() -> None:
    # Edge [0,1] shared by 3 faces
    assert validate_printability(_nonmanifold_mesh()).is_manifold is False


# ---------------------------------------------------------------------------
# Minimum feature size
# ---------------------------------------------------------------------------


def test_min_feature_ok_tiny_mesh_fails() -> None:
    assert validate_printability(_tiny_mesh()).min_feature_ok is False


def test_min_feature_ok_custom_small_threshold_passes() -> None:
    assert validate_printability(_tiny_mesh(), min_feature_mm=0.001).min_feature_ok is True


def test_min_feature_ok_custom_large_threshold_fails() -> None:
    assert validate_printability(_watertight(), min_feature_mm=100.0).min_feature_ok is False


def test_default_threshold_is_config_value() -> None:
    r = validate_printability(_watertight())
    assert r.details["min_feature_mm_threshold"] == dsfab.get_default("min_feature_mm")


# ---------------------------------------------------------------------------
# Details dict
# ---------------------------------------------------------------------------


def test_details_contains_min_edge_length() -> None:
    r = validate_printability(_watertight())
    assert "min_edge_length_mm" in r.details
    assert math.isfinite(r.details["min_edge_length_mm"])
    assert r.details["min_edge_length_mm"] > 0.0


def test_details_contains_threshold() -> None:
    assert "min_feature_mm_threshold" in validate_printability(_watertight()).details


def test_details_min_edge_matches_expected() -> None:
    r = validate_printability(_watertight())
    # Shortest edge of unit tetrahedron is exactly 1.0 mm
    assert math.isclose(r.details["min_edge_length_mm"], 1.0, rel_tol=1e-9)


def test_details_custom_threshold_stored() -> None:
    r = validate_printability(_watertight(), min_feature_mm=2.5)
    assert r.details["min_feature_mm_threshold"] == 2.5


# ---------------------------------------------------------------------------
# Never raises — invariant tests
# ---------------------------------------------------------------------------


def test_never_raises_on_empty_mesh() -> None:
    r = validate_printability(_empty_mesh())
    assert isinstance(r, PrintabilityReport)


def test_empty_mesh_min_feature_fails() -> None:
    # No edges → min_edge_mm=0.0 < any positive threshold
    assert validate_printability(_empty_mesh()).min_feature_ok is False


def test_never_raises_on_broken_trimesh_properties() -> None:
    """All properties raise — must produce False fields, not an exception."""
    r = validate_printability(_BrokenMesh())  # type: ignore[arg-type]
    assert r.is_watertight is False
    assert r.is_manifold is False
    assert r.winding_consistent is False
    assert r.min_feature_ok is False


# ---------------------------------------------------------------------------
# Exit-code mapping — explicit gate per spec
# ---------------------------------------------------------------------------


def test_watertight_mesh_maps_to_exit_ok() -> None:
    r = validate_printability(_watertight())
    assert (EXIT_OK if r.is_watertight else EXIT_WATERTIGHT_FAILURE) == EXIT_OK


def test_open_mesh_maps_to_exit_watertight_failure() -> None:
    """Non-watertight → EXIT_WATERTIGHT_FAILURE (11)."""
    r = validate_printability(_open_mesh())
    exit_code = EXIT_OK if r.is_watertight else EXIT_WATERTIGHT_FAILURE
    assert exit_code == EXIT_WATERTIGHT_FAILURE
    assert exit_code == 11


# ---------------------------------------------------------------------------
# Invalid min_feature_mm argument → ConstraintError
# ---------------------------------------------------------------------------


def test_zero_min_feature_raises() -> None:
    with pytest.raises(ConstraintError, match="[Ff]inite|positive"):
        validate_printability(_watertight(), min_feature_mm=0.0)


def test_negative_min_feature_raises() -> None:
    with pytest.raises(ConstraintError, match="[Ff]inite|positive"):
        validate_printability(_watertight(), min_feature_mm=-1.0)


def test_nan_min_feature_raises() -> None:
    with pytest.raises(ConstraintError, match="[Ff]inite|positive"):
        validate_printability(_watertight(), min_feature_mm=float("nan"))


def test_inf_min_feature_raises() -> None:
    with pytest.raises(ConstraintError, match="[Ff]inite|positive"):
        validate_printability(_watertight(), min_feature_mm=float("inf"))


# ---------------------------------------------------------------------------
# Frozen result
# ---------------------------------------------------------------------------


def test_printability_report_is_frozen() -> None:
    from dataclasses import FrozenInstanceError

    r = validate_printability(_watertight())
    with pytest.raises(FrozenInstanceError):
        r.is_watertight = False  # type: ignore[misc]
