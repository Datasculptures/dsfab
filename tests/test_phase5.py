"""Phase 5 tests: segment_by_scalar and render_legend_png."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import trimesh

import dsfab
from dsfab import (
    LegendSpec,
    SegmentResult,
    WriteError,
    WriteResult,
    render_legend_png,
    segment_by_scalar,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_CIVIDIS = LegendSpec(name="cividis", domain=(0.0, 1.0), norm="linear", bands=2, units="m")
_CIVIDIS_4 = LegendSpec(name="cividis", domain=(0.0, 1.0), norm="linear", bands=4, units="m")


def _two_sphere_mesh() -> tuple[trimesh.Trimesh, np.ndarray]:
    """Two icospheres (r=0.4) at z=0 and z=2.0: cleanly separable into 2 bands.

    Sphere 1 scalar max ≈ 0.286 → band 0 ([0.0, 0.5)).
    Sphere 2 scalar min ≈ 0.714 → band 1 ([0.5, 1.0]).
    Each body should remain watertight after segmentation.
    """
    s1 = trimesh.creation.icosphere(subdivisions=1, radius=0.4)
    s2 = trimesh.creation.icosphere(subdivisions=1, radius=0.4)
    s2.apply_translation([0.0, 0.0, 2.0])
    v = np.vstack([s1.vertices, s2.vertices])
    f = np.vstack([s1.faces, s2.faces + len(s1.vertices)])
    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    z = v[:, 2]
    scalars = (z - z.min()) / (z.max() - z.min())
    return mesh, scalars


def _unit_tet() -> trimesh.Trimesh:
    """Watertight tetrahedron: 4 vertices, 4 faces."""
    v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.5, 1.0]],
        dtype=np.float64,
    )
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


# ---------------------------------------------------------------------------
# Version gate
# ---------------------------------------------------------------------------


def test_version_is_at_least_0_0_6() -> None:
    major, minor, patch = (int(p) for p in dsfab.__version__.split("."))
    assert (major, minor, patch) >= (0, 0, 6)


# ---------------------------------------------------------------------------
# Public API presence
# ---------------------------------------------------------------------------


def test_segment_by_scalar_in_public_api() -> None:
    assert callable(dsfab.segment_by_scalar)


def test_render_legend_png_in_public_api() -> None:
    assert callable(dsfab.render_legend_png)


def test_legend_spec_in_public_api() -> None:
    assert dsfab.LegendSpec is LegendSpec


# ---------------------------------------------------------------------------
# segment_by_scalar — return type and structure
# ---------------------------------------------------------------------------


def test_segment_returns_segment_result() -> None:
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    assert isinstance(result, SegmentResult)


def test_segment_bodies_count_equals_bands() -> None:
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    assert len(result.bodies) == _CIVIDIS.bands


def test_segment_bodies_count_4_bands() -> None:
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS_4)
    assert len(result.bodies) == 4


def test_segment_band_edges_shape() -> None:
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    assert result.band_edges.shape == (3,)  # bands + 1


def test_segment_band_edges_first_is_domain_lo() -> None:
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    assert math.isclose(result.band_edges[0], 0.0)


def test_segment_band_edges_last_is_domain_hi() -> None:
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    assert math.isclose(result.band_edges[-1], 1.0)


def test_segment_legend_preserved() -> None:
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    assert result.legend is _CIVIDIS


def test_segment_bodies_is_tuple() -> None:
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    assert isinstance(result.bodies, tuple)


# ---------------------------------------------------------------------------
# segment_by_scalar — body correctness (two-sphere clean split)
# ---------------------------------------------------------------------------


def test_segment_both_bodies_are_trimesh() -> None:
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    for body in result.bodies:
        assert isinstance(body, trimesh.Trimesh)


def test_segment_both_bodies_watertight_when_no_cut() -> None:
    """Two-sphere fixture: each band == one complete closed sphere, so no cut occurs.
    Watertightness holds only because the band boundaries are at component edges,
    not because the segmentation adds caps.  See test_segment_cut_geometry_open_shell."""
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    for body in result.bodies:
        assert body.is_watertight, f"body with {len(body.faces)} faces is not watertight"


def test_segment_cut_geometry_produces_open_shell() -> None:
    """A band that cuts across continuous geometry has open boundary loops.
    segment_by_scalar assigns whole faces — it adds no caps at cut lines."""
    sphere = trimesh.creation.icosphere(subdivisions=2)
    z = sphere.vertices[:, 2]
    scalars = (z - z.min()) / (z.max() - z.min())
    legend = LegendSpec(name="cividis", domain=(0.0, 1.0), norm="linear", bands=2, units="")
    result = segment_by_scalar(sphere, scalars, legend)
    # Both bands have faces but each carries an open loop at the equatorial cut
    for body in result.bodies:
        if len(body.faces) > 0:
            assert not body.is_watertight, (
                "Cut band bodies are open shells; watertight only on whole-component bands"
            )


def test_segment_face_count_conservation() -> None:
    """Sum of body faces == total mesh faces (no face lost or duplicated)."""
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    total = sum(len(b.faces) for b in result.bodies)
    assert total == len(mesh.faces)


def test_segment_face_count_per_body_nonzero() -> None:
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    for body in result.bodies:
        assert len(body.faces) > 0


def test_segment_vertices_compacted() -> None:
    """Each body's vertex count <= original mesh vertex count."""
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    for body in result.bodies:
        assert len(body.vertices) <= len(mesh.vertices)


# ---------------------------------------------------------------------------
# segment_by_scalar — colour correctness
# ---------------------------------------------------------------------------


def test_segment_face_colors_assigned() -> None:
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    for body in result.bodies:
        assert body.visual is not None
        fc = body.visual.face_colors
        assert fc is not None
        assert len(fc) == len(body.faces)


def test_segment_cividis_colors_match_expected() -> None:
    """Band k solid colour must equal cividis((k+0.5)/bands) as uint8."""
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    cmap = matplotlib.colormaps["cividis"]
    bands = _CIVIDIS.bands
    for k, body in enumerate(result.bodies):
        norm_mid = (k + 0.5) / bands
        expected_rgba = np.array(cmap(norm_mid))
        expected_u8 = (expected_rgba * 255).round().astype(np.uint8)
        actual_u8 = np.array(body.visual.face_colors[0])
        np.testing.assert_array_equal(actual_u8, expected_u8)


def test_segment_all_faces_in_band_same_color() -> None:
    """All faces in a body share the same solid colour (band is monochromatic)."""
    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    for body in result.bodies:
        fc = np.array(body.visual.face_colors)
        assert np.all(fc == fc[0])


# ---------------------------------------------------------------------------
# segment_by_scalar — scalar clipping (out-of-domain values don't raise)
# ---------------------------------------------------------------------------


def test_segment_scalars_clipped_below_domain() -> None:
    """Scalars below domain_lo are clipped to domain_lo → assigned to band 0."""
    mesh = _unit_tet()
    scalars = np.full(len(mesh.vertices), -5.0)  # all below domain
    legend = LegendSpec(name="cividis", domain=(0.0, 1.0), norm="linear", bands=2, units="")
    result = segment_by_scalar(mesh, scalars, legend)
    assert len(result.bodies[0].faces) == len(mesh.faces)
    assert len(result.bodies[1].faces) == 0


def test_segment_scalars_clipped_above_domain() -> None:
    """Scalars above domain_hi are clipped to domain_hi → assigned to last band."""
    mesh = _unit_tet()
    scalars = np.full(len(mesh.vertices), 5.0)  # all above domain
    legend = LegendSpec(name="cividis", domain=(0.0, 1.0), norm="linear", bands=2, units="")
    result = segment_by_scalar(mesh, scalars, legend)
    assert len(result.bodies[0].faces) == 0
    assert len(result.bodies[1].faces) == len(mesh.faces)


# ---------------------------------------------------------------------------
# segment_by_scalar — empty band
# ---------------------------------------------------------------------------


def test_segment_empty_band_is_empty_trimesh() -> None:
    """With 4 bands but scalar range only in [0, 0.5], top 2 bands are empty."""
    mesh, _ = _two_sphere_mesh()
    # All scalars in [0.0, 0.4] → only bands 0 and 1 of 4 get any faces
    scalars = np.full(len(mesh.vertices), 0.2)
    legend = LegendSpec(name="cividis", domain=(0.0, 1.0), norm="linear", bands=4, units="")
    result = segment_by_scalar(mesh, scalars, legend)
    assert len(result.bodies) == 4
    for i in range(1, 4):  # bands 1, 2, 3 are empty
        body = result.bodies[i]
        assert len(body.faces) == 0 or len(body.vertices) == 0


def test_segment_empty_body_is_trimesh_instance() -> None:
    mesh = _unit_tet()
    scalars = np.full(len(mesh.vertices), 0.1)
    legend = LegendSpec(name="cividis", domain=(0.0, 1.0), norm="linear", bands=4, units="")
    result = segment_by_scalar(mesh, scalars, legend)
    for body in result.bodies:
        assert isinstance(body, trimesh.Trimesh)


# ---------------------------------------------------------------------------
# segment_by_scalar — determinism
# ---------------------------------------------------------------------------


def test_segment_deterministic() -> None:
    mesh, scalars = _two_sphere_mesh()
    r1 = segment_by_scalar(mesh, scalars, _CIVIDIS)
    r2 = segment_by_scalar(mesh, scalars, _CIVIDIS)
    for b1, b2 in zip(r1.bodies, r2.bodies, strict=True):
        np.testing.assert_array_equal(b1.vertices, b2.vertices)
        np.testing.assert_array_equal(b1.faces, b2.faces)


def test_segment_band_edges_deterministic() -> None:
    mesh, scalars = _two_sphere_mesh()
    r1 = segment_by_scalar(mesh, scalars, _CIVIDIS)
    r2 = segment_by_scalar(mesh, scalars, _CIVIDIS)
    np.testing.assert_array_equal(r1.band_edges, r2.band_edges)


# ---------------------------------------------------------------------------
# segment_by_scalar — error cases
# ---------------------------------------------------------------------------


def test_segment_scalar_wrong_shape_2d_raises() -> None:
    mesh, scalars = _two_sphere_mesh()
    bad = scalars.reshape(-1, 1)
    with pytest.raises(WriteError, match="shape"):
        segment_by_scalar(mesh, bad, _CIVIDIS)  # type: ignore[arg-type]


def test_segment_scalar_wrong_length_raises() -> None:
    mesh, scalars = _two_sphere_mesh()
    with pytest.raises(WriteError, match="shape"):
        segment_by_scalar(mesh, scalars[:-5], _CIVIDIS)


def test_segment_scalar_nan_raises() -> None:
    mesh, scalars = _two_sphere_mesh()
    bad = scalars.copy()
    bad[0] = float("nan")
    with pytest.raises(WriteError, match="non-finite"):
        segment_by_scalar(mesh, bad, _CIVIDIS)


def test_segment_scalar_inf_raises() -> None:
    mesh, scalars = _two_sphere_mesh()
    bad = scalars.copy()
    bad[0] = float("inf")
    with pytest.raises(WriteError, match="non-finite"):
        segment_by_scalar(mesh, bad, _CIVIDIS)


def test_segment_domain_lo_equals_hi_raises() -> None:
    mesh, scalars = _two_sphere_mesh()
    bad_legend = LegendSpec(name="cividis", domain=(0.5, 0.5), norm="linear", bands=2, units="")
    with pytest.raises(WriteError, match="domain"):
        segment_by_scalar(mesh, scalars, bad_legend)


def test_segment_domain_inverted_raises() -> None:
    mesh, scalars = _two_sphere_mesh()
    bad_legend = LegendSpec(name="cividis", domain=(1.0, 0.0), norm="linear", bands=2, units="")
    with pytest.raises(WriteError, match="domain"):
        segment_by_scalar(mesh, scalars, bad_legend)


def test_segment_domain_nan_raises() -> None:
    mesh, scalars = _two_sphere_mesh()
    bad_legend = LegendSpec(
        name="cividis", domain=(float("nan"), 1.0), norm="linear", bands=2, units=""
    )
    with pytest.raises(WriteError, match="domain"):
        segment_by_scalar(mesh, scalars, bad_legend)


# ---------------------------------------------------------------------------
# render_legend_png — return type and fields
# ---------------------------------------------------------------------------


def test_render_returns_write_result(tmp_path: Path) -> None:
    result = render_legend_png(_CIVIDIS, tmp_path / "legend.png")
    assert isinstance(result, WriteResult)


def test_render_fmt_is_png(tmp_path: Path) -> None:
    result = render_legend_png(_CIVIDIS, tmp_path / "legend.png")
    assert result.fmt == "png"


def test_render_file_exists(tmp_path: Path) -> None:
    dest = tmp_path / "legend.png"
    render_legend_png(_CIVIDIS, dest)
    assert dest.exists()


def test_render_bytes_matches_file_size(tmp_path: Path) -> None:
    dest = tmp_path / "legend.png"
    result = render_legend_png(_CIVIDIS, dest)
    assert result.bytes == dest.stat().st_size


def test_render_sha256_matches_file(tmp_path: Path) -> None:
    dest = tmp_path / "legend.png"
    result = render_legend_png(_CIVIDIS, dest)
    assert result.sha256 == dsfab.sha256_file(dest)


def test_render_sha256_is_hex_string(tmp_path: Path) -> None:
    result = render_legend_png(_CIVIDIS, tmp_path / "legend.png")
    assert isinstance(result.sha256, str)
    assert len(result.sha256) == 64
    assert all(c in "0123456789abcdef" for c in result.sha256)


def test_render_path_is_resolved(tmp_path: Path) -> None:
    dest = tmp_path / "legend.png"
    result = render_legend_png(_CIVIDIS, dest)
    assert result.path == dest.resolve()


def test_render_bytes_positive(tmp_path: Path) -> None:
    result = render_legend_png(_CIVIDIS, tmp_path / "legend.png")
    assert result.bytes > 0


# ---------------------------------------------------------------------------
# render_legend_png — PNG magic bytes
# ---------------------------------------------------------------------------


def test_render_output_is_valid_png(tmp_path: Path) -> None:
    dest = tmp_path / "legend.png"
    render_legend_png(_CIVIDIS, dest)
    with dest.open("rb") as fh:
        header = fh.read(8)
    assert header[:4] == b"\x89PNG"


# ---------------------------------------------------------------------------
# render_legend_png — golden stability
# ---------------------------------------------------------------------------


def test_render_golden_same_legend_same_bytes(tmp_path: Path) -> None:
    """Two renders of identical legend must produce byte-identical output."""
    legend = LegendSpec(name="cividis", domain=(0.0, 1.0), norm="linear", bands=8, units="mm")
    r1 = render_legend_png(legend, tmp_path / "leg1.png")
    r2 = render_legend_png(legend, tmp_path / "leg2.png")
    assert r1.sha256 == r2.sha256


# ---------------------------------------------------------------------------
# render_legend_png — error cases
# ---------------------------------------------------------------------------


def test_render_path_traversal_rejected(tmp_path: Path) -> None:
    bad = tmp_path / ".." / "escape.png"
    with pytest.raises(WriteError, match="traversal"):
        render_legend_png(_CIVIDIS, bad)


def test_render_domain_lo_equals_hi_raises(tmp_path: Path) -> None:
    bad = LegendSpec(name="cividis", domain=(0.5, 0.5), norm="linear", bands=2, units="")
    with pytest.raises(WriteError, match="domain"):
        render_legend_png(bad, tmp_path / "legend.png")


def test_render_domain_inverted_raises(tmp_path: Path) -> None:
    bad = LegendSpec(name="cividis", domain=(1.0, 0.0), norm="linear", bands=2, units="")
    with pytest.raises(WriteError, match="domain"):
        render_legend_png(bad, tmp_path / "legend.png")


def test_render_domain_nan_raises(tmp_path: Path) -> None:
    bad = LegendSpec(
        name="cividis", domain=(float("nan"), 1.0), norm="linear", bands=2, units=""
    )
    with pytest.raises(WriteError, match="domain"):
        render_legend_png(bad, tmp_path / "legend.png")


def test_render_unsupported_norm_raises(tmp_path: Path) -> None:
    bad = LegendSpec(name="cividis", domain=(0.0, 1.0), norm="log", bands=2, units="")
    with pytest.raises(WriteError, match="norm"):
        render_legend_png(bad, tmp_path / "legend.png")


def test_render_io_error_raises_write_error(tmp_path: Path) -> None:
    """Writing to a non-existent parent directory → OSError → WriteError."""
    bad = tmp_path / "nonexistent_subdir" / "legend.png"
    with pytest.raises(WriteError, match="Failed to write"):
        render_legend_png(_CIVIDIS, bad)


def test_render_symlink_traversal_rejected_via_internal(tmp_path: Path) -> None:
    """Resolved path outside resolved parent (symlink scenario) → WriteError."""
    from unittest.mock import patch

    from dsfab._segment import _check_write_path

    dest = tmp_path / "legend.png"
    outside = tmp_path.parent / "escaped.png"  # one level up — not under tmp_path
    call_count = 0

    def mock_resolve(self: Path) -> Path:
        nonlocal call_count
        call_count += 1
        return outside if call_count == 1 else tmp_path

    with patch.object(Path, "resolve", mock_resolve), pytest.raises(WriteError, match="traversal"):
        _check_write_path(dest)


# ---------------------------------------------------------------------------
# SegmentResult is frozen dataclass
# ---------------------------------------------------------------------------


def test_segment_result_is_frozen() -> None:
    from dataclasses import FrozenInstanceError

    mesh, scalars = _two_sphere_mesh()
    result = segment_by_scalar(mesh, scalars, _CIVIDIS)
    with pytest.raises(FrozenInstanceError):
        result.legend = _CIVIDIS_4  # type: ignore[misc]
