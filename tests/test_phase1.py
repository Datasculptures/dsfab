"""Phase 1 tests: write_mesh PLY path, path-traversal, size-cap, round-trip, golden."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trimesh

import dsfab
from dsfab import InputSizeError, WriteError, WriteResult, write_mesh

# ---------------------------------------------------------------------------
# Fixed test fixtures — deterministic mesh + colours
# ---------------------------------------------------------------------------

VERTICES = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [0.5, 0.5, 1.0],
    ],
    dtype=np.float64,
)
FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int64)
COLORS_RGB = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
COLORS_RGBA = np.column_stack([COLORS_RGB, np.array([1.0, 0.8, 0.6, 0.4])])


def _mesh() -> trimesh.Trimesh:
    return trimesh.Trimesh(vertices=VERTICES.copy(), faces=FACES.copy())


def _load(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path))
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_mesh()
    assert isinstance(loaded, trimesh.Trimesh)
    return loaded


# ---------------------------------------------------------------------------
# Version bump
# ---------------------------------------------------------------------------


def test_version_is_at_least_0_0_2() -> None:
    major, minor, patch = (int(p) for p in dsfab.__version__.split("."))
    assert (major, minor, patch) >= (0, 0, 2)


# ---------------------------------------------------------------------------
# Basic write — no colours
# ---------------------------------------------------------------------------


def test_write_ply_no_colors_creates_file(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "mesh.ply", fmt="ply")
    assert (tmp_path / "mesh.ply").exists()
    assert result.bytes > 0


def test_write_ply_no_colors_returns_write_result(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "mesh.ply", fmt="ply")
    assert isinstance(result, WriteResult)


# ---------------------------------------------------------------------------
# WriteResult field correctness
# ---------------------------------------------------------------------------


def test_write_result_fmt_is_ply(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "out.ply", fmt="ply")
    assert result.fmt == "ply"


def test_write_result_path_is_resolved(tmp_path: Path) -> None:
    p = tmp_path / "out.ply"
    result = write_mesh(_mesh(), p, fmt="ply", vertex_colors=COLORS_RGB)
    assert result.path == p.resolve()


def test_write_result_bytes_matches_file_size(tmp_path: Path) -> None:
    p = tmp_path / "out.ply"
    result = write_mesh(_mesh(), p, fmt="ply", vertex_colors=COLORS_RGB)
    assert result.bytes == p.stat().st_size


def test_write_result_sha256_matches_file(tmp_path: Path) -> None:
    p = tmp_path / "out.ply"
    result = write_mesh(_mesh(), p, fmt="ply", vertex_colors=COLORS_RGB)
    assert result.sha256 == dsfab.sha256_file(result.path)


def test_write_result_sha256_is_64_hex_chars(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "out.ply", fmt="ply")
    assert len(result.sha256) == 64
    assert all(c in "0123456789abcdef" for c in result.sha256)


# ---------------------------------------------------------------------------
# RGB and RGBA colour input
# ---------------------------------------------------------------------------


def test_write_ply_rgb_colors(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "rgb.ply", fmt="ply", vertex_colors=COLORS_RGB)
    assert result.bytes > 0


def test_write_ply_rgba_colors(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "rgba.ply", fmt="ply", vertex_colors=COLORS_RGBA)
    assert result.bytes > 0


# ---------------------------------------------------------------------------
# Round-trip: write → read → compare
# ---------------------------------------------------------------------------


def test_ply_round_trip_vertices(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "rt.ply", fmt="ply")
    loaded = _load(result.path)
    np.testing.assert_allclose(loaded.vertices, VERTICES, atol=1e-6)


def test_ply_round_trip_faces(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "rt.ply", fmt="ply")
    loaded = _load(result.path)
    # Sort rows so face ordering doesn't matter
    expected = np.sort(np.sort(FACES, axis=1), axis=0)
    actual = np.sort(np.sort(np.array(loaded.faces), axis=1), axis=0)
    np.testing.assert_array_equal(actual, expected)


def test_ply_round_trip_rgb_colors(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "rt.ply", fmt="ply", vertex_colors=COLORS_RGB)
    loaded = _load(result.path)
    expected_u8 = (np.clip(COLORS_RGB, 0.0, 1.0) * 255).round().astype(np.uint8)
    actual_u8 = np.array(loaded.visual.vertex_colors)[:, :3]
    np.testing.assert_array_equal(actual_u8, expected_u8)


def test_ply_round_trip_rgba_colors(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "rt.ply", fmt="ply", vertex_colors=COLORS_RGBA)
    loaded = _load(result.path)
    expected_u8 = (np.clip(COLORS_RGBA, 0.0, 1.0) * 255).round().astype(np.uint8)
    actual_u8 = np.array(loaded.visual.vertex_colors)
    np.testing.assert_array_equal(actual_u8, expected_u8)


# ---------------------------------------------------------------------------
# Golden-file byte stability (same inputs → identical bytes every run)
# ---------------------------------------------------------------------------


def test_ply_golden_byte_stability_with_colors(tmp_path: Path) -> None:
    p1, p2 = tmp_path / "a.ply", tmp_path / "b.ply"
    r1 = write_mesh(_mesh(), p1, fmt="ply", vertex_colors=COLORS_RGB)
    r2 = write_mesh(_mesh(), p2, fmt="ply", vertex_colors=COLORS_RGB)
    assert r1.sha256 == r2.sha256
    assert p1.read_bytes() == p2.read_bytes()


def test_ply_golden_byte_stability_no_colors(tmp_path: Path) -> None:
    p1, p2 = tmp_path / "a.ply", tmp_path / "b.ply"
    r1 = write_mesh(_mesh(), p1, fmt="ply")
    r2 = write_mesh(_mesh(), p2, fmt="ply")
    assert r1.sha256 == r2.sha256


# ---------------------------------------------------------------------------
# Path-traversal rejection
# ---------------------------------------------------------------------------


def test_path_traversal_dotdot_rejected(tmp_path: Path) -> None:
    evil = tmp_path / "sub" / ".." / ".." / "evil.ply"
    with pytest.raises(WriteError, match="[Tt]raversal"):
        write_mesh(_mesh(), evil, fmt="ply")


def test_path_traversal_leading_dotdot_rejected(tmp_path: Path) -> None:
    evil = Path("..") / "etc" / "evil.ply"
    with pytest.raises(WriteError, match="[Tt]raversal"):
        write_mesh(_mesh(), evil, fmt="ply")


# ---------------------------------------------------------------------------
# glTF guard (Phase 7)
# ---------------------------------------------------------------------------


def test_gltf_raises_not_implemented(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="[Pp]hase 7"):
        write_mesh(_mesh(), tmp_path / "out.gltf", fmt="gltf")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Size-cap enforcement (500 MB hard limit)
# ---------------------------------------------------------------------------


def test_size_cap_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dsfab._config as _config_mod

    tiny_cfg: dict[str, Any] = {
        "defaults": {
            "size_limit_bytes": 1,
            "target_mm": 1000.0,
            "min_feature_mm": 1.0,
            "colormap": "cividis",
            "colormap_norm": "linear",
            "colormap_domain": [0.0, 1.0],
        }
    }
    monkeypatch.setattr(_config_mod, "get_config", lambda: tiny_cfg)

    with pytest.raises(InputSizeError, match="size limit"):
        write_mesh(_mesh(), tmp_path / "out.ply", fmt="ply")


def test_size_cap_enforced_with_colors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dsfab._config as _config_mod

    tiny_cfg: dict[str, Any] = {
        "defaults": {
            "size_limit_bytes": 1,
            "target_mm": 1000.0,
            "min_feature_mm": 1.0,
            "colormap": "cividis",
            "colormap_norm": "linear",
            "colormap_domain": [0.0, 1.0],
        }
    }
    monkeypatch.setattr(_config_mod, "get_config", lambda: tiny_cfg)

    with pytest.raises(InputSizeError, match="size limit"):
        write_mesh(_mesh(), tmp_path / "out.ply", fmt="ply", vertex_colors=COLORS_RGB)


# ---------------------------------------------------------------------------
# Vertex-colour validation
# ---------------------------------------------------------------------------


def test_vertex_colors_wrong_vertex_count(tmp_path: Path) -> None:
    bad = np.zeros((2, 3), dtype=np.float64)  # mesh has 4 vertices
    with pytest.raises(WriteError, match="[Ss]hape"):
        write_mesh(_mesh(), tmp_path / "out.ply", fmt="ply", vertex_colors=bad)


def test_vertex_colors_wrong_channel_count(tmp_path: Path) -> None:
    bad = np.zeros((4, 2), dtype=np.float64)  # must be 3 or 4 channels
    with pytest.raises(WriteError, match="[Ss]hape"):
        write_mesh(_mesh(), tmp_path / "out.ply", fmt="ply", vertex_colors=bad)


def test_vertex_colors_1d_rejected(tmp_path: Path) -> None:
    bad = np.zeros((4,), dtype=np.float64)
    with pytest.raises(WriteError, match="[Ss]hape"):
        write_mesh(_mesh(), tmp_path / "out.ply", fmt="ply", vertex_colors=bad)


def test_vertex_colors_nan_rejected(tmp_path: Path) -> None:
    bad = COLORS_RGB.copy()
    bad[0, 0] = math.nan
    with pytest.raises(WriteError, match="[Nn]on-finite"):
        write_mesh(_mesh(), tmp_path / "out.ply", fmt="ply", vertex_colors=bad)


def test_vertex_colors_inf_rejected(tmp_path: Path) -> None:
    bad = COLORS_RGB.copy()
    bad[1, 1] = math.inf
    with pytest.raises(WriteError, match="[Nn]on-finite"):
        write_mesh(_mesh(), tmp_path / "out.ply", fmt="ply", vertex_colors=bad)


def test_vertex_colors_out_of_range_clipped(tmp_path: Path) -> None:
    """Values outside [0,1] are silently clipped — not an error."""
    out_of_range = COLORS_RGB.copy()
    out_of_range[0, 0] = 1.5
    out_of_range[1, 1] = -0.5
    result = write_mesh(_mesh(), tmp_path / "clipped.ply", fmt="ply", vertex_colors=out_of_range)
    assert result.bytes > 0


# ---------------------------------------------------------------------------
# I/O error surfaced as WriteError
# ---------------------------------------------------------------------------


def test_write_error_on_missing_directory(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent_dir" / "out.ply"
    with pytest.raises(WriteError, match="[Ff]ailed"):
        write_mesh(_mesh(), missing, fmt="ply")


# ---------------------------------------------------------------------------
# Caller's mesh is not mutated
# ---------------------------------------------------------------------------


def test_original_mesh_not_mutated(tmp_path: Path) -> None:
    mesh = _mesh()
    original_id = id(mesh.visual)
    write_mesh(mesh, tmp_path / "out.ply", fmt="ply", vertex_colors=COLORS_RGB)
    assert id(mesh.visual) == original_id
