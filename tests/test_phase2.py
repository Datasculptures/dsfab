"""Phase 2 tests: write_mesh OBJ (+MTL), STL, 3MF writers, full dispatch."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh

import dsfab
from dsfab import WriteError, WriteResult, write_mesh

# ---------------------------------------------------------------------------
# Fixed test fixtures (shared with Phase 1)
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
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
    dtype=np.float64,
)


def _mesh() -> trimesh.Trimesh:
    return trimesh.Trimesh(vertices=VERTICES.copy(), faces=FACES.copy())


def _load(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path))
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_mesh()
    assert isinstance(loaded, trimesh.Trimesh)
    return loaded


# ---------------------------------------------------------------------------
# Version gate
# ---------------------------------------------------------------------------


def test_version_is_at_least_0_0_3() -> None:
    major, minor, patch = (int(p) for p in dsfab.__version__.split("."))
    assert (major, minor, patch) >= (0, 0, 3)


# ===========================================================================
# OBJ (+MTL)
# ===========================================================================


def test_write_obj_no_colors_creates_file(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "mesh.obj", fmt="obj")
    assert (tmp_path / "mesh.obj").exists()
    assert result.bytes > 0


def test_write_obj_returns_write_result(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "out.obj", fmt="obj")
    assert isinstance(result, WriteResult)
    assert result.fmt == "obj"


def test_write_obj_result_path_is_resolved(tmp_path: Path) -> None:
    p = tmp_path / "out.obj"
    result = write_mesh(_mesh(), p, fmt="obj")
    assert result.path == p.resolve()


def test_write_obj_sha256_matches_file(tmp_path: Path) -> None:
    p = tmp_path / "out.obj"
    result = write_mesh(_mesh(), p, fmt="obj", vertex_colors=COLORS_RGB)
    assert result.sha256 == dsfab.sha256_file(result.path)


def test_write_obj_bytes_matches_file_size(tmp_path: Path) -> None:
    p = tmp_path / "out.obj"
    result = write_mesh(_mesh(), p, fmt="obj")
    assert result.bytes == p.stat().st_size


def test_write_obj_with_rgb_colors(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "col.obj", fmt="obj", vertex_colors=COLORS_RGB)
    assert result.bytes > 0


def test_obj_file_contains_vertices(tmp_path: Path) -> None:
    p = tmp_path / "out.obj"
    write_mesh(_mesh(), p, fmt="obj")
    content = p.read_text(encoding="utf-8")
    v_lines = [ln for ln in content.splitlines() if ln.startswith("v ")]
    assert len(v_lines) == 4


def test_obj_file_contains_faces(tmp_path: Path) -> None:
    p = tmp_path / "out.obj"
    write_mesh(_mesh(), p, fmt="obj")
    content = p.read_text(encoding="utf-8")
    f_lines = [ln for ln in content.splitlines() if ln.startswith("f ")]
    assert len(f_lines) == 4


def test_obj_vertex_lines_contain_color(tmp_path: Path) -> None:
    """Vertex colours appear as r g b after x y z in OBJ 'v x y z r g b' format."""
    p = tmp_path / "col.obj"
    write_mesh(_mesh(), p, fmt="obj", vertex_colors=COLORS_RGB)
    content = p.read_text(encoding="utf-8")
    v_lines = [ln for ln in content.splitlines() if ln.startswith("v ")]
    # Each vertex line should have 6 or 7 numeric fields (x y z r g b [a])
    for ln in v_lines:
        parts = ln.split()
        assert len(parts) >= 7, f"Expected 'v x y z r g b', got: {ln!r}"


def test_obj_round_trip_vertices(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "rt.obj", fmt="obj")
    loaded = _load(result.path)
    np.testing.assert_allclose(loaded.vertices, VERTICES, atol=1e-5)


def test_obj_round_trip_faces(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "rt.obj", fmt="obj")
    loaded = _load(result.path)
    expected = np.sort(np.sort(FACES, axis=1), axis=0)
    actual = np.sort(np.sort(np.array(loaded.faces), axis=1), axis=0)
    np.testing.assert_array_equal(actual, expected)


def test_obj_round_trip_colors(tmp_path: Path) -> None:
    """OBJ 'v x y z r g b' vertex colours survive round-trip within uint8 precision."""
    result = write_mesh(_mesh(), tmp_path / "rt.obj", fmt="obj", vertex_colors=COLORS_RGB)
    loaded = _load(result.path)
    expected_u8 = (np.clip(COLORS_RGB, 0.0, 1.0) * 255).round().astype(np.uint8)
    actual_u8 = np.array(loaded.visual.vertex_colors)[:, :3]
    np.testing.assert_array_equal(actual_u8, expected_u8)


def test_obj_golden_byte_stability(tmp_path: Path) -> None:
    p1, p2 = tmp_path / "a.obj", tmp_path / "b.obj"
    r1 = write_mesh(_mesh(), p1, fmt="obj", vertex_colors=COLORS_RGB)
    r2 = write_mesh(_mesh(), p2, fmt="obj", vertex_colors=COLORS_RGB)
    assert r1.sha256 == r2.sha256


def test_obj_colors_wrong_shape_raises(tmp_path: Path) -> None:
    bad = np.zeros((2, 3), dtype=np.float64)
    with pytest.raises(WriteError, match="[Ss]hape"):
        write_mesh(_mesh(), tmp_path / "out.obj", fmt="obj", vertex_colors=bad)


def test_obj_colors_nan_raises(tmp_path: Path) -> None:
    bad = COLORS_RGB.copy()
    bad[0, 0] = float("nan")
    with pytest.raises(WriteError, match="[Nn]on-finite"):
        write_mesh(_mesh(), tmp_path / "out.obj", fmt="obj", vertex_colors=bad)


def test_obj_path_traversal_rejected(tmp_path: Path) -> None:
    with pytest.raises(WriteError, match="[Tt]raversal"):
        write_mesh(_mesh(), tmp_path / ".." / "evil.obj", fmt="obj")


# ===========================================================================
# STL
# ===========================================================================


def test_write_stl_no_colors_creates_file(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "mesh.stl", fmt="stl")
    assert (tmp_path / "mesh.stl").exists()
    assert result.bytes > 0


def test_write_stl_returns_write_result(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "out.stl", fmt="stl")
    assert isinstance(result, WriteResult)
    assert result.fmt == "stl"


def test_write_stl_result_path_is_resolved(tmp_path: Path) -> None:
    p = tmp_path / "out.stl"
    result = write_mesh(_mesh(), p, fmt="stl")
    assert result.path == p.resolve()


def test_write_stl_sha256_matches_file(tmp_path: Path) -> None:
    p = tmp_path / "out.stl"
    result = write_mesh(_mesh(), p, fmt="stl")
    assert result.sha256 == dsfab.sha256_file(result.path)


def test_write_stl_silently_drops_colors(tmp_path: Path) -> None:
    """Passing vertex_colors to STL must not raise — colour is silently dropped."""
    result = write_mesh(_mesh(), tmp_path / "col.stl", fmt="stl", vertex_colors=COLORS_RGB)
    assert result.bytes > 0


def test_stl_round_trip_vertices(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "rt.stl", fmt="stl")
    loaded = _load(result.path)
    # STL stores per-face (not per-vertex) data; vertex deduplication may differ.
    # Check that all original vertices are present (possibly duplicated).
    loaded_verts = set(map(tuple, loaded.vertices.round(5)))
    for v in VERTICES:
        assert tuple(v.round(5)) in loaded_verts


def test_stl_golden_byte_stability(tmp_path: Path) -> None:
    p1, p2 = tmp_path / "a.stl", tmp_path / "b.stl"
    r1 = write_mesh(_mesh(), p1, fmt="stl")
    r2 = write_mesh(_mesh(), p2, fmt="stl")
    assert r1.sha256 == r2.sha256


def test_stl_is_binary(tmp_path: Path) -> None:
    """trimesh writes binary STL; header is 80 bytes + uint32 triangle count."""
    p = tmp_path / "out.stl"
    write_mesh(_mesh(), p, fmt="stl")
    data = p.read_bytes()
    assert len(data) >= 84  # 80-byte header + 4-byte count
    triangle_count = int.from_bytes(data[80:84], "little")
    assert triangle_count == 4  # tetrahedron has 4 faces


def test_stl_path_traversal_rejected(tmp_path: Path) -> None:
    with pytest.raises(WriteError, match="[Tt]raversal"):
        write_mesh(_mesh(), tmp_path / ".." / "evil.stl", fmt="stl")


# ===========================================================================
# 3MF (stdlib writer — no external deps, full colour support)
# ===========================================================================


def _read_3mf_model_xml(path: Path) -> ET.Element:
    """Parse the 3D/3dmodel.model XML from a 3MF ZIP."""
    with zipfile.ZipFile(path, "r") as zf:
        xml_bytes = zf.read("3D/3dmodel.model")
    return ET.fromstring(xml_bytes.decode("utf-8"))


def test_write_3mf_no_colors_creates_file(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "mesh.3mf", fmt="3mf")
    assert (tmp_path / "mesh.3mf").exists()
    assert result.bytes > 0


def test_write_3mf_returns_write_result(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "out.3mf", fmt="3mf")
    assert isinstance(result, WriteResult)
    assert result.fmt == "3mf"


def test_write_3mf_result_path_is_resolved(tmp_path: Path) -> None:
    p = tmp_path / "out.3mf"
    result = write_mesh(_mesh(), p, fmt="3mf")
    assert result.path == p.resolve()


def test_write_3mf_sha256_matches_file(tmp_path: Path) -> None:
    p = tmp_path / "out.3mf"
    result = write_mesh(_mesh(), p, fmt="3mf")
    assert result.sha256 == dsfab.sha256_file(result.path)


def test_write_3mf_with_colors(tmp_path: Path) -> None:
    result = write_mesh(_mesh(), tmp_path / "col.3mf", fmt="3mf", vertex_colors=COLORS_RGB)
    assert result.bytes > 0


def test_3mf_is_valid_zip(tmp_path: Path) -> None:
    p = tmp_path / "out.3mf"
    write_mesh(_mesh(), p, fmt="3mf")
    assert zipfile.is_zipfile(p)


def test_3mf_contains_model_file(tmp_path: Path) -> None:
    p = tmp_path / "out.3mf"
    write_mesh(_mesh(), p, fmt="3mf")
    with zipfile.ZipFile(p) as zf:
        assert "3D/3dmodel.model" in zf.namelist()


def test_3mf_xml_has_correct_vertex_count(tmp_path: Path) -> None:
    p = tmp_path / "out.3mf"
    write_mesh(_mesh(), p, fmt="3mf")
    root = _read_3mf_model_xml(p)
    ns = {"m3": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    vertices = root.findall(".//m3:vertex", ns)
    assert len(vertices) == 4


def test_3mf_xml_has_correct_face_count(tmp_path: Path) -> None:
    p = tmp_path / "out.3mf"
    write_mesh(_mesh(), p, fmt="3mf")
    root = _read_3mf_model_xml(p)
    ns = {"m3": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    triangles = root.findall(".//m3:triangle", ns)
    assert len(triangles) == 4


def test_3mf_xml_has_colorgroup_with_colors(tmp_path: Path) -> None:
    p = tmp_path / "col.3mf"
    write_mesh(_mesh(), p, fmt="3mf", vertex_colors=COLORS_RGB)
    root = _read_3mf_model_xml(p)
    ns_mat = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
    colorgroup = root.find(f".//{{{ns_mat}}}colorgroup")
    assert colorgroup is not None
    colors = colorgroup.findall(f"{{{ns_mat}}}color")
    assert len(colors) == 4  # one per vertex


def test_3mf_colour_values_correct(tmp_path: Path) -> None:
    """Colour hex values in 3MF XML match the input vertex_colors."""
    p = tmp_path / "col.3mf"
    write_mesh(_mesh(), p, fmt="3mf", vertex_colors=COLORS_RGB)
    root = _read_3mf_model_xml(p)
    ns_mat = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
    colorgroup = root.find(f".//{{{ns_mat}}}colorgroup")
    assert colorgroup is not None
    colors = colorgroup.findall(f"{{{ns_mat}}}color")
    # Expected uint8 RGBA (alpha=255, fully opaque)
    expected_u8 = (np.clip(COLORS_RGB, 0, 1) * 255).round().astype(np.uint8)
    for i, color_elem in enumerate(colors):
        hex_str = color_elem.attrib["color"].lstrip("#")
        r = int(hex_str[0:2], 16)
        g = int(hex_str[2:4], 16)
        b = int(hex_str[4:6], 16)
        np.testing.assert_array_equal([r, g, b], expected_u8[i, :3])


def test_3mf_triangles_have_color_refs_when_colored(tmp_path: Path) -> None:
    """Each triangle must have p1, p2, p3 colour refs when colours are provided."""
    p = tmp_path / "col.3mf"
    write_mesh(_mesh(), p, fmt="3mf", vertex_colors=COLORS_RGB)
    root = _read_3mf_model_xml(p)
    ns = {"m3": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    for tri in root.findall(".//m3:triangle", ns):
        assert "p1" in tri.attrib and "p2" in tri.attrib and "p3" in tri.attrib


def test_3mf_no_colorgroup_without_colors(tmp_path: Path) -> None:
    p = tmp_path / "out.3mf"
    write_mesh(_mesh(), p, fmt="3mf")
    root = _read_3mf_model_xml(p)
    ns_mat = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
    assert root.find(f".//{{{ns_mat}}}colorgroup") is None


def test_3mf_golden_byte_stability(tmp_path: Path) -> None:
    p1, p2 = tmp_path / "a.3mf", tmp_path / "b.3mf"
    r1 = write_mesh(_mesh(), p1, fmt="3mf", vertex_colors=COLORS_RGB)
    r2 = write_mesh(_mesh(), p2, fmt="3mf", vertex_colors=COLORS_RGB)
    assert r1.sha256 == r2.sha256


def test_3mf_colors_wrong_shape_raises(tmp_path: Path) -> None:
    bad = np.zeros((2, 3), dtype=np.float64)
    with pytest.raises(WriteError, match="[Ss]hape"):
        write_mesh(_mesh(), tmp_path / "out.3mf", fmt="3mf", vertex_colors=bad)


def test_3mf_colors_nan_raises(tmp_path: Path) -> None:
    bad = COLORS_RGB.copy()
    bad[0, 0] = float("nan")
    with pytest.raises(WriteError, match="[Nn]on-finite"):
        write_mesh(_mesh(), tmp_path / "out.3mf", fmt="3mf", vertex_colors=bad)


def test_3mf_path_traversal_rejected(tmp_path: Path) -> None:
    with pytest.raises(WriteError, match="[Tt]raversal"):
        write_mesh(_mesh(), tmp_path / ".." / "evil.3mf", fmt="3mf")
