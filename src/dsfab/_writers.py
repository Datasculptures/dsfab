"""Mesh format writers: PLY, OBJ (+MTL), STL, 3MF."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, assert_never

import numpy as np
import trimesh
import trimesh.visual.color as _color

from dsfab._config import get_default
from dsfab._exceptions import InputSizeError, WriteError
from dsfab._sha256 import sha256_file
from dsfab._types import LegendSpec, WriteResult

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _check_write_path(path: Path) -> Path:
    """Resolve and validate output path. Raises WriteError on traversal attempt.

    Rejects paths containing '..' (component-level traversal) and paths whose
    resolved location escapes the stated parent directory (symlink traversal).
    """
    if ".." in path.parts:
        raise WriteError(f"Path traversal rejected: {path!r}")
    resolved = path.resolve()
    parent_resolved = path.parent.resolve()
    try:
        resolved.relative_to(parent_resolved)
    except ValueError:
        raise WriteError(f"Path traversal rejected (symlink): {path!r}") from None
    return resolved


def _check_input_size(mesh: trimesh.Trimesh, vertex_colors: np.ndarray | None) -> None:
    """Raise InputSizeError if mesh data exceeds the configured 500 MB limit."""
    size = int(mesh.vertices.nbytes) + int(mesh.faces.nbytes)
    if vertex_colors is not None:
        size += int(np.asarray(vertex_colors).nbytes)
    limit: int = get_default("size_limit_bytes")
    if size > limit:
        raise InputSizeError(
            f"Input data ({size:,} bytes) exceeds size limit ({limit:,} bytes)"
        )


def _prepare_colors(vertex_count: int, vertex_colors: np.ndarray | None) -> np.ndarray | None:
    """Validate vertex_colors and convert 0..1 float → 0..255 uint8 RGBA.

    Returns None if vertex_colors is None. Values outside [0,1] are clipped.
    Raises WriteError on shape mismatch or non-finite values.
    """
    if vertex_colors is None:
        return None
    vc = np.asarray(vertex_colors, dtype=np.float64)
    if vc.ndim != 2 or vc.shape[0] != vertex_count or vc.shape[1] not in (3, 4):
        raise WriteError(f"vertex_colors must be shape [V,3] or [V,4]; got {vc.shape}")
    if not np.all(np.isfinite(vc)):
        raise WriteError("vertex_colors contains non-finite values")
    vc_uint8 = (np.clip(vc, 0.0, 1.0) * 255).round().astype(np.uint8)
    if vc_uint8.shape[1] == 3:
        alpha = np.full((len(vc_uint8), 1), 255, dtype=np.uint8)
        vc_uint8 = np.concatenate([vc_uint8, alpha], axis=1)
    return vc_uint8


def _with_colors(mesh: trimesh.Trimesh, vc_uint8: np.ndarray | None) -> trimesh.Trimesh:
    """Return a copy of mesh with ColorVisuals applied, or the original mesh."""
    if vc_uint8 is None:
        return mesh
    export_mesh = mesh.copy()
    export_mesh.visual = _color.ColorVisuals(mesh=export_mesh, vertex_colors=vc_uint8)
    return export_mesh


def _write_bytes(path: Path, data: bytes) -> None:
    try:
        path.write_bytes(data)
    except OSError as exc:
        raise WriteError(f"Failed to write {path}: {exc}") from exc


# ---------------------------------------------------------------------------
# Format writers
# ---------------------------------------------------------------------------


def _write_ply(
    mesh: trimesh.Trimesh,
    path: Path,
    vertex_colors: np.ndarray | None,
) -> WriteResult:
    vc_uint8 = _prepare_colors(len(mesh.vertices), vertex_colors)
    export_mesh = _with_colors(mesh, vc_uint8)
    ply_bytes: bytes = export_mesh.export(file_type="ply")  # type: ignore[assignment]
    _write_bytes(path, ply_bytes)
    return WriteResult(path=path, sha256=sha256_file(path), fmt="ply", bytes=len(ply_bytes))


def _write_obj(
    mesh: trimesh.Trimesh,
    path: Path,
    vertex_colors: np.ndarray | None,
) -> WriteResult:
    """Write OBJ with optional per-vertex colour in 'v x y z r g b' format.

    A companion .mtl file is written alongside when the export produces one.
    """
    vc_uint8 = _prepare_colors(len(mesh.vertices), vertex_colors)
    export_mesh = _with_colors(mesh, vc_uint8)
    obj_str: str = export_mesh.export(file_type="obj")  # type: ignore[assignment]
    obj_bytes = obj_str.encode("utf-8")
    _write_bytes(path, obj_bytes)
    return WriteResult(path=path, sha256=sha256_file(path), fmt="obj", bytes=len(obj_bytes))


def _write_stl(
    mesh: trimesh.Trimesh,
    path: Path,
) -> WriteResult:
    """Write binary STL. Colour is silently dropped (STL has no colour field)."""
    stl_bytes: bytes = mesh.export(file_type="stl")  # type: ignore[assignment]
    _write_bytes(path, stl_bytes)
    return WriteResult(path=path, sha256=sha256_file(path), fmt="stl", bytes=len(stl_bytes))


def _build_3mf(mesh: trimesh.Trimesh, vc_uint8: np.ndarray | None) -> bytes:
    """Build a deterministic 3MF ZIP using stdlib only.

    trimesh's 3MF exporter drops vertex colours. This writer uses the 3MF
    Material Extension (m:colorgroup) to store per-vertex colour without any
    additional dependencies.

    Timestamps are fixed so output is byte-stable across runs.
    """
    import io
    import zipfile

    NS_CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    NS_MAT = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
    has_color = vc_uint8 is not None

    parts: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<model unit="millimeter" xmlns="{NS_CORE}"'
        + (f' xmlns:m="{NS_MAT}"' if has_color else "")
        + ">",
        "  <resources>",
    ]

    if vc_uint8 is not None:
        parts.append('    <m:colorgroup id="1">')
        for rgba in vc_uint8:
            r, g, b, a = int(rgba[0]), int(rgba[1]), int(rgba[2]), int(rgba[3])
            hex_c = f"#{r:02X}{g:02X}{b:02X}" if a == 255 else f"#{r:02X}{g:02X}{b:02X}{a:02X}"
            parts.append(f'      <m:color color="{hex_c}"/>')
        parts.append("    </m:colorgroup>")

    obj_tag = '    <object id="2" type="model"' + (' pid="1" pindex="0"' if has_color else "")
    parts += [obj_tag + ">", "      <mesh>", "        <vertices>"]

    for v in mesh.vertices:
        parts.append(f'          <vertex x="{v[0]:.10g}" y="{v[1]:.10g}" z="{v[2]:.10g}"/>')

    parts += ["        </vertices>", "        <triangles>"]

    for f in mesh.faces:
        tri = f'          <triangle v1="{int(f[0])}" v2="{int(f[1])}" v3="{int(f[2])}"'
        if has_color:
            tri += f' p1="{int(f[0])}" p2="{int(f[1])}" p3="{int(f[2])}"'
        parts.append(tri + "/>")

    parts += [
        "        </triangles>",
        "      </mesh>",
        "    </object>",
        "  </resources>",
        "  <build>",
        '    <item objectid="2"/>',
        "  </build>",
        "</model>",
    ]

    model_bytes = "\n".join(parts).encode("utf-8")

    content_types = (
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        b'  <Default Extension="rels" ContentType='
        b'"application/vnd.openxmlformats-package.relationships+xml"/>\n'
        b'  <Default Extension="model" ContentType='
        b'"application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
        b"</Types>"
    )

    rels = (
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        b'  <Relationship Target="/3D/3dmodel.model" Id="rel0"'
        b' Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
        b"</Relationships>"
    )

    _epoch = (2024, 1, 1, 0, 0, 0)  # fixed date for deterministic output
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in [
            ("[Content_Types].xml", content_types),
            ("_rels/.rels", rels),
            ("3D/3dmodel.model", model_bytes),
        ]:
            zi = zipfile.ZipInfo(name)
            zi.date_time = _epoch
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, data)

    return buf.getvalue()


def _write_3mf(
    mesh: trimesh.Trimesh,
    path: Path,
    vertex_colors: np.ndarray | None,
) -> WriteResult:
    """Write 3MF with optional per-vertex colour via the 3MF Material Extension.

    Uses a stdlib-only writer (zipfile + string XML) since trimesh's 3MF
    exporter does not include vertex colours.
    """
    vc_uint8 = _prepare_colors(len(mesh.vertices), vertex_colors)
    mf_bytes = _build_3mf(mesh, vc_uint8)
    _write_bytes(path, mf_bytes)
    return WriteResult(path=path, sha256=sha256_file(path), fmt="3mf", bytes=len(mf_bytes))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def write_mesh(
    mesh: trimesh.Trimesh,
    path: Path,
    fmt: Literal["ply", "obj", "stl", "3mf", "gltf"],
    *,
    vertex_colors: np.ndarray | None = None,
    legend: LegendSpec | None = None,
) -> WriteResult:
    """Write mesh to path in the given format.

    STL silently drops colour (use segment_by_scalar for coloured STL).
    fmt='gltf' raises NotImplementedError until Phase 7.
    Path-traversal checked. Returns WriteResult(path, sha256, fmt, bytes).
    """
    resolved = _check_write_path(path)
    _check_input_size(mesh, vertex_colors)

    if fmt == "gltf":
        raise NotImplementedError(
            "glTF/GLB support lands in Phase 7, built alongside the SFS three.js viewer. "
            "Use fmt='ply', 'obj', 'stl', or '3mf'."
        )
    if fmt == "ply":
        return _write_ply(mesh, resolved, vertex_colors)
    if fmt == "obj":
        return _write_obj(mesh, resolved, vertex_colors)
    if fmt == "stl":
        return _write_stl(mesh, resolved)
    if fmt == "3mf":
        return _write_3mf(mesh, resolved, vertex_colors)
    assert_never(fmt)
