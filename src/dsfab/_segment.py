"""Scalar segmentation and legend rendering: the coloured-STL print path."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import matplotlib.cm
import matplotlib.colors
import matplotlib.figure
import numpy as np
import trimesh
import trimesh.visual.color as _color
from matplotlib.backends.backend_agg import FigureCanvasAgg

from dsfab._exceptions import WriteError
from dsfab._sha256 import sha256_file
from dsfab._types import LegendSpec, SegmentResult, WriteResult


def _check_write_path(path: Path) -> Path:
    if ".." in path.parts:
        raise WriteError(f"Path traversal rejected: {path!r}")
    resolved = path.resolve()
    parent_resolved = path.parent.resolve()
    try:
        resolved.relative_to(parent_resolved)
    except ValueError:
        raise WriteError(f"Path traversal rejected (symlink): {path!r}") from None
    return resolved


def segment_by_scalar(
    mesh: trimesh.Trimesh,
    scalars: np.ndarray,
    legend: LegendSpec,
) -> SegmentResult:
    """Partition mesh faces into discrete colour bands by per-vertex scalar value.

    Each of the ``legend.bands`` bands covers an equal-width interval of
    ``legend.domain``.  Every face is assigned to the band whose range contains
    the mean scalar of that face's vertices.  Scalars outside the domain are
    clipped to the nearest band edge before assignment.

    The body for each band contains only the faces that belong to that band.
    Unreferenced vertices are removed so each body is a compact, self-contained
    mesh.  Each body's solid colour is sampled from the ``legend.name`` colormap
    at the band midpoint.  Empty bands produce an empty ``trimesh.Trimesh``.

    **Watertightness:** Band boundaries that cut across geometry produce open
    boundary loops — the resulting bodies are *open shells*, not closed volumes.
    A body is watertight only when its faces happen to form a complete closed
    component (e.g. each band captures a separate disconnected sphere).  For
    the coloured-STL print path the slicer must tolerate open shells, or you
    must cap the cuts externally.

    ``band_edges`` has shape ``(legend.bands + 1,)`` and satisfies
    ``band_edges[0] == legend.domain[0]`` and ``band_edges[-1] == legend.domain[1]``.

    Args:
        mesh: Source mesh.
        scalars: Per-vertex scalar array, shape ``[V]``.  Must be finite.
        legend: Colour / band specification.

    Returns:
        SegmentResult with ``len(bodies) == legend.bands``.

    Raises:
        WriteError: on shape mismatch, non-finite scalars, or invalid domain.
    """
    scalars_f = np.asarray(scalars, dtype=np.float64)
    if scalars_f.ndim != 1 or len(scalars_f) != len(mesh.vertices):
        raise WriteError(
            f"scalars must be shape [V,] with V={len(mesh.vertices)};"
            f" got {scalars_f.shape}"
        )
    if not np.all(np.isfinite(scalars_f)):
        raise WriteError("scalars contains non-finite values")

    domain_lo = float(legend.domain[0])
    domain_hi = float(legend.domain[1])
    if not (math.isfinite(domain_lo) and math.isfinite(domain_hi) and domain_lo < domain_hi):
        raise WriteError(
            f"legend.domain must be a finite increasing interval; got {legend.domain}"
        )

    bands = legend.bands
    band_edges = np.linspace(domain_lo, domain_hi, bands + 1)
    cmap = matplotlib.colormaps[legend.name]

    # Assign each face to a band based on the mean of its vertex scalars.
    clipped = np.clip(scalars_f, domain_lo, domain_hi)
    face_mean = clipped[mesh.faces].mean(axis=1)
    span = domain_hi - domain_lo
    norm_face = (face_mean - domain_lo) / span
    face_band = np.minimum(np.floor(norm_face * bands).astype(int), bands - 1)

    bodies: list[trimesh.Trimesh] = []
    for b in range(bands):
        band_faces = mesh.faces[face_band == b]

        if len(band_faces) == 0:
            bodies.append(trimesh.Trimesh())
            continue

        # Compact: remap to only referenced vertices.
        unique_verts, new_faces_flat = np.unique(band_faces, return_inverse=True)
        new_faces = new_faces_flat.reshape(band_faces.shape)
        body = trimesh.Trimesh(
            vertices=mesh.vertices[unique_verts],
            faces=new_faces,
            process=False,
        )

        # Apply solid colour sampled from colormap at this band's midpoint.
        norm_mid = (b + 0.5) / bands
        rgba = cmap(norm_mid)
        color_u8 = (np.array(rgba) * 255).round().astype(np.uint8)
        body.visual = _color.ColorVisuals(
            mesh=body,
            face_colors=np.tile(color_u8, (len(new_faces), 1)),
        )
        bodies.append(body)

    return SegmentResult(
        bodies=tuple(bodies),
        legend=legend,
        band_edges=band_edges,
    )


def render_legend_png(
    legend: LegendSpec,
    path: Path,
) -> WriteResult:
    """Render a vertical colour-bar legend PNG for ``legend``.

    Uses matplotlib's Agg backend directly (no global state is modified).
    Output is deterministic: same ``legend`` + same matplotlib version → same bytes.

    Path-traversal is checked with the same guard used by ``write_mesh``.

    Args:
        legend: Colour / band specification.
        path: Output PNG path.

    Returns:
        WriteResult(path, sha256, fmt="png", bytes).

    Raises:
        WriteError: on path-traversal, invalid domain, unsupported norm, or I/O failure.
    """
    resolved = _check_write_path(path)

    domain_lo = float(legend.domain[0])
    domain_hi = float(legend.domain[1])
    if not (math.isfinite(domain_lo) and math.isfinite(domain_hi) and domain_lo < domain_hi):
        raise WriteError(
            f"legend.domain must be a finite increasing interval; got {legend.domain}"
        )

    cmap = matplotlib.colormaps[legend.name]

    norm: matplotlib.colors.Normalize
    if legend.norm == "linear":
        norm = matplotlib.colors.Normalize(vmin=domain_lo, vmax=domain_hi)
    else:
        raise WriteError(
            f"Unsupported norm {legend.norm!r}; only 'linear' is implemented."
        )

    fig = matplotlib.figure.Figure(figsize=(2.0, 6.0), dpi=100)
    FigureCanvasAgg(fig)  # attach Agg renderer — does not affect global pyplot state
    ax = fig.add_subplot(111)
    sm = matplotlib.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, orientation="vertical")
    cb.set_label(legend.units)
    ax.set_visible(False)

    try:
        fig.savefig(str(resolved), format="png", dpi=100, bbox_inches="tight")
    except OSError as exc:
        raise WriteError(f"Failed to write {resolved}: {exc}") from exc

    return WriteResult(
        path=resolved,
        sha256=sha256_file(resolved),
        fmt="png",
        bytes=resolved.stat().st_size,
    )
