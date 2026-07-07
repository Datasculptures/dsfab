"""Frozen value dataclasses — the return types of every public dsfab function."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import trimesh


# ---------------------------------------------------------------------------
# Write / file references
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WriteResult:
    """Returned by write_mesh, render_legend_png, write_manifest."""

    path: Path
    sha256: str  # lowercase hex SHA-256 of the written file
    fmt: str  # format string: "ply", "obj", "stl", "3mf", "png", "json"
    bytes: int  # written file size in bytes — matches JSON manifest field name


@dataclass(frozen=True)
class FileRef:
    """Reference to an input or output file recorded in a manifest."""

    path: Path
    sha256: str
    bytes: int  # file size in bytes — matches JSON manifest field name
    fmt: str | None = None


# ---------------------------------------------------------------------------
# Constraint-fitting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FitResult:
    """Returned by fit_to_cube."""

    scale_factor: float
    transform: np.ndarray  # shape (4, 4) homogeneous transform, float64
    source_extents_mm: np.ndarray  # shape (3,) — axis-aligned bounding box of input
    target_mm: float

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FitResult):
            return NotImplemented
        return (
            self.scale_factor == other.scale_factor
            and np.array_equal(self.transform, other.transform)
            and np.array_equal(self.source_extents_mm, other.source_extents_mm)
            and self.target_mm == other.target_mm
        )

    def __hash__(self) -> int:
        raise TypeError("FitResult is not hashable (contains numpy arrays)")


# ---------------------------------------------------------------------------
# Printability
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrintabilityReport:
    """Returned by validate_printability. Pure inspection — never mutates."""

    is_watertight: bool
    is_manifold: bool
    winding_consistent: bool
    min_feature_ok: bool
    details: dict[str, Any]  # free-form per-check detail dict


# ---------------------------------------------------------------------------
# Colour / segmentation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LegendSpec:
    """Colour-legend description passed to render_legend_png and returned
    by segment_by_scalar."""

    name: str  # colormap name, e.g. "cividis"
    domain: tuple[float, float]  # scalar domain, e.g. (0.0, 1.0)
    norm: str  # "linear" | "log"
    bands: int  # number of discrete bands
    units: str  # label string for the legend axis


@dataclass(frozen=True)
class SegmentResult:
    """Returned by segment_by_scalar."""

    bodies: tuple[trimesh.Trimesh, ...]  # one independently-watertight body per band
    legend: LegendSpec
    band_edges: np.ndarray  # shape (bands+1,) — scalar value at each band edge

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SegmentResult):
            return NotImplemented
        return (
            self.bodies == other.bodies
            and self.legend == other.legend
            and np.array_equal(self.band_edges, other.band_edges)
        )

    def __hash__(self) -> int:
        raise TypeError("SegmentResult is not hashable (contains numpy arrays)")
