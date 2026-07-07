"""Printability validation: check mesh for physical fabricability."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import trimesh

from dsfab._config import get_default
from dsfab._exceptions import ConstraintError
from dsfab._types import PrintabilityReport


def validate_printability(
    mesh: trimesh.Trimesh,
    *,
    min_feature_mm: float | None = None,
) -> PrintabilityReport:
    """Check mesh for physical printability.

    Runs four independent checks and returns a PrintabilityReport.  The function
    **never raises** on a failing or degenerate mesh — every trimesh property
    access is wrapped so that unexpected errors produce False rather than an
    exception.

    Checks:
        is_watertight       No open boundary edges (every edge shared by exactly
                            two faces).
        is_manifold         No non-manifold edges (no edge shared by three or
                            more faces).
        winding_consistent  All face normals point consistently inward or outward.
        min_feature_ok      Minimum unique edge length >= ``min_feature_mm``.
                            Edge-length floor is a conservative proxy for feature
                            size; thin-wall detection is deferred.
                            **Caution:** marching-cubes meshes (e.g. SFS KDE
                            isosurfaces) contain very short edges at cell corners
                            by construction, so ``min_feature_ok`` will be False
                            almost always for that output.  Do not gate on it for
                            tessellated organic meshes; use it only for
                            hand-modelled or procedural geometry.

    The ``details`` dict always contains:
        ``min_edge_length_mm``     Actual minimum edge length in the mesh (mm).
        ``min_feature_mm_threshold``  Threshold used for the min-feature check.

    Args:
        mesh: Mesh to inspect.  Assumed to be in millimetres (caller's
            responsibility — typically after ``fit_to_cube`` has been applied).
        min_feature_mm: Minimum allowed edge length in mm.  Must be finite and
            positive.  Defaults to ``min_feature_mm`` in ``config.toml``
            (default 1.0 mm).

    Returns:
        PrintabilityReport with per-check booleans and a ``details`` dict.

    Raises:
        ConstraintError: only if ``min_feature_mm`` is explicitly passed and is
            not finite or not positive.  Mesh quality failures never raise.
    """
    if min_feature_mm is None:
        threshold = float(get_default("min_feature_mm"))
    else:
        if not math.isfinite(min_feature_mm) or min_feature_mm <= 0.0:
            raise ConstraintError(
                f"min_feature_mm must be finite and positive; got {min_feature_mm!r}"
            )
        threshold = float(min_feature_mm)

    try:
        is_watertight = bool(mesh.is_watertight)
    except Exception:
        is_watertight = False

    try:
        # No edge should be shared by more than 2 faces (non-manifold edge).
        edges_sorted = np.sort(mesh.edges, axis=1)
        _, counts = np.unique(edges_sorted, axis=0, return_counts=True)
        is_manifold = bool(np.all(counts <= 2))
    except Exception:
        is_manifold = False

    try:
        winding_consistent = bool(mesh.is_winding_consistent)
    except Exception:
        winding_consistent = False

    try:
        edge_lengths = mesh.edges_unique_length
        min_edge_mm = float(np.min(edge_lengths)) if len(edge_lengths) > 0 else 0.0
        min_feature_ok = min_edge_mm >= threshold
    except Exception:
        min_edge_mm = 0.0
        min_feature_ok = False

    details: dict[str, Any] = {
        "min_edge_length_mm": min_edge_mm,
        "min_feature_mm_threshold": threshold,
    }

    return PrintabilityReport(
        is_watertight=is_watertight,
        is_manifold=is_manifold,
        winding_consistent=winding_consistent,
        min_feature_ok=min_feature_ok,
        details=details,
    )
