"""Provenance manifest writer — schema v1.0."""

from __future__ import annotations

import datetime
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dsfab._constants import EXIT_OK, EXIT_WATERTIGHT_FAILURE
from dsfab._exceptions import WriteError
from dsfab._sha256 import sha256_file
from dsfab._types import FileRef, LegendSpec, PrintabilityReport, WriteResult


def _utcnow_iso() -> str:
    return datetime.datetime.now(tz=datetime.UTC).isoformat()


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


def write_manifest(
    *,
    path: Path,
    tool: str,
    inputs: Sequence[FileRef],
    outputs: Sequence[WriteResult],
    params: Mapping[str, Any] | None = None,
    colormap: LegendSpec | None = None,
    printability: PrintabilityReport | None = None,
    tool_fields: Mapping[str, Any] | None = None,
) -> WriteResult:
    """Write a provenance manifest JSON file (schema v1.0).

    Key ordering follows the schema: schema_version → tool → created_utc →
    inputs → outputs → params → colormap? → printability? → tool_fields.
    ``colormap`` and ``printability`` are omitted entirely when ``None``.
    ``tool_fields`` is written verbatim and never parsed by dsfab.

    Args:
        path: Destination path for the manifest (must not traverse outside parent).
        tool: Tool identifier string (e.g. ``"sfs"``).
        inputs: Input file references (path, sha256, bytes).
        outputs: Output file results (path, sha256, fmt, bytes).
        params: Tool parameters written verbatim.
        colormap: Colour-map specification, serialised as name/domain/norm.
        printability: Printability report; ``exit_code`` is derived automatically.
        tool_fields: Arbitrary tool-specific data, written verbatim.

    Returns:
        WriteResult for the manifest file itself (fmt="json").

    Raises:
        WriteError: on path-traversal, non-serialisable data, or I/O failure.
    """
    resolved = _check_write_path(path)

    doc: dict[str, Any] = {
        "schema_version": "1.0",
        "tool": tool,
        "created_utc": _utcnow_iso(),
        "inputs": [
            {"path": str(ref.path), "sha256": ref.sha256, "bytes": ref.bytes}
            for ref in inputs
        ],
        "outputs": [
            {"path": str(r.path), "sha256": r.sha256, "fmt": r.fmt, "bytes": r.bytes}
            for r in outputs
        ],
        "params": dict(params) if params is not None else {},
    }

    if colormap is not None:
        doc["colormap"] = {
            "name": colormap.name,
            "domain": list(colormap.domain),
            "norm": colormap.norm,
        }

    if printability is not None:
        exit_code = EXIT_OK if printability.is_watertight else EXIT_WATERTIGHT_FAILURE
        doc["printability"] = {
            "is_watertight": printability.is_watertight,
            "exit_code": exit_code,
        }

    doc["tool_fields"] = dict(tool_fields) if tool_fields is not None else {}

    try:
        text = json.dumps(doc, allow_nan=False, indent=2)
    except (ValueError, TypeError) as exc:
        raise WriteError(f"Manifest contains non-serialisable data: {exc}") from exc

    try:
        resolved.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise WriteError(f"Failed to write manifest {resolved}: {exc}") from exc

    return WriteResult(
        path=resolved,
        sha256=sha256_file(resolved),
        fmt="json",
        bytes=resolved.stat().st_size,
    )
