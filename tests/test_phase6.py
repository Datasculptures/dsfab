"""Phase 6 tests: write_manifest."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

import dsfab
from dsfab import (
    EXIT_OK,
    EXIT_WATERTIGHT_FAILURE,
    FileRef,
    LegendSpec,
    PrintabilityReport,
    WriteError,
    WriteResult,
    write_manifest,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_FIXED_UTC = "2026-01-15T12:00:00+00:00"
_LEGEND = LegendSpec(name="cividis", domain=(0.0, 1.0), norm="linear", bands=8, units="m")
_REPORT_OK = PrintabilityReport(
    is_watertight=True, is_manifold=True, winding_consistent=True, min_feature_ok=True, details={}
)
_REPORT_FAIL = PrintabilityReport(
    is_watertight=False, is_manifold=True, winding_consistent=True, min_feature_ok=True, details={}
)


def _ref(path: Path) -> FileRef:
    return FileRef(path=path, sha256="a" * 64, bytes=1234)


def _out(path: Path) -> WriteResult:
    return WriteResult(path=path, sha256="b" * 64, fmt="ply", bytes=5678)


def _write(dest: Path, **kwargs: object) -> WriteResult:
    """Call write_manifest with a fixed timestamp and sensible defaults."""
    kw: dict[str, object] = {"tool": "sfs", "inputs": [], "outputs": []}
    kw.update(kwargs)
    with patch("dsfab._manifest._utcnow_iso", return_value=_FIXED_UTC):
        return write_manifest(path=dest, **kw)  # type: ignore[arg-type]


def _load(result: WriteResult) -> dict[str, object]:
    return json.loads(result.path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Version gate
# ---------------------------------------------------------------------------


def test_version_is_at_least_0_1_0() -> None:
    major, minor, patch_v = (int(p) for p in dsfab.__version__.split("."))
    assert (major, minor, patch_v) >= (0, 1, 0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def test_write_manifest_in_public_api() -> None:
    assert callable(dsfab.write_manifest)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------


def test_returns_write_result(tmp_path: Path) -> None:
    assert isinstance(_write(tmp_path / "m.json"), WriteResult)


def test_fmt_is_json(tmp_path: Path) -> None:
    assert _write(tmp_path / "m.json").fmt == "json"


def test_file_exists_after_write(tmp_path: Path) -> None:
    dest = tmp_path / "m.json"
    _write(dest)
    assert dest.exists()


# ---------------------------------------------------------------------------
# Schema structure
# ---------------------------------------------------------------------------


def test_output_is_valid_json(tmp_path: Path) -> None:
    result = _write(tmp_path / "m.json")
    data = _load(result)
    assert isinstance(data, dict)


def test_schema_version_is_1_0(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json"))
    assert data["schema_version"] == "1.0"


def test_tool_field_correct(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json", tool="dts"))
    assert data["tool"] == "dts"


def test_created_utc_is_fixed_timestamp(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json"))
    assert data["created_utc"] == _FIXED_UTC


def test_created_utc_is_string(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json"))
    assert isinstance(data["created_utc"], str)


def test_inputs_empty_list_by_default(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json"))
    assert data["inputs"] == []


def test_outputs_empty_list_by_default(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json"))
    assert data["outputs"] == []


def test_params_empty_dict_by_default(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json"))
    assert data["params"] == {}


def test_tool_fields_empty_dict_by_default(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json"))
    assert data["tool_fields"] == {}


# ---------------------------------------------------------------------------
# Key ordering matches spec
# ---------------------------------------------------------------------------


def test_key_order_schema_version_first(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json"))
    keys = list(data.keys())
    assert keys[0] == "schema_version"


def test_key_order_tool_second(tmp_path: Path) -> None:
    keys = list(_load(_write(tmp_path / "m.json")).keys())
    assert keys[1] == "tool"


def test_key_order_created_utc_third(tmp_path: Path) -> None:
    keys = list(_load(_write(tmp_path / "m.json")).keys())
    assert keys[2] == "created_utc"


def test_key_order_tool_fields_last(tmp_path: Path) -> None:
    data = _load(
        _write(tmp_path / "m.json", colormap=_LEGEND, printability=_REPORT_OK)
    )
    keys = list(data.keys())
    assert keys[-1] == "tool_fields"


def test_key_order_colormap_before_printability(tmp_path: Path) -> None:
    data = _load(
        _write(tmp_path / "m.json", colormap=_LEGEND, printability=_REPORT_OK)
    )
    keys = list(data.keys())
    assert keys.index("colormap") < keys.index("printability")


def test_key_order_printability_before_tool_fields(tmp_path: Path) -> None:
    data = _load(
        _write(tmp_path / "m.json", colormap=_LEGEND, printability=_REPORT_OK)
    )
    keys = list(data.keys())
    assert keys.index("printability") < keys.index("tool_fields")


# ---------------------------------------------------------------------------
# Inputs serialization
# ---------------------------------------------------------------------------


def test_inputs_path_sha256_bytes(tmp_path: Path) -> None:
    ref = _ref(tmp_path / "input.csv")
    data = _load(_write(tmp_path / "m.json", inputs=[ref]))
    assert len(data["inputs"]) == 1  # type: ignore[arg-type]
    entry = data["inputs"][0]  # type: ignore[index]
    assert entry["sha256"] == "a" * 64
    assert entry["bytes"] == 1234
    assert "path" in entry


def test_inputs_no_fmt_field(tmp_path: Path) -> None:
    """Inputs must not carry a fmt key (schema shows path/sha256/bytes only)."""
    ref = _ref(tmp_path / "input.csv")
    data = _load(_write(tmp_path / "m.json", inputs=[ref]))
    assert "fmt" not in data["inputs"][0]  # type: ignore[index]


def test_inputs_multiple_entries(tmp_path: Path) -> None:
    refs = [_ref(tmp_path / f"f{i}.csv") for i in range(3)]
    data = _load(_write(tmp_path / "m.json", inputs=refs))
    assert len(data["inputs"]) == 3  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Outputs serialization
# ---------------------------------------------------------------------------


def test_outputs_path_sha256_fmt_bytes(tmp_path: Path) -> None:
    out = _out(tmp_path / "mesh.ply")
    data = _load(_write(tmp_path / "m.json", outputs=[out]))
    entry = data["outputs"][0]  # type: ignore[index]
    assert entry["sha256"] == "b" * 64
    assert entry["fmt"] == "ply"
    assert entry["bytes"] == 5678
    assert "path" in entry


def test_outputs_multiple_entries(tmp_path: Path) -> None:
    outs = [_out(tmp_path / f"mesh{i}.ply") for i in range(2)]
    data = _load(_write(tmp_path / "m.json", outputs=outs))
    assert len(data["outputs"]) == 2  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Params
# ---------------------------------------------------------------------------


def test_params_preserved(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json", params={"size_mm": 200.0, "bands": 8}))
    assert data["params"] == {"size_mm": 200.0, "bands": 8}


def test_params_unicode_preserved(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json", params={"label": "résumé 日本語"}))
    assert data["params"]["label"] == "résumé 日本語"


# ---------------------------------------------------------------------------
# Colormap
# ---------------------------------------------------------------------------


def test_colormap_present_when_provided(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json", colormap=_LEGEND))
    assert "colormap" in data


def test_colormap_absent_when_none(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json"))
    assert "colormap" not in data


def test_colormap_name(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json", colormap=_LEGEND))
    assert data["colormap"]["name"] == "cividis"  # type: ignore[index]


def test_colormap_domain_as_list(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json", colormap=_LEGEND))
    assert data["colormap"]["domain"] == [0.0, 1.0]  # type: ignore[index]


def test_colormap_norm(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json", colormap=_LEGEND))
    assert data["colormap"]["norm"] == "linear"  # type: ignore[index]


# ---------------------------------------------------------------------------
# Printability
# ---------------------------------------------------------------------------


def test_printability_present_when_provided(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json", printability=_REPORT_OK))
    assert "printability" in data


def test_printability_absent_when_none(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json"))
    assert "printability" not in data


def test_printability_watertight_true_exit_ok(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json", printability=_REPORT_OK))
    p = data["printability"]  # type: ignore[index]
    assert p["is_watertight"] is True
    assert p["exit_code"] == EXIT_OK
    assert p["exit_code"] == 0


def test_printability_watertight_false_exit_watertight_failure(tmp_path: Path) -> None:
    data = _load(_write(tmp_path / "m.json", printability=_REPORT_FAIL))
    p = data["printability"]  # type: ignore[index]
    assert p["is_watertight"] is False
    assert p["exit_code"] == EXIT_WATERTIGHT_FAILURE
    assert p["exit_code"] == 11


# ---------------------------------------------------------------------------
# tool_fields
# ---------------------------------------------------------------------------


def test_tool_fields_preserved_verbatim(tmp_path: Path) -> None:
    fields = {"rod_count": 42, "mst_edges": [1, 2, 3]}
    data = _load(_write(tmp_path / "m.json", tool_fields=fields))
    assert data["tool_fields"] == fields


def test_tool_fields_nested_dict(tmp_path: Path) -> None:
    fields = {"nested": {"a": 1, "b": [2, 3]}}
    data = _load(_write(tmp_path / "m.json", tool_fields=fields))
    assert data["tool_fields"]["nested"]["a"] == 1  # type: ignore[index]


# ---------------------------------------------------------------------------
# WriteResult fields
# ---------------------------------------------------------------------------


def test_write_result_sha256_matches_file(tmp_path: Path) -> None:
    dest = tmp_path / "m.json"
    result = _write(dest)
    assert result.sha256 == dsfab.sha256_file(dest)


def test_write_result_bytes_matches_file(tmp_path: Path) -> None:
    dest = tmp_path / "m.json"
    result = _write(dest)
    assert result.bytes == dest.stat().st_size


def test_write_result_path_is_resolved(tmp_path: Path) -> None:
    dest = tmp_path / "m.json"
    result = _write(dest)
    assert result.path == dest.resolve()


def test_write_result_bytes_positive(tmp_path: Path) -> None:
    assert _write(tmp_path / "m.json").bytes > 0


def test_write_result_sha256_is_64_hex(tmp_path: Path) -> None:
    sha = _write(tmp_path / "m.json").sha256
    assert len(sha) == 64
    assert all(c in "0123456789abcdef" for c in sha)


# ---------------------------------------------------------------------------
# UTF-8 encoding
# ---------------------------------------------------------------------------


def test_utf8_encoding_round_trip(tmp_path: Path) -> None:
    dest = tmp_path / "m.json"
    _write(dest, params={"note": "日本語テスト"})
    raw = dest.read_bytes()
    parsed = json.loads(raw.decode("utf-8"))
    assert parsed["params"]["note"] == "日本語テスト"


# ---------------------------------------------------------------------------
# Golden stability (fixed timestamp → byte-identical output)
# ---------------------------------------------------------------------------


def test_golden_same_inputs_same_bytes(tmp_path: Path) -> None:
    """Identical inputs with fixed timestamp → byte-identical manifest."""
    kw = dict(
        tool="sfs",
        inputs=[_ref(Path("/data/input.csv"))],
        outputs=[_out(Path("/out/mesh.ply"))],
        params={"size_mm": 200.0},
        colormap=_LEGEND,
        printability=_REPORT_OK,
        tool_fields={"extra": 1},
    )
    r1 = _write(tmp_path / "m1.json", **kw)
    r2 = _write(tmp_path / "m2.json", **kw)
    assert r1.sha256 == r2.sha256


# ---------------------------------------------------------------------------
# allow_nan=False — NaN/Inf in params raises WriteError
# ---------------------------------------------------------------------------


def test_nan_in_params_raises_write_error(tmp_path: Path) -> None:
    with pytest.raises(WriteError, match="[Nn]on-serial"):
        _write(tmp_path / "m.json", params={"v": float("nan")})


def test_inf_in_params_raises_write_error(tmp_path: Path) -> None:
    with pytest.raises(WriteError, match="[Nn]on-serial"):
        _write(tmp_path / "m.json", params={"v": float("inf")})


def test_nan_in_tool_fields_raises_write_error(tmp_path: Path) -> None:
    with pytest.raises(WriteError, match="[Nn]on-serial"):
        _write(tmp_path / "m.json", tool_fields={"v": float("nan")})


def test_non_serialisable_tool_fields_raises_write_error(tmp_path: Path) -> None:
    with pytest.raises(WriteError, match="[Nn]on-serial"):
        _write(tmp_path / "m.json", tool_fields={"v": object()})


# ---------------------------------------------------------------------------
# Path traversal
# ---------------------------------------------------------------------------


def test_path_traversal_dotdot_rejected(tmp_path: Path) -> None:
    bad = tmp_path / ".." / "escape.json"
    with pytest.raises(WriteError, match="traversal"):
        _write(bad)


def test_path_traversal_symlink_rejected(tmp_path: Path) -> None:
    from dsfab._manifest import _check_write_path

    dest = tmp_path / "m.json"
    outside = tmp_path.parent / "escaped.json"
    call_count = 0

    def mock_resolve(self: Path) -> Path:
        nonlocal call_count
        call_count += 1
        return outside if call_count == 1 else tmp_path

    with patch.object(Path, "resolve", mock_resolve), pytest.raises(WriteError, match="traversal"):
        _check_write_path(dest)


# ---------------------------------------------------------------------------
# I/O error
# ---------------------------------------------------------------------------


def test_io_error_raises_write_error(tmp_path: Path) -> None:
    bad = tmp_path / "nonexistent_subdir" / "m.json"
    with pytest.raises(WriteError, match="[Ff]ailed"):
        _write(bad)


# ---------------------------------------------------------------------------
# Frozen result
# ---------------------------------------------------------------------------


def test_utcnow_iso_returns_iso_string() -> None:
    """_utcnow_iso() must return a non-empty, parseable ISO 8601 UTC string."""
    import datetime

    from dsfab._manifest import _utcnow_iso

    ts = _utcnow_iso()
    assert isinstance(ts, str) and len(ts) > 0
    # Must be parseable and UTC-aware
    dt = datetime.datetime.fromisoformat(ts)
    assert dt.tzinfo is not None


def test_write_result_is_frozen(tmp_path: Path) -> None:
    from dataclasses import FrozenInstanceError

    result = _write(tmp_path / "m.json")
    with pytest.raises(FrozenInstanceError):
        result.fmt = "xml"  # type: ignore[misc]
