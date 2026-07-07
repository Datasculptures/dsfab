"""Phase 0 smoke tests: imports, constants, exceptions, types, sha256, config."""

from __future__ import annotations

import hashlib
import math
import tempfile
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import dsfab
from dsfab import (
    EXIT_CONSTRAINT_FAILURE,
    EXIT_OK,
    EXIT_WATERTIGHT_FAILURE,
    ConstraintError,
    DsfabError,
    FileRef,
    InputSizeError,
    LegendSpec,
    PrintabilityReport,
    WriteError,
    WriteResult,
    get_config,
    get_default,
    sha256_bytes,
    sha256_file,
)

# ---------------------------------------------------------------------------
# Version
# ---------------------------------------------------------------------------


def test_version_string() -> None:
    parts = dsfab.__version__.split(".")
    assert len(parts) == 3 and all(p.isdigit() for p in parts)


# ---------------------------------------------------------------------------
# Exit-code constants
# ---------------------------------------------------------------------------


def test_exit_ok_is_zero() -> None:
    assert EXIT_OK == 0


def test_exit_watertight_failure() -> None:
    assert EXIT_WATERTIGHT_FAILURE == 11


def test_exit_constraint_failure() -> None:
    assert EXIT_CONSTRAINT_FAILURE == 12


def test_exit_codes_are_ints() -> None:
    assert isinstance(EXIT_OK, int)
    assert isinstance(EXIT_WATERTIGHT_FAILURE, int)
    assert isinstance(EXIT_CONSTRAINT_FAILURE, int)


def test_exit_codes_distinct() -> None:
    codes = [EXIT_OK, EXIT_WATERTIGHT_FAILURE, EXIT_CONSTRAINT_FAILURE]
    assert len(codes) == len(set(codes))


# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------


def test_dsfab_error_is_exception() -> None:
    assert issubclass(DsfabError, Exception)


def test_constraint_error_is_dsfab_error() -> None:
    assert issubclass(ConstraintError, DsfabError)


def test_write_error_is_dsfab_error() -> None:
    assert issubclass(WriteError, DsfabError)


def test_input_size_error_is_dsfab_error() -> None:
    assert issubclass(InputSizeError, DsfabError)


def test_exception_subclasses_are_distinct() -> None:
    assert ConstraintError is not WriteError
    assert ConstraintError is not InputSizeError
    assert WriteError is not InputSizeError


def test_constraint_error_raise_catch() -> None:
    with pytest.raises(DsfabError):
        raise ConstraintError("zero-extent axis")


def test_write_error_raise_catch() -> None:
    with pytest.raises(DsfabError):
        raise WriteError("disk full")


def test_input_size_error_raise_catch() -> None:
    with pytest.raises(DsfabError):
        raise InputSizeError("exceeds 500 MB")


# ---------------------------------------------------------------------------
# Value dataclasses — WriteResult
# ---------------------------------------------------------------------------


def test_write_result_fields() -> None:
    r = WriteResult(path=Path("/tmp/out.ply"), sha256="abc", fmt="ply", bytes=42)
    assert r.path == Path("/tmp/out.ply")
    assert r.sha256 == "abc"
    assert r.fmt == "ply"
    assert r.bytes == 42


def test_write_result_frozen() -> None:
    r = WriteResult(path=Path("/tmp/out.ply"), sha256="abc", fmt="ply", bytes=42)
    with pytest.raises(FrozenInstanceError):
        r.bytes = 99  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Value dataclasses — FileRef
# ---------------------------------------------------------------------------


def test_file_ref_defaults() -> None:
    ref = FileRef(path=Path("/tmp/mesh.ply"), sha256="deadbeef", bytes=1024)
    assert ref.fmt is None


def test_file_ref_with_fmt() -> None:
    ref = FileRef(path=Path("/tmp/mesh.ply"), sha256="deadbeef", bytes=1024, fmt="ply")
    assert ref.fmt == "ply"


def test_file_ref_frozen() -> None:
    ref = FileRef(path=Path("/tmp/x"), sha256="x", bytes=0)
    with pytest.raises(FrozenInstanceError):
        ref.bytes = 1  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Value dataclasses — LegendSpec
# ---------------------------------------------------------------------------


def test_legend_spec_fields() -> None:
    spec = LegendSpec(name="cividis", domain=(0.0, 1.0), norm="linear", bands=5, units="conf")
    assert spec.name == "cividis"
    assert spec.domain == (0.0, 1.0)
    assert spec.norm == "linear"
    assert spec.bands == 5
    assert spec.units == "conf"


def test_legend_spec_frozen() -> None:
    spec = LegendSpec(name="cividis", domain=(0.0, 1.0), norm="linear", bands=5, units="")
    with pytest.raises(FrozenInstanceError):
        spec.bands = 10  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Value dataclasses — PrintabilityReport
# ---------------------------------------------------------------------------


def test_printability_report_fields() -> None:
    r = PrintabilityReport(
        is_watertight=True,
        is_manifold=True,
        winding_consistent=True,
        min_feature_ok=True,
        details={},
    )
    assert r.is_watertight is True
    assert r.details == {}


def test_printability_report_failing_mesh() -> None:
    r = PrintabilityReport(
        is_watertight=False,
        is_manifold=False,
        winding_consistent=True,
        min_feature_ok=True,
        details={"open_boundary_edges": 3},
    )
    assert r.is_watertight is False
    assert r.details["open_boundary_edges"] == 3


# ---------------------------------------------------------------------------
# SHA-256 helpers
# ---------------------------------------------------------------------------


def test_sha256_bytes_known_value() -> None:
    # echo -n "hello" | sha256sum
    expected = hashlib.sha256(b"hello").hexdigest()
    assert sha256_bytes(b"hello") == expected


def test_sha256_bytes_empty() -> None:
    assert sha256_bytes(b"") == hashlib.sha256(b"").hexdigest()


def test_sha256_bytes_is_lowercase_hex() -> None:
    result = sha256_bytes(b"test")
    assert result == result.lower()
    assert len(result) == 64
    assert all(c in "0123456789abcdef" for c in result)


def test_sha256_file_matches_bytes() -> None:
    data = b"dsfab phase 0 golden"
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(data)
        p = Path(f.name)
    try:
        assert sha256_file(p) == sha256_bytes(data)
    finally:
        p.unlink()


def test_sha256_file_large_streaming() -> None:
    """Verify streaming hash matches in-memory hash for a multi-chunk payload."""
    data = b"x" * (200 * 1024)  # 200 KiB — forces multiple 64 KiB chunks
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(data)
        p = Path(f.name)
    try:
        assert sha256_file(p) == sha256_bytes(data)
    finally:
        p.unlink()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_get_config_returns_dict() -> None:
    cfg = get_config()
    assert isinstance(cfg, dict)
    assert "defaults" in cfg


def test_config_defaults_present() -> None:
    defaults = get_config()["defaults"]
    assert "target_mm" in defaults
    assert "min_feature_mm" in defaults
    assert "colormap" in defaults
    assert "size_limit_bytes" in defaults


def test_config_target_mm() -> None:
    assert get_default("target_mm") == 1000.0


def test_config_min_feature_mm() -> None:
    assert get_default("min_feature_mm") == 1.0


def test_config_colormap_is_cividis() -> None:
    assert get_default("colormap") == "cividis"


def test_config_size_limit_is_500mb() -> None:
    limit = get_default("size_limit_bytes")
    assert limit == 500 * 1024 * 1024


def test_config_size_limit_is_finite() -> None:
    assert math.isfinite(get_default("size_limit_bytes"))


def test_config_cached() -> None:
    """get_config must return the same dict object on repeated calls."""
    assert get_config() is get_config()
