"""dsfab — Datasculptures Fabrication library.

Presentation-agnostic: never prints, never exits, never reads argv.
Returns typed result objects, raises typed exceptions.
The calling tool's CLI maps results → exit codes + stdout.
"""

from dsfab._config import get_config, get_default
from dsfab._constants import EXIT_CONSTRAINT_FAILURE, EXIT_OK, EXIT_WATERTIGHT_FAILURE
from dsfab._exceptions import ConstraintError, DsfabError, InputSizeError, WriteError
from dsfab._fit import fit_to_cube
from dsfab._manifest import write_manifest
from dsfab._printability import validate_printability
from dsfab._segment import render_legend_png, segment_by_scalar
from dsfab._sha256 import sha256_bytes, sha256_file
from dsfab._types import (
    FileRef,
    FitResult,
    LegendSpec,
    PrintabilityReport,
    SegmentResult,
    WriteResult,
)
from dsfab._writers import write_mesh

__version__ = "0.1.0"

__all__ = [
    # exit-code constants
    "EXIT_OK",
    "EXIT_WATERTIGHT_FAILURE",
    "EXIT_CONSTRAINT_FAILURE",
    # exceptions
    "DsfabError",
    "ConstraintError",
    "WriteError",
    "InputSizeError",
    # value types
    "WriteResult",
    "FitResult",
    "PrintabilityReport",
    "SegmentResult",
    "LegendSpec",
    "FileRef",
    # mesh writers
    "write_mesh",
    # constraint-fitting
    "fit_to_cube",
    # printability
    "validate_printability",
    # segmentation
    "segment_by_scalar",
    "render_legend_png",
    # manifest
    "write_manifest",
    # helpers
    "sha256_file",
    "sha256_bytes",
    "get_config",
    "get_default",
]
