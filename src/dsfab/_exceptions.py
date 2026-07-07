"""Typed exception hierarchy. All dsfab errors are DsfabError subclasses."""


class DsfabError(Exception):
    """Base class for all dsfab errors."""


class ConstraintError(DsfabError):
    """fit_to_cube received degenerate input (single point, zero-extent axis)
    or a size/fit bound was violated. Caller maps to EXIT_CONSTRAINT_FAILURE."""


class WriteError(DsfabError):
    """A mesh, PNG, or manifest write failed (I/O error, path-traversal
    rejection, or format-level error)."""


class InputSizeError(DsfabError):
    """Input data exceeds the 500 MB hard limit. Caller maps to
    EXIT_CONSTRAINT_FAILURE."""
