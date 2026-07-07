"""SHA-256 helpers used throughout dsfab for provenance recording."""

import hashlib
from pathlib import Path

_CHUNK = 65536  # 64 KiB read chunks for streaming file hashing


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of a file, streaming in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of in-memory bytes."""
    return hashlib.sha256(data).hexdigest()
