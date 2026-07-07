"""Load the bundled config.toml using tomllib (stdlib, Python ≥ 3.11)."""

from __future__ import annotations

import tomllib
from functools import lru_cache
from importlib.resources import files
from typing import Any


@lru_cache(maxsize=1)
def get_config() -> dict[str, Any]:
    """Return the parsed config.toml, cached after first load.

    Uses importlib.resources so the file resolves correctly whether the package
    is installed from a wheel, an editable install, or a zipapp.
    """
    data = files("dsfab").joinpath("config.toml").read_bytes()
    return tomllib.loads(data.decode("utf-8"))


def get_default(key: str) -> Any:
    """Convenience accessor: get_default("target_mm") → 1000.0."""
    return get_config()["defaults"][key]
