"""The store of solved weights (core design 6.5): the table that ships, then the cache file, then a solve."""

from importlib import resources
from pathlib import Path

SOLVED = "solved.bin"


def shipped() -> Path | None:
    """The table of solved weights in the package."""
    return Path(str(resources.files("openconv.weights") / SOLVED))
