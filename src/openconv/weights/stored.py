"""The store of solved weights (core design 6.5): the table that ships, then the cache file, then a solve."""

import os
from pathlib import Path
from typing import TYPE_CHECKING

from openconv._core.store import Store
from openconv.weights import cache

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

PURE = os.environ.get("OPENCONV_PURE") == "1"  # the Python reference: every weight solved afresh, nothing stored
SOLVED = "solved.bin"
_STORES: dict[Path, Store] = {}  # by cache folder
_SHIPPED: dict[Path | None, Store] = {}  # the shipped table alone, for pure mode


def shipped() -> Path | None:
    """The table of solved weights in the package."""
    return Path(__file__).with_name(SOLVED)


def store() -> Store | None:
    """The store of the cache folder, made at the first call for that folder; None in pure mode."""
    if PURE:
        return None
    folder = cache.cache_dir()
    if folder not in _STORES:
        _STORES[folder] = Store(shipped(), folder)
    return _STORES[folder]


def ships(key: bytes) -> bool:
    """Whether the table of solved weights in the package holds the record under key, in pure mode too."""
    into = store()
    if into is None:
        path = shipped()
        if path not in _SHIPPED:
            _SHIPPED[path] = Store(path, None)
        into = _SHIPPED[path]
    return into.origin(key) == "shipped"


def solved(
    key: bytes,
    compute: Callable[[], tuple[tuple[int, ...], np.ndarray]],
) -> tuple[tuple[int, ...], np.ndarray]:
    """The record under key: from the store, else computed and put there."""
    found = None if (into := store()) is None else into.get(key)
    if found is None:
        found = compute()
        if into is not None:
            into.put(key, *found)
    return found


def origin(key: bytes | None) -> str:
    """Where the record under key came from: "computed" in pure mode, for None and for records the store did not keep."""
    found = None if key is None or (into := store()) is None else into.origin(key)
    return found or "computed"
