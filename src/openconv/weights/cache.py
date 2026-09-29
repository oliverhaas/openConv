"""Moments cached in memory and in .npy files (spec Section 9.5)."""

import os
import tempfile
import warnings
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import platformdirs

from openconv.weights.kinds import compute
from openconv.weights.problem import Problem
from openconv.weights.routes import CTX, DPS, Mp

DIGITS = 50  # round-trips the 136 bits of 40 digits
_MEMO: dict[str, list[Mp]] = {}
GUARD = (
    "prefetch could not run its worker processes. They import the main module, so a script that calls prefetch"
    ' at top level needs if __name__ == "__main__":'
)


def cache_dir() -> Path:
    """$OPENCONV_CACHE_DIR if set, else the user cache directory."""
    return Path(os.environ.get("OPENCONV_CACHE_DIR") or platformdirs.user_cache_dir("openconv"))


def moments(problem: Problem) -> list[Mp]:
    """Z_m, m < 20, at 40 digits: from memory, from the cache files, or computed and stored."""
    key = problem.key
    if key not in _MEMO:
        path = cache_dir() / f"{key}.npy"
        if path.exists():
            remember(key, [str(s) for s in np.load(path)])
        else:
            store(key, work(problem))
    return _MEMO[key]


def work(problem: Problem) -> list[str]:
    """The moments as decimal strings, computed at 40 digits."""
    with CTX.workdps(DPS):
        return [CTX.nstr(z, DIGITS) for z in compute(problem)]


def remember(key: str, strings: list[str]) -> None:
    with CTX.workdps(DPS):
        _MEMO[key] = [CTX.mpf(s) for s in strings]


def store(key: str, strings: list[str]) -> None:
    """Keeps the moments in memory and writes them atomically, a temporary file and then a rename (spec 9.5)."""
    remember(key, strings)
    folder = cache_dir()
    temporary = None
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as f:
            temporary = Path(f.name)
            np.save(f, np.array(strings))
        temporary.replace(folder / f"{key}.npy")
    except OSError as err:
        if temporary:
            temporary.unlink(missing_ok=True)
        warnings.warn(f"openconv keeps its moments in memory only, since {folder} is not writable: {err}", stacklevel=2)


def prefetch(problems: Iterable[Problem], workers: int | None = None) -> None:
    """Computes the moments that are neither in memory nor in the cache files, in parallel processes.

    The processes import the main module, so a script that calls this at top level needs if __name__ == "__main__".
    """
    missing = {p.key: p for p in problems if p.key not in _MEMO and not (cache_dir() / f"{p.key}.npy").exists()}
    if not missing:
        return
    try:
        with ProcessPoolExecutor(workers) as pool:
            found = list(pool.map(work, missing.values()))
    except (BrokenProcessPool, ConnectionError) as err:
        raise RuntimeError(GUARD) from err
    for key, strings in zip(missing, found, strict=True):
        store(key, strings)
