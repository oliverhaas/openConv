"""Moments cached in memory and in .npy files (spec Section 9.5)."""

import contextlib
import multiprocessing
import os
import secrets
import sys
import warnings
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import platformdirs

from openconv.weights.kinds import compute
from openconv.weights.problem import Problem
from openconv.weights.routes import CTX, DPS, LOCK, Mp

DIGITS = 50  # round-trips the 136 bits of 40 digits
_MEMO: dict[str, list[Mp]] = {}
GUARD = (
    "prefetch could not run its worker processes. They import the main module, so a script that calls prefetch"
    ' at top level needs if __name__ == "__main__":'
)
# not fork: a forked worker holds every lock that another thread held, and waits for it forever
START = multiprocessing.get_context("spawn" if sys.platform in ("darwin", "win32") else "forkserver")


def cache_dir() -> Path:
    """$OPENCONV_CACHE_DIR if set, else the user cache directory."""
    return Path(os.environ.get("OPENCONV_CACHE_DIR") or platformdirs.user_cache_dir("openconv"))


def moments(problem: Problem) -> list[Mp]:
    """Z_m, m < 20, at 40 digits: from memory, from the cache files, or computed and stored."""
    key = problem.key
    if key not in _MEMO and not load(key):
        store(key, work(problem))
    return _MEMO[key]


def load(key: str) -> bool:
    """Reads the moments from their file into memory: False if there is none, or it cannot be read."""
    path = cache_dir() / f"{key}.npy"
    if not os.path.exists(path):  # noqa: PTH110  (Path.exists raises for a folder it may not enter before 3.14)
        return False
    try:
        remember(key, [str(s) for s in np.load(path)])
    except (OSError, ValueError, EOFError) as err:
        warnings.warn(f"openconv recomputes the moments in {path}, which it could not read: {err}", stacklevel=2)
        return False
    return True


def work(problem: Problem) -> list[str]:
    """The moments as decimal strings, computed at 40 digits."""
    with LOCK, CTX.workdps(DPS):
        return [CTX.nstr(z, DIGITS) for z in compute(problem)]


def remember(key: str, strings: list[str]) -> None:
    with LOCK, CTX.workdps(DPS):
        _MEMO[key] = [CTX.mpf(s) for s in strings]


def store(key: str, strings: list[str]) -> None:
    """Keeps the moments in memory and writes them atomically, a temporary file and then a rename (spec 9.5)."""
    remember(key, strings)
    folder = cache_dir()
    temporary = folder / f"{key}.{secrets.token_hex(8)}.tmp"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with temporary.open("xb") as f:  # the umask sets its mode, where tempfile's would be 0o600
            np.save(f, np.array(strings))
        temporary.replace(folder / f"{key}.npy")
    except OSError as err:
        with contextlib.suppress(OSError):
            temporary.unlink()
        warnings.warn(f"openconv keeps its moments in memory only, since {folder} is not writable: {err}", stacklevel=2)


def prefetch(problems: Iterable[Problem], workers: int | None = None) -> None:
    """Computes the moments that are neither in memory nor in the cache files, in parallel processes.

    Each result is stored as it arrives, and a failure cancels the problems not yet started. The processes import the
    main module, so a script that calls this at top level needs if __name__ == "__main__".
    """
    missing = {p.key: p for p in problems if p.key not in _MEMO and not load(p.key)}
    if not missing:
        return
    pool = ProcessPoolExecutor(workers, mp_context=START)
    try:
        futures = {pool.submit(work, p): key for key, p in missing.items()}
        for done in as_completed(futures):
            store(futures[done], done.result())
    except (BrokenProcessPool, ConnectionError) as err:
        raise RuntimeError(GUARD) from err
    finally:
        pool.shutdown(cancel_futures=True)
