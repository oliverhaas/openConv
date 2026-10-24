"""Moments cached in memory and in .npy files, and those that ship with the package (spec Section 9.5)."""

import contextlib
import functools
import multiprocessing
import os
import secrets
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import platformdirs

from openconv.weights.kinds import compute
from openconv.weights.routes import COUNT, CTX, DPS, LOCK, Mp

if TYPE_CHECKING:
    from collections.abc import Iterable

    from openconv.weights.problem import Problem

DIGITS = 50  # round-trips the 136 bits of 40 digits
SHIPPED = "shipped.npz"  # package data: python -m openconv.weights.shipped writes it
_MEMO: dict[str, tuple[tuple[Mp, ...], str]] = {}  # the moments in memory, and whether shipped, cached or computed
GUARD = (
    "prefetch could not run its worker processes: a worker died, for example killed for lack of memory, or the main"
    " module ran prefetch again. Workers import the main module, so a script that calls prefetch at top level needs"
    ' if __name__ == "__main__":'
)
# not fork: a forked worker holds every lock that another thread held, and waits for it forever
START = multiprocessing.get_context("spawn" if sys.platform in ("darwin", "win32") else "forkserver")


def cache_dir() -> Path:
    """$OPENCONV_CACHE_DIR if set, else the user cache directory."""
    return Path(os.environ.get("OPENCONV_CACHE_DIR") or platformdirs.user_cache_dir("openconv"))


def moments(problem: Problem) -> tuple[Mp, ...]:
    """Z_m, m < 20, at 40 digits: from memory, from the package, from the cache files, or computed and stored."""
    key = problem.key
    if key not in _MEMO and not unpack(key) and not load(key):
        store(key, work(problem))
    return _MEMO[key][0]


@functools.cache
def packaged() -> dict[str, np.ndarray]:
    """The moments that ship with the package, by key, read at first use: none if they cannot be read, whatever
    numpy, zipfile, zlib or tokenize raise on a damaged archive."""
    path = resources.files("openconv.weights") / SHIPPED
    try:
        with path.open("rb") as f, np.load(f) as archive:
            return dict(zip((key.decode() for key in archive["keys"]), archive["moments"], strict=True))
    except Exception as err:  # noqa: BLE001
        warnings.warn(f"openconv computes the moments it ships, since it could not read {path}: {err}", stacklevel=2)
        return {}


def unpack(key: str) -> bool:
    """Reads shipped moments into memory: False if the package does not ship them."""
    found = packaged().get(key)
    if found is not None:
        remember(key, [s.decode() for s in found], "shipped")
    return found is not None


def load(key: str) -> bool:
    """Reads the moments from their file into memory: False if there is none, or it cannot be read, whatever numpy
    or tokenize raise on a damaged file."""
    path = cache_dir() / f"{key}.npy"
    if not path.exists():
        return False
    try:
        remember(key, read(path), "cached")
    except Exception as err:  # noqa: BLE001
        warnings.warn(f"openconv recomputes the moments in {path}, which it could not read: {err}", stacklevel=2)
        return False
    return True


def read(path: Path) -> list[str]:
    """The moments in a cache file as decimal strings: COUNT of them, each finite."""
    found = np.load(path)
    if found.shape != (COUNT,) or found.dtype.kind != "U":
        raise ValueError(f"it holds {found.dtype} of shape {found.shape}, not {COUNT} decimal strings")
    with LOCK, CTX.workdps(DPS):
        if not all(CTX.isfinite(CTX.mpf(s)) for s in found):
            raise ValueError("it holds moments that are not finite")
    return [str(s) for s in found]


def work(problem: Problem) -> list[str]:
    """The moments as decimal strings, computed at 40 digits."""
    with LOCK, CTX.workdps(DPS):
        return [CTX.nstr(z, DIGITS) for z in compute(problem)]


def remember(key: str, strings: list[str], origin: str) -> None:
    with LOCK, CTX.workdps(DPS):
        _MEMO[key] = (tuple(CTX.mpf(s) for s in strings), origin)


def origin(key: str) -> str:
    """Where the moments of a problem in memory came from: "shipped", "cached" or "computed"."""
    return _MEMO[key][1]


def store(key: str, strings: list[str]) -> None:
    """Keeps the moments in memory and writes them atomically, a temporary file and then a rename (spec 9.5)."""
    remember(key, strings, "computed")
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
        cause = err.strerror or type(err).__name__  # not the name of the file, so that the default filter warns once
        warnings.warn(
            f"openconv keeps its moments in memory only, since {folder} is not writable: {cause}",
            stacklevel=2,
        )


def prefetch(problems: Iterable[Problem], workers: int | None = None) -> None:
    """Computes the moments that are neither in memory, nor shipped, nor in the cache files, in parallel processes.

    Each result is stored as it arrives, and a failure cancels the problems not yet started. The processes import the
    main module, so a script that calls this at top level needs if __name__ == "__main__".
    """
    missing = {p.key: p for p in problems if p.key not in _MEMO and not unpack(p.key) and not load(p.key)}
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
