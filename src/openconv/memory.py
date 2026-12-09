"""The bytes a plan holds, as summary prints them and as "auto" weighs its far fields."""

import numpy as np
from scipy import sparse


def held(x: object, seen: set[int] | None = None) -> int:
    """The bytes of the arrays that x holds, each buffer once, however many views share it."""
    seen = set() if seen is None else seen
    while isinstance(x, np.ndarray) and isinstance(x.base, np.ndarray):
        x = x.base
    if id(x) in seen:
        return 0
    seen.add(id(x))
    if isinstance(x, np.ndarray):
        return x.nbytes
    if isinstance(x, sparse.sparray):
        parts = [getattr(x, a) for a in ("data", "indices", "indptr", "coords", "offsets") if hasattr(x, a)]
    elif isinstance(x, (list, tuple)):
        parts = list(x)
    elif isinstance(x, dict):
        parts = list(x.values())
    else:
        parts = list(vars(x).values()) if hasattr(x, "__dict__") else []
    return sum(held(y, seen) for y in parts)


def size(n: int) -> str:
    """A number of bytes as summary prints it."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= scale:
            return f"{n / scale:.3g} {unit}"
    return f"{n} bytes"
