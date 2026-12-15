"""The bytes a plan holds, as summary prints them and as "auto" weighs its far fields."""

import numpy as np
from scipy import sparse

from openconv._core import OverBudgetError


class Budget:
    """The limit on the bytes of an FMM, checked as it builds; None for no limit."""

    def __init__(self, limit: int | None) -> None:
        self.limit, self.used = limit, 0

    def take(self, n: int) -> None:
        """Counts n more bytes; OverBudgetError past the limit."""
        self.used += n
        self.reserve(0)

    def reserve(self, n: int) -> None:
        """OverBudgetError where n more bytes, still to come, would pass the limit."""
        if self.limit is not None and self.used + n > self.limit:
            raise OverBudgetError(self.used + n)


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
