"""Backends (spec Section 11): they take targets, sources with quadrature weights and the kernel in t, never a grid."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from openconv.backends.dense import Dense

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

NAMES = ("auto", "dense", "fmm", "fft")
DENSE_LIMIT = 2000  # "auto" takes the dense backend up to n = 2000


@dataclass(frozen=True)
class Points:
    """The sum of weights[j] kernel(targets[i], sources[j]) f[j] over all pairs but the left-out ones (spec 10)."""

    targets: np.ndarray
    sources: np.ndarray
    weights: np.ndarray
    kernel: Callable[[np.ndarray, np.ndarray], np.ndarray]
    left_out: tuple[np.ndarray, np.ndarray]  # rows and columns of the pairs left out on sites


def check(name: str, n: int) -> None:
    """Raises unless this version has a backend of that name for n sources, before any planning."""
    if name not in NAMES:
        raise ValueError(f"backend must be one of {', '.join(map(repr, NAMES))}, got {name!r}")
    if name == "fmm":
        raise NotImplementedError("the FMM backend arrives in M3")
    if name == "fft":
        raise NotImplementedError("the FFT backend arrives in M6")
    if name == "auto" and n > DENSE_LIMIT:
        raise NotImplementedError(
            f'"auto" takes the FMM above n = {DENSE_LIMIT}, which arrives in M3; pass backend="dense" meanwhile',
        )


def choose(name: str, points: Points) -> Dense:
    """The backend of that name on the points; "auto" takes the dense one up to DENSE_LIMIT sources."""
    check(name, len(points.sources))
    return Dense(points)
