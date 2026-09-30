"""Backends (spec Section 11): they take targets, sources with quadrature weights and the kernel in t, never a grid."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from openconv.backends.dense import Dense

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

NAMES = ("auto", "dense", "fmm", "fft")
DENSE_LIMIT = 2000  # "auto" takes the dense backend up to n = 2000


type Curve = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Layout:
    """Targets at t0 + (i + theta) h and sources at t0 + j h, for i and j below n: the boxes share one basis."""

    t0: float
    h: float
    theta: float


@dataclass(frozen=True)
class Toeplitz:
    """The same sum as left[i] core((j - i - theta) h) right[j]: shared operators, needs a layout (spec 11)."""

    core: Curve
    left: np.ndarray
    right: np.ndarray  # zero where the weights are zero
    offsets: tuple[complex, ...]  # tau(s) - s of each curve, the same at every target


@dataclass(frozen=True)
class Points:
    """The sum of scale[i] kernel(targets[i], sources[j]) weights[j] f[j] over all pairs but the left-out ones."""

    targets: np.ndarray
    sources: np.ndarray
    weights: np.ndarray
    kernel: Callable[[np.ndarray, np.ndarray], np.ndarray]
    left_out: tuple[np.ndarray, np.ndarray]  # rows and columns of the pairs left out on sites
    scale: np.ndarray | None = None  # None for 1
    curves: tuple[Curve, ...] = ()  # tau(s): where the kernel is not smooth in t, at the targets s
    layout: Layout | None = None
    toeplitz: Toeplitz | None = None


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
