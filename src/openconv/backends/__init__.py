"""Backends (spec Section 11): they take targets, sources with quadrature weights and the kernel in t, never a grid."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from openconv.backends.dense import Dense
from openconv.backends.fft import FFT
from openconv.backends.fmm import FMM
from openconv.backends.h2 import H2
from openconv.backends.separable import Separable

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

NAMES = ("auto", "dense", "fmm", "fft", "h2", "separable")
DENSE_LIMIT = 2000  # "auto" takes the dense backend up to n = 2000, and the FMM above


type Curve = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Layout:
    """Targets at t0 + (first + i + theta) h and sources at t0 + j h: the boxes share one basis.

    Parity puts the targets on the right half of a mirrored grid, from its node first (spec 7).
    """

    t0: float
    h: float
    theta: float
    first: int = 0


@dataclass(frozen=True)
class Toeplitz:
    """The same sum as left[i] core((j - first - i - theta) h) right[j]: shared operators, needs a layout (spec 11)."""

    core: Curve
    left: np.ndarray
    right: np.ndarray  # zero where the weights are zero
    offsets: tuple[complex, ...]  # tau(s) - s of each curve, the same at every target
    power: float = 0.0  # left holds y^power: q + 1 for a homogeneous kernel on a log grid, else 0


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
    support: str = "all"  # the kernel's: "all", "r > y" or "r < y"; the maps increase, so r > y where t > s


def check(name: str) -> None:
    """Raises unless this version has a backend of that name, before any planning."""
    if name not in NAMES:
        raise ValueError(f"backend must be one of {', '.join(map(repr, NAMES))}, got {name!r}")


def choose(name: str, points: Points, eps: float) -> Dense | FMM | FFT | H2 | Separable:
    """The backend of that name on the points; "auto" takes the dense one up to DENSE_LIMIT sources, else the FMM."""
    check(name)
    if name == "fft":
        return FFT(points)
    if name == "h2":
        return H2(points, eps)
    if name == "separable":
        return Separable(points, eps)
    if name == "fmm" or (name == "auto" and len(points.sources) > DENSE_LIMIT):
        return FMM(points, eps)
    return Dense(points)
