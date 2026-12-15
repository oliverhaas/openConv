"""Backends (spec Section 11): they take targets, sources with quadrature weights and the kernel in t, never a grid."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from openconv._core import OverBudgetError
from openconv.backends.dense import Dense, NotFiniteError
from openconv.backends.exp import Exp
from openconv.backends.fft import FFT
from openconv.backends.fmm import FMM
from openconv.backends.h2 import H2
from openconv.backends.separable import NotProductError, Separable
from openconv.memory import held, size

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

NAMES = ("auto", "dense", "fmm", "fft", "h2", "separable", "exp")
DENSE_LIMIT = 2000  # "auto" takes the dense backend up to n = 2000 in the Python planner
AUTO_MAX_BYTES = 20_000  # the bytes per target that T holds at most under "auto"
PRODUCT = "auto took them because the kernel passed the check"  # what summary says of running sums under "auto"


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


def cap(points: Points) -> int:
    """The bytes T holds at most under "auto": AUTO_MAX_BYTES per target, and no more than the dense matrix."""
    return min(AUTO_MAX_BYTES, 8 * len(points.sources)) * len(points.targets)


def within[T](limit: int, make: Callable[[int], T]) -> T | None:
    """The far field that make builds on a budget of limit bytes, or None where it would hold more."""
    try:
        found = make(limit)
    except OverBudgetError:
        return None
    return found if held(found) <= limit else None


def last[D: Dense](points: Points, dense: Callable[[], D], tried: str) -> D:
    """What "auto" does where the far fields tried pass the cap: the dense matrix if it fits, else ValueError."""
    if 8 * len(points.sources) > AUTO_MAX_BYTES:
        n, limit = len(points.targets), size(AUTO_MAX_BYTES)
        raise ValueError(
            f'T needs more than {limit} per node at n = {n} ({size(cap(points))}) with {tried}, so backend="auto"'
            ' stopped. A larger eps can help, or a grid that resolves the kernel. backend="fmm", "h2" or'
            ' "dense" builds the plan without this limit.',
        )
    backend = dense()
    backend.against = f"auto took it because {tried} would hold more"
    return backend


def choose(name: str, points: Points, eps: float) -> Dense | FMM | FFT | H2 | Separable | Exp:  # noqa: PLR0911
    """The backend of that name on the points; "auto" takes the dense one up to DENSE_LIMIT sources, then automatic."""
    check(name)
    if name == "fft":
        return FFT(points)
    if name == "h2":
        return H2(points, eps)
    if name == "separable":
        return Separable(points, eps)
    if name == "exp":
        return Exp(points, eps)
    if name == "fmm":
        return FMM(points, eps)
    if name == "auto" and len(points.sources) > DENSE_LIMIT:
        return automatic(points, eps)
    return Dense(points)


def automatic(points: Points, eps: float) -> Dense | FMM | Separable:
    """T under "auto" past DENSE_LIMIT sources: running sums where the kernel passes their check, else the FMM within
    the cap, else what last gives. A term that is not finite splits boxes, so past the cap it is named first."""
    bad = None
    try:
        sums = Separable(points, eps)
    except NotProductError:
        pass
    except NotFiniteError as err:
        bad = err
    else:
        sums.against = PRODUCT
        return sums
    fmm = within(cap(points), lambda budget: FMM(points, eps, budget))
    if fmm is None and bad is not None:
        raise bad
    return fmm or last(points, lambda: Dense(points), "the FMM")
