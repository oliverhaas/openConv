"""Grids (spec Section 7): nodes t_j = t0 + j h, uniform in t, and points r_j = phi(t_j) under a map."""

import math
import operator
from collections.abc import Callable
from dataclasses import Field, dataclass, field, replace
from typing import Any, ClassVar, Self

import numpy as np
from scipy.special import exprel

type Function = Callable[..., np.ndarray]

MIN_NODES = 2


@dataclass(frozen=True)
class Map:
    """r = phi(t) with phi', its inverse and the difference quotient, vectorized and complex-capable (spec 7)."""

    phi: Function
    dphi: Function
    inverse: Function
    quotient: Function | None = None

    def ratio(self, t: np.ndarray, tau: np.ndarray) -> np.ndarray:
        """(phi(t) - phi(tau)) / (t - tau) for real t and tau, and phi'(tau) where they meet."""
        if self.quotient is not None:
            return self.quotient(t, tau)
        t, tau = np.broadcast_arrays(np.asarray(t, float), np.asarray(tau, float))
        d = t - tau
        meet = np.abs(d) <= 1e-12 * np.maximum(1.0, np.abs(tau))
        with np.errstate(all="ignore"):
            q = (self.phi(t) - self.phi(tau)) / np.where(meet, 1.0, d)
        return np.where(meet, self.dphi(tau), q)


def _real(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, float)


def _sinhc(x: np.ndarray) -> np.ndarray:
    return (exprel(x) + exprel(-x)) / 2


def _log(z: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.emath.log(z)


def _log1p(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z)
    with np.errstate(divide="ignore"):
        return np.log1p(z.astype(complex)) if np.iscomplexobj(z) or np.any(z < -1) else np.log1p(z)


def linear() -> Map:
    """phi(t) = t."""
    return Map(
        phi=np.asarray,
        dphi=lambda t: np.ones(np.shape(t)),
        inverse=np.asarray,
        quotient=lambda t, tau: np.ones(np.broadcast_shapes(np.shape(t), np.shape(tau))),
    )


def exponential(r0: float) -> Map:
    """phi(t) = r0 e^t."""
    return Map(
        phi=lambda t: r0 * np.exp(t),
        dphi=lambda t: r0 * np.exp(t),
        inverse=lambda r: _log(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.exp(_real(tau)) * exprel(_real(t) - _real(tau)),
    )


def hyperbolic(r0: float) -> Map:
    """phi(t) = r0 sinh t."""
    return Map(
        phi=lambda t: r0 * np.sinh(t),
        dphi=lambda t: r0 * np.cosh(t),
        inverse=lambda r: np.arcsinh(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.cosh((_real(t) + _real(tau)) / 2) * _sinhc((_real(t) - _real(tau)) / 2),
    )


def shifted_exponential(r0: float) -> Map:
    """phi(t) = r0 (e^t - 1)."""
    return Map(
        phi=lambda t: r0 * np.expm1(t),
        dphi=lambda t: r0 * np.exp(t),
        inverse=lambda r: _log1p(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.exp(_real(tau)) * exprel(_real(t) - _real(tau)),
    )


def _positive(name: str, x: float) -> float:
    if not (math.isfinite(x) and x > 0):
        raise ValueError(f"{name} must be a positive finite number, got {x!r}")
    return float(x)


def _finite(name: str, x: float) -> float:
    if not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number, got {x!r}")
    return float(x)


def _count(n: int) -> int:
    try:
        count = operator.index(n)
    except TypeError:
        count = 0
    if isinstance(n, bool) or count < MIN_NODES:
        raise ValueError(f"n must be an integer >= {MIN_NODES}, got {n!r}")
    return count


class Grid:
    """n nodes t_j = t0 + j h and their points r_j = phi(t_j) (spec Section 7)."""

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]
    h: float
    n: int
    t0: float
    map: Map

    @property
    def t(self) -> np.ndarray:
        return self.t0 + self.h * np.arange(self.n)

    @property
    def r(self) -> np.ndarray:
        return self.map.phi(self.t)

    def shifted(self, theta: float) -> Self:
        """The grid of the outputs, theta steps on in t."""
        return replace(self, t0=self.t0 + theta * self.h)

    def _check(self) -> None:
        object.__setattr__(self, "h", _positive("h", self.h))
        object.__setattr__(self, "n", _count(self.n))


@dataclass(frozen=True)
class Uniform(Grid):
    """r_j = start + j h."""

    h: float = 0.01
    n: int = 1000
    start: float = 0.0
    t0: float = field(init=False, repr=False)
    map: Map = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._check()
        object.__setattr__(self, "start", _finite("start", self.start))
        object.__setattr__(self, "t0", self.start)
        object.__setattr__(self, "map", linear())

    def shifted(self, theta: float) -> Self:
        return replace(self, start=self.start + theta * self.h)


@dataclass(frozen=True)
class Log(Grid):
    """r_j = r0 e^(j h); the output shift is a fixed ratio."""

    r0: float = 1e-6
    h: float = 0.02
    n: int = 1500
    t0: float = field(init=False, repr=False)
    map: Map = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._check()
        object.__setattr__(self, "r0", _positive("r0", self.r0))
        object.__setattr__(self, "t0", 0.0)
        object.__setattr__(self, "map", exponential(self.r0))

    def shifted(self, theta: float) -> Self:
        return replace(self, r0=self.r0 * math.exp(theta * self.h))


@dataclass(frozen=True)
class Sinh(Grid):
    """r_j = r0 sinh(t0 + j h)."""

    r0: float = 0.01
    h: float = 0.02
    n: int = 800
    t0: float = 0.0
    map: Map = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._check()
        object.__setattr__(self, "r0", _positive("r0", self.r0))
        object.__setattr__(self, "t0", _finite("t0", self.t0))
        object.__setattr__(self, "map", hyperbolic(self.r0))


@dataclass(frozen=True)
class Atomic(Grid):
    """r_j = r0 (e^(t0 + j h) - 1)."""

    r0: float = 0.01
    h: float = 0.02
    n: int = 800
    t0: float = 0.0
    map: Map = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._check()
        object.__setattr__(self, "r0", _positive("r0", self.r0))
        object.__setattr__(self, "t0", _finite("t0", self.t0))
        object.__setattr__(self, "map", shifted_exponential(self.r0))


@dataclass(frozen=True)
class Mapped(Grid):
    """r_j = phi(t0 + j h) for a user map: vectorized, analytic, complex-capable and increasing on the real axis."""

    phi: Function
    dphi: Function
    inverse: Function
    h: float = 0.01
    n: int = 1000
    t0: float = 0.0
    map: Map = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not all(callable(f) for f in (self.phi, self.dphi, self.inverse)):
            raise TypeError("phi, dphi and inverse must be callables")
        self._check()
        object.__setattr__(self, "t0", _finite("t0", self.t0))
        object.__setattr__(self, "map", Map(self.phi, self.dphi, self.inverse))
        r = self.r
        if not (np.all(np.isfinite(r)) and np.all(np.diff(r) > 0)):
            raise ValueError("phi must be increasing and finite on the grid")
