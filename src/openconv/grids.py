"""Grids (spec Section 7): nodes t_j = t0 + j h, uniform in t, and points r_j = phi(t_j) under a map."""

import math
from collections.abc import Callable
from dataclasses import Field, dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np
from scipy.special import exprel, lambertw, wrightomega

from openconv.checks import count, finite, positive

__all__ = [
    "Atomic",
    "DoubleExp",
    "Grid",
    "Log",
    "Map",
    "Mapped",
    "Sinh",
    "Uniform",
    "double_exponential",
    "exponential",
    "hyperbolic",
    "linear",
    "shifted_exponential",
]

type Function = Callable[..., np.ndarray]

MIN_NODES = 2
MAX_NODES = 10**11  # 800 GB for the nodes alone
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(20)
GAUSS = ((_NODES + 1) / 2, _WEIGHTS / 2)  # Gauss-Legendre on [0, 1], for the ratio of a user map


@dataclass(frozen=True)
class Map:
    """r = phi(t) with phi', its inverse and the difference quotient, vectorized and complex-capable (spec 7)."""

    phi: Function
    dphi: Function
    inverse: Function
    quotient: Function | None = None

    def ratio(self, t: np.ndarray, tau: np.ndarray) -> np.ndarray:
        """(phi(t) - phi(tau)) / (t - tau) for real t and real or complex tau, and phi'(tau) where they meet.

        Without a quotient, where the difference cancels within a unit of tau, it is the mean of phi' by Gauss-Legendre.
        """
        if self.quotient is not None:
            return self.quotient(t, tau)
        t, tau = np.broadcast_arrays(np.asarray(t, float), np.asarray(tau))
        d = t - tau
        s, w = GAUSS
        with np.errstate(all="ignore"):
            a, b = self.phi(t), self.phi(tau)
            # Gauss-Legendre loses digits on a segment that nears a pole of phi.
            cancels = ((np.abs(a - b) < np.maximum(np.abs(a), np.abs(b)) / 2) & (np.abs(d) <= 1)) | (d == 0)
            q = (a - b) / np.where(cancels, 1.0, d)
            mean = (self.dphi(tau[..., None] + d[..., None] * s) * w).sum(axis=-1)
        return np.where(cancels, mean, q)


def _frozen(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x)
    a.flags.writeable = False
    return a


def _exprel(z: np.ndarray) -> np.ndarray:
    """(e^z - 1) / z, and 1 at z = 0, for real or complex z."""
    z = np.asarray(z)
    if not np.iscomplexobj(z):
        return exprel(z)
    zero = z == 0
    return np.where(zero, 1.0, np.expm1(z) / np.where(zero, 1.0, z))


def _sinhc(z: np.ndarray) -> np.ndarray:
    """sinh(z) / z, and 1 at z = 0, for real or complex z."""
    z = np.asarray(z)
    if not np.iscomplexobj(z):
        return (exprel(z) + exprel(-z)) / 2
    zero = z == 0
    return np.where(zero, 1.0, np.sinh(z) / np.where(zero, 1.0, z))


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
        quotient=lambda t, tau: r0 * np.exp(tau) * _exprel(np.asarray(t) - tau),
    )


def hyperbolic(r0: float) -> Map:
    """phi(t) = r0 sinh t."""
    return Map(
        phi=lambda t: r0 * np.sinh(t),
        dphi=lambda t: r0 * np.cosh(t),
        inverse=lambda r: np.arcsinh(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.cosh((np.asarray(t) + tau) / 2) * _sinhc((np.asarray(t) - tau) / 2),
    )


def shifted_exponential(r0: float) -> Map:
    """phi(t) = r0 (e^t - 1)."""
    return Map(
        phi=lambda t: r0 * np.expm1(t),
        dphi=lambda t: r0 * np.exp(t),
        inverse=lambda r: _log1p(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.exp(tau) * _exprel(np.asarray(t) - tau),
    )


def double_exponential(r0: float) -> Map:
    """phi(t) = r0 exp(t - e^-t), which falls double exponentially to r = 0 at t = -inf (spec 6.8)."""

    def phi(t: np.ndarray) -> np.ndarray:
        return r0 * np.exp(t - np.exp(-np.asarray(t)))

    def inverse(r: np.ndarray) -> np.ndarray:
        # t = s + W0(e^-s) with s = log(r / r0), by Wright's omega, which never forms e^-s; scipy puts its cut at
        # Im = -pi on the other branch, so each side of the negative axis is taken from its own half plane
        r = np.asarray(r)
        s = _log(r / r0)
        flip = np.imag(s) > 0
        w = wrightomega(np.where(flip, -np.conj(s), -s))
        w = np.where(flip, np.conj(w), w)  # e^-t
        # on the negative axis past e r0 e^-s is real in (-1/e, 0), where scipy's omega takes W_-1 up to e^2 r0
        with np.errstate(divide="ignore", over="ignore"):
            q = r0 / np.abs(r)
        axis = (np.imag(r) == 0) & (np.real(r) < 0) & (q < math.exp(-1))
        w = np.where(axis, np.real(lambertw(np.where(axis, -q, 0.0))), w)
        with np.errstate(invalid="ignore"):
            t = s + w
        big = np.abs(w) > 1  # where t < 0 the sum cancels, and -log|w| keeps the digits of its real part
        real = np.where(big, -np.log(np.where(big, np.abs(w), 1.0)), np.real(t))
        t = real + 1j * np.imag(t) if np.iscomplexobj(t) else real
        return np.where(r == 0, -np.inf, t)

    def quotient(t: np.ndarray, tau: np.ndarray) -> np.ndarray:
        # g = t - e^-t has g(t) - g(tau) = d q; within a unit of tau phi(tau) exprel(d q) q keeps the digits that
        # the difference cancels, and beyond it the difference cancels nothing and e^-d may overflow
        t, tau = np.broadcast_arrays(np.asarray(t, float), np.asarray(tau))
        d = t - tau
        close = np.abs(d) <= 1
        dc = np.where(close, d, 0.0)
        q = 1 + np.exp(-tau) * _exprel(-dc)
        with np.errstate(all="ignore"):
            far = (phi(t) - phi(tau)) / np.where(close, 1.0, d)
        return np.where(close, phi(tau) * _exprel(dc * q) * q, far)

    return Map(phi=phi, dphi=lambda t: phi(t) * (1 + np.exp(-np.asarray(t))), inverse=inverse, quotient=quotient)


class Grid:
    """n nodes t_j = t0 + j h and their points r_j = phi(t_j) (spec Section 7)."""

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]
    if TYPE_CHECKING:  # read-only, as the grids are frozen dataclasses

        @property
        def h(self) -> float: ...
        @property
        def n(self) -> int: ...
        @property
        def t0(self) -> float: ...
        @property
        def map(self) -> Map: ...

    @cached_property
    def t(self) -> np.ndarray:
        """The nodes, computed once and read-only, so that planning maps each node a few times only."""
        return _frozen(self.t0 + self.h * np.arange(self.n))

    @cached_property
    def r(self) -> np.ndarray:
        return _frozen(self.map.phi(self.t))

    def shifted(self, theta: float) -> Self:
        """The grid of the outputs, theta steps on in t."""
        return replace(self, t0=self.t0 + theta * self.h)

    def _check(self) -> None:
        object.__setattr__(self, "h", positive("h", self.h))
        object.__setattr__(self, "n", count("n", self.n, MIN_NODES, MAX_NODES))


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
        object.__setattr__(self, "start", finite("start", self.start))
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
        object.__setattr__(self, "r0", positive("r0", self.r0))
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
        object.__setattr__(self, "r0", positive("r0", self.r0))
        object.__setattr__(self, "t0", finite("t0", self.t0))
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
        object.__setattr__(self, "r0", positive("r0", self.r0))
        object.__setattr__(self, "t0", finite("t0", self.t0))
        object.__setattr__(self, "map", shifted_exponential(self.r0))


@dataclass(frozen=True)
class DoubleExp(Grid):
    """r_j = r0 exp(t_j - e^-t_j), for data that decay like e^-r: no end corrections near r = 0 (spec 6.8)."""

    r0: float = 1.0
    h: float = 0.02
    n: int = 400
    t0: float = -3.0
    map: Map = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._check()
        object.__setattr__(self, "r0", positive("r0", self.r0))
        object.__setattr__(self, "t0", finite("t0", self.t0))
        object.__setattr__(self, "map", double_exponential(self.r0))
        with np.errstate(over="ignore"):
            r = self.r
        if not np.isfinite(r[-1]):
            last = self.t0 + (self.n - 1) * self.h
            raise ValueError(f"the last node of the DoubleExp grid overflows at t = {last:g}: lower t0, h or n")
        if not (r[0] >= np.finfo(float).tiny and np.all(np.diff(r) > 0)):  # no subnormal nodes, which lose digits
            raise ValueError(
                f"the first nodes of the DoubleExp grid underflow to r = {r[0]:g} at t0 = {self.t0:g}: raise t0",
            )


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
        object.__setattr__(self, "t0", finite("t0", self.t0))
        object.__setattr__(self, "map", Map(self.phi, self.dphi, self.inverse))
        r = self.r
        if not (np.all(np.isfinite(r)) and np.all(np.diff(r) > 0)):
            raise ValueError("phi must be increasing and finite on the grid")
