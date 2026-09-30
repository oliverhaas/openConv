"""The built-in kernels (spec Section 6.5), declared by terms and factors as a user would declare them."""

import math
import numbers

import numpy as np
from scipy.special import rgamma

from openconv.kernels.terms import Kernel, Term, power


def _positive(name: str, x: float) -> float:
    if isinstance(x, bool) or not isinstance(x, numbers.Real) or not (math.isfinite(x) and x > 0):
        raise ValueError(f"{name} must be a positive finite number, got {x!r}")
    return float(x)


def _count(name: str, n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 0:
        raise ValueError(f"{name} must be an integer >= 0, got {n!r}")
    return int(n)


def gaussian(sigma: float) -> Kernel:
    """Kernel 1: exp(-(y - r)^2 / (2 sigma^2)), with no singular points."""
    s = _positive("sigma", sigma)
    return Kernel(Term(lambda y, r: np.exp(-((y - r) ** 2) / (2 * s**2))), difference=True)


def causal_exponential(tau: float) -> Kernel:
    """Kernel 5: exp(-(y - r) / tau) for r < y, a jump at y."""
    t = _positive("tau", tau)

    def coefficient(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):  # far past y, outside the support
            return np.exp((r - y) / t)

    return Kernel(Term(coefficient), support="r < y", difference=True)


def running_integral() -> Kernel:
    """Kernel 6: 1 for r < y, a jump at y."""
    return Kernel(Term(1.0), support="r < y", difference=True)


def riemann_liouville(nu: float) -> Kernel:
    """Kernel 8: (y - r)^(nu - 1) / Gamma(nu) for r < y, a one-sided power at y that meets the grid start."""
    v = _positive("nu", nu)
    return Kernel(Term(float(rgamma(v)), power(v - 1, at=lambda y: y)), support="r < y", difference=True)


def abel() -> Kernel:
    """Kernel 12: 2r / sqrt(r^2 - y^2) for r > y, powers at y and -y, with the zero of 2r at 0 declared."""
    return Kernel(
        Term(2.0, power(1, at=0), power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)),
        support="r > y",
        homogeneous=0,
    )


def abel_inverse_kernel() -> Kernel:
    """Kernel 13: 1 / sqrt(r^2 - y^2) for r > y, powers at y and -y."""
    return Kernel(Term(1.0, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)), support="r > y", homogeneous=-1)


def cormack(n: int) -> Kernel:
    """Kernel 14: 2r T_n(y / r) / sqrt(r^2 - y^2) for r > y, as the polynomial r^n T_n(y / r) times r^(1 - n).

    The factor r^(1 - n) is declared at 0: the zero of 2r for n = 0, and a pole of order n - 1 for n >= 2.
    """
    m = _count("n", n)

    def coefficient(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        before, now = np.ones_like(y), y  # P_0 and P_1, with P_j = r^j T_j(y / r) = 2y P_(j-1) - r^2 P_(j-2)
        for _ in range(m - 1):
            before, now = now, 2 * y * now - r**2 * before
        return 2 * (now if m else before)

    at_zero = [] if m == 1 else [power(1 - m, at=0)]
    return Kernel(
        Term(coefficient, *at_zero, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)),
        support="r > y",
        homogeneous=0,
    )


def erdelyi_kober(nu: float) -> Kernel:
    """Kernel 15: 2r (r^2 - y^2)^(nu - 1) / Gamma(nu) for r > y, powers at y and -y, with the zero of 2r at 0 declared."""
    v = _positive("nu", nu)
    return Kernel(
        Term(2 * float(rgamma(v)), power(1, at=0), power(v - 1, at=lambda y: y), power(v - 1, at=lambda y: -y)),
        support="r > y",
        homogeneous=2 * v - 1,
    )
