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
