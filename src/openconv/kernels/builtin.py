"""The built-in kernels (spec Section 6.5), declared by terms and factors as a user would declare them."""

import math

import numpy as np
from scipy.special import rgamma

from openconv.checks import as_float, count, positive, real
from openconv.kernels.terms import Kernel, Term, log, power

MAX_CORMACK = 1000  # past about 1000, r^n or r^(1 - n) overflows on every grid that spans a factor of 4 in r
MAX_MULTIPOLE = 1000  # past about 1000, y^l or r^-(l + 1) overflows on every grid that spans a factor of 4 in r


def gaussian(sigma: float) -> Kernel:
    """Kernel 1: exp(-(y - r)^2 / (2 sigma^2)), with no singular points."""
    s = positive("sigma", sigma)
    return Kernel(Term(lambda y, r: np.exp(-((y - r) ** 2) / (2 * s**2))), difference=True)


def lorentzian(a: float) -> Kernel:
    """Kernel 2: a / (pi ((y - r)^2 + a^2)), poles at y +- i a, which one complex point declares (spec 6.1)."""
    s = positive("a", a)
    return Kernel(Term(s / math.pi, power(-2, at=lambda y: y + 1j * s)), difference=True)


def soft_coulomb(eps: float) -> Kernel:
    """Kernel 3: ((y - r)^2 + eps^2)^(-1/2), branch points at y +- i eps."""
    e = positive("eps", eps)
    return Kernel(Term(1.0, power(-1, at=lambda y: y + 1j * e)), difference=True)


def exponential(kappa: float) -> Kernel:
    """Kernel 4: exp(-kappa |y - r|), a kink at y (rule 5): cosh(kappa (r - y)) - |r - y| sinh(kappa (r - y)) / (r - y).

    value gives the kernel, which the rule takes wherever the terms would cancel.
    Near grid ends the terms grow to about exp((k - 1) kappa h) times the kernel, so order 6 needs kappa h <= 1/2 there.
    """
    k = positive("kappa", kappa)

    def even(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            return np.cosh(k * (r - y))

    def kink(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        x = k * (r - y)
        with np.errstate(over="ignore", invalid="ignore"):
            return -k * np.where(x == 0, 1.0, np.sinh(x) / np.where(x == 0, 1.0, x))

    def value(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        return np.exp(-k * np.abs(r - y))

    return Kernel(Term(even), Term(kink, power(1, at=lambda y: y)), value=value, difference=True)


def causal_exponential(tau: float) -> Kernel:
    """Kernel 5: exp(-(y - r) / tau) for r < y, a jump at y."""
    t = positive("tau", tau)

    def coefficient(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):  # far past y, outside the support
            return np.exp((r - y) / t)

    return Kernel(Term(coefficient), support="r < y", difference=True)


def running_integral() -> Kernel:
    """Kernel 6: 1 for r < y, a jump at y."""
    return Kernel(Term(1.0), support="r < y", difference=True)


def riemann_liouville(nu: float) -> Kernel:
    """Kernel 8: (y - r)^(nu - 1) / Gamma(nu) for r < y, a one-sided power at y that meets the grid start."""
    v = positive("nu", nu)
    return Kernel(Term(float(rgamma(v)), power(v - 1, at=lambda y: y)), support="r < y", difference=True)


def riesz(alpha: float) -> Kernel:
    """Kernel 7: |y - r|^(-alpha) for 0 < alpha < 1, a power at y."""
    a = as_float("alpha", alpha) if real(alpha) else math.nan
    if not 0 < a < 1:
        raise ValueError(f"alpha must be a number between 0 and 1, got {alpha!r}")
    return Kernel(Term(1.0, power(-a, at=lambda y: y)), difference=True)


def logarithmic() -> Kernel:
    """Kernel 9: log|y - r|, a log at y."""
    return Kernel(Term(1.0, log(at=lambda y: y)), difference=True)


def hilbert() -> Kernel:
    """Kernel 10: 1 / (pi (y - r)), a principal value at y."""
    return Kernel(Term(-1 / math.pi, power(-1, at=lambda y: y, odd=True)), difference=True)


def finite_hilbert() -> Kernel:
    """Kernel 11: 1 / (pi (y - r)) on a grid from -1 to 1, where the principal value meets the ends."""
    return hilbert()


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

    The factor r^(1 - n) is declared at 0: the zero of 2r for n = 0, and a pole of order n - 1 for n >= 2. For even
    n >= 2 the term 2 T_n(0) r / sqrt(r^2 - y^2) splits off, so that the rest vanishes at y = 0 as for odd n.
    """
    m = count("n", n, 0, MAX_CORMACK)

    def chebyshev(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        before, now = np.ones_like(y), y  # P_0 and P_1, with P_j = r^j T_j(y / r) = 2y P_(j-1) - r^2 P_(j-2)
        for _ in range(m - 1):
            before, now = now, 2 * y * now - r**2 * before
        return now if m else before

    points = (power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y))
    if m == 0 or m % 2:
        at_zero = [] if m == 1 else [power(1 - m, at=0)]
        return Kernel(Term(lambda y, r: 2 * chebyshev(y, r), *at_zero, *points), support="r > y", homogeneous=0)
    return Kernel(
        Term(lambda y, r: 2 * (chebyshev(y, r) - chebyshev(np.zeros_like(y), r)), power(1 - m, at=0), *points),
        Term(2.0 * (-1) ** (m // 2), power(1, at=0), *points),
        support="r > y",
        homogeneous=0,
    )


def erdelyi_kober(nu: float) -> Kernel:
    """Kernel 15: 2r (r^2 - y^2)^(nu - 1) / Gamma(nu) for r > y, powers at y and -y, with the zero of 2r at 0 declared."""
    v = positive("nu", nu)
    return Kernel(
        Term(2 * float(rgamma(v)), power(1, at=0), power(v - 1, at=lambda y: y), power(v - 1, at=lambda y: -y)),
        support="r > y",
        homogeneous=2 * v - 1,
    )


def stieltjes() -> Kernel:
    """Kernel 16: 1 / (y + r), a pole at -y that meets the grid start r = 0 at y = 0."""
    return Kernel(Term(1.0, power(-1, at=lambda y: -y)), homogeneous=-1)


def kramers_kronig() -> Kernel:
    """Kernel 17: (2 / pi) r / (r^2 - y^2), a principal value at y and a pole at -y, with the zero of r at 0 declared."""
    return Kernel(
        Term(2 / math.pi, power(1, at=0), power(-1, at=lambda y: y, odd=True), power(-1, at=lambda y: -y)),
        homogeneous=-1,
    )


def multipole(l: int) -> Kernel:  # noqa: E741
    """Kernel 18: r_<^l / r_>^(l + 1), a kink at y, as two pieces with their own support (spec 6.2, rule 5).

    The piece for r < y declares its zero of order l at r = 0 and the piece for r > y its pole of order l + 1 there.
    The steps must resolve (r / y)^l: at order 6 on Log grids the errors reach about 2e-4 at l h = 0.31, 3e-6 at 0.16.
    """
    m = count("l", l, 0, MAX_MULTIPOLE)
    zero = (power(m, at=0),) if m else ()

    def value(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        lo, hi = np.minimum(y, r), np.maximum(y, r)
        return (lo / hi) ** m / hi

    return Kernel(
        Term(lambda y, _: y ** -(m + 1), *zero, support="r < y"),
        Term(lambda y, _: y**m, power(-(m + 1), at=0), support="r > y"),
        value=value,
        homogeneous=-1,
    )
