"""The built-in kernels (spec Section 6.5), declared by terms and factors as a user would declare them."""

import math

import numpy as np
from scipy.special import ellipkm1, gammaln, hyp0f1, ive, rgamma

from openconv.checks import as_float, count, positive, real
from openconv.kernels.terms import Kernel, Term, log, power

MAX_CORMACK = 1000  # past about 1000, r^n or r^(1 - n) overflows on every grid that spans a factor of 4 in r
MAX_MULTIPOLE = 1000  # past about 1000, y^l or r^-(l + 1) overflows on every grid that spans a factor of 4 in r
RESCALE = 1e200  # the polynomial of k_l rescales past this, a step before it could overflow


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

    The piece for r < y declares its zero r^l at r = 0, odd for odd l, and the piece for r > y its pole r^-(l + 1).
    The steps must resolve (r / y)^l: at order 6 on Log grids the errors reach about 2e-4 at l h = 0.31, 3e-6 at 0.16.
    """
    m = count("l", l, 0, MAX_MULTIPOLE)
    zero = (power(m, at=0, odd=m % 2 == 1),) if m else ()

    def value(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        lo, hi = np.minimum(y, r), np.maximum(y, r)
        return (lo / hi) ** m / hi

    return Kernel(
        Term(lambda y, _: y ** -(m + 1), *zero, support="r < y"),
        Term(lambda y, _: y**m, power(-(m + 1), at=0), support="r > y"),
        value=value,
        homogeneous=-1,
    )


def _log_i(m: int, x: np.ndarray) -> np.ndarray:
    """The log of (2m + 1)!! i_m(x) e^-x / x^m, which is e^-x 0F1(; m + 3/2; x^2 / 4), 0 at x = 0.

    Past x = 500, or past the order m + 1/2 if that is larger, 0F1 would overflow, and I_(m + 1/2) scaled by e^-x
    takes over: there it stays above about e^(-m / 2).
    """
    near = x <= max(500.0, m + 0.5)
    far = np.where(near, 1.0, x)
    with np.errstate(divide="ignore"):
        series = np.log(hyp0f1(m + 1.5, np.where(near, x, 0.0) ** 2 / 4)) - x
        bessel = gammaln(m + 1.5) - (m + 0.5) * np.log(far / 2) + np.log(ive(m + 0.5, far))
    return np.where(near, series, bessel)


def _log_k(m: int, x: np.ndarray) -> np.ndarray:
    """The log of x^(m + 1) k_m(x) e^x / (2m - 1)!!, a polynomial of degree m with positive coefficients, 0 at x = 0.

    Its recursion runs on values rescaled past 1e200, whose logs it keeps apart: near x = m the polynomial overflows.
    """
    before, now, scale = np.ones_like(x), 1 + x, np.zeros_like(x)
    for j in range(1, m):
        before, now = now, now + x * x * before / ((2 * j + 1) * (2 * j - 1))
        big = now > RESCALE
        if big.any():
            s = np.where(big, now, 1.0)
            before, now, scale = before / s, now / s, scale + np.log(s)
    return np.log(now if m else before) + scale


def screened_multipole(l: int, kappa: float) -> Kernel:  # noqa: E741
    """Kernel 19: (2l + 1) kappa i_l(kappa r_<) k_l(kappa r_>), a kink at y, as two pieces with their own support.

    i_l(x) is x^l and k_l(x) is e^-x / x^(l + 1) times a series, which the pieces declare at r = 0 as kernel 18 does.
    The Bessel functions meet in logs, since each alone overflows where kappa r passes about 700 or l.
    """
    m, k = count("l", l, 0, MAX_MULTIPOLE), positive("kappa", kappa)
    zero = (power(m, at=0, odd=m % 2 == 1),) if m else ()

    def bessels(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """(2l + 1) kappa i_l(kappa lo) k_l(kappa hi) without the powers (lo / hi)^l / hi."""
        return np.exp(_log_i(m, k * lo) + _log_k(m, k * hi) - k * (hi - lo))

    def value(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        lo, hi = np.minimum(y, r), np.maximum(y, r)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (lo / hi) ** m / hi * bessels(lo, hi)

    def inner(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return bessels(r, y) / y ** (m + 1)

    def outer(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        return y**m * bessels(y, r)

    return Kernel(
        Term(inner, *zero, support="r < y"),
        Term(outer, power(-(m + 1), at=0), support="r > y"),
        value=value,
    )


def thin_disc() -> Kernel:
    """Kernel 20: 4r / (r + y) K(4ry / (r + y)^2), a log at y, with -(8r / (pi (r + y))) K(m1) as its coefficient.

    Here m1 = ((r - y) / (r + y))^2 and K(m) = K(1 - m1). The rest is smooth at y, and value gives the kernel.
    Its terms grow with log r, so units in which the grid ends near r = 1 keep them small (spec 13).
    """

    def moduli(y: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """m1 and 1 - m1 = 4ry / (r + y)^2, each without the rounding of the other."""
        s = r + y
        return ((r - y) / s) ** 2, 4 * r * y / s**2

    def coefficient(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        _, p = moduli(y, r)
        return -8 * r / (math.pi * (r + y)) * ellipkm1(p)

    def rest(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        m1, p = moduli(y, r)
        with np.errstate(divide="ignore", invalid="ignore"):
            smooth = np.where(m1 == 0, math.log(4), ellipkm1(m1) + ellipkm1(p) * np.log(m1) / math.pi)
            return 4 * r / (r + y) * (smooth + 2 / math.pi * ellipkm1(p) * np.log(r + y))

    def value(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        m1, _ = moduli(y, r)
        return 4 * r / (r + y) * ellipkm1(m1)

    return Kernel(Term(coefficient, log(at=lambda y: y)), Term(rest), value=value, homogeneous=0)
