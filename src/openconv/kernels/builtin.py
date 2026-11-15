"""The built-in kernels (spec Section 6.5), declared by terms and factors as a user would declare them."""

import math
from collections.abc import Callable  # noqa: TC003
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from scipy.special import ellipkm1, gammaln, hyp0f1, ive, rgamma

from openconv.checks import as_float, count, kind, positive, real
from openconv.grids import Atomic, DoubleExp, Grid, Log, Sinh, Uniform
from openconv.kernels.terms import Kernel, Term, log, power

MAX_CORMACK = 1000  # past about 1000, r^n or r^(1 - n) overflows on every grid that spans a factor of 4 in r
MAX_MULTIPOLE = 1000  # past about 1000, y^l or r^-(l + 1) overflows on every grid that spans a factor of 4 in r
MAX_NU = 171  # past 171.35, 1 / Gamma(nu) is subnormal in float64; past 171.62, scipy's rgamma returns 0
RESCALE = 1e200  # the polynomial of k_l rescales past this, a step before it could overflow
ORIGIN = frozenset({Fraction(0), Fraction(-1, 2)})  # grids that start at r = 0 or half a step from it (spec 7)

type Supported = tuple[tuple[type[Grid], frozenset[Fraction] | None], ...]  # None: from any start

# the grids that the accuracy tests cover (spec 6.5)
UNIFORM: Supported = ((Uniform, None),)
# a Sinh grid can start anywhere: one that spans the whole line has r = 0 at a middle node, not at its first node
NEAR_AXIS: Supported = ((Uniform, None), (Sinh, None), (Log, None), (DoubleExp, None), (Atomic, ORIGIN))
ABEL: Supported = ((Log, None), (Atomic, ORIGIN), (Uniform, ORIGIN))
# DoubleExp grids join the kernels whose tests pass on them: of ABEL's, cormack, not abel, abel_inverse_kernel and
# erdelyi_kober, whose orders on them miss at every step pair (M8b)
ABEL_DE: Supported = (*ABEL[:1], (DoubleExp, None), *ABEL[1:])
RADIAL: Supported = ((Log, None), (DoubleExp, None), (Atomic, ORIGIN))
KRAMERS_KRONIG: Supported = ((Log, None), (DoubleExp, None), (Uniform, frozenset({Fraction(0)})), (Sinh, ORIGIN))
LOG: Supported = ((Log, None), (DoubleExp, None))
# the further grids that the parity tests cover (spec 14): the fold on Atomic, Log and DoubleExp grids, the full line
# on Sinh grids
FOLD: Supported = ((Atomic, ORIGIN), (Log, None), (DoubleExp, None))
FOLD_AND_LINE: Supported = (*FOLD, (Sinh, ORIGIN))


class Scale(NamedTuple):
    """The largest step that resolves a built-in (spec 13): in r, in t on Log and Atomic grids, or as the span in log r
    of the last six steps ("span")."""

    axis: str
    width: float
    rule: str  # the width as a formula


@dataclass(frozen=True, init=False)
class Builtin(Kernel):
    """A kernel of the catalogue (spec 6.5): its name, the grids its tests cover, without parity and under it, and the
    steps that resolve it."""

    name: str
    grids: Supported
    parity_grids: Supported
    scales: tuple[Scale, ...]

    def __init__(  # noqa: PLR0913
        self,
        name: str,
        grids: Supported,
        *terms: Term,
        parity_grids: Supported = (),
        scales: tuple[Scale, ...] = (),
        value: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        support: str = "all",
        difference: bool = False,
        homogeneous: float | None = None,
    ) -> None:
        super().__init__(*terms, value=value, support=support, difference=difference, homogeneous=homogeneous)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "grids", grids)
        object.__setattr__(self, "parity_grids", parity_grids)
        object.__setattr__(self, "scales", scales)


def gaussian(sigma: float) -> Builtin:
    """Kernel 1: exp(-(y - r)^2 / (2 sigma^2)), with no singular points."""
    s = positive("sigma", sigma)

    def coefficient(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", under="ignore"):  # sigma^2 itself can leave float64
            return np.exp(-0.5 * ((y - r) / s) ** 2)

    return Builtin(
        f"gaussian({s:.6g})",
        UNIFORM,
        Term(coefficient),
        scales=(Scale("r", s / 2, "sigma / 2"),),
        difference=True,
    )


def lorentzian(a: float) -> Builtin:
    """Kernel 2: a / (pi ((y - r)^2 + a^2)), poles at y +- i a, which one complex point declares (spec 6.1)."""
    s = positive("a", a)
    return Builtin(
        f"lorentzian({s:.6g})",
        NEAR_AXIS,
        Term(s / math.pi, power(-2, at=lambda y: y + 1j * s)),
        difference=True,
    )


def soft_coulomb(eps: float) -> Builtin:
    """Kernel 3: ((y - r)^2 + eps^2)^(-1/2), branch points at y +- i eps."""
    e = positive("eps", eps)
    return Builtin(f"soft_coulomb({e:.6g})", NEAR_AXIS, Term(1.0, power(-1, at=lambda y: y + 1j * e)), difference=True)


def exponential(kappa: float) -> Builtin:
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

    return Builtin(
        f"exponential({k:.6g})",
        UNIFORM,
        Term(even),
        Term(kink, power(1, at=lambda y: y)),
        scales=(Scale("r", 1 / (2 * k), "1 / (2 kappa)"),),
        value=value,
        difference=True,
    )


def causal_exponential(tau: float) -> Builtin:
    """Kernel 5: exp(-(y - r) / tau) for r < y, a jump at y."""
    t = positive("tau", tau)

    def coefficient(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):  # far past y, outside the support
            return np.exp((r - y) / t)

    scales = (Scale("r", t / 2, "tau / 2"),)
    return Builtin(
        f"causal_exponential({t:.6g})",
        UNIFORM,
        Term(coefficient),
        parity_grids=FOLD,
        scales=scales,
        support="r < y",
        difference=True,
    )


def running_integral() -> Builtin:
    """Kernel 6: 1 for r < y, a jump at y."""
    return Builtin("running_integral()", UNIFORM, Term(1.0), support="r < y", difference=True)


def riemann_liouville(nu: float) -> Builtin:
    """Kernel 8: (y - r)^(nu - 1) / Gamma(nu) for r < y, a one-sided power at y that meets the grid start."""
    v = _nu(nu)
    term = Term(float(rgamma(v)), power(v - 1, at=lambda y: y))
    return Builtin(f"riemann_liouville({v:.6g})", UNIFORM, term, support="r < y", difference=True)


def _nu(nu: float) -> float:
    v = positive("nu", nu)
    if v > MAX_NU:
        raise ValueError(f"nu must be at most {MAX_NU}, where 1 / Gamma(nu) is a normal float64, got {nu!r}")
    return v


def riesz(alpha: float) -> Builtin:
    """Kernel 7: |y - r|^(-alpha) for 0 < alpha < 1, a power at y."""
    a = as_float("alpha", alpha) if real(alpha) else math.nan
    if not 0 < a < 1:
        raise ValueError(f"alpha must be a number between 0 and 1, got {alpha!r}{kind(alpha)}")
    return Builtin(f"riesz({a:.6g})", UNIFORM, Term(1.0, power(-a, at=lambda y: y)), difference=True)


def logarithmic() -> Builtin:
    """Kernel 9: log|y - r|, a log at y."""
    return Builtin("logarithmic()", UNIFORM, Term(1.0, log(at=lambda y: y)), difference=True)


def hilbert() -> Builtin:
    """Kernel 10: 1 / (pi (y - r)), a principal value at y."""
    term = Term(-1 / math.pi, power(-1, at=lambda y: y, odd=True))
    return Builtin("hilbert()", UNIFORM, term, parity_grids=FOLD_AND_LINE, difference=True)


def finite_hilbert() -> Builtin:
    """Kernel 11: 1 / (pi (y - r)) on a grid from -1 to 1, where the principal value meets the ends."""
    term = Term(-1 / math.pi, power(-1, at=lambda y: y, odd=True))
    return Builtin("finite_hilbert()", UNIFORM, term, difference=True)


def abel() -> Builtin:
    """Kernel 12: 2r / sqrt(r^2 - y^2) for r > y, powers at y and -y, with the zero of 2r at 0 declared."""
    return Builtin(
        "abel()",
        ABEL,
        Term(2.0, power(1, at=0), power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)),
        support="r > y",
        homogeneous=0,
    )


def abel_inverse_kernel() -> Builtin:
    """Kernel 13: 1 / sqrt(r^2 - y^2) for r > y, powers at y and -y."""
    term = Term(1.0, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y))
    return Builtin("abel_inverse_kernel()", ABEL, term, support="r > y", homogeneous=-1)


@dataclass(frozen=True)
class Cormack:
    """2 r^m T_m(y / r), the coefficient of kernel 14 at m = 0 and odd m; the compiled core runs it in C."""

    m: int

    def chebyshev(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        """P_m = r^m T_m(y / r), from P_0 = 1 and P_1 = y with P_j = 2y P_(j-1) - r^2 P_(j-2)."""
        before, now = np.ones_like(y), y
        with np.errstate(over="ignore", invalid="ignore"):  # r^j overflows far past y: the plan checks what it keeps
            for _ in range(self.m - 1):
                before, now = now, 2 * y * now - r**2 * before
        return now if self.m else before

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        return 2 * self.chebyshev(y, r)


def cormack(n: int) -> Builtin:
    """Kernel 14: 2r T_n(y / r) / sqrt(r^2 - y^2) for r > y, as the polynomial r^n T_n(y / r) times r^(1 - n).

    The factor r^(1 - n) is declared at 0: the zero of 2r for n = 0, and a pole of order n - 1 for n >= 2. For even
    n >= 2 the term 2 T_n(0) r / sqrt(r^2 - y^2) splits off, so that the rest vanishes at y = 0 as for odd n.
    """
    m = count("n", n, 0, MAX_CORMACK)
    chebyshev = Cormack(m).chebyshev
    points = (power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y))
    scales = (Scale("span", math.log(math.cosh(6 / m)), "ln cosh(6 / n)"),) if m >= 2 else ()  # noqa: PLR2004
    if m == 0 or m % 2:
        at_zero = [] if m == 1 else [power(1 - m, at=0)]
        term = Term(Cormack(m), *at_zero, *points)
        return Builtin(f"cormack({m})", ABEL_DE, term, support="r > y", scales=scales, homogeneous=0)
    return Builtin(
        f"cormack({m})",
        ABEL_DE,
        Term(lambda y, r: 2 * (chebyshev(y, r) - chebyshev(np.zeros_like(y), r)), power(1 - m, at=0), *points),
        Term(2.0 * (-1) ** (m // 2), power(1, at=0), *points),
        support="r > y",
        scales=scales,
        homogeneous=0,
    )


def erdelyi_kober(nu: float) -> Builtin:
    """Kernel 15: 2r (r^2 - y^2)^(nu - 1) / Gamma(nu) for r > y, powers at y and -y, with the zero of 2r at 0 declared."""
    v = _nu(nu)
    return Builtin(
        f"erdelyi_kober({v:.6g})",
        ABEL,
        Term(2 * float(rgamma(v)), power(1, at=0), power(v - 1, at=lambda y: y), power(v - 1, at=lambda y: -y)),
        support="r > y",
        homogeneous=2 * v - 1,
    )


def stieltjes() -> Builtin:
    """Kernel 16: 1 / (y + r), a pole at -y that meets the grid start r = 0 at y = 0."""
    return Builtin("stieltjes()", RADIAL, Term(1.0, power(-1, at=lambda y: -y)), homogeneous=-1)


def kramers_kronig() -> Builtin:
    """Kernel 17: (2 / pi) r / (r^2 - y^2), a principal value at y and a pole at -y, with the zero of r at 0 declared."""
    return Builtin(
        "kramers_kronig()",
        KRAMERS_KRONIG,
        Term(2 / math.pi, power(1, at=0), power(-1, at=lambda y: y, odd=True), power(-1, at=lambda y: -y)),
        homogeneous=-1,
    )


def multipole(l: int) -> Builtin:  # noqa: E741
    """Kernel 18: r_<^l / r_>^(l + 1), a kink at y, as two pieces with their own support (spec 6.2, rule 5).

    The piece for r < y declares its zero r^l at r = 0, odd for odd l, and the piece for r > y its pole r^-(l + 1).
    The steps must resolve (r / y)^l: at order 6 on Log grids the errors reach about 2e-4 at l h = 0.31, 3e-6 at 0.16.
    """
    m = count("l", l, 0, MAX_MULTIPOLE)
    zero = (power(m, at=0, odd=m % 2 == 1),) if m else ()

    def value(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        lo, hi = np.minimum(y, r), np.maximum(y, r)
        return (lo / hi) ** m / hi

    return Builtin(
        f"multipole({m})",
        RADIAL,
        Term(lambda y, _: y ** -(m + 1), *zero, support="r < y"),
        Term(lambda y, _: y**m, power(-(m + 1), at=0), support="r > y"),
        scales=(Scale("t", 0.3 / m, "0.3 / l"),) if m else (),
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


@dataclass(frozen=True)
class Screened:
    """The value of kernel 19 at l = m; the compiled core runs it in C."""

    m: int
    kappa: float

    def bessels(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """(2l + 1) kappa i_l(kappa lo) k_l(kappa hi) without the powers (lo / hi)^l / hi."""
        k = self.kappa
        return np.exp(_log_i(self.m, k * lo) + _log_k(self.m, k * hi) - k * (hi - lo))

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        lo, hi = np.minimum(y, r), np.maximum(y, r)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (lo / hi) ** self.m / hi * self.bessels(lo, hi)


def screened_multipole(l: int, kappa: float) -> Builtin:  # noqa: E741
    """Kernel 19: (2l + 1) kappa i_l(kappa r_<) k_l(kappa r_>), a kink at y, as two pieces with their own support.

    i_l(x) is x^l and k_l(x) is e^-x / x^(l + 1) times a series, which the pieces declare at r = 0 as kernel 18 does.
    The Bessel functions meet in logs, since each alone overflows where kappa r passes about 700 or l.
    """
    m, k = count("l", l, 0, MAX_MULTIPOLE), positive("kappa", kappa)
    zero = (power(m, at=0, odd=m % 2 == 1),) if m else ()
    value = Screened(m, k)

    def inner(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return value.bessels(r, y) / y ** (m + 1)

    def outer(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        return y**m * value.bessels(y, r)

    steps = (Scale("t", 0.3 / m, "0.3 / l"),) if m else ()
    return Builtin(
        f"screened_multipole({m}, {k:.6g})",
        RADIAL,
        Term(inner, *zero, support="r < y"),
        Term(outer, power(-(m + 1), at=0), support="r > y"),
        scales=(*steps, Scale("r", 1 / (2 * k), "1 / (2 kappa)")),
        value=value,
    )


def thin_disc() -> Builtin:
    """Kernel 20: 4r / (r + y) K(4ry / (r + y)^2), a log at y, with -(8r / (pi (r + y))) K(m1) as its coefficient.

    Here m1 = ((r - y) / (r + y))^2 and K(m) = K(1 - m1). The rest is smooth at y, and value gives the kernel.
    Its terms grow with log r, so units in which the grid ends near r = 1 keep them small (spec 13).
    """

    def moduli(y: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """m1 and 1 - m1 = 4ry / (r + y)^2, each without the rounding of the other."""
        s = r + y
        return ((r - y) / s) ** 2, 4 * (r / s) * (y / s)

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

    return Builtin("thin_disc()", LOG, Term(coefficient, log(at=lambda y: y)), Term(rest), value=value, homogeneous=0)
