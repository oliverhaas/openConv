"""Routes to the regularized moments (spec Sections 4.1 and 9.2) in a private mpmath context of 40 digits."""

import contextlib
import functools
import math
import os
import threading
from copy import replace
from fractions import Fraction
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
from mpmath.calculus.quadrature import GaussLegendre, TanhSinh
from mpmath.ctx_mp import MPContext
from scipy.special import lambertw

from openconv._core import moments
from openconv.weights.problem import AXIS

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from openconv.weights.problem import Factor

type Mp = Any  # a number of CTX: mpmath has no type information

DPS = 40
CTX: Any = MPContext()
CTX.dps = DPS
TANH_SINH = TanhSinh(CTX)  # the public class of mpmath's tanh-sinh rule, whose nodes it caches per degree
GAUSS_LEGENDRE = GaussLegendre(CTX)  # its guess_degree sets the Gauss-Legendre degrees of moments.abel_plana
LOCK = threading.RLock()  # held by whatever sets CTX's precision, which all threads share
COUNT = 20  # moments m < 20 serve every k <= 19
SERIES_GAP = 30  # the large-gap series serves when every other point lies on the axis at least this many steps away
SERIES_TERMS = 200
MIN_TERMS = 4
CANCEL = 4  # digits the hump of an asymptotic series may cancel before Abel-Plana takes the moment
EM_GAP = 20  # the Euler-Maclaurin route sums about 2 dps / 5 steps past every point, which costs extra_digits of that
TAIL = [CTX.ldexp(1, k) for k in range(-2, 7)]  # Abel-Plana's tail in octaves of t: all of [0, inf] keeps 32 digits
MAX_BINOMIALS = 256  # binomial rows kept, one per exponent, count and precision
MAX_BRANCHES = 4096  # Lambert W branches shape_roots takes; past them a side of a 'de' shape takes the other routes
MAX_ROOT_SETS = 4096  # root sets of shapes kept, one per shape, distance and reach
SHAPE_CODES = {"exp": 1, "de": 2, "expm1": 3, "dem1": 4, "qexpm1": 5, "qdem1": 6}  # a shape's kind in the C moments
POINTED = ("expm1", "dem1")  # axis shapes with the point's power, which is 0 or infinite there
LOG_HUGE = 700.0  # e^-t past this overflows a float: a 'de' shape is 0 there
COMPILED = os.environ.get("OPENCONV_PURE") != "1"  # Abel-Plana's sums in C (spec 8.25); reference() turns it off


def num(x: Fraction | int) -> Mp:
    """An exact number in the context's precision."""
    x = Fraction(x)
    return CTX.mpf(x.numerator) / x.denominator


def fraction(x: Mp) -> Fraction:
    """The exact value of a number of the context; man_exp holds its magnitude."""
    x = CTX.mpf(x)
    man, exp = x.man_exp
    magnitude = Fraction(man) * Fraction(2) ** exp
    return -magnitude if x < 0 else magnitude


def extra_digits(gap: Fraction | int) -> int:
    """Guard digits for moments that hold a point gap steps away: their sums and shifts cancel about m log10(gap)."""
    return int(20 * math.log10(float(gap) + 1)) + 20


def first_node(theta: Fraction, side: int) -> Fraction:
    """Distance in steps from the site to its first node on a side (1 right, -1 left), the site's own node left out."""
    if side > 0:
        return theta if theta > 0 else Fraction(1)
    return 1 - theta


def hurwitz(s: Mp, a: Mp, logs: int) -> Mp:
    """reg sum_{i >= 0} (a + i)^(-s) log(a + i)^logs: (-1)^logs zeta^(logs)(s, a), at the pole the Stieltjes gamma."""
    if s == 1:
        return CTX.stieltjes(logs, a)
    return (-1) ** logs * CTX.zeta(s, a, logs)


def zeta_values(alpha: Fraction, a: Fraction, logs: int) -> list[Mp]:
    """hurwitz(-alpha - i, a, logs), i < COUNT; from moments.hurwitz in C within its limits, where it finds the digits."""
    if COMPILED and CTX.prec <= moments.MAX_PREC and alpha >= -1 and 0 < a <= 1:
        with contextlib.suppress(ArithmeticError):
            return [CTX.mpf(x) for x in moments.hurwitz(alpha, a, logs, CTX.prec)[:COUNT]]
    return [hurwitz(-num(alpha) - i, num(a), logs) for i in range(COUNT)]


def value(factors: Sequence[Factor], x: Mp) -> Mp:
    """The product of the factors at x, with their logs; a factor with a positive exponent is 0 at its point."""
    v = CTX.one
    for f in factors:
        d = x - num(f.at)
        if f.shape is not None and (d != 0 or f.shape[0] not in POINTED):
            v *= shape_size(f, d) * (CTX.sign(d) if f.odd else 1)
            continue
        if f.lift:
            r2 = d * d + num(f.lift) ** 2
            v *= r2 ** (num(f.alpha) / 2)
            if f.logs:
                v *= (CTX.log(r2) / 2 - CTX.log(num(f.unit))) ** f.logs
            continue
        if d == 0:
            if f.singular:
                raise ValueError(f"a node at {x} lies on a point with exponent {f.alpha}, where the weight is infinite")
            if f.alpha > 0:
                return CTX.zero
            continue
        v *= abs(d) ** num(f.alpha) * (CTX.sign(d) if f.odd else 1)
        if f.logs:
            v *= CTX.log(abs(d) / num(f.unit)) ** f.logs
    return v


def powers(total: list[Mp], w: Mp, x: Mp) -> None:
    """Adds w x^m to total[m]."""
    for m in range(COUNT):
        total[m] += w
        w *= x


def node_sums(factors: Sequence[Factor], theta: Fraction, j0: int, j1: int) -> list[Mp]:
    """sum_{j0 <= j < j1} W(x) x^m, m < COUNT, x = j + theta, W the product of the factors; from moments.node_sums in
    C unless COMPILED is off or a limit of it is passed (spec 8.30)."""
    if (
        COMPILED
        and CTX.prec <= moments.MAX_PREC
        and len(factors) <= moments.MAX_PARTS
        and j1 - j0 <= moments.MAX_NODES
        and not any(map(axis, factors))
    ):
        parts = [c_factor(f) for f in factors]
        return [CTX.mpf(x) for x in moments.node_sums(parts, theta, j0, j1, CTX.prec)]
    total = [CTX.zero] * COUNT
    for j in range(j0, j1):
        x = num(j + theta)
        powers(total, value(factors, x), x)
    return total


def weighted_sums(factors: Sequence[Factor], xs: Sequence[Fraction], weights: Sequence[Mp]) -> list[Mp]:
    """sum_k w_k W(x_k) x_k^m, m < COUNT, W the product of the factors; from moments.weighted_sums in C within the
    limits of node_sums, where the weights are finite (spec 8.36)."""
    if COMPILED and CTX.prec <= moments.MAX_PREC and len(factors) <= moments.MAX_PARTS and len(xs) <= moments.MAX_NODES:
        parts = [c_factor(f) for f in factors]
        with contextlib.suppress(ArithmeticError):
            found = moments.weighted_sums(parts, xs, [pair(w) for w in weights], CTX.prec)
            return [CTX.mpf(x) for x in found]
    total = [CTX.zero] * COUNT
    for x, w in zip(xs, weights, strict=True):
        y = num(x)
        powers(total, w * value(factors, y), y)
    return total


def pair(z: Mp) -> tuple[int, int]:
    """A number as (mantissa, exponent), exactly; ArithmeticError where it is not finite."""
    sign, man, exp, _ = CTX.convert(z)._mpf_
    if not man and exp:
        raise ArithmeticError("a number is not finite")
    return -man if sign else man, exp


def shifted(t: Sequence[Mp], origin: Fraction) -> list[Mp]:
    """Moments about origin moved to 0: sum_l binom(m, l) origin^(m - l) t_l; from moments.shifted in C within its
    limits, where the values are finite (spec 8.36)."""
    if origin == 0:
        return list(t)
    if COMPILED and CTX.prec <= moments.MAX_PREC and len(t) <= COUNT:
        with contextlib.suppress(ArithmeticError):
            return [CTX.mpf(x) for x in moments.shifted([pair(x) for x in t], origin, CTX.prec)]
    o = num(origin)
    return [CTX.fsum(math.comb(m, i) * o ** (m - i) * t[i] for i in range(m + 1)) for m in range(len(t))]


def beta_moments(a0: Fraction, a1: Fraction, length: Fraction) -> list[Mp] | None:
    """L^(a0 + a1 + 1 + i) B(a0 + 1 + i, a1 + 1), i < COUNT, of a segment of length L from moments.beta in C; None in
    pure mode, past its limits or where it finds a value that is not finite (spec 8.36)."""
    if COMPILED and CTX.prec <= moments.MAX_PREC:
        with contextlib.suppress(ArithmeticError):
            return [CTX.mpf(x) for x in moments.beta(a0, a1, length, CTX.prec)]
    return None


def cut_sum(terms: Callable[[int], Mp], length: int = SERIES_TERMS) -> Mp | None:
    """Sum of an asymptotic series past the hump of its first terms, stopped where the envelope of term pairs falls
    below eps of the sum; None where the envelope grows again before, or the hump cancels more than CANCEL digits."""
    total, last, envelope, peak, falling = CTX.zero, CTX.zero, CTX.inf, CTX.zero, False
    for r in range(length):
        t = terms(r)
        e = max(abs(t), abs(last))
        if r >= MIN_TERMS and e <= CTX.eps * abs(total):
            if e <= envelope:
                total += t
            return total if peak <= CTX.mpf(10) ** CANCEL * abs(total) else None
        if r >= MIN_TERMS and falling and e > envelope:
            return None
        falling = falling or (r > 1 and e < envelope)
        total, last, peak = total + t, t, max(peak, abs(t))
        envelope = min(envelope, e) if falling else e if r else CTX.inf
    return None


def product(a: Sequence[Mp], b: Sequence[Mp], count: int = SERIES_TERMS) -> list[Mp]:
    """The first count coefficients of the product of two power series."""
    return [CTX.fsum(a[i] * b[r - i] for i in range(r + 1)) for r in range(count)]


def size(f: Factor, d: Mp) -> Mp:
    """|d + i lift|^alpha: the factor at the distance d from its point, without its logs; that of its shape if any."""
    if f.shape is not None:
        return shape_size(f, d)
    return (d * d + num(f.lift) ** 2) ** (num(f.alpha) / 2)


def shape_entries(f: Factor) -> tuple[str, Fraction, Fraction, Fraction]:
    """kind, h, t_at and c of the shape of a factor, 0 where its kind has none (M9d3, M9e)."""
    if f.shape is None:
        raise ValueError("the factor has no shape")
    kind, h, *rest = f.shape
    t_at, c = (*rest, Fraction(0), Fraction(0))[:2]
    return kind, h, t_at, c


def c_shape(f: Factor) -> tuple[int, Fraction, Fraction, Fraction] | None:
    """The shape of a factor as the C moments take it: (code, h, t_at, c) with the codes of SHAPE_CODES."""
    if f.shape is None:
        return None
    kind, h, t_at, c = shape_entries(f)
    return (SHAPE_CODES[kind], h, t_at, c)


def c_factor(f: Factor) -> tuple[Any, ...]:
    """A factor as the C moments take it: (at, alpha, logs, unit, lift, odd, shape)."""
    return (f.at, f.alpha, f.logs, f.unit, f.lift, f.odd, c_shape(f))


def shape_exponent(f: Factor, d: Mp) -> Mp:
    """g at d steps from the point of a shape: h d for 'exp', t - e^-t - c at t = t_at + h d for 'de' (M9d3)."""
    kind, h, t_at, c = shape_entries(f)
    if kind == "exp":
        return num(h) * d
    t = num(t_at) + num(h) * d
    return t - CTX.exp(-t) - num(c)


def shape_size(f: Factor, d: Mp) -> Mp:
    """(1 + e^-g)^(alpha / 2) at d steps from the point of a shape, by log1p on the side where it does not overflow;
    axis_size for an axis shape."""
    if f.shape[0] in AXIS:
        return axis_size(f, d)
    g = shape_exponent(f, d)
    lz = CTX.log1p(CTX.exp(-g)) if CTX.re(g) >= 0 else CTX.log1p(CTX.exp(g)) - g
    return CTX.exp(num(f.alpha) / 2 * lz)


def shape_expansion(f: Factor, d: Mp, count: int) -> list[Mp]:
    """The Taylor coefficients in x of shape_size(f, d + x) / shape_size(f, d): the series of g, of e^-g by its
    exponential recurrence, then of (1 + e^-g)^(alpha / 2) by J. C. P. Miller's recurrence."""
    if f.shape[0] in AXIS:
        return axis_expansion(f, d, count)
    kind, h, t_at, c = shape_entries(f)
    hh = num(h)
    if kind == "exp":
        g = [hh * d, hh] + [CTX.zero] * max(0, count - 2)
    else:
        t = num(t_at) + hh * d
        term = -CTX.exp(-t)
        g = [t + term - num(c)]
        for n in range(1, count):
            term = term * -hh / n
            g.append(term + hh if n == 1 else term)
    e = [CTX.exp(-g[0])]
    for n in range(1, count):
        e.append(-CTX.fsum(k * g[k] * e[n - k] for k in range(1, n + 1)) / n)
    a, u0 = num(f.alpha) / 2, 1 + e[0]
    q = [CTX.one]
    for n in range(1, count):
        q.append(CTX.fsum(((a + 1) * k - n) * e[k] * q[n - k] for k in range(1, n + 1)) / (n * u0))
    return q[:count]


def axis(f: Factor) -> bool:
    """Whether a factor has an axis shape (M9e)."""
    return f.shape is not None and f.shape[0] in AXIS


def axis_g(f: Factor, d: Mp) -> tuple[Mp, Mp]:
    """g at d steps from the point of an axis shape, h d or h d - E expm1(-h d) with E = e^-t_at, and g'(0)."""
    kind, h, t_at, _ = shape_entries(f)
    hh = num(h)
    if kind.endswith("expm1"):
        return hh * d, hh
    e = CTX.exp(-num(t_at))
    return hh * d - e * CTX.expm1(-hh * d), hh * (1 + e)


def axis_jac(f: Factor, d: Mp) -> Mp:
    """J = (1 + E e^-(h d)) / (1 + E) of a 'dem1' shape, g'(d) / g'(0); 1 for 'expm1'."""
    kind, h, t_at, _ = shape_entries(f)
    if kind.endswith("expm1"):
        return CTX.one
    e = CTX.exp(-num(t_at))
    return (1 + e * CTX.exp(-num(h) * d)) / (1 + e)


def axis_size(f: Factor, d: Mp) -> Mp:
    """W = e^g J |expm1(g) / g'(0)|^alpha at d steps from the point of an axis shape, by logs; its q kind divides by
    |d|^alpha and is 1 at d = 0 (M9e)."""
    g, g1 = axis_g(f, d)
    if f.shape[0].startswith("q"):
        if d == 0:
            return CTX.one
        g1 *= d
    return axis_jac(f, d) * CTX.exp(g + num(f.alpha) * (CTX.log(abs(CTX.expm1(g))) - CTX.log(abs(g1))))


def axis_expansion(f: Factor, d: Mp, count: int) -> list[Mp]:
    """The Taylor coefficients in x of axis_size(f, d + x) / axis_size(f, d): the series of g, of e^g by its
    exponential recurrence, of expm1(g)^alpha by J. C. P. Miller's recurrence, times those of e^g and J; a q kind takes
    expm1(g) / x at d = 0 and the binomial series of (1 + x / d)^-alpha elsewhere."""
    kind, h, t_at, _ = shape_entries(f)
    hh, al = num(h), num(f.alpha)
    q = CTX.exp(-num(t_at) - hh * d)
    if kind.endswith("expm1"):
        g = [hh * d, hh] + [CTX.zero] * max(0, count - 1)
    else:
        g = [hh * d - CTX.exp(-num(t_at)) * CTX.expm1(-hh * d)]
        term = -q
        for n in range(1, count + 1):
            term = term * -hh / n
            g.append(term + hh if n == 1 else term)
    big = [CTX.exp(g[0])]
    for n in range(1, count + 1):
        big.append(CTX.fsum(k * g[k] * big[n - k] for k in range(1, n + 1)) / n)
    z = [CTX.expm1(g[0]), *big[1:]]
    quotient = kind.startswith("q")
    if quotient and d == 0:
        z = z[1:]
    out = [CTX.one]
    for n in range(1, count):
        out.append(CTX.fsum(((al + 1) * k - n) * z[k] * out[n - k] for k in range(1, n + 1)) / (n * z[0]))
    out = product(out, [b / big[0] for b in big], count)
    if not kind.endswith("expm1"):
        jc, term = [CTX.one], q / (1 + q)
        for n in range(1, count):
            term = term * -hh / n
            jc.append(term)
        out = product(out, jc, count)
    if quotient and d != 0:
        out = product(out, [CTX.binomial(-al, n) / d**n for n in range(count)], count)
    return out


@functools.lru_cache(maxsize=MAX_ROOT_SETS)
def axis_roots(f: Factor, reach: float) -> tuple[complex, ...]:
    """The zeros of expm1(g) of an axis shape other than its point, within reach, in steps from it: of each conjugate
    pair the one above the axis, one per Lambert W branch k >= 0, the nearest the axis; 'expm1' has 2 pi i / |h| (M9e).

    'dem1' has t - e^-t = c' + 2 pi i j, c' = t_at - e^-t_at, so t = c' + W_k(e^-c') + 2 pi i j. Branch k has
    Re t <= -log((2k - 2) pi), so k <= 1 + e^(reach |h| - t_at) / (2 pi) holds every root within reach; at most
    MAX_BRANCHES, whose roots lie furthest behind.
    """
    kind, h, t_at, _ = shape_entries(f)
    hh = abs(float(h))
    if kind.endswith("expm1"):
        return (2j * math.pi / hh,) if 2 * math.pi / hh <= reach else ()
    reach_t = min(reach * hh - float(t_at), math.log(2 * math.pi * MAX_BRANCHES))
    branches = np.arange(min(MAX_BRANCHES, 2 + int(math.exp(reach_t) / (2 * math.pi))) + 1)
    with LOCK, CTX.workdps(DPS):
        e = CTX.exp(-num(t_at))
        c = num(t_at) - e
        if -c < LOG_HUGE:
            w = lambertw(math.exp(-float(c)), branches, tol=1e-14)
            re = w.real - float(e)  # Re t - t_at = Re W_k - E
        else:
            x = CTX.exp(-c)
            ws = [CTX.lambertw(x, int(k)) for k in branches]
            w = np.array([complex(v) for v in ws])
            re = np.array([float(CTX.re(v) - e) for v in ws])
    im = np.where(branches == 0, 2 * math.pi, np.abs(np.remainder(w.imag + math.pi, 2 * math.pi) - math.pi))
    roots = re / float(h) + 1j * im / hh
    return tuple(complex(z) for z in roots if abs(z) <= reach)


@functools.lru_cache(maxsize=MAX_BINOMIALS)
def binomials(alpha: Fraction, count: int, prec: int) -> tuple[Mp, ...]:
    """binom(alpha, r), r < count, at prec bits: expansion takes them once per exponent."""
    with LOCK, CTX.workprec(prec):
        al = num(alpha)
        return tuple(CTX.binomial(al, r) for r in range(count))


def expansion(f: Factor, d: Mp, count: int = SERIES_TERMS) -> list[Mp]:
    """The Taylor coefficients in x of |x + d + i lift|^alpha (log(|x + d + i lift| / unit))^logs / |d + i lift|^alpha,
    d > 0 on the axis: binomials there, off it Gegenbauer polynomials C_r^(-alpha/2)(cos phi), phi = arg(d + i lift).
    A shape takes shape_expansion."""
    if f.shape is not None:
        return shape_expansion(f, d, count)
    dd, al = d, num(f.alpha)
    rho = CTX.hypot(dd, num(f.lift))
    if not f.lift:
        c = list(binomials(f.alpha, count, CTX.prec))
        log = [CTX.mpf((-1) ** (r + 1)) / r for r in range(1, count)]
    else:
        cos, mu, phi = dd / rho, -al / 2, CTX.atan2(num(f.lift), dd)
        c = [CTX.one, -2 * mu * cos]
        for r in range(2, count):
            c.append(-(2 * cos * (r + mu - 1) * c[r - 1] + (r + 2 * mu - 2) * c[r - 2]) / r)
        log = [(-1) ** (r + 1) * CTX.cos(r * phi) / r for r in range(1, count)]
    log = [CTX.log(rho / num(f.unit)), *log]
    for _ in range(f.logs):
        c = product(c, log, count)
    return [x / rho**r for r, x in enumerate(c[:count])]


def taylor(far: Sequence[tuple[Fraction, Factor]], count: int) -> tuple[list[Mp], Mp]:
    """The first count Taylor coefficients in x of the product of expansion(f, d) over the far factors (d, f), and that
    of size(f, d), from moments.taylor in C within its limits."""
    if (
        COMPILED
        and CTX.prec <= moments.MAX_PREC
        and len(far) <= moments.MAX_PARTS
        and count <= moments.MAX_TAYLOR_TERMS
    ):
        parts = [(d, f.alpha, f.logs, f.unit, f.lift, c_shape(f)) for d, f in far]
        with contextlib.suppress(ArithmeticError):
            terms, scale = moments.taylor(parts, count, CTX.prec)
            return [CTX.mpf(x) for x in terms], CTX.mpf(scale)
    if not far:
        return [CTX.one] + [CTX.zero] * (count - 1), CTX.one
    terms = functools.reduce(functools.partial(product, count=count), (expansion(f, num(d), count) for d, f in far))
    return terms, math.prod(size(f, num(d)) for d, f in far)


def series(own: Factor, far: Sequence[tuple[Fraction, Factor]], a: Fraction, sgn: int) -> list[Mp | None]:
    """T_l, l < COUNT, of sgn x^alpha (log x)^logs prod F_d(x) x^l from the Taylor series of the far factors at 0, None
    where cut_sum finds no sum; from moments.series in C within its limits, where it finds the digits."""
    if COMPILED and CTX.prec <= moments.MAX_PREC and len(far) <= moments.MAX_PARTS and 0 < a <= 1:
        parts = [(d, f.alpha, f.logs, f.unit, f.lift, c_shape(f)) for d, f in far]
        with contextlib.suppress(ArithmeticError):
            found = moments.series(parts, a, own.alpha, own.logs, sgn, CTX.prec)
            return [None if x is None else CTX.mpf(x) for x in found]
    c = [CTX.one] + [CTX.zero] * (SERIES_TERMS - 1)
    scale = CTX.one
    for d, f in far:
        c = product(c, expansion(f, num(d)))
        scale *= size(f, num(d))
    aa, al = num(a), num(own.alpha)
    lead = next(r for r, x in enumerate(c) if x != 0)  # far logs with their gap as unit start at x^logs
    zeta: dict[int, Mp] = {}

    def term(i: int, r: int) -> Mp:
        if i + r not in zeta:
            zeta[i + r] = hurwitz(-al - i - r, aa, own.logs)
        return c[r] * zeta[i + r]

    sums = [cut_sum(lambda r, i=i: term(i, lead + r), SERIES_TERMS - lead) for i in range(COUNT)]
    return [None if x is None else sgn * scale * x for x in sums]


@contextlib.contextmanager
def reference() -> Generator[None]:
    """Abel-Plana's sums in mpmath while it lasts, as the shipped archive keeps them; it holds LOCK."""
    global COMPILED  # noqa: PLW0603
    with LOCK:
        before, COMPILED = COMPILED, False
        try:
            yield
        finally:
            COMPILED = before


def plana(  # noqa: PLR0913, PLR0917
    far: Sequence[tuple[Fraction, Factor]],
    sgn: int,
    a: Fraction,
    alpha: Fraction,
    logs: int,
    origin: Fraction = Fraction(0),
    s: int = 1,
) -> list[Mp]:
    """abel_plana of sgn times the far factors, from moments.abel_plana in C unless COMPILED is off or CTX.prec is past
    its MAX_PREC."""
    if not COMPILED or CTX.prec > moments.MAX_PREC:
        return abel_plana(far_product(far, sgn), a, alpha, logs, origin, s)
    parts = [(d, f.alpha, f.logs, f.unit) for d, f in far]
    degrees = TANH_SINH.guess_degree(CTX.prec) + 2
    values = moments.abel_plana(parts, a, alpha, logs, origin, s, sgn, CTX.prec, degrees, legendre_degrees(CTX.prec))
    return [CTX.mpf(x) for x in values]


def legendre_degrees(prec: int) -> int:
    """The Gauss-Legendre degrees of moments.abel_plana at prec bits: mpmath's guess less its margin of 2, which the
    fallback to tanh-sinh covers."""
    return min(GAUSS_LEGENDRE.guess_degree(prec) - 2, moments.MAX_LEGENDRE)


def far_product(far: Sequence[tuple[Fraction, Factor]], sgn: int) -> Callable[[Mp], Mp]:
    """sgn prod F_d(x) for the factors d steps behind x = 0, continued off the axis."""
    parts = [(num(d), num(f.alpha), f.logs, num(f.unit)) for d, f in far]

    def g(x: Mp) -> Mp:
        v = CTX.mpf(sgn)
        for d, e, logs, unit in parts:
            v *= (x + d) ** e
            if logs:
                v *= CTX.log((x + d) / unit) ** logs
        return v

    return g


def abel_plana(  # noqa: PLR0913, PLR0917
    g: Callable[[Mp], Mp],
    a: Fraction,
    alpha: Fraction,
    logs: int = 0,
    origin: Fraction = Fraction(0),
    s: int = 1,
) -> list[Mp]:
    """reg[sum_{i >= 0} F(a + i) - int_0^inf F], m < COUNT, for F = x^alpha (log x)^logs g (origin + s x)^m.

    g is analytic for Re x >= 0. The head substitutes x = v^q, q = 1/(1 + alpha), since tanh-sinh keeps few digits
    on x^alpha. At alpha = -1 it is the finite part, which drops the powers of log eps as the Stieltjes constants do.
    """
    aa, al, o = num(a), num(alpha), num(origin)

    def f(x: Mp) -> Mp:
        return x**al * (CTX.log(x) ** logs if logs else 1) * g(x)

    def tail(t: Mp) -> list[Mp]:
        x = aa + 1j * t
        return [CTX.im(y) for y in monomials(o + s * x, f(x) / CTX.expm1(2 * CTX.pi * t))]

    if alpha == -1:
        lead = monomials(o, g(CTX.zero))

        def finite(x: Mp) -> list[Mp]:
            lg = CTX.log(x) ** logs if logs else 1
            return [lg * (y - y0) / x for y, y0 in zip(monomials(o + s * x, g(x)), lead, strict=True)]

        part = CTX.log(aa) ** (logs + 1) / (logs + 1)
        head = [h + y0 * part for h, y0 in zip(quad(finite, [CTX.zero, aa]), lead, strict=True)]
    else:
        q = 1 / (1 + al)
        head = quad(
            lambda v: monomials(o + s * v**q, q * ((q * CTX.log(v)) ** logs if logs else 1) * g(v**q)),
            [CTX.zero, aa ** (1 / q)],
        )
    near, top = quad(tail, [CTX.zero, *TAIL]), TAIL[-1]
    far = quad(lambda u: [top / u**2 * y for y in tail(top / u)], [CTX.zero, CTX.one])
    ends = monomials(o + s * aa, f(aa))
    return [e / 2 - 2 * (n + r) - h for e, n, r, h in zip(ends, near, far, head, strict=True)]


def monomials(x: Mp, y: Mp, count: int = COUNT) -> list[Mp]:
    """y x^l, l < count."""
    out = []
    for _ in range(count):
        out.append(y)
        y *= x
    return out


def quad(f: Callable[[Mp], Sequence[Mp]], points: Sequence[Mp], count: int = COUNT) -> list[Mp]:
    """int f(v)_l dv, l < count, over the intervals between points: tanh-sinh on nodes all l share.

    An interval stops at the degree where mpmath's error estimate is below eps of int |f(v)_l| for every l.
    """
    rule, prec = TANH_SINH, CTX.prec
    total = [CTX.zero] * count
    with CTX.extraprec(20):
        for lo, hi in pairwise(points):
            half, mid = (hi - lo) / 2, (hi + lo) / 2
            raw, mass, results = [CTX.zero] * count, [CTX.zero] * count, []
            for degree in range(1, rule.guess_degree(prec) + 3):
                for t, w in rule.get_nodes(-1, 1, degree, prec):
                    for i, y in enumerate(f(mid + half * t)):
                        raw[i] += w * y
                        mass[i] += abs(w * y)
                step = CTX.ldexp(half, -degree)
                results.append([step * r for r in raw])
                if degree > 2 and all(converged(results, i, step * mass[i]) for i in range(count)):  # noqa: PLR2004
                    break
            total = [a + b for a, b in zip(total, results[-1], strict=True)]
    return [+x for x in total]


def converged(results: list[list[Mp]], i: int, size: Mp) -> bool:
    """mpmath's estimate from the last three degrees, relative to size."""
    d1, d2 = (abs(results[-1][i] - results[j][i]) for j in (-2, -3))
    if d1 <= CTX.eps * size:
        return True
    if not d2:
        return False
    e1, e2 = CTX.log10(d1 / size), CTX.log10(d2 / size)
    return min(0, max(e1 * e1 / e2, 2 * e1)) <= CTX.log10(CTX.eps)


def head(own: Factor, rest: Sequence[Factor], end: Mp, sgn: int) -> list[Mp]:
    """int_0^end W x^l, l < COUNT, for W = sgn own rest, own at 0 and the rest behind it or off the axis.

    One factor off the axis alone takes its closed form where its point lies over [0, end]; else tanh-sinh, graded
    towards the points off the axis, and x = v^q or the finite part at alpha = -1 near 0 as in abel_plana. The
    tanh-sinh sums come from moments.head in C unless COMPILED is off or a limit of it is passed (spec 8.26); in C,
    moments.head_series takes the head first where no factor is lifted and the Taylor series of the rest reaches end
    (spec 8.37). An axis shape on own splits into own's power and its q kind, and the tanh-sinh panels halve towards
    the roots of every axis shape (M9e).
    """
    if axis(own):
        q = replace(own, at=Fraction(0), odd=False, shape=("q" + own.shape[0], *own.shape[1:]))
        own, rest = replace(own, shape=None), [q, *rest]
    if (
        own.trivial
        and len(rest) == 1
        and rest[0].lift
        and rest[0].shape is None
        and not rest[0].logs
        and 0 <= num(rest[0].at) <= end
    ):
        return [sgn * x for x in lifted_integral(rest[0], end)]
    points = sorted(x for x in graded_cuts(rest, end) if 0 <= x <= end)
    if (
        COMPILED
        and CTX.prec <= moments.MAX_PREC
        and len(rest) <= moments.MAX_PARTS
        and 1 < len(points) <= moments.MAX_POINTS
        and not any(map(axis, rest))
    ):
        mine = None if own.trivial else (own.alpha, own.logs, own.unit)
        parts = [c_factor(f) for f in rest]
        if not any(f.lift or f.shape for f in rest):
            with contextlib.suppress(ArithmeticError):
                series = moments.head_series(mine, parts, fraction(end), sgn, CTX.prec)
                if series is not None:
                    return [CTX.mpf(x) for x in series]
        degrees = TANH_SINH.guess_degree(CTX.prec) + 2
        found = moments.head(mine, parts, [fraction(x) for x in points], sgn, CTX.prec, degrees)
        return [CTX.mpf(x) for x in found]

    def g(x: Mp) -> Mp:
        return sgn * value(rest, x)

    if own.trivial:
        return quad(lambda x: monomials(x, g(x)), points)
    first, al, logs, unit = points[1], num(own.alpha), own.logs, CTX.log(num(own.unit))
    tail = quad(lambda x: monomials(x, g(x) * x**al * (CTX.log(x) - unit) ** logs), points[1:])
    if own.alpha == -1:
        g0 = g(CTX.zero)

        def finite(x: Mp) -> list[Mp]:
            lg, gx = (CTX.log(x) - unit) ** logs, g(x)
            return [lg * (gx - g0) / x, *monomials(x, lg * gx, COUNT - 1)]

        near = quad(finite, [CTX.zero, first])
        near[0] += g0 * (CTX.log(first) - unit) ** (logs + 1) / (logs + 1)
    else:
        q = 1 / (1 + min(al, 0))
        near = quad(
            lambda v: monomials(v**q, q * v ** (q * (1 + al) - 1) * g(v**q) * (q * CTX.log(v) - unit) ** logs),
            [CTX.zero, first ** (1 / q)],
        )
    return [a + b for a, b in zip(near, tail, strict=True)]


def graded_cuts(rest: Sequence[Factor], end: Mp) -> set[Mp]:
    """The ends of head's tanh-sinh panels: 0, end, and cuts graded towards each point off the axis by powers of 10,
    and by powers of 2 towards each root of an axis shape, around the place p on [0, end] nearest it; of the roots
    nearest an end only the nearest one (M9e)."""
    cuts = {CTX.zero, end}
    for f in (f for f in rest if f.lift):
        c, lam = num(f.at), num(f.lift)
        cuts |= {c} | {c + sg * lam * 10**i for i in range(int(CTX.log10(end / lam)) + 2) for sg in (1, -1)}
    span, graded = float(end), {}
    for f in filter(axis, rest):
        for z in axis_roots(f, 2 * span):
            root = complex(float(f.at) + z.real, z.imag)
            p = min(max(root.real, 0.0), span)
            delta = abs(root - p)
            if delta < span and (p not in (0.0, span) or delta < graded.get(p, math.inf)):
                graded[p] = delta
    for p, delta in graded.items():
        steps = range(-1, math.ceil(math.log2(span / delta)) + 2)
        cuts |= {CTX.mpf(p)} | {CTX.mpf(p + sg * delta * 2.0**i) for i in steps for sg in (1, -1)}
    return cuts


def lifted_integral(f: Factor, end: Mp) -> list[Mp]:
    """int_0^end x^l ((x - c)^2 + lam^2)^(alpha/2), l < COUNT: hypergeometric functions, then a recurrence in l. For c
    off [0, end] both ends lie on one side of c, and the difference of their values cancels digits."""
    c, lam, al = num(f.at), num(f.lift), num(f.alpha)

    def moments(b: Mp) -> list[Mp]:
        """int_0^b v^l (v^2 + lam^2)^(alpha/2), l < COUNT; the recurrence only where |b| > lam, where it is stable."""
        if not b:
            return [CTX.zero] * COUNT

        def direct(i: int) -> Mp:
            return (
                b ** (i + 1)
                / (i + 1)
                * lam**al
                * CTX.hyp2f1((i + 1) / CTX.mpf(2), -al / 2, (i + 3) / CTX.mpf(2), -((b / lam) ** 2))
            )

        if abs(b) <= lam:
            return [direct(i) for i in range(COUNT)]
        big, out = (b * b + lam * lam) ** (al / 2 + 1), [direct(0), direct(1)]
        for i in range(2, COUNT):
            k = i + al + 1
            out.append(direct(i) if k == 0 else (b ** (i - 1) * big - (i - 1) * lam**2 * out[i - 2]) / k)
        return out

    top, bottom = moments(end - c), moments(-c)
    return [CTX.fsum(math.comb(m, i) * c ** (m - i) * (top[i] - bottom[i]) for i in range(m + 1)) for m in range(COUNT)]


def em_reach(growth: float) -> float:
    """Steps from the nearest point past which the smallest Euler-Maclaurin term is below 10^-dps of w, for negative
    exponents adding up to -growth: N - A - A log(N / A) = dps log(10), N = 2 pi steps, A = growth."""
    target = CTX.dps * math.log(10)
    n = target + growth + math.sqrt(2 * growth * target)
    if growth:
        for _ in range(8):
            n -= (n - growth - growth * math.log(n / growth) - target) / (1 - growth / n)
    return n / (2 * math.pi) + 2


def euler_maclaurin(own: Factor, far: Sequence[tuple[Fraction, Factor]], a: Fraction, sgn: int) -> list[Mp]:
    """T_l, l < COUNT, of sgn x^alpha (log x)^logs prod F_d(x) x^l over the nodes x = a + i: the nodes up to X, the
    Euler-Maclaurin series beyond, less the integral up to X. X lies far enough from every point for 10^-dps. Its tail
    comes from moments.em_tail in C within the limits, where the values are finite."""
    own = replace(own, at=Fraction(0), odd=False)
    rest = [replace(f, at=-d, odd=False) for d, f in far if not f.trivial]
    local = rest if own.trivial else [own, *rest]
    if any(map(sums_directly, local)):
        return decaying_sums(own, rest, a, sgn)
    growth = float(sum(max(0, -f.alpha) for f in local))
    reach = em_reach(growth)
    start = max([0 if own.trivial else reach] + [reach + float(f.at) for f in rest])
    nodes = max(0, math.ceil(start - a))
    x0 = num(a + nodes)
    terms = int(math.pi * reach - growth / 2) + 1  # k of the smallest term at that distance: 2 k = 2 pi reach - growth
    if (
        COMPILED
        and CTX.prec <= moments.MAX_PREC
        and len(local) <= moments.MAX_PARTS
        and terms <= moments.MAX_EM_TERMS
        and not any(map(axis, local))
    ):
        parts = [(a + nodes - f.at, f.alpha, f.logs, f.unit, f.lift, c_shape(f)) for f in local]
        with contextlib.suppress(ArithmeticError):
            tail = shifted([CTX.mpf(x) for x in moments.em_tail(parts, terms, sgn, CTX.prec)], a + nodes)
            sums = node_sums(local, a, 0, nodes)
            return [t + sgn * s - h for t, s, h in zip(tail, sums, head(own, rest, x0, sgn), strict=True)]
    w = [CTX.mpf(sgn)] + [CTX.zero] * (2 * terms + COUNT)
    for f in local:
        w = product(w, [size(f, x0 - num(f.at)) * x for x in expansion(f, x0 - num(f.at), len(w))], len(w))
    bernoulli = [CTX.bernoulli(2 * k) / (2 * k) for k in range(1, terms + 1)]
    tol = CTX.eps * abs(w[0])
    tail = []
    for i in range(COUNT):
        total, last = w[0] / 2 if i == 0 else CTX.zero, CTX.inf
        for k in range(max(1, (i + 2) // 2), terms + 1):
            t = bernoulli[k - 1] * w[2 * k - 1 - i]
            total -= t
            if max(abs(t), last) < tol:
                break
            last = abs(t)
        tail.append(total)
    out = [CTX.fsum(math.comb(m, i) * x0 ** (m - i) * tail[i] for i in range(m + 1)) for m in range(COUNT)]
    for j in range(nodes):
        x = num(a + j)
        y = sgn * value(local, x)
        for m in range(COUNT):
            out[m] += y
            y *= x
    return [p - q for p, q in zip(out, head(own, rest, x0, sgn), strict=True)]


def sums_directly(f: Factor) -> bool:
    """Whether a shape decays on the summed side too fast for Euler-Maclaurin's Bernoulli series, whose terms fall
    only for rates below 2 pi: a 'de' shape decays doubly exponentially, an 'exp' one at |alpha h| / 2 (M9d3); an
    axis shape decays where h < 0, 'dem1' doubly, 'expm1' at |h|, which sums directly from |h| = 1 on (M9e)."""
    if axis(f):
        return f.shape[1] < 0 and (f.shape[0].endswith("dem1") or f.shape[1] <= -1)
    if f.shape is None or f.shape[1] > 0 or f.alpha >= 0:
        return False
    return f.shape[0] == "de" or abs(f.alpha * f.shape[1]) >= 2  # noqa: PLR2004


def float_shape(f: Factor, x: float) -> tuple[float, float]:
    """g and dg/dx of a shape at x in floats; past a float's range of e^-t a 'de' or 'dem1' shape has g = dg/dx =
    -inf."""
    kind, h, t_at, c = shape_entries(f)
    d, hh = x - float(f.at), float(h)
    if kind in ("exp", "expm1", "qexpm1"):
        return hh * d, hh
    if axis(f):
        m = -float(t_at) - hh * d  # log(E e^(-h d))
        if m > LOG_HUGE:
            return -math.inf, -math.inf
        return hh * d - math.exp(-float(t_at)) * math.expm1(-hh * d), hh * (1 + math.exp(m))
    t = float(t_at) + hh * d
    if -t > LOG_HUGE:
        return -math.inf, -math.inf
    m = math.exp(-t)
    return t - m - float(c), hh * (1 + m)


def float_level(f: Factor, x: float) -> tuple[float, float]:
    """log |F(x)| of a factor F with its logs, x past its point, and an upper bound of its slope from x on."""
    if axis(f):
        return axis_level(f, x)
    if f.shape is not None:
        g, dg = float_shape(f, x)
        a = float(f.alpha) / 2
        if g == -math.inf:
            return -math.inf, -math.inf
        lz = math.log1p(math.exp(-g)) if g >= 0 else -g + math.log1p(math.exp(g))
        sigma = math.exp(-g) / (1 + math.exp(-g)) if g >= 0 else 1 / (1 + math.exp(g))
        return a * lz, -a * dg * sigma
    d = x - float(f.at)
    r = math.hypot(d, float(f.lift))
    level = float(f.alpha) * math.log(r) + f.logs * math.log1p(abs(math.log(r / float(f.unit))))
    return level, max(0.0, float(f.alpha) * d / (r * r)) + f.logs / r


def axis_level(f: Factor, x: float) -> tuple[float, float]:
    """float_level of an axis shape past its point: log W = g + log J + alpha (log |expm1(g)| - log |g'(0)|). With
    alpha < 0 its slope from x on is at most g'(x) (1 + alpha) on the growing side, g'(x) + (log J)'(x) on the
    decaying one, h (1 + q^2 / (1 + q)) with q = E e^(-h d) (M9e)."""
    g, dg = float_shape(f, x)
    if g == -math.inf:
        return -math.inf, -math.inf
    lz = g + math.log(-math.expm1(-g)) if g > 0 else math.log(-math.expm1(g))
    kind, h, t_at, _ = shape_entries(f)
    hh, a, g1, lj, sj = float(h), float(f.alpha), abs(float(h)), 0.0, 0.0
    if kind.endswith("dem1"):
        e, q = math.exp(-float(t_at)), math.exp(-float(t_at) - hh * (x - float(f.at)))
        g1 *= 1 + e
        lj, sj = math.log1p(q) - math.log1p(e), -hh * q / (1 + q)
    return g + lj + a * (lz - math.log(g1)), dg * (1 + a) if hh > 0 else dg + sj


def decay_nodes(local: Sequence[Factor], a: Fraction) -> int:
    """The nodes x = a + j, j < n, past which W x^m, m < COUNT, falls 2^-(prec + 16) below its largest value, W the
    product of the local factors, of which one decays by a shape. Slopes bound the rest of the sum: past every point
    each factor's bound falls, a decaying shape's slope too (M9d3)."""
    past = max(float(f.at) + float(f.lift) for f in local)
    drop, top = (CTX.prec + 16) * math.log(2), -math.inf
    for j in range(moments.MAX_NODES + 1):
        x = float(a) + j
        levels = [float_level(f, x) for f in local]
        level = math.fsum(v for v, _ in levels) + max(0.0, (COUNT - 1) * math.log(x))
        slope = math.fsum(v for _, v in levels) + (COUNT - 1) / x if x > 0 else math.inf
        top = max(top, level)
        if x > past and slope < -(2.0**-10) and level < top - drop:
            return j + 1
    raise ValueError(f"a shape decays past MAX_NODES = {moments.MAX_NODES} nodes")


def decaying_sums(own: Factor, rest: list[Factor], a: Fraction, sgn: int) -> list[Mp]:
    """T_l, l < COUNT, as in euler_maclaurin where a shape decays too fast for its series: the nodes until the
    terms fall below the working precision, less the integral up to the last of them (M9d3)."""
    local = rest if own.trivial else [own, *rest]
    n = decay_nodes(local, a)
    sums = node_sums(local, a, 0, n)
    return [sgn * x - y for x, y in zip(sums, head(own, rest, num(a + n), sgn), strict=True)]


@functools.lru_cache(maxsize=MAX_ROOT_SETS)
def shape_roots(f: Factor, d: Fraction, reach: int) -> tuple[complex, ...] | None:
    """The singular points of a 'de' shape d steps behind the site, in steps from it, one per ladder, the one nearest
    the axis: all within reach and all ahead. None where h <= 0, which has roots ahead without end (M9d4)."""
    _, h, t_at, c = shape_entries(f)
    if h <= 0 or abs(c) > LOG_HUGE:
        return None
    site = float(t_at + h * d)
    reach_t = reach * float(h) - site
    if reach_t > math.log(2 * math.pi * MAX_BRANCHES):
        return None
    # Branch k has Re t <= -log((2|k| - 2) pi): past this bound a root lies over reach behind (M9d4, Section 8.41).
    count = 2 + int(math.exp(reach_t) / (2 * math.pi))
    branches = np.arange(-count, count + 1)
    w = lambertw(-math.exp(-float(c)), branches, tol=1e-14)
    lost = ~np.isfinite(w)
    if lost.any():
        # scipy gives NaN for W_0 and W_-1 within about 1e-5 of their branch point -1/e: mpmath takes them from exact c.
        with LOCK, CTX.workdps(DPS):
            z = -CTX.exp(-CTX.mpf(c.numerator) / c.denominator)
            w[lost] = [complex(CTX.lambertw(z, int(k))) for k in branches[lost]]
    x = (float(c) + w.real - site + 1j * np.abs(np.remainder(w.imag, 2 * math.pi) - math.pi)) / float(h)
    return tuple(complex(v) for v in x)


def serves(d: Fraction, f: Factor) -> bool:
    """Whether the large-gap series serves a far factor d steps behind the site. From a point off the axis ahead of
    the site or level with it, it misses a term of about exp(-2 pi lift) lift^m at any lift. A 'de' shape needs all
    its roots behind the site and SERIES_GAP away (M9d4)."""
    if f.shape is not None and f.shape[0] == "de":
        roots = shape_roots(f, d, SERIES_GAP)
        return roots is not None and all(x.real < 0 and abs(x) >= SERIES_GAP for x in roots)
    if not f.lift:
        return d >= SERIES_GAP
    return d > 0 and d * d + f.lift**2 >= SERIES_GAP**2


def lifted_sums(own: Factor, far: Sequence[tuple[Fraction, Factor]], a: Fraction, sgn: int) -> list[Mp]:
    """T_l, l < COUNT, of euler_maclaurin with the guard digits of the points ahead of the site, past which it sums."""
    ahead = max([0, *(-d for d, f in far if f.lift)])
    with CTX.extradps(extra_digits(math.ceil(ahead) + EM_GAP)):
        return [+x for x in euler_maclaurin(own, far, a, sgn)]


def side(origin: Fraction, s: int, a: Fraction, own: Factor, others: Sequence[Factor]) -> list[Mp]:
    """Z_m, m < COUNT, of one side: reg[sum - integral] of W(xi) xi^m over xi = origin + s x, x >= 0, nodes x = a + i.

    own is the factor at origin, and the others lie behind it, s (origin - at) > 0, or off the axis anywhere.
    """
    far = [(s * (origin - f.at), f if s > 0 else f.reflected()) for f in others]
    own = own if s > 0 else own.reflected()
    if any(d <= 0 for d, f in far if not f.lift):
        raise ValueError("a point lies in the summed range: it is a site of its own")
    sgn = s ** (own.odd + sum(f.odd for _, f in far))
    if axis(own) or any(axis(f) for _, f in far):
        return shifted([s**i * x for i, x in enumerate(lifted_sums(own, far, a, sgn))], origin)
    if not far:
        t = [sgn * s**i * x for i, x in enumerate(zeta_values(own.alpha, a, own.logs))]
        return shifted(t, origin)
    lifted = any(f.lift for _, f in far)
    if all(serves(d, f) for d, f in far):
        t = series(own, far, a, sgn)
        if any(x is None for x in t):
            sums = lifted_sums(own, far, a, sgn) if lifted else plana(far, sgn, a, own.alpha, own.logs)
            t = [p if x is None else x for x, p in zip(t, sums, strict=True)]
        return shifted([s**i * x for i, x in enumerate(t)], origin)
    if lifted:
        return shifted([s**i * x for i, x in enumerate(lifted_sums(own, far, a, sgn))], origin)
    return plana(far, sgn, a, own.alpha, own.logs, origin, s)
