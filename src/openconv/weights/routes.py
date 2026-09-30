"""Routes to the regularized moments (spec Sections 4.1 and 9.2) in a private mpmath context of 40 digits."""

import math
import threading
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from mpmath.ctx_mp import MPContext

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from openconv.weights.problem import Factor

type Mp = Any  # a number of CTX: mpmath has no type information

DPS = 40
CTX: Any = MPContext()
CTX.dps = DPS
LOCK = threading.RLock()  # held by whatever sets CTX's precision, which all threads share
COUNT = 20  # moments m < 20 serve every k <= 19
SERIES_GAP = 30  # the large-gap series serves when every other point is at least this many steps away
SERIES_TERMS = 200
MIN_TERMS = 4


def num(x: Fraction | int) -> Mp:
    """An exact number in the context's precision."""
    x = Fraction(x)
    return CTX.mpf(x.numerator) / x.denominator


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


def value(factors: Sequence[Factor], x: Mp) -> Mp:
    """The product of the factors at x, without their logs."""
    v = CTX.one
    for f in factors:
        d = x - num(f.at)
        if d == 0 and f.singular:
            raise ValueError(f"a node at {x} lies on a point with exponent {f.alpha}, where the weight is infinite")
        v *= abs(d) ** num(f.alpha) * (CTX.sign(d) if f.odd else 1)
    return v


def shifted(t: Sequence[Mp], origin: Fraction) -> list[Mp]:
    """Moments about origin moved to 0: sum_l binom(m, l) origin^(m - l) t_l."""
    if origin == 0:
        return list(t)
    o = num(origin)
    return [CTX.fsum(math.comb(m, i) * o ** (m - i) * t[i] for i in range(m + 1)) for m in range(len(t))]


def cut_sum(terms: Callable[[int], Mp]) -> Mp:
    """Sum of an asymptotic series, stopped when the envelope of term pairs grows or falls below eps of the sum."""
    total, last, envelope = CTX.zero, CTX.zero, CTX.inf
    for r in range(SERIES_TERMS):
        t = terms(r)
        e = max(abs(t), abs(last))
        if r >= MIN_TERMS and (e > envelope or e <= CTX.eps * abs(total)):
            if e <= envelope:
                total += t
            break
        total, last, envelope = total + t, t, min(envelope, e) if r else CTX.inf
    return total


def series(own: Factor, far: Sequence[tuple[Fraction, Factor]], a: Fraction, sgn: int) -> list[Mp]:
    """T_l, l < COUNT, of sgn x^alpha prod (x + d)^alpha_d x^l from the Taylor series of the far factors at x = 0."""
    c = [CTX.one] + [CTX.zero] * (SERIES_TERMS - 1)
    scale = CTX.one
    for d, f in far:
        dd, al = num(d), num(f.alpha)
        b = [CTX.binomial(al, r) / dd**r for r in range(SERIES_TERMS)]
        c = [CTX.fsum(c[i] * b[r - i] for i in range(r + 1)) for r in range(SERIES_TERMS)]
        scale *= dd**al
    aa, al = num(a), num(own.alpha)
    zeta: dict[int, Mp] = {}

    def term(i: int, r: int) -> Mp:
        if i + r not in zeta:
            zeta[i + r] = CTX.zeta(-al - i - r, aa)
        return c[r] * zeta[i + r]

    return [sgn * scale * cut_sum(lambda r, i=i: term(i, r)) for i in range(COUNT)]


def abel_plana(f: Callable[[Mp], Mp], a: Fraction, alpha: Fraction) -> Mp:
    """reg[sum_{i >= 0} f(a + i) - int_0^inf f] for f analytic for Re x >= a and f ~ x^alpha at 0.

    The head integral substitutes x = v^q, q = 1/(1 + alpha), since tanh-sinh keeps few digits on x^alpha.
    """
    aa, q = num(a), 1 / (1 + num(alpha))
    head = CTX.quad(lambda v: f(v**q) * q * v ** (q - 1), [0, aa ** (1 / q)])
    tail = CTX.quad(lambda t: CTX.im(f(aa + 1j * t)) / CTX.expm1(2 * CTX.pi * t), [0, CTX.inf])
    return f(aa) / 2 - 2 * tail - head


def side(origin: Fraction, s: int, a: Fraction, own: Factor, others: Sequence[Factor]) -> list[Mp]:
    """Z_m, m < COUNT, of one side: reg[sum - integral] of W(xi) xi^m over xi = origin + s x, x >= 0, nodes x = a + i.

    own is the factor at origin, and the others lie behind it: s (origin - at) > 0.
    """
    far = [(s * (origin - f.at), f) for f in others]
    if any(d <= 0 for d, _ in far):
        raise ValueError("a point lies in the summed range: it is a site of its own")
    if any(f.logs for _, f in far) or (far and own.logs):
        raise NotImplementedError("log factors next to other points arrive in M4")
    sgn = s ** (own.odd + sum(f.odd for _, f in far))
    if not far:
        t = [sgn * s**i * hurwitz(-num(own.alpha) - i, num(a), own.logs) for i in range(COUNT)]
        return shifted(t, origin)
    if min(d for d, _ in far) >= SERIES_GAP:
        t = series(own, far, a, sgn)
        return shifted([s**i * x for i, x in enumerate(t)], origin)
    if own.alpha <= -1:
        raise NotImplementedError("principal values next to other points arrive in M4")
    o, al = num(origin), num(own.alpha)
    powers = [(num(d), num(f.alpha)) for d, f in far]

    def w(x: Mp) -> Mp:
        v = sgn * x**al
        for d, e in powers:
            v *= (x + d) ** e
        return v

    return [abel_plana(lambda x, m=m: w(x) * (o + s * x) ** m, a, own.alpha) for m in range(COUNT)]
