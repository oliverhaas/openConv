"""Kernel declarations (spec Section 6.1): power and log factors at points, terms, supports and flags."""

import cmath
import math
import numbers
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from openconv.checks import as_float, count, finite, flag, kind, real
from openconv.weights.problem import MAX_LOGS

type Point = float | complex | Callable[[np.ndarray], np.ndarray]
type Coefficient = float | Callable[[np.ndarray, np.ndarray], np.ndarray | float]

SUPPORTS = ("all", "r > y", "r < y")
TOLERANCE = 1e-6  # relative, for the flag checks on sample points
SHIFTED = 1e-12  # relative move of y - r under the shift by c, past which a pair cannot test difference=True
SCALE = 2.0  # the factor lambda of the homogeneity check: a power of 2, so that lambda y and lambda r keep r - y
TINY, BIG = np.finfo(float).tiny, np.finfo(float).max  # the normal floats: a product within them keeps its digits
MAX_FACTORS = 16  # of a term or a form: a factor at its own point is a site, and plan time grows steeply with them
MAX_TERMS = 1000  # of a kernel, mirror images under parity included: each term plans its own sites


@dataclass(frozen=True)
class Power:
    """|r - sigma(y)|^alpha, times sign(r - sigma) if odd and log|r - sigma| to the power logs."""

    alpha: float
    at: Point
    odd: bool = False
    logs: int = 0

    def point(self, y: np.ndarray) -> np.ndarray:
        """sigma(y) on the shape of y; a complex point stands for itself and its conjugate."""
        y = np.asarray(y, float)
        return np.broadcast_to(np.asarray(self.at(y) if callable(self.at) else self.at), y.shape)

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        y, sigma = np.asarray(y, float), self.point(y)
        if self.odd and np.iscomplexobj(sigma):
            pair = np.imag(sigma) != 0
            if pair.any():
                raise ValueError(
                    f"the odd version needs a real point, got {sigma[pair][0]:.6g} at y = {y[pair][0]:.6g}",
                )
            sigma = sigma.real
        return self.of(np.asarray(r, float) - sigma)

    def of(self, d: np.ndarray) -> np.ndarray:
        """The factor at r - sigma(y) = d."""
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):  # the plan checks every value it uses
            size = np.abs(d)
            out = size**self.alpha
            if self.odd:
                out = out * np.sign(d)
            if self.logs:
                out = out * np.log(size) ** self.logs
                if self.alpha > 0:
                    out = np.where(size == 0, 0.0, out)
        return out


def power(alpha: float, at: Point, *, odd: bool | np.bool_ = False, logs: int = 0) -> Power:
    """The factor |r - at|^alpha; at is a number or a callable of y, and a complex point stands for a pair."""
    a = finite("alpha", alpha)
    if isinstance(at, bool) or not (callable(at) or isinstance(at, numbers.Number)):
        raise TypeError(f"at must be a number or a callable of y, got {at!r}")
    odd, logs = flag("odd", odd), count("logs", logs, 0, MAX_LOGS)
    point = at
    if not callable(at):
        z = complex(as_float("at", at)) if real(at) else complex(at)
        if not cmath.isfinite(z):
            raise ValueError(f"at must be finite, got {at!r}")
        if odd and z.imag != 0:
            raise ValueError(f"the odd version needs a real point, got {at!r}")
        point = z.real if z.imag == 0 else z
    return Power(a, point, odd, logs)


def log(at: Point) -> Power:
    """The factor log|r - at|."""
    return power(0, at, logs=1)


def _support(support: str) -> str:
    if not (isinstance(support, str) and support in SUPPORTS):
        raise ValueError(f"support must be one of {', '.join(map(repr, SUPPORTS))}, got {support!r}")
    return support


def inside(support: str, y: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Where the pairs (y, r) lie in the support."""
    if support == "r > y":
        return np.asarray(r > y)
    if support == "r < y":
        return np.asarray(r < y)
    return np.ones(np.broadcast_shapes(np.shape(y), np.shape(r)), bool)


@dataclass(frozen=True, init=False)
class Term:
    """A coefficient times power and log factors; its support, if given, overrides the kernel's (spec 6.1)."""

    coefficient: Coefficient
    factors: tuple[Power, ...]
    support: str | None

    def __init__(self, coefficient: Coefficient, *factors: Power, support: str | None = None) -> None:
        if not (
            callable(coefficient) or (real(coefficient) and math.isfinite(as_float("the coefficient", coefficient)))
        ):
            raise ValueError(
                f"the coefficient must be a real number or a callable of (y, r), got {coefficient!r}{kind(coefficient)}",
            )
        for factor in factors:
            if not isinstance(factor, Power):
                raise TypeError(f"the factors of a term must come from power or log, got {factor!r}")
        if len(factors) > MAX_FACTORS:
            raise ValueError(f"a term takes at most {MAX_FACTORS} factors, got {len(factors)}")
        object.__setattr__(self, "coefficient", coefficient if callable(coefficient) else float(coefficient))
        object.__setattr__(self, "factors", factors)
        object.__setattr__(self, "support", None if support is None else _support(support))

    def coefficient_at(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        """The coefficient on the pairs (y, r), which must be real."""
        c = np.asarray(self.coefficient(y, r) if callable(self.coefficient) else self.coefficient)
        if np.iscomplexobj(c):
            raise ValueError("the coefficient returned complex values, but kernels are real")
        return np.array(np.broadcast_to(c.astype(float), np.broadcast_shapes(np.shape(y), np.shape(r))))

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        y, r = np.asarray(y, float), np.asarray(r, float)
        out = self.coefficient_at(y, r)
        normal = np.abs(out) >= TINY
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for factor in self.factors:
                out *= factor(y, r)
                normal &= np.abs(out) >= TINY  # a partial product below the normal floats loses digits for good
            normal &= np.abs(out) <= BIG
        if not np.all(normal):  # such as 1 / Gamma(171) times a factor below 1
            a, b = (np.broadcast_to(v, out.shape)[~normal] for v in (y, r))
            out[~normal] = wide_product(self.coefficient_at(a, b), (factor(a, b) for factor in self.factors))
        return out


@dataclass(frozen=True, init=False)
class Kernel:
    """K(y, r) as a sum of terms, each within its support (spec 6.1); planning never changes it."""

    terms: tuple[Term, ...]
    value: Callable[[np.ndarray, np.ndarray], np.ndarray | float] | None
    support: str
    difference: bool
    homogeneous: float | None

    def __init__(
        self,
        *terms: Term,
        value: Callable[[np.ndarray, np.ndarray], np.ndarray | float] | None = None,
        support: str = "all",
        difference: bool | np.bool_ = False,
        homogeneous: float | None = None,
    ) -> None:
        if not terms:
            raise ValueError("a kernel needs at least one term")
        for term in terms:
            if not isinstance(term, Term):
                raise TypeError(f"the terms of a kernel must come from Term, got {term!r}")
        if len(terms) > MAX_TERMS:
            raise ValueError(
                f"a kernel takes at most {MAX_TERMS} terms, with their mirror images under parity, got {len(terms)}:"
                " terms with the same factors and support can share one term, whose coefficient is the sum of theirs",
            )
        if value is not None and not callable(value):
            raise TypeError(f"value must be a callable of (y, r) or None, got {value!r}")
        if homogeneous is not None and not (real(homogeneous) and math.isfinite(as_float("homogeneous", homogeneous))):
            raise ValueError(
                f"homogeneous must be None or a finite real number, got {homogeneous!r}{kind(homogeneous)}",
            )
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "support", _support(support))
        object.__setattr__(self, "difference", flag("difference", difference))
        object.__setattr__(self, "homogeneous", None if homogeneous is None else float(homogeneous))

    def support_of(self, term: Term) -> str:
        """The term's own support, or the kernel's."""
        return term.support or self.support

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        """value within the kernel's support if given, else the sum of the terms (spec 6.1)."""
        y, r = np.asarray(y, float), np.asarray(r, float)
        if self.value is None:
            return self.by_terms(y, r)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            v = np.asarray(self.value(y, r))
        if np.iscomplexobj(v):
            raise ValueError("value returned complex values, but kernels are real")
        v = np.broadcast_to(v.astype(float), np.broadcast_shapes(y.shape, r.shape))
        return np.where(inside(self.support, y, r), v, 0.0)

    def by_terms(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        """The sum of the terms, each zero outside its support."""
        y, r = np.asarray(y, float), np.asarray(r, float)
        out = np.zeros(np.broadcast_shapes(y.shape, r.shape))
        for term in self.terms:
            out += np.where(inside(self.support_of(term), y, r), term(y, r), 0.0)
        return out

    def check_flags(self, y: np.ndarray, r: np.ndarray) -> None:
        """Check the difference and homogeneous flags on the sample points y and r (spec 6.1 and 13)."""
        y, r = np.asarray(y, float)[:, None], np.asarray(r, float)[None, :]
        k = self(y, r)
        if self.difference:
            c = 0.25 * (max(y.max(), r.max()) - min(y.min(), r.min())) + 0.1
            ym, rm = y + c, r + c
            here, moved = self(ym - c, rm - c), self(ym, rm)  # not K(y, r): y + c rounds, which moves y - r
            with np.errstate(invalid="ignore"):
                kept = np.abs(((ym - c) - (rm - c)) - (ym - rm)) <= SHIFTED * np.abs(ym - rm)
            if (at := _mismatch(np.where(kept, here, np.nan), moved)) is not None:
                yi, rj = y[at[0], 0], r[0, at[1]]
                (a, b), (ya, ra), (yb, rb) = _apart(here[at], moved[at]), _apart(yi, rj), _apart(yi + c, rj + c)
                raise ValueError(f"difference=True does not hold: K({ya}, {ra}) = {a} but K({yb}, {rb}) = {b}")
        if self.homogeneous is not None:
            q = self.homogeneous
            scaled = self(SCALE * y, SCALE * r) / SCALE**q
            if (at := _mismatch(k, scaled)) is not None:
                yi, rj = y[at[0], 0], r[0, at[1]]
                (a, b), (ya, ra), (yb, rb) = _apart(k[at], scaled[at]), _apart(yi, rj), _apart(SCALE * yi, SCALE * rj)
                raise ValueError(
                    f"homogeneous={q:g} does not hold: K({ya}, {ra}) = {a} but K({yb}, {rb}) / {SCALE:g}^{q:g} = {b}",
                )


@dataclass(frozen=True)
class FoldedValue:
    """value(y, r) + parity value(y, -r), each zero outside the support: the value of a kernel folded by parity (spec
    7)."""

    value: Callable[[np.ndarray, np.ndarray], np.ndarray | float]
    support: str
    parity: int

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        own, image = self.sides(y, r)
        return own + self.parity * image

    def sides(self, y: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """value at r and at -r, each zero outside the support."""
        y, r = np.asarray(y, float), np.asarray(r, float)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            own = np.where(inside(self.support, y, r), self.value(y, r), 0.0)
            image = np.where(inside(self.support, y, -r), self.value(y, -r), 0.0)
        return own, image


def wide_product(first: np.ndarray, rest: Iterable[np.ndarray], twos: np.ndarray | int = 0) -> np.ndarray:
    """first times each array of rest and 2^twos, with the binary exponents summed apart: no partial product leaves the
    floats, so the product rounds as the plain one where that stays normal, and is 0 or inf only where its value is."""
    with np.errstate(all="ignore"):
        m, e = np.frexp(first)
        for value in rest:
            fm, fe = np.frexp(value)
            m, e = m * fm, e + fe
        return np.ldexp(m, e + twos)


def _apart(a: float, b: float) -> tuple[str, str]:
    """a and b with 6 digits, or with 17 where they differ but 6 digits tie."""
    digits = 17 if a != b and f"{a:.6g}" == f"{b:.6g}" else 6
    return f"{a:.{digits}g}", f"{b:.{digits}g}"


def _mismatch(a: np.ndarray, b: np.ndarray) -> tuple[int, int] | None:
    """The first index where a and b are both finite and differ by more than the tolerance of their size."""
    finite = np.isfinite(a) & np.isfinite(b)
    size = np.abs(a[finite & (a != 0)])
    floor = np.median(size) if size.size else 0.0  # near a zero of K, rounding moves K by more than its value
    with np.errstate(invalid="ignore"):
        bad = finite & (np.abs(a - b) > TOLERANCE * np.maximum(np.maximum(np.abs(a), np.abs(b)), floor))
    where = np.argwhere(bad)
    return (int(where[0][0]), int(where[0][1])) if len(where) else None
