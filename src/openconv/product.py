"""The product route of kernels on a grid of their own: T, the trapezoid in t with the kernel's interpolant, plus C,
the windows where the integrand is not smooth (spec 2026-11-15, Sections 6.1 to 6.5)."""

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property, partial
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

from openconv import parity as mirrors
from openconv._core import Fallback
from openconv._core import product as compiled
from openconv.backends import Layout, Points
from openconv.interpolant import GAP_POINTS, MACHINE, MAX_DEGREE, TAIL, Interpolant, geometric_tail
from openconv.trapezoid import diagonal
from openconv.weights.problem import tied

if TYPE_CHECKING:
    from openconv._core.kernel import Kern
    from openconv.forms import Form
    from openconv.grids import Grid, Map
    from openconv.kernels.sampled import Sampled

MAX_HALF_WIDTH = 16  # nodes on each side of a window's point
MAX_PIECE_NODES = 129  # tanh-sinh nodes on one piece of a window
MAX_WINDOWS = 4  # windows of one output: at r = y, at r = 0 and at the two ends of the data grid
SPAN = 4.0  # the tanh-sinh nodes lie at u in [-SPAN, SPAN]
FINE = 1e-10  # eps below which the tanh-sinh step is 1/16, else 1/8
CHUNK = 256  # outputs per batch of window points

__all__ = [
    "CHUNK",
    "GAP_POINTS",
    "LEBESGUE",
    "MAX_DEGREE",
    "MAX_HALF_WIDTH",
    "MAX_PIECE_NODES",
    "MAX_WINDOWS",
    "Folded",
    "Kappa",
    "Product",
    "degree",
    "em_weights",
    "plan",
    "tanh_sinh",
    "windows",
]


def _lebesgue(p: int) -> float:
    """The Lebesgue constant of p + 1 equispaced nodes at the points between their two central nodes."""
    nodes = np.arange(p + 1)
    u = p // 2 + np.linspace(0.0, 1.0, 1001)
    total = np.zeros(u.size)
    for k in nodes:
        others = nodes[nodes != k]
        total += np.abs(np.prod((u[:, None] - others) / (k - others), axis=1))
    return float(total.max())


LEBESGUE = (1.0, *(_lebesgue(p) for p in range(1, MAX_DEGREE + 1)))  # by degree p: the centered stencils of p + 1 nodes


def degree(order: int) -> int:
    """The degree p = order + 3 of the interpolants of the product route."""
    p = order + 3
    if p > MAX_DEGREE:
        raise ValueError(f"order {order} takes degree {p}, past MAX_DEGREE = {MAX_DEGREE}")
    return p


class Kappa:
    """kappa(x) of a Sampled kernel on W: form factors times the samples' interpolant, by parity at x < 0; past W's ends
    0 where the samples decayed below eps times the largest, else NaN, and below a first node past 0 the fit with the
    least estimate. Between nodes it takes log |v| or v, whichever meets degree p + 2 better at the midpoint."""

    def __init__(self, kernel: Sampled, degree: int, eps: float) -> None:
        if kernel.grid is None:
            raise ValueError("Kappa takes a Sampled kernel with a grid of its own")
        self.kernel, self.degree, self.eps = kernel, degree, eps
        grid = self.grid = kernel.grid
        self._sign = -1.0 if kernel.parity == "odd" else 1.0
        parity = None if kernel.parity is None else int(self._sign) * flip(kernel.form)
        self.interpolant = Interpolant(grid, degree, kernel.form, parity=parity)
        v = kernel.values
        largest = float(np.abs(v).max())
        self.decayed = (  # below the first node and past the last
            float(np.abs(v[:TAIL]).max()) < eps * largest,
            float(np.abs(v[-TAIL:]).max()) < eps * largest,
        )
        self._gap = None  # the error estimate of the fit below W's first node and its rounding
        if self.interpolant.fits and not self.decayed[0]:
            k, error, floor = self.interpolant.choose(v)
            self.interpolant.use(int(k[0]))
            self._gap = (float(error[0]), float(floor[0]))
        # the error of degree p from degree p + 2, which degree p - 2 overstates next to a family; p - 2 past MAX_DEGREE
        other = Interpolant(grid, degree + 2 if degree + 2 <= MAX_DEGREE else degree - 2, kernel.form, parity=parity)
        self._mid = grid.shifted(0.5).r[:-1]
        plain = np.abs(self.interpolant.values(v, self._mid) - other.values(v, self._mid))
        logged = np.abs(self.interpolant.values(v, self._mid, logs=True) - other.values(v, self._mid, logs=True))
        self._logs = logged < plain
        self._error = np.minimum(plain, logged)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """kappa at the points x, of any shape."""
        x = np.asarray(x, float)
        shape, x = x.shape, x.ravel()
        a = np.abs(x) if self.kernel.parity else x
        low, high = self.interpolant.low, float(self.grid.r[-1])
        out = np.full(a.size, math.nan)
        inside = (a >= low) & (a <= high)
        if inside.any():
            ai = a[inside]
            v = self.interpolant.values(self.kernel.values, ai, logs=self._logs)
            for factor in self.kernel.form.factors:
                v = v * factor.of(ai)
            out[inside] = v
        out[a > high] = 0.0 if self.decayed[1] else math.nan
        out[a < low] = 0.0 if self.decayed[0] else math.nan
        if self.decayed[0]:
            out[a < float(self.grid.r[0])] = 0.0
        if self.kernel.parity:
            out[x < 0] *= self._sign
        return out.reshape(shape)

    def reach(self) -> tuple[float, float]:
        """The range of x where kappa holds no NaN."""
        high = math.inf if self.decayed[1] else float(self.grid.r[-1])
        if self.kernel.parity:
            return (-high, high)
        return (-math.inf if self.decayed[0] else self.interpolant.low, high)

    def worst(self) -> float | None:
        """The x near which the interpolant misses eps times the largest sample at W's midpoints, or None (spec 6.2)."""
        return self._worst

    @cached_property
    def _worst(self) -> float | None:
        p, v, mid = self.degree, self.kernel.values, self._mid
        rows = self.interpolant.rows(mid)
        rows.data = np.abs(v)[rows.indices]
        stencil = rows.max(axis=1).toarray().ravel()
        excess = self._error - (self.eps * float(np.abs(v).max()) + 4 * MACHINE * LEBESGUE[p] * stencil)
        if not np.any(excess > 0):
            return None
        k = int(np.argmax(excess))
        near = slice(max(k - p, 0), k + p + 1)  # a kink spreads over the p + 1 stencils that hold it: their center
        weight = np.maximum(excess[near], 0.0)
        return float(np.sum(weight * mid[near]) / np.sum(weight))

    def below(self) -> str | None:
        """The warning of spec 6.2 where the error of the fit below the first node of W passes eps, or None."""
        d = self._below
        if d is None:
            return None
        return (
            "the samples of the Sampled kernel do not fix it below the first node of its grid W, at x <"
            f" {float(self.grid.r[0]):.6g}: there the fits two and four degrees lower put its error at {d:.2g} times the"
            " largest sample, more than eps. Causes: a kernel that varies too much near x = 0 or near W's first nodes"
            " for W's start, or a family at x = 0 that the form does not declare"
        )

    @property
    def _below(self) -> float | None:
        if self._gap is None:
            return None
        (d, floor), largest = self._gap, float(np.abs(self.kernel.values).max())
        return d / largest if d > self.eps * largest + floor else None

    def check(self) -> str | None:
        """The warning of spec 6.2 where the interpolant misses eps times the largest sample at W's midpoints."""
        worst = self.worst()
        if worst is None:
            return None
        return (
            f"the samples of the Sampled kernel are not smooth at the steps of its grid W near x = {worst:.6g}: the"
            f" interpolant of degree {self.degree} misses eps times the largest sample there. Causes: a kink, a jump, a"
            " family that the form does not declare, noise in the samples, or steps of W too coarse for eps"
        )


class Folded:
    """K(y, r) = kappa(y - r), plus sign kappa(y + r) under parity: the kernel of the product route (spec 6.1, 6.5)."""

    def __init__(self, kappa: Kappa, sign: int | None) -> None:
        self.kappa, self.sign = kappa, sign

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        y, r = np.asarray(y, float), np.asarray(r, float)
        return self.of(y - r, y + r)

    def of(self, minus: np.ndarray, plus: np.ndarray) -> np.ndarray:
        """K from its offsets y - r and y + r, which the windows compute without cancellation."""
        out = self.kappa(minus)
        if self.sign is not None:
            out = out + self.sign * self.kappa(plus)
        return out


class Gap:
    """The piece of C from r = 0 to the first node r0 under parity, by tanh-sinh in r with y - r from y - r0 by the
    quotient of the map; with the difference of the data's fit there and the fit two degrees lower in place of the
    samples, times the tail factor of the fits two and four lower, the error of that fit, unseen by Richardson (6.7)."""

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        folded: Folded,
        grid: Grid,
        rule: tuple[np.ndarray, np.ndarray, np.ndarray],
        tau: np.ndarray,
        y: np.ndarray,
        data: Interpolant,
        form: Form | None,
        scale: np.ndarray | None,
    ) -> None:
        self.folded, self.grid, self.rule, self.tau, self.y, self.scale = folded, grid, rule, tau, y, scale
        lower, upper, _ = rule
        r0 = float(grid.r[0])
        self.radii = np.where(lower < 1 / 2, r0 * lower, r0 - r0 * upper)
        below = data.below
        if below is None:
            raise ValueError("the data grid starts at r <= 0, so no piece lies below its first node")
        fit, low, lowest = data.extrapolation(self.radii)
        self.fit, self.families, self.nodes = below, bool(data.families), below.nodes
        factor = _factor(form, self.radii)[:, None]  # the differences over the nodes, times the data factors
        self.difference, self.second = (fit - low) * factor, (low - lowest) * factor
        self._cache: tuple[bytes, np.ndarray] | None = None

    def line(self) -> str:
        """The line of summary on the fit below the first node."""
        fit, r = self.fit, self.grid.r
        kind, power = ("even", 2 * fit.degree) if fit.parity == 1 else ("odd", 2 * fit.degree + 1)
        extra = 2 * fit.family_degree + 1
        families = f" plus each family times a polynomial of degree up to {extra} whose product with it is {kind}"
        families = families if self.families else ""
        return (
            f"data below the first node, r < {r[0]:.6g}: a fit on {fit.nodes.size} nodes up to r ="
            f" {r[fit.nodes[-1]]:.6g}, an {kind} polynomial of degree {power}{families}; estimate_error adds its error"
        )

    def _rows(self, outputs: np.ndarray) -> np.ndarray:
        """The weights at the radii times the difference of the fits, one row per output over the fit's nodes, kept
        for the outputs of the last call; the weights by CHUNK outputs, which bounds their memory."""
        key = outputs.tobytes()
        cached = self._cache
        if cached is None or cached[0] != key:
            rows = [self.weights(outputs[k : k + CHUNK]) @ self.difference for k in range(0, outputs.size, CHUNK)]
            cached = self._cache = (key, np.vstack(rows) if rows else np.zeros((0, self.nodes.size)))
        return cached[1]

    def weights(self, outputs: np.ndarray) -> np.ndarray:
        """The weights at the radii, one row per output."""
        _, upper, dw = self.rule
        m, tf, r0 = self.grid.map, float(self.grid.t[0]), float(self.grid.r[0])
        tau, y = self.tau[outputs], self.y[outputs]
        base = (np.real(m.ratio(np.full(tau.size, tf), tau)) * (tau - tf))[:, None]
        return r0 * dw * self.folded.of(base + r0 * upper, y[:, None] + self.radii[None, :])

    def error(self, f: np.ndarray, outputs: np.ndarray) -> np.ndarray:
        """|the piece times f| at these outputs with the difference of the fits, times the tail factor of the
        differences at the radii, per column of f."""
        local = f[self.nodes]
        first, second = self.difference @ local, self.second @ local
        out = self._rows(outputs) @ local
        if self.scale is not None:
            out = out * (self.scale[outputs] if out.ndim == 1 else self.scale[outputs, None])
        return np.abs(out) * geometric_tail(np.abs(first).max(axis=0), np.abs(second).max(axis=0))


@dataclass
class Product:
    """A plan of the product route: T as points for a backend, C, the outputs, the lines of summary, the warnings, the
    kernel of T in the core (None on the Python route), the planner that summary names and the part of C below the
    first node under parity."""

    points: Points
    corrections: sparse.csr_array
    y: np.ndarray
    lines: tuple[str, ...]
    messages: list[str]
    kern: Kern | None
    planner: str
    gap: Gap | None = None


def _bernoulli(m: int) -> list[Fraction]:
    b = [Fraction(1)]
    for k in range(1, m + 1):
        b.append(-sum((math.comb(k + 1, j) * b[j] for j in range(k)), Fraction(0)) / (k + 1))
    return b


def em_weights(s: int) -> np.ndarray:
    """The weights in units of h on nodes e - s .. e + s of sum_k B_2k h^2k / (2k)! g^(2k-1)(t_e), k = 1 .. s: the
    derivatives of the polynomial of degree 2s through the nodes, in exact arithmetic."""
    b, z = _bernoulli(2 * s), range(-s, s + 1)
    out = []
    for j in z:
        coefficients = [Fraction(1)]  # of x^m in the Lagrange polynomial of node j
        for k in z:
            if k != j:
                grown = [Fraction(0)] * (len(coefficients) + 1)
                for m, c in enumerate(coefficients):
                    grown[m + 1] += c / (j - k)
                    grown[m] -= c * k / (j - k)
                coefficients = grown
        out.append(float(sum((b[2 * k] / (2 * k) * coefficients[2 * k - 1] for k in range(1, s + 1)), Fraction(0))))
    return np.array(out)


def tanh_sinh(step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For the unit piece: the distances of the tanh-sinh nodes at u = -SPAN .. SPAN from its lower and its upper end,
    and their weights."""
    u = np.arange(-round(SPAN / step), round(SPAN / step) + 1) * step
    v = np.pi / 2 * np.sinh(u)
    return 1 / (1 + np.exp(-2 * v)), 1 / (1 + np.exp(2 * v)), np.pi / 2 * np.cosh(u) * step / (2 * np.cosh(v) ** 2)


def windows(  # noqa: PLR0913
    grid: Grid,
    i: np.ndarray,
    theta: float,
    d: int,
    s: int,
    *,
    folded: bool,
    at_y: int | None = None,
    at_zero: int | None = None,
) -> list[list[tuple[int, int]]]:
    """Per output, the node ranges of its windows: at_y nodes around r = y, at_zero at the grid start and at r = 0 on
    grids that hold it without parity, d at the grid end (at_y and at_zero d where not given); ends within s nodes of a
    grid end move to it, and windows nearer than 2s + 1 merge."""
    at_y, at_zero = d if at_y is None else at_y, d if at_zero is None else at_zero
    last = grid.n - 1
    fixed = [(0, at_zero), (last - d, last)]
    if not folded and grid.r[0] < 0 < grid.r[-1]:
        z = round((float(np.real(grid.map.inverse(np.array(0.0)))) - grid.t0) / grid.h)
        fixed.append((z - at_zero, z + at_zero))
    extra = int(theta > 0)
    out = []
    for k in np.asarray(i).tolist():
        spans = sorted(
            (0 if a < s else a, last if b > last - s else b) for a, b in [*fixed, (k - at_y, k + at_y + extra)]
        )
        merged = [list(spans[0])]
        for a, b in spans[1:]:
            if a - merged[-1][1] < 2 * s + 1:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        if len(merged) > MAX_WINDOWS:
            raise ValueError(f"an output takes {len(merged)} windows, past MAX_WINDOWS = {MAX_WINDOWS}")
        out.append([(a, b) for a, b in merged])
    return out


def _in_t(folded: Folded, m: Map, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """K at the points of s and t, as the backends take it."""
    return folded(np.real(m.phi(s)), np.real(m.phi(t)))


def _image(m: Map, s: np.ndarray) -> np.ndarray:
    """tau(s) of r = -y, where kappa(y + r) meets x = 0."""
    with np.errstate(all="ignore"):
        return np.asarray(m.inverse(-np.real(m.phi(np.real(s))) + 0j), complex)


def plan(  # noqa: PLR0913
    kernel: Sampled,
    grid: Grid,
    theta: float,
    *,
    order: int,
    eps: float,
    parity: str | None,
    data: Form | None,
    result: Form | None,
    why: str | None = None,
) -> Product:
    """T and C of the product route on the data grid, for outputs at t0 + (i + theta) h (spec 6.1 to 6.5); T in the
    core unless why gives the reason it leaves the plan to Python or the core cannot take the grids."""
    p = degree(order)
    d, s = p + 1, math.ceil((p + 1) / 2) + 1
    if d > MAX_HALF_WIDTH:
        raise ValueError(
            f"order {order} takes windows of {d} nodes on each side of their point, past MAX_HALF_WIDTH = {MAX_HALF_WIDTH}",
        )
    rule = tanh_sinh(1 / 16 if eps < FINE else 1 / 8)
    if rule[0].size > MAX_PIECE_NODES:
        raise ValueError(
            f"eps = {eps:.3g} takes {rule[0].size} tanh-sinh nodes per piece of a window, past MAX_PIECE_NODES ="
            f" {MAX_PIECE_NODES}",
        )
    sign = mirrors.sign(parity)
    if sign is not None and grid.r[0] < 0:
        raise ValueError(
            f"under parity the product route integrates from r = 0, so the data grid must start at r >= 0, but it"
            f" starts at r = {grid.r[0]:.6g}",
        )
    kappa = Kappa(kernel, p, eps)
    folded = Folded(kappa, sign)
    kern = None
    if why is None:
        try:
            kern = compiled.kern(kappa, sign, grid)
        except Fallback as err:
            why = str(err)
    m, n, h = grid.map, grid.n, grid.h
    t = np.asarray(grid.t, float)
    tau = t if theta == 0 else grid.t0 + (np.arange(n) + theta) * h
    r, y = np.real(m.phi(t)), np.real(m.phi(tau))
    _reach(kappa, y, r, sign)
    _converge(kernel, data, sign, theta=theta, y=y, r=r)
    jac = np.real(m.dphi(t))
    factor = _factor(data, r)
    weights = h * jac * factor
    weights[[0, -1]] /= 2
    scale = _scale(result, y)
    left = np.flatnonzero(~np.isfinite(folded(y, r))) if theta == 0 else np.array([], dtype=int)
    points = Points(
        tau,
        t,
        weights,
        partial(_in_t, folded, m),
        (left, left),
        scale=scale,
        curves=(diagonal,) if sign is None else (diagonal, partial(_image, m)),
        layout=Layout(grid.t0, h, theta),
    )
    # a factor's singularity d nodes past a window end spoils the Euler-Maclaurin stencil there: 2d keeps it off
    singular = bool(kernel.form is not None and kernel.form.factors)
    at_y = 2 * d if singular else d
    at_zero = 2 * d if (data is not None and data.factors) or (singular and sign is not None) else d
    spans = windows(grid, np.arange(n), theta, d, s, folded=sign is not None, at_y=at_y, at_zero=at_zero)
    interpolant = Interpolant(grid, p, data, parity=None if sign is None else sign * flip(data))
    gap = (
        None if sign is None or interpolant.below is None else Gap(folded, grid, rule, tau, y, interpolant, data, scale)
    )
    if kern is None:
        assembly = _Assembly(grid, folded, interpolant, data, rule, em_weights(s), s, tau, y, r, jac * factor, gap)
    else:
        assembly = compiled.Windows(kern, interpolant, data, rule, em_weights(s), s, tau, y, r, jac * factor, grid)
    blocks = [assembly.rows(np.arange(k, min(k + CHUNK, n)), spans[k : k + CHUNK]) for k in range(0, n, CHUNK)]
    lines, messages = _report(kappa, gap, spans, s, rule[0].size)
    corrections = sparse.vstack(blocks, format="csr")
    if scale is not None:
        corrections = (sparse.diags_array(scale) @ corrections).tocsr()
    planner = "product route in the core" if why is None else f"product route in Python ({why})"
    return Product(points, corrections, y, lines, messages, kern, planner, gap)


def _report(
    kappa: Kappa,
    gap: Gap | None,
    spans: list[list[tuple[int, int]]],
    s: int,
    nodes: int,
) -> tuple[tuple[str, ...], list[str]]:
    """The lines of summary and the warnings of a plan of the product route."""
    p, worst, count = kappa.degree, kappa.worst(), [len(w) for w in spans]
    lines = (
        "route: product (spec M8)",
        (
            f"windows per output: {min(count)} to {max(count)}, half-width {p + 1}, Euler-Maclaurin to B_{2 * s},"
            f" tanh-sinh {nodes} nodes per piece"
        ),
        f"interpolation: degree {p}, check {'passed' if worst is None else f'warned at x = {worst:.6g}'}",
    )
    if gap is not None:
        lines += (gap.line(),)
    fit, below, w = kappa.interpolant.below, kappa.below(), kappa.grid.r
    if fit is not None and kappa.decayed[0]:
        lines += (f"kernel below the first node of W, x < {w[0]:.6g}: 0, as its first {TAIL} samples decayed",)
    elif fit is not None:
        status = "passed" if below is None else "warned"
        line = f"kernel below the first node of W, x < {w[0]:.6g}: a fit on {fit.nodes.size} nodes up to x ="
        lines += (f"{line} {w[fit.nodes[-1]]:.6g}, check {status}",)
    return lines, [text for text in (kappa.check(), below) if text is not None]


def _at_zero(form: Form | None, *, families: bool = False) -> list:
    """The factors of a form at 0, or its families there."""
    if form is None:
        return []
    return [f for f in (form.extra if families else form.factors) if f.at == 0]


def flip(form: Form | None) -> int:
    """-1 where the form has an odd count of odd factors at 0, which flips the parity of the samples, else 1."""
    return -1 if sum(f.odd for f in _at_zero(form)) % 2 else 1


def _lead(form: Form | None, samples: int | None) -> tuple[Fraction, bool]:
    """The exponent of S v at 0 and whether S v is odd there: v from its lowest family, or v ~ x where v is odd."""
    terms = [(Fraction(1), True) if samples == -1 else (Fraction(0), False)]
    terms += [(Fraction(f.alpha), bool(f.odd)) for f in _at_zero(form, families=True)]
    beta, odd = min(terms, key=lambda term: term[0])
    factors = _at_zero(form)
    return tied(sum((Fraction(f.alpha) for f in factors), beta)), odd != (sum(f.odd for f in factors) % 2 == 1)


def _diverges(alpha: Fraction, y: float, at: str, *, odd: bool, hint: str = "") -> None:
    """Raises where |x|^alpha does not integrate: a principal value (odd, at -1, on both sides) the route lacks."""
    if alpha > -1:
        return
    if alpha == -1 and odd:
        raise NotImplementedError(
            f"the integral at y = {y:.6g} is a principal value at {at}: the product route takes none (spec M8)",
        )
    raise ValueError(f"the integral diverges at y = {y:.6g}: the exponents at {at} add up to {float(alpha):g}{hint}")


def _converge(  # noqa: PLR0913
    kernel: Sampled,
    data: Form | None,
    sign: int | None,
    *,
    theta: float,
    y: np.ndarray,
    r: np.ndarray,
) -> None:
    """Raises where an output's integral diverges: at r = y, at r = 0, and where an output sits at r = 0."""
    own = None if kernel.parity is None else (-1 if kernel.parity == "odd" else 1)
    alpha, odd = _lead(kernel.form, None if own is None else own * flip(kernel.form))
    _diverges(alpha, float(y[0]), f"r = y = {y[0]:.6g}", odd=odd)
    if sign is None and not r[0] <= 0 <= r[-1]:
        return
    beta, odd_data = _lead(data, None if sign is None else sign * flip(data))
    inside = sign is None and r[0] < 0 < r[-1]  # both sides of r = 0; under parity the fold takes r >= 0
    gain = 1 if sign == -1 else 0  # kappa(y - r) - kappa(y + r) vanishes at r = 0
    _diverges(beta + gain, float(y[0]), "r = 0", odd=inside and odd_data)
    zero = np.flatnonzero(y == 0)
    if zero.size and not (sign is not None and own == -sign):  # kappa(-r) + P kappa(r) is 0 where P = -own
        hint = f": an output_shift such as output_shift={0.5 if theta == 0 else 0} moves the outputs off r = 0"
        _diverges(tied(alpha + beta), 0.0, "r = 0", odd=inside and odd != odd_data, hint=hint)


def _factor(data: Form | None, r: np.ndarray) -> np.ndarray:
    """The data factors S at r, 0 where S is not finite: the windows integrate there (spec 6.4)."""
    if data is None or not data.factors:
        return np.ones(np.shape(r))
    with np.errstate(all="ignore"):
        v = data(r)
    return np.where(np.isfinite(v), v, 0.0)


def _scale(result: Form | None, y: np.ndarray) -> np.ndarray | None:
    """1 / R at the outputs, or None without result factors; raises where R is zero or not finite at an output."""
    if result is None or not result.factors:
        return None
    with np.errstate(all="ignore"):
        out = 1 / result(y)
    bad = ~np.isfinite(out) | (out == 0)
    if bad.any():
        raise NotImplementedError(
            f"the result form is zero or not finite at y = {y[bad][0]:.6g}, an output: the product route takes no"
            " limit rows (spec M8), and an output_shift such as output_shift=0.5 moves the outputs off it",
        )
    return out


def _reach(kappa: Kappa, y: np.ndarray, r: np.ndarray, sign: int | None) -> None:
    """Raises where the plan needs kappa at offsets x that W does not reach (spec 6.2)."""
    low, high = kappa.reach()
    first = 0.0 if sign is not None else float(r[0])
    lowest, highest = float(y[0] - r[-1]), float(y[-1] - first)
    if sign is not None:
        highest = max(highest, float(y[-1] + r[-1]))
    end = float(kappa.grid.r[-1])
    if highest > high or (kappa.kernel.parity and -lowest > high):
        largest = max(highest, -lowest) if kappa.kernel.parity else highest
        raise ValueError(
            f"the plan needs the kernel at offsets up to x = {largest:.6g}, but its grid W ends at x = {end:.6g}, where"
            " its samples have not decayed below eps times the largest: extend W",
        )
    if lowest < low:
        raise ValueError(
            f"the plan needs the kernel at offsets down to x = {lowest:.6g}, but its grid W starts at x = {low:.6g}: a"
            " kernel without parity needs W to hold every offset, x < 0 included, or parity='even' or 'odd'",
        )


class _Assembly:
    """The rows of C for a batch of outputs: each window's integral by tanh-sinh minus its trapezoid and its
    Euler-Maclaurin terms at inner ends, as sparse products of the window points with the rows of the data's
    interpolant (spec 6.3)."""

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        grid: Grid,
        folded: Folded,
        data: Interpolant,
        form: Form | None,
        rule: tuple[np.ndarray, np.ndarray, np.ndarray],
        em: np.ndarray,
        s: int,
        tau: np.ndarray,
        y: np.ndarray,
        r: np.ndarray,
        jac: np.ndarray,
        gap: Gap | None,
    ) -> None:
        self.grid, self.folded, self.data, self.form, self.em, self.s = grid, folded, data, form, em, s
        self.lower, self.upper, self.dw = rule
        self.tau, self.y, self.r, self.jac = tau, y, r, jac
        self.t = np.asarray(grid.t, float)
        inside = folded.sign is None and r[0] < 0 < r[-1]
        self.zero = float(np.real(grid.map.inverse(np.array(0.0)))) if inside else math.nan
        self.gap = gap

    def rows(self, outputs: np.ndarray, spans: list[list[tuple[int, int]]]) -> sparse.csr_array:
        """The rows of C of these outputs, from their windows."""
        owner = np.repeat(np.arange(outputs.size), [len(w) for w in spans])
        a, b = (np.array([w[k] for ws in spans for w in ws], dtype=np.int64) for k in (0, 1))
        shape = (outputs.size, self.grid.n)
        node, coefficient, where = self._smooth(a, b)
        i = outputs[owner[where]]
        with np.errstate(all="ignore"):
            k = self.folded(self.y[i], self.r[node])
        k = np.where((node == i) & (self.tau[i] == self.t[node]) & ~np.isfinite(k), 0.0, k)  # left-out pairs
        smooth = sparse.csr_array((coefficient * self.jac[node] * k, (owner[where], node)), shape=shape)
        exact = self._exact(outputs, owner, a, b)
        return (exact - smooth).tocsr()

    def _smooth(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The nodes, coefficients and windows of the trapezoid on each window, with half weights at its ends, plus the
        Euler-Maclaurin terms at its inner ends."""
        h, s, last = self.grid.h, self.s, self.grid.n - 1
        size = b - a + 1
        where = np.repeat(np.arange(a.size), size)
        node = np.arange(size.sum()) - np.repeat(np.cumsum(size) - size, size) + a[where]
        coefficient = np.where((node == a[where]) | (node == b[where]), h / 2, h)
        stencil = np.arange(-s, s + 1)
        parts = [(node, coefficient, where)]
        for ends, sign in ((a, 1.0), (b, -1.0)):
            inner = np.flatnonzero((ends != 0) & (ends != last))
            parts.append(
                (
                    (ends[inner, None] + stencil).ravel(),
                    np.tile(sign * h * self.em, inner.size),
                    np.repeat(inner, stencil.size),
                ),
            )
        nodes, coefficients, owners = (np.concatenate(x) for x in zip(*parts, strict=True))
        return nodes, coefficients, owners

    def _exact(self, outputs: np.ndarray, owner: np.ndarray, a: np.ndarray, b: np.ndarray) -> sparse.csr_array:
        """The integral of each window by tanh-sinh on its pieces, cut at r = y and r = 0, and from r = 0 under parity."""
        m, t = self.grid.map, self.t
        gi = outputs[owner]
        ti = self.tau[gi]
        cuts = np.full((a.size, 4), math.nan)
        cuts[:, 0], cuts[:, 3] = t[a], t[b]
        on = (ti > t[a]) & (ti < t[b])
        cuts[on, 1] = ti[on]
        if math.isfinite(self.zero):
            on = (self.zero > t[a]) & (self.zero < t[b]) & (self.zero != ti)
            cuts[on, 2] = self.zero
        cuts = np.sort(cuts, axis=1)
        valid = np.isfinite(cuts[:, :-1]) & np.isfinite(cuts[:, 1:])
        piece = np.nonzero(valid)[0]
        lo, hi = cuts[:, :-1][valid][:, None], cuts[:, 1:][valid][:, None]
        length = hi - lo
        target, y = self.tau[gi[piece]][:, None], self.y[gi[piece]][:, None]
        tq = np.where(self.lower < 1 / 2, lo + length * self.lower, hi - length * self.upper)
        offset = np.where(hi == target, length * self.upper, np.where(lo == target, -length * self.lower, target - tq))
        with np.errstate(all="ignore"):
            minus = np.real(m.ratio(tq, np.broadcast_to(target, tq.shape))) * offset
        rq = np.clip(np.real(m.phi(tq)), self.r[0], self.r[-1])
        values = [length * self.dw * np.real(m.dphi(tq)) * self.folded.of(minus, y + rq)]
        owners, radii, ts = [np.repeat(owner[piece], self.dw.size)], [rq.ravel()], [tq.ravel()]
        if self.gap is not None:
            first = np.flatnonzero(a == 0)
            values.append(self.gap.weights(gi[first]))
            owners.append(np.repeat(owner[first], self.dw.size))
            radii.append(np.tile(self.gap.radii, first.size))
        weights = np.concatenate([v.ravel() for v in values])
        weights = weights * _factor(self.form, np.concatenate(radii))
        rows = self.data.rows(radii[0], ts[0])
        if len(radii) > 1:
            rows = sparse.vstack([rows, self.data.rows(radii[1])], format="csr")
        spread = sparse.csr_array(
            (weights, (np.concatenate(owners), np.arange(weights.size))),
            shape=(outputs.size, weights.size),
        )
        return spread @ rows
