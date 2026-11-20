"""The v1 rule (spec Section 10): the sites of each output, their weights in C, and the points of T."""

import cmath
import contextlib
import heapq
import itertools
import math
from array import array
from collections import Counter
from copy import replace
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, cached_property, lru_cache, partial
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy import sparse
from scipy.special import gammaln, kve

from openconv import limits
from openconv.backends import Curve, Layout, Points, Toeplitz
from openconv.forms import Form
from openconv.grids import Atomic, DoubleExp, Log, Sinh, Uniform
from openconv.kernels.sampled import Bound
from openconv.kernels.terms import BIG, TINY, TOLERANCE, FoldedValue, Kernel, Power, Term, inside, wide_product
from openconv.meetings import constant
from openconv.weights import COUNT, mixed, stored, tables
from openconv.weights.problem import (
    MAX_LOG_SETS,
    MAX_LOGS,
    ONE,
    Earlier,
    Factor,
    Problem,
    check_convergent,
    exact,
    summed,
    tied,
)
from openconv.weights.routes import CTX, axis_roots
from openconv.weights.solve import SingularError

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from openconv.grids import Grid, Map
    from openconv.weights.problem import Shape

EPS = float(10 * np.finfo(float).eps)
MAX_EXP = math.log(np.finfo(float).max)  # e^u is finite below this
SNAP = 1e-12  # in steps: points and nodes this near coincide, or within their rounding if larger (spec 10, step 7)
ROUNDING = 16 * np.finfo(float).eps  # relative: the rounding of a position, from t, t0 and r through the map
NOISE = 4 * np.finfo(float).eps  # in steps, like SNAP: complex points move only by rounding, a move s costs s / lift
DENOMINATOR = 1000  # an output shift within SNAP of a fraction with this denominator or less is that fraction
MAX_GROWTH = 100  # terms over value at the nodes of an output: past 150, kernel 4 at order 6 loses to order 0
KINK_REACH = 1.0  # in t: nearer a range end, a kink bends u like (t - t_q)^alpha; farther, the map dominates
CARRY = 1  # past this exponent, an earlier site's weights on a range end's nodes cancel the end's in double
LEAVE = (  # C_k for k = 1 to 19: a real point rho steps away that u takes costs C_k (rho - (k - 1) / 2)^-(k + 1)
    0.099,
    0.098,
    0.16,
    0.39,
    1.5,
    6.2,
    32,
    190,
    1.4e3,
    1.3e4,
    1.5e5,
    2e6,
    2.8e7,
    4.7e8,
    7.6e9,
    1.5e11,
    2.9e12,
    6.2e13,
    1.4e15,
)
KERNEL, DATA, KINK, END = 0, 1, 2, 3  # the ranks of sites: kernel points, data points, kinks, range ends (spec 9.1)
SENT = 2  # Place.kind of a real point that the map sends off the axis: 0 is a real place, 1 a pair
SHAPED = 3  # Place.kind of a sent point whose factor W holds whole, with every preimage, by its shape (M9d3)
AXIS = 4  # Place.kind of a real place whose factor W holds whole, with every root of phi(t) = y, by its shape (M9e)
BISECTION = 1e-12  # in t: the accuracy of axis_limit
NEWTON = 50  # steps of preimage(): Newton converges quadratically from a start where log phi has grown by 2 pi i
CHUNK = 1 << 14  # sites of a group that rule() computes at once: its arrays take a few MB each
MAX_FAMILIES = 8  # extra families of a data form with mirror images, which add absorber rows, or of a result form
MAX_EXPONENTS = 1024  # exponents of powers kept as exact fractions: a kernel and a data form declare a few

type Declared = tuple[Power, bool]  # a factor, and whether the kernel declares it (else the data form)
type Point = tuple[Fraction, Fraction]  # a position in steps and a lift off the axis in steps, 0 for real points
type Done = tuple[Place, tuple[int, ...], tuple[int, ...], list[Place]]  # a site: place, sides, offsets, held points


@dataclass(frozen=True)
class Rule:
    """T as points for a backend and C as a sparse matrix: the result is T f + C f (spec Section 10). The samples on
    the void nodes, the nodes of extra families of the data not 0 there in floats, take no weight (spec 9.4). Those
    on the zeros, the other nodes of log families that mix no rows, must be finite: the family is 0 there."""

    points: Points
    corrections: sparse.csr_array
    void: tuple[int, ...] = ()
    zeros: tuple[int, ...] = ()


@dataclass(frozen=True)
class Place:
    """Declared points of a term that coincide at an output, or a range end: x in steps, tau in t, sigma in r.

    A complex point lies at x = Re tau with its factors lifted off the axis, and its site is the node that holds it.
    """

    x: Fraction
    tau: complex
    sigma: complex
    factor: Factor  # the product of the factors there, at x
    data: Factor  # the product of the data factors among them
    rank: int
    pairs: tuple[Place, ...] = ()  # the complex points whose site this node is

    def power(self, factor: Factor | None = None) -> Power:
        """A product of the factors here, by default all of them, as one power to evaluate in u."""
        f = self.factor if factor is None else factor
        return Power(float(f.alpha) / 2 if self.kind in (SENT, SHAPED) else float(f.alpha), self.sigma, f.odd, f.logs)

    @property
    def kind(self) -> int:
        """0 on the axis, AXIS there with an axis shape, 1 for a pair, SENT for a real sigma off the axis, whose factor
        holds its exponent twice, and SHAPED for one whose factor has a shape."""
        if not self.factor.lift:
            return 0 if self.factor.shape is None else AXIS
        if complex(self.sigma).imag:
            return 1
        return SENT if self.factor.shape is None else SHAPED

    @cached_property
    def kernel(self) -> Factor:
        """The product of the kernel's factors here: the factors without the data factors."""
        f, d = self.factor, self.data
        return Factor.of(
            tied(f.alpha - d.alpha),
            exact(self.x),
            f.logs - d.logs,
            odd=f.odd != d.odd,
            unit=ONE,
            lift=f.lift,
        )

    @cached_property
    def kink(self) -> bool:
        """Whether the kernel's factors here are a polynomial on each side of the point (spec 6.2, rule 5)."""
        return not self.factor.lift and kinked(self.kernel.alpha, self.kernel.logs)

    @property
    def trivial(self) -> bool:
        """Whether the place holds no factor: a range end, or a node without complex points."""
        return self.factor.trivial and not self.pairs

    @property
    def flat(self) -> tuple[Place, ...]:
        """The place and the complex points it holds."""
        return (self, *self.pairs)

    def __hash__(self) -> int:
        return self.hashed

    @cached_property
    def hashed(self) -> int:
        """The hash of the fields as dataclass makes it, kept: the planner hashes its places many times."""
        return hash((self.x, self.tau, self.sigma, self.factor, self.data, self.rank, self.pairs))


@dataclass(frozen=True)
class Site:
    """A site of one output and term: its problem, its stencil and how it splits the factors (spec 10, step 6)."""

    output: int
    term: int | None  # None: every term at once, from the kernel
    problem: Problem
    base: int  # the node at or right of the site, from which the offsets count
    offsets: tuple[int, ...]
    held: tuple[Place, ...]  # in W: the site, the earlier sites and the outside points it holds
    loose: tuple[Power, ...]  # in u: the later sites, the other outside points and the far points
    data: tuple[Power, ...]  # the data factors in u, which a site of every term takes
    families: tuple[Factor, ...] = ()  # an absorber's extra families, in steps from the site (spec 9.4)
    settled: tuple[Factor, ...] = ()  # those of the earlier absorbers, which its weights keep exact
    extra: int = 0  # an absorber's rows of xi^m past the order, which keep it off the error of the smooth part


def weight_class(group: Group) -> str:
    """The class of spec 9.3 whose weights a group of sites takes."""
    problem = group.problem
    if group.families:  # the absorbers of extra families of the data
        return "mixed"
    if group.rows or group.direct:  # a direct group: a family of one site, from its own problem
        return "per site" if group.direct else "table in n"
    if tables.folds(problem):
        return "folded"
    factors = (*problem.product, *problem.lifted)
    if any(f.lift or f.shape for f in (problem.factor, *factors)):
        return "per site, Euler-Maclaurin"
    if problem.kind == "universal":
        return "universal"
    return "table in n" if all(f.at.denominator <= DENOMINATOR for f in factors) else "per site"


class Chunk(NamedTuple):
    """Sites of a group as arrays: their numbers in the order of all sites, outputs, nodes, gaps and points."""

    number: np.ndarray
    output: np.ndarray
    nodes: np.ndarray  # (site, stencil node)
    gap: np.ndarray
    points: np.ndarray  # (site, point): of the factors in W, then of the logged factors, then of the powers in u


class Group:
    """Sites that rule() computes at once: one term, stencil and problem, or family of problems with rows, and the same
    factors in W and u. A site keeps its number, output, node, gap and points as 8-byte numbers (spec 10)."""

    def __init__(self, site: Site, *, rows: bool) -> None:
        self.term, self.offsets, self.problem, self.rows = site.term, site.offsets, site.problem, rows
        self.direct = False  # a family of one site that takes the weights of its own problem: Sites.lone()
        self.families, self.settled, self.extra = site.families, site.settled, site.extra
        self.p = sum(float(q.factor.alpha) for q in site.held)
        self.held = tuple((float(q.factor.alpha), q.kind) for q in site.held if q.factor.alpha)
        self.logged = tuple(bool(f.lift) for f in site.problem.logged)
        self.loose = tuple(
            (p, None) if callable(p.at) else (replace(p, at=0.0), bool(np.iscomplexobj(p.at))) for p in site.loose
        )
        self.values = array("d")

    def add(self, number: int, site: Site, gap: float, points: list[complex]) -> None:
        self.values.extend((number, site.output, site.base, gap))
        for z in points:
            self.values.extend((z.real, z.imag))

    def __len__(self) -> int:
        """The number of sites."""
        return len(self.values) // self.width

    @property
    def width(self) -> int:
        """The numbers a site keeps: its number, output, node and gap, and two for each point."""
        return 4 + 2 * (len(self.held) + len(self.logged) + sum(lifted is not None for _, lifted in self.loose))

    def chunks(self) -> Iterator[Chunk]:
        values = np.frombuffer(self.values).reshape(-1, self.width)
        offsets = np.array(self.offsets)
        for v in (values[start : start + CHUNK] for start in range(0, len(values), CHUNK)):
            number, output, base = (v[:, m].astype(int) for m in range(3))
            yield Chunk(number, output, base[:, None] + offsets, v[:, 3], v[:, 4:].view(complex))

    def split(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The points of the factors in W, of the logged factors and of the powers in u."""
        a, b = len(self.held), len(self.held) + len(self.logged)
        return points[:, :a], points[:, a:b], points[:, b:]


class Sites:
    """The sites of every output and term, with their problems and stencils (spec Section 10, steps 1 to 7)."""

    planner = "Python"  # what summary() names: the core, or Python and why the core left the plan

    def __init__(  # noqa: PLR0913
        self,
        kernel: Kernel,
        grid: Grid,
        *,
        order: int = 6,
        theta: float = 0.0,
        eps: float = EPS,
        data: Form | None = None,
        result: Form | None = None,
        first: int = 0,
        start: Fraction = Fraction(0),
        images: int | None = None,
        sampled: np.ndarray | None = None,
    ) -> None:
        """Parity (spec 7): the outputs from node first on, the summed range from start in steps, the image terms of a
        folded kernel from index images on, and the r of the sample on each node, grid.r unless the grid is mirrored."""
        self.data = Form() if data is None else data
        self.result = Form() if result is None else result
        if len(self.result.extra) > MAX_FAMILIES:
            raise ValueError(f"a result form takes at most {MAX_FAMILIES} extra families, got {len(self.result.extra)}")
        self.extra = extra_families(self.data.extra)
        self.own = list(kernel.families) if isinstance(kernel, Bound) else []  # the kernel's, at r = y (spec 6.4)
        # exponents of k or more need no rows, but at order 0 an infinite family still needs its convergence check
        self.mixing = [
            p for p in [*self.extra, *self.own] if Factor(p.alpha).alpha < order or family(p, Fraction(0)).singular
        ]
        self.kernel, self.grid, self.order = kernel, grid, order
        self.sampled = grid.r if sampled is None else sampled
        self.shift, self.lattice = exact_shift(theta)
        self.theta = float(self.shift)  # the outputs lie where the plan computes them, also where theta snaps
        self.other = "0" if self.shift == Fraction(1, 2) else "0.5"  # the output shift that hints suggest
        self.first, self.ends, self.images = first, (start, Fraction(grid.n - 1)), images
        self.targets = grid.t0 + (first + np.arange(grid.n - first) + self.theta) * grid.h
        self.y = grid.map.phi(self.targets)
        self.scale, self.limits = limits.scale(self)
        self.end_reach = end_reach(order, eps)  # in steps: range ends hold the farther ones nearer than this
        self.axis_limit = axis_limit(grid, self.end_reach)  # in t: kernel places below it take an axis shape
        self.real_reach = real_reach(order, eps)  # in steps: range ends leave real points past this
        self.eps = eps
        split = isinstance(kernel, Bound) and kernel.reach is not None
        self.split_reach = max(round(kernel.reach / grid.h), order + 2) if split else None  # in steps (spec 6.4)
        self.affine = isinstance(grid, Uniform)  # where r is affine in t, a kink is a polynomial in t too
        data_factors = [(p, False) for p in self.data.factors]
        self.declared = [[(p, True) for p in term.factors] + data_factors for term in kernel.terms]
        powers = [*(p for d in self.declared for p, _ in d), *self.mixing]
        self.messages: list[str] = []  # warnings for the plan: a second preimage within reach, mixed weights that lose
        # digits to the samples' noise
        self.located = {p: self.locate(p) for p in dict.fromkeys(powers)}
        self.void: set[int] = set()  # nodes of extra families that the samples hold off 0: execute zeroes them
        self.blocked: set[int] = set()  # at the output in planning, void too: the node of the kernel's families
        self.loud: list[tuple[float, float, float, int]] = []  # per chunk past GUARD: amplification, r, y, absorbers
        self.found: list[Site] = []  # the sites of the output in planning, which keep() then stores in groups
        self.groups: dict[tuple[object, ...], Group] = {}
        self.count = 0  # the sites stored, numbered in the order that rule() and its errors follow
        self.nodes: list[tuple[int, int, int, float]] = []  # output, node, term and share where C adds the plain rule
        self.analyse()

    def analyse(self) -> None:
        """The sites of every output and their groups, the left-out nodes and the limit rows (spec 10, steps 1 to 7)."""
        self.left = [self.output(i) for i in range(self.grid.n - self.first)]
        self.lone()
        self.limited = limits.rows(self)  # after the errors of the other outputs

    def lone(self) -> None:
        """A family of one site whose rows do not ship takes the weights of its own problem: one solve in place of 35
        rows (spec 9.3)."""
        for g in self.groups.values():
            if g.rows and len(g) == 1 and not tables.ships(g.problem, g.offsets, len(g.offsets)):
                g.rows, g.direct = False, True

    def locate(self, power: Power) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The point in r and t at every output, where it is far (at infinite t, or off the axis at order 0 or beyond
        reach of a mapped grid) and its snap window (spec 10). W holds a real point sent off the axis within reach; log
        factors, an odd sign or a family raise, and a second preimage within reach of a pair, not whole, warns."""
        y = self.y
        sigma = power.point(y)
        bad = ~np.isfinite(sigma)
        if bad.any():
            raise ValueError(
                f"the point of a factor with exponent {power.alpha:g} is not finite at y = {y[bad][0]:.6g}",
            )
        pair = np.imag(sigma) != 0
        if power.odd and pair.any():
            raise ValueError(f"the odd version needs a real point, got {sigma[pair][0]:.6g} at y = {y[pair][0]:.6g}")
        with np.errstate(all="ignore"):
            tau = np.asarray(self.grid.map.inverse(sigma))
            size = np.abs(sigma / self.grid.map.dphi(tau))
        lost = np.isnan(tau)
        if lost.any():
            raise ValueError(
                f"the grid's map cannot send the point r = {sigma[lost][0]:.6g} to t, at y = {y[lost][0]:.6g}",
            )
        lifted = np.imag(tau) != 0
        sent = lifted & ~pair  # singular at tau and its conjugate: W pairs them at sites near y, at range ends far off
        mapped = not isinstance(self.grid, Uniform)
        alpha = float(power.alpha)
        steps = np.where(pair, alias_reach(-alpha / 2, self.eps), alias_reach(-alpha, self.eps))
        beyond = mapped & (np.abs(np.imag(tau)) >= steps * self.grid.h)
        near = sent & ~beyond
        cause = " with log factors" if power.logs else " with an odd sign" if power.odd else ""
        if self.order and near.any() and not self.pairable(power):
            raise NotImplementedError(
                f"the grid's map sends the real point r = {sigma[near][0]:.6g} off the axis within reach"
                f"{cause or ' for a family'}, at y = {y[near][0]:.6g}: a step h below"
                f" {abs(np.imag(tau[near][0])) / steps[near][0]:.3g} moves it beyond reach",
            )
        # W holds tau and its conjugate, so u must not take another zero of phi - sigma, unless W holds them all
        if self.order and near.any() and not whole(self.grid, alpha, power.logs, odd=power.odd):
            other = preimage(self.grid.map, sigma[near], tau[near])
            close = np.abs(np.imag(other)) < steps[near] * self.grid.h
            if close.any():
                i = np.flatnonzero(close)[0]
                self.messages.append(
                    f"the grid's map sends the real point r = {sigma[near][i]:.6g} off the axis within reach with a"
                    f" second preimage t = {other[i]:.6g}, which u takes, at y = {y[near][i]:.6g} and"
                    f" {np.count_nonzero(close) - 1} more outputs, which may lose digits: a step h below"
                    f" {abs(np.imag(other[i])) / steps[near][i]:.3g} moves it beyond reach",
                )
        far = (lifted & (not self.order or beyond)) | np.isinf(tau)
        return sigma, tau, far, self.window(np.real(tau), size, lifted=lifted)

    def pairable(self, power: Power) -> bool:
        """Whether W can hold a real point that the map sends off the axis as one pair factor |t - tau|^(2 alpha): not
        with log factors, an odd sign or for a family."""
        return not power.logs and not power.odd and power not in self.mixing

    def window(self, t: np.ndarray, size: np.ndarray, *, lifted: np.ndarray | bool = False) -> np.ndarray:
        """The distance in steps within which a position at t snaps: SNAP, or NOISE for a complex one, or the rounding
        that t, t0 and size = |r / phi'(t)| carry into it where that is larger (spec 10, steps 6 and 7)."""
        with np.errstate(over="ignore"):  # past the floats in steps: positions() takes the point as far
            scale = (np.abs(t) + abs(self.grid.t0) + size) / self.grid.h
        return np.where(lifted, NOISE * np.maximum(1.0, scale), np.maximum(SNAP, ROUNDING * scale))

    def positions(self, i: int) -> tuple[dict[Power, Point | None], dict[Power, Point]]:
        """The exact positions in steps of the points at output i with their lifts, None for far ones and those past the
        floats in steps, and those of the far points off the axis, complex or sent ones that W can pair, which range
        ends hold within end reach (spec 10, step 5)."""
        h, t0 = self.grid.h, self.grid.t0
        known = [self.at(i)]
        out: dict[Power, Point | None] = {}
        distant: dict[Power, Point] = {}
        for power, (sigma, tau, far, window) in self.located.items():
            out[power] = None
            z = tau.item(i)  # Python numbers: the doubles of the arrays, without a numpy scalar for each
            if not cmath.isfinite(z):
                continue
            t, lift = z.real, abs(z.imag) / h
            x, tol = (t - t0) / h, window.item(i)
            if not (math.isfinite(x * self.lattice) and math.isfinite(lift)):
                continue
            on = Fraction(round(x * self.lattice), self.lattice)
            if sigma.item(i) == self.y.item(i):  # at y: a lattice point would move it off the range ends there
                at = known[0]
            else:
                at = on if abs(x - on) <= tol else next((p for p in known if abs(x - p) <= tol), Fraction(x))
            if at not in known:
                known.append(at)
            point = (at, Fraction(lift))
            if not far.item(i):
                out[power] = point
            elif point[1] and (sigma.item(i).imag or self.pairable(power)):
                distant[power] = point
        return out, distant

    def at(self, i: int) -> Fraction:
        """The position of output i in steps."""
        return self.first + i + self.shift

    def output(self, i: int) -> set[int]:
        """Finds the sites of output i, and returns the nodes that T leaves out for it (spec 10, steps 5 and 7)."""
        n, x_y = self.grid.n, self.at(i)
        at, distant = self.positions(i)
        self.void |= self.unread(i, at, [p for p in self.mixing if p not in self.own])
        self.blocked = self.void | self.unread(i, at, [p for p in self.mixing if p in self.own])
        real = [x for x, lift in filter(None, at.values()) if not lift]
        left = {int(x) for x in self.ends if x.denominator == 1}
        left |= {int(x) for x in real if x.denominator == 1 and 0 <= x < n}
        if x_y.denominator == 1 and x_y < n and any(self.kernel.support_of(t) != "all" for t in self.kernel.terms):
            left.add(int(x_y))
        groups = [grouped(d, at)[0] for d in self.declared]
        for term, g in zip(self.kernel.terms, groups, strict=True):
            lo, hi = self.span(term, x_y)
            left |= {anchor(x, lo, hi) for x, lift in g if lift and lo <= x <= hi and lo < hi}
        if i in self.limits:  # T's row is 0 there, and C's the limit row
            return left
        kinks = {x for g in groups for (x, lift), group in g.items() if not lift and kinked(*kernel_power(group))}
        self.pinned: set[tuple[Fraction, Fraction]] = set()
        count, self.keeps, self.spoiled = len(self.nodes), {}, {}
        for index in range(len(self.declared) if len(self.declared) > 1 and self.data.factors else 0):
            self.term(i, index, (at, distant), kinks, left, dry=True)  # the data points a range end keeps in one term
        self.pinned, split = self.split(), True
        while split:  # a site keeps the points within its stencil, and a data point it keeps in one term in all
            self.found, self.keeps, self.spoiled = [], {}, {}
            del self.nodes[count:]
            for index in range(len(self.declared)):
                self.term(i, index, (at, distant), kinks, left)
            split = self.split()
            self.pinned |= split
        self.keep(self.merge(i, self.found))
        return left

    def split(self) -> set[tuple[Fraction, Fraction]]:
        """The range ends and data points, by position, that one term keeps and another leaves, and the sites and the
        left points within their stencils."""
        kept = {pair for keeps in self.keeps.values() for pair, k in keeps.items() if k}
        dropped = {pair for keeps in self.keeps.values() for pair, k in keeps.items() if not k}
        return kept & dropped | {pair for pairs in self.spoiled.values() for pair in pairs}

    def unread(self, i: int, at: dict[Power, Point | None], powers: list[Power]) -> set[int]:
        """The nodes of the families whose samples the plan does not read: all but those where the family is 0 in
        floats, with a positive exponent, no log and its point on the r of the sample to the last bit (spec 7, 9.4)."""
        out = set()
        for p in powers:
            point = at[p]
            if point is None or point[1] or point[0].denominator != 1 or not 0 <= point[0] < self.grid.n:
                continue
            j = int(point[0])
            if p.alpha <= 0 or p.logs or complex(self.located[p][0][i]) != complex(self.sampled[j]):
                out.add(j)  # infinite, nan for 0 times a log, or off by the snap: the sample is no smooth value
        return out

    def families(self, at: dict[Power, Point | None]) -> dict[Fraction, tuple[Factor, ...]]:
        """The mixing families of the data and of the kernel by their position in steps, where it is near (spec 9.4)."""
        out: dict[Fraction, tuple[Factor, ...]] = {}
        for p in self.mixing:
            point = at[p]
            if point is not None and not point[1]:
                out[point[0]] = (*out.get(point[0], ()), family(p, point[0]))
        return out

    def span(self, term: Term, x_y: Fraction) -> tuple[Fraction, Fraction]:
        """The summed range of a term in steps: the grid, cut at the output by the term's support."""
        start, end = self.ends
        support = self.kernel.support_of(term)
        if support == "r > y":
            return max(start, x_y), end
        if support == "r < y":
            return start, min(end, x_y)
        return start, end

    def place(  # noqa: PLR0913
        self,
        i: int,
        x: Fraction,
        group: list[Declared],
        *,
        kink: bool = False,
        lift: Fraction = Fraction(0),
        mixing: bool = False,
    ) -> Place:
        """The place of the factors in group at x and lift steps off the axis, or a range end if group is empty.

        Data points rank with kinks where a term has a kink, so that every term orders its sites alike (spec 9.1).
        """
        if group:
            sigma, tau, *_ = self.located[group[0][0]]
            where, r = (
                (complex(tau.item(i)), complex(sigma.item(i))) if lift else (tau.item(i).real, sigma.item(i).real)
            )
        else:
            where = self.grid.t0 + float(x) * self.grid.h
            r = float(self.grid.map.phi(np.array(where)))
        logs = sum(p.logs for p, _ in group)
        if logs > MAX_LOGS:
            raise ValueError(
                f"the log factors at r = {r:.6g} (y = {self.y[i]:.6g}) add up to {logs}, but a point takes at most"
                f" {MAX_LOGS}",
            )
        sent = bool(lift) and not complex(r).imag
        factor, data = product(group, x, lift=lift, sent=sent), product(group, x, data=True, lift=lift, sent=sent)
        shape = shape_of(self.grid, complex(where), abs(r), factor) if sent else None
        axial = (
            not lift and not mixing and data.trivial and where.real < self.axis_limit
        )  # data or a family keep it plain
        if group and axial and any(kernel for _, kernel in group):
            shape = axis_shape(self.grid, where.real, factor)  # W holds every root of phi(t) = r within end reach (M9e)
        if shape is not None:  # W holds the whole factor of the sent point, every preimage at once (M9d3, spec 10)
            factor = replace(factor, shape=shape)
            data = data if data.trivial or data.odd else replace(data, shape=shape)
        place = Place(x, where, r, factor, data, DATA)
        if factor.trivial:
            rank = END
        elif any(kernel for _, kernel in group):
            rank = KINK if place.kink else KERNEL
        else:
            rank = KINK if kink else DATA
        return place if rank == DATA else Place(x, where, r, factor, data, rank)

    def term(  # noqa: PLR0913
        self,
        i: int,
        index: int,
        points: tuple[dict[Power, Point | None], dict[Power, Point]],
        kinks: set[Fraction],
        left: set[int],
        *,
        dry: bool = False,
    ) -> None:
        """The sites of one term at output i, and the left-out nodes where C adds the plain rule (spec 10, step 7).

        A complex point in the range takes the node nearest Re tau as its site, which T leaves out (spec 10, step 5).
        A far one is distant: range ends hold it within end reach, and u takes it elsewhere.
        """
        lo, hi = self.span(self.kernel.terms[index], self.at(i))
        if lo >= hi:
            return
        at, distant = points
        groups, far = grouped(self.declared[index], at)
        far, remote = self.remote(i, far, distant)
        real = {x: group for (x, lift), group in groups.items() if not lift}
        families = self.families(at)
        places = {x: self.place(i, x, group, kink=x in kinks, mixing=x in families) for x, group in real.items()}
        meeting = {
            x: [*real.get(x, []), *((p, False) for p in self.mixing if at[p] == (x, False))] for x in {*real, *families}
        }
        if self.skips(i, index, meeting, places, (lo, hi), families=families):
            return
        pairs = [self.place(i, x, group, lift=lift) for (x, lift), group in groups.items() if lift]
        outer: list[Place] = []
        for pair in (p for p in pairs if not p.factor.trivial):
            if not lo <= pair.x <= hi:
                outer.append(pair)
                continue
            j = Fraction(anchor(pair.x, lo, hi))
            host = places[j] if j in places else self.place(i, j, [])
            places[j] = replace(host, rank=min(host.rank, pair.rank), pairs=(*host.pairs, pair))
        for j in sorted(left):
            if j in places or j in self.blocked or not lo <= j <= hi:
                continue
            if self.order == 0:
                self.nodes.append((i, j, index, 0.5 if j in (lo, hi) else 1.0))
            elif lo < j < hi and j not in families:  # the absorber on a family's node takes its weight
                self.nodes.append((i, j, index, 1.0))
        if self.order:
            self.correct(
                i,
                index,
                (lo, hi),
                places,
                lifted=tuple(outer),
                far=tuple(far),
                distant=remote,
                families=families,
                dry=dry,
            )

    def remote(
        self,
        i: int,
        far: list[Declared],
        distant: dict[Power, Point],
    ) -> tuple[list[Declared], tuple[Place, ...]]:
        """The far points that u takes, and the places of the distant ones, which range ends can hold (spec 10)."""
        apart: dict[Point, list[Declared]] = {}
        for d in (d for d in far if d[0] in distant):
            apart.setdefault(distant[d[0]], []).append(d)
        places = tuple(self.place(i, x, group, lift=lift) for (x, lift), group in apart.items())
        return [d for d in far if d[0] not in distant], places

    def correct(  # noqa: PLR0913
        self,
        i: int,
        index: int,
        span: tuple[Fraction, Fraction],
        places: dict[Fraction, Place],
        *,
        lifted: tuple[Place, ...],
        far: tuple[Declared, ...],
        distant: tuple[Place, ...],
        families: dict[Fraction, tuple[Factor, ...]],
        dry: bool = False,  # only find the points that each site keeps
    ) -> None:
        """The sites of one term in the order of spec 9.1, each with its problem, stencil and split of the factors.

        lifted holds the complex points outside the range, which act as outside points, and distant the far ones. A
        range end with points beyond it other than linear kinks in t is a guard: its site comes first and holds them.
        """
        lo, hi = span
        avoid = far_sides([x for x in families if not lo < x < hi], span, self.grid.n)
        inner = [p for x, p in places.items() if lo <= x <= hi]
        inner += [self.place(i, x, []) for x in span if x not in places]
        outer = [p for x, p in places.items() if not lo <= x <= hi and not p.factor.trivial] + list(lifted)
        every = [q for p in (*places.values(), *lifted, *distant) for q in p.flat]
        guards = {
            x for x in span if any(not (self.affine and linear(q.factor)) and (q.x < lo) == (x == lo) for q in outer)
        }
        if dry:
            self.kept(index, inner, guards)
            return
        while True:  # a kink within a stencil makes the range end beyond it a guard, and the sites start over
            found = self.layout(
                i,
                index,
                span,
                (inner, outer, every),
                guards=guards,
                far=far,
                distant=distant,
                avoid=avoid,
            )
            if isinstance(found, Fraction):
                guards.add(found)
                continue
            self.found += found if families else self.carry(found, guards)
            if families:  # the absorbers of the extra families come after the usual sites (spec 9.4)
                self.found += self.absorbers(i, index, span, (found, outer, every), families, far=far, distant=distant)
            return

    def carry(self, sites: list[Site], guards: set[Fraction]) -> list[Site]:
        """The sites of one term, where a range end other than a guard takes earlier sites into its weights as one
        rule on its nodes: those on its own nodes, if one has an exponent past CARRY, and those that cancels() picks
        and no other site takes, since another site recomputes their weights on their own nodes (spec 9.1)."""
        number = {s.held[0].x: n for n, s in enumerate(sites)}
        taken = [{t.held[0].x + e.factor.at for e in t.problem.earlier} for t in sites]
        out, gone = list(sites), set[int]()
        for n, s in enumerate(sites):
            problem, nodes, x = s.problem, {s.base + j for j in s.offsets}, s.held[0].x
            if s.held[0].rank != END or x in guards or not problem.earlier:
                continue
            others = {p for o, t in enumerate(taken) if o != n for p in t}
            mine: dict[Earlier, int] = {}
            for e in problem.earlier:
                m = number.get(x + e.factor.at)
                if m is None or m in gone or e.factor.trivial or e.problem is not None:
                    continue
                alone = not {x, x + e.factor.at} & others
                if {sites[m].base + j for j in sites[m].offsets} == nodes or (alone and cancels(e.factor, len(nodes))):
                    mine[e] = m
            if not mine or max(e.factor.alpha for e in mine) <= CARRY:
                continue
            if any(not set(e.outside) <= set(problem.outside) for e in problem.earlier if e not in mine):
                continue  # a later problem holds the outside points of the earlier sites it applies
            earlier = [replace(e, carried=True) if e in mine else e for e in problem.earlier]
            out[n] = replace(
                s,
                problem=Problem(
                    problem.factor,
                    problem.theta,
                    problem.sides,
                    earlier,
                    problem.outside,
                    lifted=problem.lifted,
                    family=problem.family,
                ),
            )
            gone |= set(mine.values())
        return [s for n, s in enumerate(out) if n not in gone]

    def layout(  # noqa: PLR0913
        self,
        i: int,
        index: int,
        span: tuple[Fraction, Fraction],
        points: tuple[list[Place], list[Place], list[Place]],
        *,
        guards: set[Fraction],
        far: tuple[Declared, ...],
        distant: tuple[Place, ...],
        avoid: frozenset[int],
    ) -> list[Site] | Fraction:
        """The sites of one term with the guards first, or the range end that must guard a kink within a stencil.

        A site holds the outside points beyond its summed range, which the earlier one-sided sites cut (spec 9.1). A
        site at a range end holds the distant points near it, and a later problem those that its earlier sites hold.
        """
        lo, hi = span
        inner, outer, every = points
        ordered, gone = self.kept(index, inner, guards)
        spoiled = self.spoiled[index] = set()  # the sites and the left points within their stencils, by position
        done: list[Done] = []
        out: list[Site] = []
        for number, place in enumerate(ordered):
            on = sides(place.x, lo, hi)
            later = [q for q in ordered[number + 1 :] if not q.trivial]
            left = [q for q in ordered[:number] if q in gone[number]]
            earlier = [d for d in done if (not d[0].trivial or d[0].x in guards) and d[0] not in gone[number]]
            a, b = summed(on, [(q.x - place.x, s) for q, s, *_ in earlier])
            beyond = [q for q in outer if not a <= q.x - place.x <= b]
            end = place.rank == END and place.x not in guards
            near = self.near(place, on, span, distant) if len(on) == 1 else []
            if end:
                held = self.end_held(i, place, on, earlier, (outer, beyond, later, near), avoid=avoid)
            else:
                held = [*beyond, *near]
                held += [q for q in dict.fromkeys(q for *_, h in earlier for q in h if q in distant) if q not in held]
            loose = [q for q in outer if q not in held] + later + [q for q in distant if q not in held] + left
            base, offsets = self.stencil(i, place, singular(loose) | self.blocked, avoid)
            hull = (base + offsets[0], base + offsets[-1])
            for q in (q for q in outer if q not in held and spoils(q, hull)):
                guard = lo if q.x < lo else hi
                if bends(q) and guard not in guards:
                    return guard
                raise NotImplementedError(
                    f"the point r = {q.sigma:.6g} lies outside the range of the integral but within the stencil of"
                    f" the site at r = {place.sigma:.6g} (y = {self.y[i]:.6g}), and no range end holds it: a lower"
                    " order makes the stencils smaller",
                )
            spoiled |= {(place.x, q.x) for q in left if spoils(q, hull)}
            late = bool(earlier) and any(on[0] * (q.x - place.x) < 0 for q in held)  # its problem is a later one
            kept: dict[Place, Place] = {}  # places whose kink goes into u, and their data factors, which stay in W
            if end and not late:  # no site takes this end as an earlier one, so linear kinks off its stencil go into u
                taken = (*(d[0] for d in earlier), *held)
                kept = {  # on Uniform grids: on the others a kink is no polynomial in t (spec 9.1)
                    q: replace(q, factor=q.data)
                    for q in taken
                    if self.affine and linear(q.kernel) and not hull[0] <= q.x <= hull[1]
                }
                earlier = [
                    (kept.get(q, q), s, o, h) for q, s, o, h in earlier if not kept.get(q, q).trivial or q.x in guards
                ]
                held = [kept.get(q, q) for q in held if not kept.get(q, q).trivial]
                loose += [replace(q, factor=q.kernel, data=Factor(0, q.x), pairs=()) for q in kept]
            if end and not held:  # the guards cut nothing that it holds
                earlier = [d for d in earlier if not d[0].trivial]
            before = [
                Earlier(q.factor.moved(place.x), s, o, lifted=moved(q.pairs, place.x), outside=moved(h, place.x))
                for q, s, o, h in earlier
            ]
            own, pairs = place.factor.moved(place.x), moved(place.pairs, place.x)
            problem = Problem(own, (-place.x) % 1, on, before, moved(held, place.x), lifted=pairs)
            self.check_sets(i, place, problem)
            done.append((place, on, offsets, held))
            mine = (*place.flat, *(p for q, *_ in earlier for p in q.flat), *held)
            data = [q.power(q.data) for q in every if q not in (*mine, *kept) and not q.data.trivial]
            data += [p for p, kernel in far if not kernel]
            loose_powers = (*(p.power() for q in loose for p in q.flat if not p.factor.trivial), *(p for p, _ in far))
            out.append(Site(i, index, problem, base, offsets, mine, loose_powers, tuple(data)))
        return out

    def kept(self, index: int, inner: list[Place], guards: set[Fraction]) -> tuple[list[Place], list[set[Place]]]:
        """The places of one term in the order of their sites, and the earlier ones that each leaves in u. It notes the
        data points that the data points and range ends keep, by position."""
        ends = self.ends  # of two guards, the one inside the grid comes first: no point crosses it on-grid
        ordered = sorted(inner, key=lambda p: (p.x not in guards, p.x in guards and p.x in ends, p.rank, p.x))
        gone = self.out_of_reach(ordered, guards)
        self.keeps[index] = {
            (s.x, q.x): q not in gone[n]
            for n, s in enumerate(ordered)
            if s.rank in (DATA, END)
            for q in ordered[:n]
            if q.rank == DATA
        }
        return ordered, gone

    def out_of_reach(self, ordered: list[Place], guards: set[Fraction]) -> list[set[Place]]:
        """The earlier sites that each site leaves in u: a range end other than a guard leaves those past real reach
        (spec 9.1). A site that keeps an earlier one keeps what that one keeps, and that one keeps what the site keeps,
        so the earlier problems are the prefixes of the later ones that weights.kinds rebuilds."""
        earlier = [[q for q in ordered[:n] if not q.trivial or q.x in guards] for n in range(len(ordered))]
        left = [
            {q for q in earlier[n] if q.x not in guards and self.left_by_end(s, q) and (s.x, q.x) not in self.pinned}
            if s.rank == END and s.x not in guards and not s.pairs
            else set()
            for n, s in enumerate(ordered)
        ]
        number = {q: n for n, q in enumerate(ordered)}
        changed = True
        while changed:
            changed = False
            for n, before in enumerate(earlier):
                for m in (number[q] for q in before if q not in left[n]):
                    kept, undo = set(earlier[m]) - left[m], left[m] - left[n]
                    if left[n] & kept or undo:
                        left[n] -= kept
                        left[m] -= undo
                        changed = True
        return left

    def left_by_end(self, end: Place, q: Place) -> bool:
        """Whether a range end leaves the earlier place q in u: past real reach, or the factor of a split kernel at y
        past the reach of the split, where the samples hold the kernel (spec 6.4 and 9.1)."""
        d = abs(q.x - end.x)
        if leavable(q) and d >= self.real_reach:
            return True
        split = self.split_reach is not None and d >= self.split_reach
        return split and q.rank == KERNEL and q.data.trivial and not q.pairs and not q.factor.lift

    def check_sets(self, i: int, place: Place, problem: Problem) -> None:
        """A site's weights take one set per tuple of log powers of the factors it holds: at most MAX_LOG_SETS."""
        sets = math.prod(f.logs + 1 for f in problem.logged)
        if sets > MAX_LOG_SETS:
            raise ValueError(
                f"the site at r = {place.sigma:.6g} (y = {self.y[i]:.6g}) holds points with"
                f" {tuple(f.logs for f in problem.logged)} log factors, whose weights take {sets} sets, but a site"
                f" takes at most {MAX_LOG_SETS}",
            )

    def absorbers(  # noqa: PLR0913
        self,
        i: int,
        index: int,
        span: tuple[Fraction, Fraction],
        points: tuple[list[Site], list[Place], list[Place]],
        families: dict[Fraction, tuple[Factor, ...]],
        *,
        far: tuple[Declared, ...],
        distant: tuple[Place, ...],
    ) -> list[Site]:
        """The absorbers of one term after its usual sites (spec 9.4). Past the reach of a split from y, they take the
        usual sites near their stations only, and u the factors of the others, unless a stencil comes near y."""
        dropped = self.dropped(i, span, points, families, distant)
        if dropped is not None:
            out = self.absorber_sites(i, index, span, dropped[0], families, far=far, distant=dropped[1])
            y = self.at(i)
            if all(max(s.base + s.offsets[0] - y, y - s.base - s.offsets[-1]) >= self.order + 2 for s in out):
                return out
        return self.absorber_sites(i, index, span, points, families, far=far, distant=distant)

    def dropped(
        self,
        i: int,
        span: tuple[Fraction, Fraction],
        points: tuple[list[Site], list[Place], list[Place]],
        families: dict[Fraction, tuple[Factor, ...]],
        distant: tuple[Place, ...],
    ) -> tuple[tuple[list[Site], list[Place], list[Place]], tuple[Place, ...]] | None:
        """The points and distant places of the absorbers past the reach of a split from y: the usual sites within reach
        of a station, if none holds the factor at y, and the kernel places that the others hold go into u."""
        usual, outer, every = points
        y, reach = self.at(i), self.split_reach
        stops = [x for x, _ in stations(families, span)]
        if reach is None or any(abs(x - y) < reach for x in stops):
            return None
        kept = [s for s in usual if any(abs(s.held[0].x - x) < reach for x in stops)]
        if any(f.at == y - s.held[0].x and not f.lift and not f.trivial for s in kept for f in s.problem.whole):
            return None
        mine = {q for s in kept for q in s.held}
        ids = {id(s) for s in kept}
        moved = [q for s in usual if id(s) not in ids for q in s.held if q not in mine and not q.kernel.trivial]
        moved = list(dict.fromkeys(moved))
        points = (kept, [q for q in outer if q not in moved], every)
        return points, (*distant, *(q for q in moved if q not in distant))

    def absorber_sites(  # noqa: PLR0913
        self,
        i: int,
        index: int,
        span: tuple[Fraction, Fraction],
        points: tuple[list[Site], list[Place], list[Place]],
        families: dict[Fraction, tuple[Factor, ...]],
        *,
        far: tuple[Declared, ...],
        distant: tuple[Place, ...],
    ) -> list[Site]:
        """The absorbers after the usual sites, which hold every point the usual sites hold: each makes the whole rule
        exact for its families and keeps it exact for the earlier ones (spec 9.4)."""
        usual, outer, every = points
        lo, hi = span
        outside = [x for x in families if not lo < x < hi]
        held = [*outer, *(q for q in distant if any(q in s.held for s in usual))]
        loose = [q for q in distant if q not in held]
        sites = [p for s in usual for p in s.held[0].flat]
        data = [q.power(q.data) for q in every if q not in (*sites, *held) and not q.data.trivial]
        data += [p for p, kernel in far if not kernel]
        powers = (*(p.power() for q in loose for p in q.flat if not p.factor.trivial), *(p for p, _ in far))
        out: list[Site] = []
        done: list[tuple[Fraction, Problem, tuple[int, ...], tuple[Factor, ...], tuple[Factor, ...], int]] = []
        absorbed: tuple[Factor, ...] = ()
        for x, own in stations(families, span):
            mine, settled = own, absorbed
            if x.denominator == 1 and lo < x < hi:  # its node, left to it, holds samples of the earlier families too
                mine, settled = (*absorbed, *own), ()
            absorbed += own
            on = sides(x, *span)
            place = replace(self.place(i, x, []), rank=DATA)
            covered = {f.at for f in (*mine, *settled)}  # the far sides of the others spoil its rows
            avoid = far_sides([y for y in outside if y not in covered], span, self.grid.n)
            bad = singular(loose) | self.blocked
            more = mixed.EXTRA if all(abs(f.at - x) < 1 for f in own) else 0  # rows past k for families within a step
            base, offsets, extra = self.wide(i, place, on, (*mine, *settled), bad, avoid=avoid, extra=more)
            if extra and not all(base + offsets[0] <= f.at <= base + offsets[-1] for f in own):  # and on the stencil
                base, offsets, extra = self.wide(i, place, on, (*mine, *settled), bad, avoid=avoid)
            earlier = [Earlier.of(s.problem, s.held[0].x - x, s.offsets, len(s.offsets)) for s in usual]
            earlier += [
                Earlier.of(
                    p,
                    b - x,
                    o,
                    self.order,
                    families=[f.moved(x) for f in fs],
                    settled=[f.moved(x) for f in ss],
                    extra=e,
                )
                for b, p, o, fs, ss, e in done
            ]
            problem = Problem(Factor(0), (-x) % 1, on, earlier, moved(held, x))
            self.check_sets(i, place, problem)
            done.append((x, problem, offsets, mine, settled, extra))
            relative = tuple(f.moved(x) for f in mine), tuple(f.moved(x) for f in settled)
            out.append(
                Site(i, index, problem, base, offsets, (place, *sites, *held), powers, tuple(data), *relative, extra),
            )
        return out

    def wide(  # noqa: PLR0913
        self,
        i: int,
        place: Place,
        on: tuple[int, ...],
        families: tuple[Factor, ...],
        bad: set[int],
        *,
        avoid: frozenset[int] = frozenset(),
        extra: int = 0,
    ) -> tuple[int, tuple[int, ...], int]:
        """The stencil of an absorber and its rows of xi^m past the order (spec 9.4): with the extra rows, off the nodes
        in avoid and at the measured width where the grid leaves room, giving up the rows, avoid and width in turn."""
        first = (mixed.END if len(on) == 1 else mixed.LINE)[self.order]  # the width of check U, then the wider ones
        full = tuple(w for w in mixed.WIDTHS if w >= first)
        narrow = tuple(w for w in reversed(mixed.WIDTHS) if w < first)  # widest first: their weights grow
        tries = ((extra, avoid, full), (0, avoid, full), (0, frozenset(), full), (0, frozenset(), narrow))
        where = f"the absorber at r = {place.sigma:.6g} (y = {self.y[i]:.6g})"
        short = ValueError(f"{where} finds no regular stencil: a lower order, fewer families or more nodes")
        for more, off, widths in dict.fromkeys(tries):
            try:
                found = self.nearest(i, place, families, bad | off, extra=more, widths=widths)
            except ValueError as error:  # no room; a later try whose systems are all singular keeps this message
                short = error
            else:
                if found is not None:
                    return (*found, more)
        raise short

    def nearest(  # noqa: PLR0913
        self,
        i: int,
        place: Place,
        families: tuple[Factor, ...],
        bad: set[int],
        *,
        extra: int,
        widths: tuple[float, ...],
    ) -> tuple[int, tuple[int, ...]] | None:
        """The nearest free nodes on both sides of an absorber, a width times as many as the conditions on them: the
        first of the widths with room on the grid whose system is regular (spec 9.4). None if all are singular."""
        k, n, base, theta = self.order, self.grid.n, math.ceil(place.x), (-place.x) % 1
        moved_families = [f.moved(place.x) for f in families]
        short = None  # the fewest nodes that a width without room needs, and the free ones
        for width in widths:
            size, offsets = k + extra, []
            while len(offsets) < size:
                free = (j for j in preferred(theta, base, n) if base + j not in bad)
                offsets = list(itertools.islice(free, size))
                if len(offsets) < size:
                    break
                size = mixed.size(moved_families, k, [j + theta for j in offsets], width, extra)
            if len(offsets) < size:
                short = min(short or (size, len(offsets)), (size, len(offsets)))
            elif width > 1 or not mixed.stored_singular(moved_families, k, [j + theta for j in sorted(offsets)], extra):
                return base, tuple(sorted(offsets))
        if short is None:
            return None
        raise ValueError(
            f"the absorber at r = {place.sigma:.6g} (y = {self.y[i]:.6g}) takes extra families, whose weights need"
            f" {short[0]} nodes, but the grid has {short[1]} free ones: a lower order, fewer families or more nodes",
        )

    def near(
        self,
        place: Place,
        on: tuple[int, ...],
        span: tuple[Fraction, Fraction],
        distant: tuple[Place, ...],
    ) -> list[Place]:
        """The distant points that a range end holds: within end reach, in the range or past the end, and steep ones.
        The end corrects its own terms of the trapezoidal sum, and those of a point in the range stay with the sum (spec
        10). Distant points lie beyond reach (positions()), so Problem.kind counts a held one at an end as a boundary."""
        lo, hi = span
        return [
            q
            for q in distant
            if (on[0] * (q.x - place.x) <= hi - lo and math.hypot(q.x - place.x, q.factor.lift) < self.end_reach)
            or self.steep(q, place)
        ]

    def end_held(  # noqa: PLR0913
        self,
        i: int,
        place: Place,
        on: tuple[int, ...],
        earlier: list[Done],
        points: tuple[list[Place], list[Place], list[Place], list[Place]],
        *,
        avoid: frozenset[int],
    ) -> list[Place]:
        """The outside points that a range end other than a guard holds: without earlier sites those off its summed
        side, those beyond its summed range within its stencil or, on mapped grids, kinks within KINK_REACH (spec 9.1),
        and the distant points near it (spec 10). points: outer, beyond, later, near."""
        outer, beyond, later, near = points
        a, b = summed(on, [])
        plain = [] if any(not q.trivial for q, *_ in earlier) else [q for q in outer if not a <= q.x - place.x <= b]
        bad = singular([q for q in outer if q not in plain] + later) | self.blocked
        base, offsets = self.stencil(i, place, bad, avoid)
        hull = (base + offsets[0], base + offsets[-1])
        kinks = [] if self.affine else [q for q in beyond if bends(q) and abs(q.x - place.x) * self.grid.h < KINK_REACH]
        held = plain + [q for q in beyond if q not in plain and (spoils(q, hull) or q in kinks or self.steep(q, place))]
        held += near
        if earlier and any(on[0] * (q.x - place.x) < 0 for q in held):  # a later problem holds what earlier ones hold
            held += [q for q in dict.fromkeys(q for *_, h in earlier for q in h) if q not in held]
        return held

    def steep(self, q: Place, place: Place) -> bool:
        """Whether a range end at place holds the outside point q, which it would else leave in u: within steep reach."""
        return any(
            math.hypot(p.x - place.x, p.factor.lift) < steep_reach(p.factor, self.order, self.eps) for p in q.flat
        )

    def merge(self, i: int, sites: list[Site]) -> list[Site]:
        """The sites of every term at a data point or range end as one site of the kernel, where they agree (spec 10).

        They agree in problem, stencil and held points (data factors only), and the stencil lies inside every support.
        Then u takes the kernel as a whole, from value where given, so terms that cancel (kernel 4) lose no digits.
        """
        count = len(self.kernel.terms)
        if count == 1 and self.kernel.value is None:
            return sites
        groups: dict[tuple[object, ...], list[int]] = {}
        for number, site in enumerate(sites):  # absorbers merge with absorbers only
            if site.held[0].rank in (DATA, END):
                groups.setdefault((site.held[0].x, site.families, site.settled, site.extra), []).append(number)
        gone: set[int] = set()
        joined: list[Site] = []
        for group in groups.values():
            first, *rest = (sites[n] for n in group)
            if len(group) != count or any(shape(s) != shape(first) for s in rest):
                continue
            if any(q.factor != q.data for q in first.held) or not self.within(i, first.base + np.array(first.offsets)):
                continue
            gone.update(group)
            joined.append(replace(first, term=None, loose=first.data))
        return [s for n, s in enumerate(sites) if n not in gone] + joined

    def keep(self, sites: list[Site]) -> None:
        """Stores the sites of an output in the groups that rule() computes at once, numbered in order (spec 10)."""
        for site in sites:
            family = None if site.families else tables.family(site.problem)
            shared, points = split(site)
            key = (site.term, site.offsets, site.problem.key if family is None else family, shared)
            key += (site.families, site.settled, site.extra)
            if key not in self.groups:
                self.groups[key] = Group(site, rows=family is not None)
            gap = 0.0 if family is None else float(tables.gap(site.problem))
            self.groups[key].add(self.count, site, gap, points)
            self.count += 1

    def within(self, i: int, nodes: np.ndarray) -> bool:
        """Whether the nodes lie strictly inside the support of the kernel and of every term, at output i."""
        y, r = self.y[i], self.grid.r[nodes]
        supports = {self.kernel.support, *(self.kernel.support_of(t) for t in self.kernel.terms)}
        return all(bool(np.all(inside(s, y, r))) for s in supports)

    def skips(  # noqa: PLR0913
        self,
        i: int,
        index: int,
        groups: dict[Fraction, list[Declared]],
        places: dict[Fraction, Place],
        span: tuple[Fraction, Fraction],
        *,
        families: dict[Fraction, tuple[Factor, ...]],
    ) -> bool:
        """Whether a term that diverges at output i adds nothing there, its coefficient being zero (spec 10). Each extra
        family of the data must converge with the factors at its point too (spec 9.4).

        Where it diverges and adds something, it raises, with a shift where one helps (spec 13).
        """
        lo, hi = span
        for x, declared in groups.items():
            place, on = places[x] if x in places else self.place(i, x, []), sides(x, lo, hi)
            products = (place.factor, *(place.factor.merged(f) for f in families.get(x, ())))
            total = next((f for f in products if not converges(f, on)), None)
            if not lo <= x <= hi or total is None:
                continue
            if self.vanishes(i, index, span):
                return True
            hint = ""
            alone = all(converges(Factor(p.alpha, odd=p.odd), on) for p, _ in declared)
            move = self.move_hint(place, declared)
            if x == self.at(i) and len(declared) > 1 and alone:  # the points meet at the output
                hint = (
                    ": the points meet at every output, so no output_shift parts them"
                    if self.meet(i, declared)
                    else move
                )
            elif (
                x == self.at(i)
                and x in self.ends
                and self.kernel.support_of(self.kernel.terms[index]) == "all"
                and converges(place.factor, (1, -1))
            ):
                hint = self.end_hint(place)
            elif x == self.at(i) and self.leaves(i, index, declared):
                hint = move
            note = "" if total is place.factor else " with an extra family of the data"
            if self.images is not None and index >= self.images:
                note += f": parity mirrors the kernel's point at r = {-place.sigma + 0.0:.6g} there"
            elif self.first and place.sigma.real < 0:  # outputs from a later node: the full line of parity
                note += ": parity sums over the full line, r < 0 included"
            raise ValueError(
                f"the integral diverges at y = {self.y[i]:.6g}: the exponents at r = {place.sigma + 0.0:.6g}"
                f" add up to {float(total.alpha):g}{note}{hint}",
            )
        return False

    def move_hint(self, place: Place, declared: list[Declared]) -> str:
        """The hint where moving the outputs parts the points: the other shift, and where the kernel declares them all,
        a zero of the data, which comes in pairs on the full line of parity, its data form being even or odd (spec 7)."""
        hint = f": an output_shift such as output_shift={self.other} moves the outputs off the points"
        if all(kernel for _, kernel in declared):
            m, c = math.floor(-1 - place.factor.alpha) + 1, place.sigma + 0.0
            zero = f"oc.power({m}, at={c:.6g})" + (f", oc.power({m}, at={-c:.6g})" if self.first and c else "")
            hint += f", or, if the data vanish there, a declared zero such as data=oc.Form({zero}) makes it converge"
        return hint

    def end_hint(self, place: Place) -> str:
        """The hint where a principal value meets a grid end: the other shift, and on the full line of parity, whose
        data form must be even or odd, also the zeros of the data at both ends (spec 7)."""
        hint = (
            ": a principal value needs both sides of its point, and an output_shift such as"
            f" output_shift={self.other} moves the outputs off the grid ends"
        )
        if self.first:
            hint += (
                ", or, if the data vanish at both ends, zeros such as data=oc.Form(oc.power(1, at=R),"
                f" oc.power(1, at=-R)) with R = grid.r[-1] = {place.sigma.real:.6g} make it converge"
            )
        return hint

    def leaves(self, i: int, index: int, group: list[Declared]) -> bool:
        """Whether, at the other output shift, no point of group lies on the summed range of term index at output i,
        nor, under parity, the mirror image of a kernel's point on the range of its image term (spec 7)."""
        x_y = self.first + i + Fraction(self.other)
        term = self.kernel.terms[index]
        lo, hi = self.span(term, x_y)
        h, t0 = self.grid.h, self.grid.t0
        y = self.grid.map.phi(np.asarray(t0 + float(x_y) * h))
        ends = self.grid.map.phi(t0 + np.array([float(x) for x in self.ends]) * h)
        has_image = self.images is not None and index < self.images and self.kernel.support_of(term) != "r > y"
        for p, kernel in group:
            sigma = complex(p.point(y))
            if has_image and kernel and not sigma.imag and ends[0] <= -sigma.real <= ends[1]:
                return False
            with np.errstate(all="ignore"):
                tau = complex(self.grid.map.inverse(np.asarray(sigma if sigma.imag else sigma.real)))
            if np.isnan(tau):
                return False
            if sigma.imag or tau.imag or np.isinf(tau):
                continue
            with np.errstate(all="ignore"):
                size = abs(sigma.real / float(self.grid.map.dphi(np.asarray(tau.real))))
            x, tol = (tau.real - t0) / h, float(self.window(np.asarray(tau.real), np.asarray(size)))
            if lo - tol <= x <= hi + tol:
                return False
        return True

    def meet(self, i: int, group: list[Declared]) -> bool:
        """Whether the points of group meet at output i at the other output shift too."""
        x_y = self.first + i + Fraction(self.other)
        y = self.grid.map.phi(np.asarray(self.grid.t0 + float(x_y) * self.grid.h))
        with np.errstate(all="ignore"):
            return len({complex(p.point(y)) for p, _ in group}) == 1

    def vanishes(self, i: int, index: int, span: tuple[Fraction, Fraction]) -> bool:
        """Whether the coefficient of a term is zero at output i on the ends, nodes and midpoints of its range."""
        lo, hi = span
        x = np.union1d([float(lo), float(hi)], np.arange(math.ceil(2 * lo), math.floor(2 * hi) + 1) / 2)
        r = self.grid.map.phi(self.grid.t0 + x * self.grid.h)
        with np.errstate(all="ignore"):
            return bool(np.all(self.kernel.terms[index].coefficient_at(self.y[i], r) == 0))

    def stencil(
        self,
        i: int,
        place: Place,
        bad: set[int],
        avoid: frozenset[int] = frozenset(),
    ) -> tuple[int, tuple[int, ...]]:
        """The node at or right of the site, and k nodes around it inside the grid as offsets from it (spec 9.1).

        A node on a point in u whose factor is infinite gives way to the next free node past the other end, and so
        does one in avoid, unless the grid then has too few nodes (spec 9.4).
        """
        if avoid:
            with contextlib.suppress(ValueError):
                return self.stencil(i, place, bad | avoid)
        base = math.ceil(place.x)
        if place.x == base and base in self.blocked:  # off its node, two more nodes keep the error of the plain rule
            with contextlib.suppress(ValueError):
                return self.around(i, place, bad, min(self.order + mixed.EXTRA, COUNT - 1))
        return self.around(i, place, bad, self.order)

    def around(self, i: int, place: Place, bad: set[int], k: int) -> tuple[int, tuple[int, ...]]:
        """The node at or right of the site, and k free nodes around it inside the grid as offsets from it."""
        n, base = self.grid.n, math.ceil(place.x)
        first = min(max(base - (k - 1) // 2, 0), n - k)
        nodes = list(range(first, first + k))
        for j in [j for j in nodes if j in bad]:
            nodes.remove(j)
            below = range(min(nodes, default=j) - 1, -1, -1)
            above = range(max(nodes, default=j) + 1, n)
            spare = next((c for c in ((*below, *above) if j > place.x else (*above, *below)) if c not in bad), None)
            if spare is None:
                raise ValueError(
                    f"the stencil of the site at r = {place.sigma:.6g} (y = {self.y[i]:.6g}) finds no node"
                    " off the points where a factor is infinite: lower the order",
                )
            nodes.append(spare)
        return base, tuple(sorted(j - base for j in nodes))

    def problems(self) -> list[Problem]:
        """The problems of the sites, one per group: that of a family of sites with rows stands for all of them."""
        return list({g.problem.key: g.problem for g in self.groups.values()}.values())

    def needed(self) -> list[Problem]:
        """The problems whose moments rule() loads, for prefetch (spec 9.5): absorbers take those of their rows."""
        out = {
            q.key: q
            for g in self.groups.values()
            if not g.families
            for q in tables.needed(g.problem, rows=not g.direct)
        }
        for g in (g for g in self.groups.values() if g.families):
            out |= {q.key: q for q in mixed.needed(g.problem, g.families, g.offsets, self.order, g.settled)}
        return list(out.values())

    def classes(self) -> dict[str, int]:
        """The number of sites in each weight class of spec 9.3."""
        classes: Counter[str] = Counter()
        for group in self.groups.values():
            classes[weight_class(group)] += len(group)
        return dict(classes)

    def origins(self) -> dict[str, int]:
        """The number of records of solved weights that rule() reads from each origin: shipped, cached or computed."""
        return dict(Counter(stored.origin(key) for key in self.records()))

    def records(self) -> list[bytes]:
        """The keys of the records of solved weights that rule() reads, each once: those of the absorbers' mixed
        weights last (core design 6.5)."""
        rows, single, absorbers = {}, {}, {}
        for g in self.groups.values():
            if g.families:
                absorbers[mixed.key(g.problem, g.families, g.offsets, self.order, g.settled, extra=g.extra)] = None
            elif g.rows:
                rows[tables.family(g.problem), g.offsets] = g
            else:
                single[g.problem.key, g.offsets] = g
        keys = {
            (tables.rows_key if tables.far_points(q) else tables.weights_key)(q, g.offsets, len(g.offsets)): None
            for g in rows.values()
            for q in map(g.problem.reduced, tables.powers(g.problem))
        }
        keys |= {
            (tables.direct_key if g.direct else tables.weights_key)(g.problem, g.offsets, len(g.offsets)): None
            for g in single.values()
        }
        return [*keys, *absorbers]

    def smooth(self, group: Group, chunk: Chunk) -> np.ndarray:
        """u without the data at the stencil nodes of a chunk of sites: coefficient, distortion, loose factors, phi' and
        1/R (spec 10), as one product with the exponents apart. Values that are not finite stay, and rule() raises for
        the first site that has one."""
        grid, nodes = self.grid, chunk.nodes
        t, r, y = grid.t[nodes], grid.r[nodes], self.y[chunk.output][:, None]
        term = None if group.term is None else self.kernel.terms[group.term]
        held, _, loose = group.split(chunk.points)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            k = self.kernel(y, r) if term is None else term.coefficient_at(y, r)
            factors = [grid.map.dphi(t), self.scale[chunk.output][:, None]]
            for (alpha, kind), tau in zip(group.held, held.T, strict=True):
                z = (tau.real if kind in (0, AXIS) else tau)[:, None]
                if kind == AXIS:
                    factors.append(axis_column(grid, alpha, t, z))
                    continue
                ratio = np.abs(grid.map.ratio(t, z))
                if kind == SHAPED:
                    factors.append(sent_column(grid, alpha, ratio, t, z))
                    continue
                factors.append((np.sqrt(ratio / np.abs(t - z)) if kind == SENT else ratio) ** alpha)
            points = iter(loose.T)
            for power, lifted in group.loose:
                if lifted is None:
                    factors.append(power(y, r))
                else:
                    sigma = next(points)
                    factors.append(power.of(r - (sigma if lifted else sigma.real)[:, None]))
        return wide_product(k, factors)

    def logs(self, group: Group, chunk: Chunk, sets: dict[tuple[int, ...], np.ndarray]) -> np.ndarray:
        """The weight sets times the powers of ell_c = log(h |r - sigma_c| / |t - tau_c|) at the nodes (spec 10).

        log|r - sigma_c| = ell_c + log|xi - a_c|, with xi - a_c in steps, at each held point with logs.
        """
        t = self.grid.t[chunk.nodes]
        _, logged, _ = group.split(chunk.points)
        ell = [
            np.log(self.grid.h * np.abs(self.grid.map.ratio(t, (tau if lifted else tau.real)[:, None])))
            for lifted, tau in zip(group.logged, logged.T, strict=True)
        ]
        return sum(
            (w * math.prod(e**k for e, k in zip(ell, p, strict=True)) for p, w in sets.items()),
            np.zeros(t.shape),
        )

    def finite(self, corrections: sparse.csr_array) -> sparse.csr_array:
        """C, refused where an entry is not finite: its factors are, so a product or a sum at a node leaves the
        floats."""
        bad = np.flatnonzero(~np.isfinite(corrections.data))
        if bad.size:
            i = int(np.searchsorted(corrections.indptr, bad[0], side="right")) - 1
            y, r = self.y[i], self.grid.r[corrections.indices[bad[0]]]
            raise ValueError(
                f"the kernel times its weights overflows at y = {y:.6g}, r = {r:.6g}: scale the kernel into the range"
                " of float64",
            )
        return corrections

    def not_finite(self, i: int, j: int, term: Term | None = None) -> ValueError:
        """The error for a value at output i and node j that is not finite, by its cause (spec Section 13). The image
        terms and the value of a folded kernel take it at -r, so their errors name that r and the kernel's own points
        (spec 7)."""
        y, t, r = self.y[i], self.grid.t[j], self.grid.r[j]
        if term is None and self.images is not None:  # a folded kernel: the term that is not finite there
            with np.errstate(all="ignore"):
                found = (
                    s for s in self.kernel.terms if inside(self.kernel.support_of(s), y, r) and not np.isfinite(s(y, r))
                )
                term = next(found, None)
        image = self.images is not None and any(term is s for s in self.kernel.terms[self.images :])
        if term is None and isinstance(self.kernel.value, FoldedValue):  # the value the user wrote, at r or at -r
            own, other = self.kernel.value.sides(y, r)
            image = bool(np.isfinite(own)) and not np.isfinite(other)
        side = -1 if image else 1
        mirrored = image or (self.first > 0 and r < 0)  # parity takes the kernel at r < 0 here
        value = self.kernel if term is None else term.coefficient_at
        with np.errstate(all="ignore"):
            here, *near = value(y, np.array([r, *self.grid.map.phi(t + np.array([-0.25, 0.25]) * self.grid.h)]))
        where = f"y = {y:.6g}, r = {side * r + 0.0:.6g}"  # + 0.0: the image of r = 0 is 0, not -0
        if term is None and self.kernel.value is not None and not np.isfinite(here):
            cause = (
                ": parity takes the kernel at r < 0, so value must be finite there"
                if mirrored
                else ", away from the declared points: declare the point with power or log, or make value finite there"
            )
            return ValueError(f"value is not finite at {where}{cause}")
        support = "all" if term is None else self.kernel.support_of(term)
        if not np.isfinite(here) and r != y and not inside(support, y, r):
            return ValueError(
                f"the coefficient of a term is not finite at {where}, past the support of the term: stencils reach"
                " a few nodes past its boundary, so the coefficient must be finite and smooth there too",
            )
        terms = (
            [term] if term is not None else [s for s in self.kernel.terms if inside(self.kernel.support_of(s), y, r)]
        )
        with np.errstate(all="ignore"):  # away from its point, a factor is not finite only where it overflows
            big = next((p for s in terms for p in s.factors if p.point(y) != r and not np.isfinite(p(y, r))), None)
        if big is not None:
            return ValueError(
                f"the factor with exponent {big.alpha:g} at r = {side * big.point(y)[()] + 0.0:.6g} overflows at"
                f" {where}: start the grid farther from that point, or lower the exponent",
            )
        if np.isnan(here):
            need = "parity takes the kernel at r < 0, so its" if mirrored else "its"
            return ValueError(f"the kernel is NaN at {where}: {need} coefficient must have a finite value there")
        if np.isinf(here) and not np.isfinite(near).all():
            off = self.grid.map.phi(self.targets[i] + self.grid.h / 4)
            with np.errstate(all="ignore"):
                moved = np.isfinite(value(off, np.array([r]))).all()
            cause = (
                f"is not finite at {where}, but it is at y = {off:.6g}: an output_shift such as"
                f" output_shift={self.other} moves the outputs off y = {y:.6g}"
                if moved
                else f"overflows at {where}: scale it into the range of float64"
            )
        elif np.isfinite(here):
            with np.errstate(all="ignore"):  # the coefficient and each factor are finite, their product may not be
                product = term is None or np.isfinite(term(y, np.array([r]))).all()
            cause = (
                f"times its weights overflows at {where}: scale the kernel into the range of float64"
                if product
                else f"overflows at {where}: scale it into the range of float64"
            )
        else:
            with np.errstate(all="ignore"):
                declared = any(p.point(y) == r for s in terms for p in s.factors)
            cause = (
                f"is not finite at {where}, because its coefficient is not finite there: declare each singular factor"
                " with power or log, so that the coefficient stays finite at the declared points"
                if declared
                else f"is not finite at {where}, away from its declared points: declare the point with power or log"
            )
        return ValueError(f"the kernel {cause}")

    def kernel_in_t(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The kernel at the points of s and t (spec 10, step 8); h, phi' and the forms are in the weights and scale."""
        phi = self.grid.map.phi
        return self.kernel(phi(s), phi(t))

    def curves(self) -> tuple[Curve, ...]:
        """tau(s) of each factor of the kernel that is no polynomial, and s itself where a support ends at y."""
        m = self.grid.map
        powers = dict.fromkeys(p for term in self.kernel.terms for p in term.factors if not polynomial(p))
        out: list[Curve] = [partial(curve, m, p) for p in powers]
        if any(self.kernel.support_of(term) != "all" for term in self.kernel.terms):
            out.append(diagonal)
        return tuple(out)

    def toeplitz(self, weights: np.ndarray) -> Toeplitz | str:
        """The terms as a function of t - s (difference kernels on a uniform grid, homogeneous ones on a log grid) at the
        node weights of left_out, or why they are not: the factors must be normal floats, and the core finite at each
        pair that the sum keeps (spec 11)."""
        grid, kernel, power = self.grid, self.kernel, toeplitz_power(self.kernel, self.grid)
        if power is None:
            return "the terms are no function of t - s"
        offsets = self.offsets(self.curves())
        if offsets is None:
            return "a point of the kernel does not keep its distance in t from the outputs"
        if self.limits:
            return f"the output at y = {self.y[min(self.limits)]:.6g} is a limit row of the result form"
        if isinstance(grid, Uniform):
            left, core, name = self.scale, partial(difference_core, kernel), "K(0, u)"
        else:
            with np.errstate(all="ignore"):
                left = self.y**power * self.scale
            core, name = partial(homogeneous_core, kernel), "e^u K(1, e^u)"
        normal = np.isfinite(left) & (np.abs(left) >= TINY)
        if not normal.all():
            i = int(np.argmin(normal))
            factor = ("1" if not power else f"y^{power:g}") + ("/R(y)" if self.result.factors else "")
            return f"{factor} is {left[i]:.3g} at y = {self.y[i]:.6g}, outside the normal floats"
        lag = np.arange(-(grid.n - 1), len(self.y))  # i - j
        u = (-lag - self.first - self.theta) * grid.h  # t - s at each lag
        with np.errstate(all="ignore"):
            values = np.asarray(core(u), float)
        pair = self.kept_pair(lag[~np.isfinite(values)], weights)
        if pair is not None:
            i, j = pair
            with np.errstate(all="ignore"):
                finite = np.isfinite(kernel(self.y[i : i + 1], grid.r[j : j + 1])).all()
            if not finite:  # the sum keeps a pair where the kernel is not finite
                raise self.not_finite(i, j)
            e = i - j + grid.n - 1
            return (
                f"the core {name} is {values[e]:.3g} at u = {u[e]:.6g}, where the kernel at y = {self.y[i]:.6g},"
                f" r = {grid.r[j]:.6g} is finite"
            )
        right = np.where(weights == 0, 0.0, grid.h * self.data(grid.r))
        return Toeplitz(core, left, right, offsets, power)

    def kept_pair(self, lags: np.ndarray, weights: np.ndarray) -> tuple[int, int] | None:
        """The first pair at one of the ascending lags i - j that the sum keeps, by output and then by node: its weight
        is not zero, and no site leaves it out."""
        n, zero = self.grid.n, set(np.flatnonzero(weights == 0).tolist())
        rows = np.arange(len(self.left))
        lo, hi = np.searchsorted(lags, rows - n + 1), np.searchsorted(lags, rows, side="right")  # 0 <= j = i - e < n
        for i in np.flatnonzero(hi > lo).tolist():
            for e in lags[lo[i] : hi[i]][::-1].tolist():  # j from the smallest
                j = i - e
                if j not in zero and j not in self.left[i]:
                    return i, j
        return None

    def node_weights(self) -> tuple[np.ndarray, set[int]]:
        """h phi'(t) S(r) at the nodes, zero at the nodes that every output leaves out, and these nodes."""
        grid = self.grid
        everywhere = set(range(grid.n)).intersection(*self.left)
        with np.errstate(all="ignore"):
            weights = grid.h * grid.map.dphi(grid.t) * self.data(grid.r)
        weights[sorted(everywhere)] = 0.0
        return weights, everywhere

    def offsets(self, curves: tuple[Curve, ...]) -> tuple[complex, ...] | None:
        """tau(s) - s of each curve if it is one number at every output, else None; curves at infinity drop out."""
        s = self.targets
        tolerance = 1e-9 * max(self.grid.h, float(np.abs(s).max()))
        out = []
        for tau in curves:
            u = tau(s) - s
            finite = np.isfinite(u)
            if not finite.any():
                continue
            if not finite.all() or np.abs(u - u[0]).max() > tolerance:
                return None
            out.append(complex(u[0]))
        return tuple(out)

    def rule(self) -> Rule:
        """C from the weights of every site and the plain rule at left-out nodes, and T as points (spec 10)."""
        corrections = self.corrections()
        weights, pairs = self.left_out()
        rest = [constant(p).real for p in self.extra if p.logs and p not in self.mixing]
        zeros = sorted({int(j) for a in rest for j in np.flatnonzero(self.sampled == a)} - self.void)
        return Rule(self.points(weights, pairs), corrections, tuple(sorted(self.void)), tuple(zeros))

    def corrections(self) -> sparse.csr_array:
        """C: the weights of every site, the plain rule at the left-out nodes of C and the limit rows."""
        h = self.grid.h
        plain = self.plain()
        chunks = [(group, chunk) for group in self.groups.values() for chunk in group.chunks()]
        if self.kernel.value is not None:  # before the weights, which a rejected plan would compute in vain
            number, i, j = entries([c for g, c in chunks if g.term is not None])  # where the terms count one by one
            first = np.argsort(number, kind="stable")
            self.check_terms(i[first], j[first], plain)
        smooth = [self.smooth(group, chunk) for group, chunk in chunks]  # before the weights too
        bad = [
            (c.number[s], c.output[s], c.nodes[s][~np.isfinite(u[s])][0], g.term)
            for (g, c), u in zip(chunks, smooth, strict=True)
            for s in np.flatnonzero(~np.isfinite(u).all(axis=1))[:1]
        ]
        if bad:
            _, i, j, index = min(bad, key=lambda b: b[0])
            raise self.not_finite(int(i), int(j), None if index is None else self.kernel.terms[index])
        rows, cols, vals = ([a] for a in self.limited)
        solved: dict[tuple[object, ...], tuple[dict[tuple[int, ...], np.ndarray], int, float]] = {}
        for (group, chunk), u in zip(chunks, smooth, strict=True):
            sets, twos = self.weights(group, chunk, solved)
            _, i, j = entries([chunk])
            m, e = step(h, 1 + group.p)
            v = wide_product(np.full(u.shape, m), (self.logs(group, chunk, sets), u), e + np.reshape(twos, (-1, 1)))
            rows.append(i)
            cols.append(j)
            vals.append(v.ravel())
        if self.loud:
            self.messages.append(loudest(self.loud))
        return self.with_plain(plain, rows, cols, vals)

    def with_plain(
        self,
        plain: list[tuple[Term | None, tuple[np.ndarray, np.ndarray, np.ndarray]]],
        rows: list[np.ndarray],
        cols: list[np.ndarray],
        vals: list[np.ndarray],
    ) -> sparse.csr_array:
        """C from the entries of the sites and the plain rule at the left-out nodes, which follow them."""
        grid = self.grid
        for term, (i, j, share) in plain:
            y, r = self.y[i], grid.r[j]
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                v = (self.kernel(y, r) if term is None else term(y, r)) * self.data(r) * grid.map.dphi(grid.t[j])
            v = v * self.scale[i]
            bad = ~np.isfinite(v)
            if bad.any():
                raise self.not_finite(int(i[bad][0]), int(j[bad][0]), term)
            rows.append(i)
            cols.append(j)
            with np.errstate(over="ignore"):
                vals.append(grid.h * share * v)
        return self.finite(
            sparse.coo_array(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                shape=(len(self.y), grid.n),
            ).tocsr(),
        )

    def left_out(self) -> tuple[np.ndarray, np.ndarray]:
        """The weight of each node in T, and the pairs of output and node that T leaves out, as an (m, 2) array."""
        weights, everywhere = self.node_weights()
        pairs = np.array([(i, j) for i, left in enumerate(self.left) for j in sorted(left - everywhere)], int)
        return weights, pairs.reshape(-1, 2)

    def points(self, weights: np.ndarray, pairs: np.ndarray) -> Points:
        """T as points for a backend: the node weights, the pairs left out, the curves and the Toeplitz form."""
        grid = self.grid
        curves = self.curves()
        supports = {self.kernel.support_of(term) for term in self.kernel.terms}
        if self.kernel.value is not None:
            supports = {self.kernel.support}
        form = self.toeplitz(weights)
        return Points(
            self.targets,
            grid.t,
            weights,
            self.kernel_in_t,
            (pairs[:, 0], pairs[:, 1]),
            scale=self.scale,
            curves=curves,
            layout=Layout(grid.t0, grid.h, self.theta, self.first),
            toeplitz=form if isinstance(form, Toeplitz) else None,
            support=supports.pop() if len(supports) == 1 else "all",
        )

    def weights(
        self,
        group: Group,
        chunk: Chunk,
        solved: dict[tuple[object, ...], tuple[dict[tuple[int, ...], np.ndarray], int, float]],
    ) -> tuple[dict[tuple[int, ...], np.ndarray], np.ndarray | int]:
        """The weight sets of a chunk of sites and their power of 2 apart: from rows for a family of problems, else once
        per problem and stencil, mixed for an absorber (spec 9.4)."""
        if group.rows:
            return tables.batch(group.problem, chunk.gap, group.offsets, len(group.offsets))
        key = (group.problem.key, group.offsets, group.families, group.settled, group.extra)
        if key not in solved:
            if group.families:
                try:
                    solved[key] = mixed.stored_weights(
                        group.problem,
                        group.families,
                        group.offsets,
                        self.order,
                        group.settled,
                        extra=group.extra,
                    )
                except SingularError as error:  # singular at full precision, though regular in the stencil's test
                    r, y = self.absorber(group, chunk)
                    raise ValueError(
                        f"the absorber at r = {r:.6g} (y = {y:.6g}) finds no regular stencil: a lower order, fewer"
                        " families or more nodes",
                    ) from error
            else:
                solved[key] = (*tables.scaled(group.problem, group.offsets, direct=group.direct), 0.0)
        sets, twos, amplification = solved[key]
        if group.families:  # each chunk, also one whose weights an earlier chunk solved
            self.guard(group, chunk, amplification)
        return sets, twos

    def guard(self, group: Group, chunk: Chunk, amplification: float) -> None:
        """Notes the absorbers of a chunk whose mixed weights amplify the rounding of the samples past GUARD (spec
        9.4)."""
        if amplification > mixed.GUARD:
            self.loud.append((amplification, *self.absorber(group, chunk), len(chunk.number)))

    def absorber(self, group: Group, chunk: Chunk) -> tuple[float, float]:
        """Where the absorber of a chunk lies in r, and the first output of the chunk."""
        x = chunk.nodes[0, 0] - group.offsets[0] - float(group.problem.theta)  # the absorber, in steps
        return float(self.grid.map.phi(np.asarray(self.grid.t0 + x * self.grid.h))), float(self.y[chunk.output[0]])

    def plain(self) -> list[tuple[Term | None, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """The left-out nodes where C adds the plain rule: outputs, nodes and shares, per term or for all at once.

        A node that every term leaves to the plain rule with one share, strictly inside every support, takes the
        kernel as a whole, as a site of every term does.
        """
        shares: dict[tuple[int, int], dict[int, float]] = {}
        for i, j, index, share in self.nodes:
            shares.setdefault((i, j), {})[index] = share
        count, whole = len(self.kernel.terms), len(self.kernel.terms) > 1 or self.kernel.value is not None
        groups: dict[int | None, list[tuple[int, int, float]]] = {}
        for (i, j), by_term in shares.items():
            one = set(by_term.values())
            if whole and len(by_term) == count and len(one) == 1 and self.within(i, np.array([j])):
                groups.setdefault(None, []).append((i, j, one.pop()))
            else:
                for index, share in by_term.items():
                    groups.setdefault(index, []).append((i, j, share))
        out = []
        for index, entries in groups.items():
            i, j, share = (np.array(v) for v in zip(*entries, strict=True))
            out.append((None if index is None else self.kernel.terms[index], (i, j, share)))
        return out

    def check_value(self, i: np.ndarray, j: np.ndarray) -> None:
        """The terms must add up to value, to the output's digits, wherever the rule takes them one by one (spec 6.2,
        rule 3). Where a support ends, at r = y, each term counts from its own side, and value can jump there.
        The errors of the rule grow with the terms, so at the nodes of an output they reach at most MAX_GROWTH times value.
        """
        y, r = self.y[i], self.grid.r[j]
        supports = {self.kernel.support, *(self.kernel.support_of(t) for t in self.kernel.terms)}
        ends = (r == y) & (supports != {"all"})
        with np.errstate(all="ignore"):
            k = self.kernel(y, r)
            parts = [np.where(inside(self.kernel.support_of(t), y, r), t(y, r), 0.0) for t in self.kernel.terms]
            total = np.sum(parts, axis=0)
            terms = np.sum(np.abs(parts), axis=0)
        finite = np.isfinite(k) & np.isfinite(terms)
        top = np.zeros(len(self.y)), np.zeros(len(self.y))
        np.maximum.at(top[0], i[finite], terms[finite])
        np.maximum.at(top[1], i[finite], np.abs(k[finite]))
        with np.errstate(all="ignore"):
            bad = finite & (np.abs(k - total) > TOLERANCE * np.maximum(*top)[i]) & ~ends
        if bad.any():
            m = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"the terms add up to {total[m]:.6g} but value is {k[m]:.6g} at y = {y[m]:.6g}, r = {r[m]:.6g}:"
                " the terms must add up to value where the rule takes them one by one: near their points, at data"
                f" points, and at range ends, which leave them to value only past {self.real_reach:.4g} steps from"
                " kernel and data points on the axis with exponents from -1 to 1/2 and at most two log powers (rule 3"
                " and spec 9.1)",
            )
        with np.errstate(all="ignore"):
            growth = top[0] / top[1]
        grown = np.flatnonzero(growth > MAX_GROWTH)
        if grown.size:
            o = int(grown[0])
            hint = self.smaller(np.array(parts)[:, finite & (i == o)])
            raise ValueError(
                f"at y = {self.y[o]:.6g} the terms reach {growth[o]:.3g} times value where the rule takes"
                f" them one by one (rule 3), but at most {MAX_GROWTH} times keeps the errors of the rule small: {hint}",
            )

    def check_terms(
        self,
        i: np.ndarray,
        j: np.ndarray,
        plain: list[tuple[Term | None, tuple[np.ndarray, np.ndarray, np.ndarray]]],
    ) -> None:
        """check_value on the entries of the sites of single terms, then on the plain rule of single terms."""
        used = [(i, j)] + [(a, b) for term, (a, b, _) in plain if term is not None]
        self.check_value(np.concatenate([u[0] for u in used]), np.concatenate([u[1] for u in used]))

    def smaller(self, parts: np.ndarray) -> str:
        """What makes the terms smaller, from their values at the nodes of an output. Under parity, where the kernel's
        terms and its image's terms each stay within MAX_GROWTH of their sum, the image cancels the kernel (spec 7)."""
        if self.images is not None:
            with np.errstate(all="ignore"):
                apart = [
                    np.max(np.sum(np.abs(side), axis=0)) <= MAX_GROWTH * np.max(np.abs(np.sum(side, axis=0)))
                    for side in (parts[: self.images], parts[self.images :])
                ]
            if all(apart):
                grid = (
                    "a grid"
                    if isinstance(self.grid, (Uniform, Sinh))
                    else f"a Uniform or Sinh grid in place of this {type(self.grid).__name__} grid,"
                )
                return (
                    "parity adds the kernel at -r, which cancels it here; parity sums over the full line instead on"
                    f" {grid} from r = 0 or half a step past it"
                )
        if self.kernel.homogeneous is not None and any(p.logs for t in self.kernel.terms for p in t.factors):
            return (
                "the kernel is homogeneous, so units in which the grid ends near r = 1 make its log terms smaller, or a"
                f" finer grid puts the range ends past real reach, {self.real_reach:.4g} steps, where the rule takes value"
            )
        return "a finer grid or a lower order makes the terms smaller"


def real_reach(k: int, eps: float) -> float:
    """The steps from which a range end of order k leaves a real point of the kernel or the data in u: one rho steps
    away costs at most C_k (rho - (k - 1) / 2)^-(k + 1) of the sum of |K D f| (spec 9.1). Order 0 takes no sites."""
    if not k:
        return math.inf
    return max(k, (k - 1) / 2 + (LEAVE[k - 1] / eps) ** (1 / (k + 1)))


def leavable(q: Place) -> bool:
    """Whether a range end can leave the place in u past real reach: LEAVE holds for such points only (spec 9.1)."""
    f = q.factor
    measured = -1 <= f.alpha <= Fraction(1, 2) and f.logs <= 2  # noqa: PLR2004
    return q.rank in (KERNEL, DATA) and not q.pairs and not f.lift and measured


def end_reach(k: int, eps: float) -> float:
    """The steps within which a range end of order k holds a far complex point: one rho steps away that u takes costs
    about 10^max(0, k - 5) rho^-(k + 1) there, as measured at k up to 10 (spec 9.1)."""
    return (10 ** max(0, k - 5) / eps) ** (1 / (k + 1))


def preimage(m: Map, sigma: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """The zero of phi(t) - sigma nearest the axis other than tau and its conjugate, by Newton from tau +- 2 pi i
    sigma / phi'(tau), where log phi has grown by 2 pi i, upwards from the upper one; NaN where neither start finds one."""
    up = np.real(tau) + 1j * np.abs(np.imag(tau))
    best = np.full(up.shape, complex(np.nan, np.nan))
    with np.errstate(all="ignore"):
        step = 2j * np.pi * sigma / m.dphi(up)
        for start in (up + step, up - step):
            t = start
            for _ in range(NEWTON):
                t = t - (m.phi(t) - sigma) / m.dphi(t)
            found = np.isfinite(t) & (np.abs(m.phi(t) - sigma) <= TOLERANCE * np.abs(sigma))
            apart = np.minimum(np.abs(t - up), np.abs(t - np.conj(up))) > np.imag(up) / 2  # not tau itself
            nearer = found & apart & ~(np.abs(np.imag(best)) <= np.abs(np.imag(t)))
            best = np.where(nearer, t, best)
    return best


@cache
def alias_reach(s: float, eps: float) -> float:
    """The steps off the axis past which a point of exponent -s aliases below eps in u on a mapped grid: the alias is
    4 (pi lam)^nu K_nu(2 pi lam) / Gamma(nu) with nu = s - 1/2, and 2 e^(-2 pi lam) for s <= 1."""
    base = math.log(2 / eps) / (2 * math.pi)
    if s <= 1:
        return base
    nu = s - 0.5

    def above(lam: float) -> bool:
        x = 2 * math.pi * lam
        scaled = kve(nu, x)
        if math.isfinite(scaled):
            log_k = math.log(scaled) - x
        else:  # Debye's expansion
            w = math.hypot(1, x / nu)
            log_k = math.log(math.pi / (2 * nu * w)) / 2 - nu * (w + math.log(x / nu / (1 + w)))
            log_k += math.log1p((5 / w**3 - 3 / w) / (24 * nu))
        return not math.log(4 / eps) + log_k + nu * math.log(math.pi * lam) - gammaln(nu) <= 0

    lo, hi = base, 2 * base
    for _ in range(64):
        if not above(hi):
            break
        lo, hi = hi, 2 * hi
    else:
        return math.inf
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if above(mid) else (lo, mid)
    return hi


def steep_reach(factor: Factor, k: int, eps: float) -> float:
    """The steps within which a range end of order k holds a point of the factor that it would leave in u, or 0: there
    its derivative of order k + 1 grows like binom(alpha, k + 1), at each point of a pair with half the exponent, and
    past |binom| = 1 that multiplies the cost of end reach off the axis and of real reach on it (spec 9.1)."""
    alpha = float(factor.alpha / 2 if factor.lift else factor.alpha)
    grow = abs(math.prod((alpha - j) / (j + 1) for j in range(k + 1)))
    if grow <= 1:
        return 0.0
    return (end_reach if factor.lift else real_reach)(k, eps / grow) if math.isfinite(grow) else math.inf


def cancels(factor: Factor, k: int) -> bool:
    """Whether an earlier site past CARRY lies within (alpha + k) / (pi e) steps of a range end of k nodes, where the
    weights of the two outgrow their sum (spec 9.1)."""
    return factor.alpha > CARRY and abs(factor.at) < (factor.alpha + k) / (math.pi * math.e)


def polynomial(p: Power) -> bool:
    """Whether a factor is a polynomial in r, smooth everywhere: no logs, an integer power, odd with odd powers."""
    return p.logs == 0 and p.alpha >= 0 and float(p.alpha).is_integer() and (int(p.alpha) % 2 == 1) == p.odd


def extra_families(extra: Sequence[Power]) -> list[Power]:
    """The extra families of a data form (spec 8), each once: at real points, of no odd version, and none that is a
    polynomial in r, which the smooth part of the data holds."""
    if len(extra) > MAX_FAMILIES:
        raise ValueError(
            f"a data form takes at most {MAX_FAMILIES} extra families, with their mirror images under parity, got"
            f" {len(extra)}",
        )
    for p in extra:
        z = constant(p)
        if z.imag != 0:
            raise NotImplementedError(f"extra families need real points, got r = {z:.6g}")
        if p.odd:
            raise NotImplementedError(
                f"extra families have no odd version: |r - a|^g sign(r - a) is (r - a) |r - a|^(g - 1), so"
                f" power({p.alpha - 1:g}, at={z.real:.6g}) declares it, with the smooth part times r - a",
            )
        if polynomial(p):
            raise ValueError(
                f"the extra family with exponent {p.alpha:g} at r = {z.real:.6g} is a polynomial in r, which the"
                " smooth part of the data holds: leave it out",
            )
    return list(dict.fromkeys(extra))


def loudest(loud: list[tuple[float, float, float, int]]) -> str:
    """The warning where mixed weights pass GUARD: the largest amplification, and how many more absorbers pass (spec
    9.4)."""
    top, r, y, _ = max(loud)
    count = sum(c for *_, c in loud) - 1
    more = f", and those of {count} more absorbers more than {mixed.GUARD:g} times" if count else ""
    return (
        f"the mixed weights of the absorber at r = {r:.6g} (y = {y:.6g}) amplify the rounding of the samples"
        f" {top:.3g} times, so the extra families lose up to {math.log10(top):.0f} digits{more}: a lower order"
        " loses fewer"
    )


def family(p: Power, x: Fraction) -> Factor:
    """An extra family as a factor at x steps."""
    return Factor(p.alpha, x, p.logs)


def stations(
    families: dict[Fraction, tuple[Factor, ...]],
    span: tuple[Fraction, Fraction],
) -> list[tuple[Fraction, tuple[Factor, ...]]]:
    """The absorbers of a term in order, each with its families: one at each family in the range by position, then one
    at each range end for those beyond it (spec 9.4)."""
    lo, hi = span
    ordered = sorted(families.items())
    behind = tuple(f for x, fs in ordered if x <= lo for f in fs)
    past = tuple(f for x, fs in ordered if x >= hi for f in fs)
    return [(x, fs) for x, fs in ordered if lo < x < hi] + [(end, fs) for end, fs in ((lo, behind), (hi, past)) if fs]


def preferred(theta: Fraction, base: int, n: int) -> Iterator[int]:
    """The offsets from base in the order absorbers take them, inside the grid: nearest first on both sides of the
    site, the right one on a tie. At a range end too, as the data goes on past it (spec 9.4)."""
    lo, hi = -base, n - 1 - base
    right = ((j + theta, 0, j) for j in range(hi + 1))
    left = ((-j - theta, 1, j) for j in range(-1, lo - 1, -1))
    yield from (j for *_, j in heapq.merge(right, left))


def far_sides(points: Sequence[Fraction], span: tuple[Fraction, Fraction], n: int) -> frozenset[int]:
    """The nodes on the far side of each point outside the range, its own node included, which stencils keep off: a
    stencil that straddles such a point leaves residues that the absorbers take only with large weights (spec 9.4)."""
    lo, hi = span
    out: set[int] = set()
    for x in points:
        if x >= hi:
            out.update(range(math.ceil(x) if x > hi else math.floor(x) + 1, n))
        else:
            out.update(range(math.floor(x) + 1 if x < lo else math.ceil(x)))
    return frozenset(out)


def grouped(
    declared: list[Declared],
    at: dict[Power, Point | None],
) -> tuple[dict[Point, list[Declared]], list[Declared]]:
    """The factors of a term by their position in steps and lift, and the far ones."""
    groups: dict[Point, list[Declared]] = {}
    far: list[Declared] = []
    for d in declared:
        x = at[d[0]]
        if x is None:
            far.append(d)
        else:
            groups.setdefault(x, []).append(d)
    return groups, far


def product(
    group: list[Declared],
    x: Fraction,
    *,
    data: bool = False,
    lift: Fraction = Fraction(0),
    sent: bool = False,
) -> Factor:
    """The factors of group multiplied, as one factor at x and lift steps off the axis, or only the data factors; a
    point that the map sends off the axis (sent) has its exponent at tau and at its conjugate, so twice in the factor."""
    group = [(p, kernel) for p, kernel in group if not (data and kernel)]
    odd = sum(p.odd for p, _ in group) % 2 == 1
    return Factor.of(
        tied(2 * added(p for p, _ in group)) if sent else added(p for p, _ in group),
        exact(x),
        sum(p.logs for p, _ in group),
        odd=odd,
        unit=ONE,
        lift=exact(lift),
    )


def whole(grid: Grid, power: float | Fraction, logs: int, *, odd: bool) -> bool:
    """Whether W holds the factor of a sent point whole, every zero of phi - sigma at once, by a shape: for powers from
    -1 to 0 without logs or an odd sign, on Log, Atomic and DoubleExp grids (M9d3, spec 10). Below -1, u = phi^power
    times phi' would grow towards the start faster than the data's corrections can follow."""
    return -1 <= power < 0 and not logs and not odd and isinstance(grid, Log | Atomic | DoubleExp)


def axis_gap(grid: Grid, t_at: float, reach: float = math.inf) -> float:
    """The steps from a real place at t_at to the nearest other root of phi(t) = phi(t_at): 2 pi / h on Log and Atomic
    grids, on DoubleExp ones growing with t_at towards that (M9e). Roots past reach count as 2 pi / h."""
    full = 2 * math.pi / grid.h
    if not isinstance(grid, DoubleExp):
        return full
    f = Factor(-1, 0, shape=("dem1", exact(grid.h), exact(t_at)))
    return min((abs(z) for z in axis_roots(f, min(reach, full) * (1 + BISECTION))), default=full)


def axis_limit(grid: Grid, reach: float) -> float:
    """T in t: places below it have another root of phi(t) = y within reach steps, which an axis shape holds; inf where
    every place of the grid has one, -inf where none has or the grid takes no axis shapes (M9e)."""
    if not isinstance(grid, Log | Atomic | DoubleExp):
        return -math.inf
    lo, hi = grid.t0 - grid.h, grid.t0 + grid.n * grid.h
    if axis_gap(grid, hi, reach) < reach:
        return math.inf
    if axis_gap(grid, lo, reach) >= reach:
        return -math.inf
    while hi - lo > BISECTION and lo < (mid := (lo + hi) / 2) < hi:
        lo, hi = (mid, hi) if axis_gap(grid, mid, reach) < reach else (lo, mid)
    return lo


def axis_shape(grid: Grid, t_at: float, factor: Factor) -> Shape | None:
    """The axis shape of a real place's factor: ('expm1', h) on Log and Atomic grids, ('dem1', h, t_at) on DoubleExp
    ones, for powers from -1 to 0 without logs, else None (M9e)."""
    if not (-1 <= factor.alpha < 0 and not factor.logs and isinstance(grid, Log | Atomic | DoubleExp)):
        return None
    if isinstance(grid, DoubleExp):
        return ("dem1", exact(grid.h), exact(t_at))
    return ("expm1", exact(grid.h))


def axis_exponent(grid: Grid, t: np.ndarray, z: np.ndarray) -> np.ndarray:
    """g at t of the axis shape of a real place at z: t - z on Log and Atomic grids, t - e^-t - (z - e^-z) on DoubleExp
    ones, with phi(t) / phi(z) = e^g there (M9e)."""
    if isinstance(grid, DoubleExp):
        return t - np.exp(-t) - (z - np.exp(-z))
    return t - z


def axis_column(grid: Grid, alpha: float, t: np.ndarray, z: np.ndarray) -> np.ndarray:
    """u's factor of a real place at z whose axis shape W holds: |phi'(z)|^alpha e^-g, over J = (1 + e^-t) / (1 + e^-z)
    on DoubleExp grids, so that W times it is |phi(t) - phi(z)|^alpha / h^alpha (M9e)."""
    column = np.abs(grid.map.dphi(z)) ** alpha * np.exp(-axis_exponent(grid, t, z))
    if isinstance(grid, DoubleExp):
        column *= (1 + np.exp(-z)) / (1 + np.exp(-t))
    return column


def shape_of(grid: Grid, tau: complex, sigma: float, factor: Factor) -> Shape | None:
    """The shape of the factor of a sent point sigma at tau that W holds whole, with e^g = phi(t) / |sigma|: ('exp', h)
    with g = h d on Log and Atomic grids, ('de', h, t_at, c) on DoubleExp ones, None where W holds a pair."""
    if not whole(grid, factor.alpha / 2, factor.logs, odd=factor.odd):
        return None
    if isinstance(grid, DoubleExp):
        return ("de", exact(grid.h), exact(float(tau.real)), exact(math.log(abs(sigma) / grid.r0)))
    return ("exp", exact(grid.h))


def sent_exponent(grid: Grid, t: np.ndarray, z: np.ndarray) -> np.ndarray:
    """g at t of the sent point at z that a shape holds: t - Re z on Log and Atomic grids, t - e^-t - c on DoubleExp
    ones, with c = Re(z - e^-z) = log(|sigma| / r0)."""
    if isinstance(grid, DoubleExp):
        return t - np.exp(-t) - np.real(z - np.exp(-z))
    return t - np.real(z)


def sent_column(grid: Grid, alpha: float, ratio: np.ndarray, t: np.ndarray, z: np.ndarray) -> np.ndarray:
    """u's factor of a sent point at z whose shape W holds, [sqrt(|ratio| |t - z| / (1 + e^-g)) / h]^alpha: |phi(t) -
    sigma|^(alpha / 2) over the shape (1 + e^-g)^(alpha / 2) and h^alpha, which the weights carry."""
    with np.errstate(divide="ignore"):
        logs = np.log(np.abs(ratio)) + np.log(np.abs(t - z)) - np.logaddexp(0.0, -sent_exponent(grid, t, z))
    return np.exp(alpha * (logs / 2 - math.log(grid.h)))


@lru_cache(maxsize=MAX_EXPONENTS)
def exponent(alpha: float) -> Fraction:
    """The exponent of a power as an exact fraction."""
    return Fraction(alpha)


def added(powers: Iterable[Power]) -> Fraction:
    """The exponents of the powers added exactly, and tied."""
    alphas = [exponent(p.alpha) for p in powers]
    return tied(sum(alphas[1:], alphas[0])) if alphas else Fraction(0)


def moved(places: Sequence[Place], x: Fraction) -> list[Factor]:
    """The factors of the places with xi measured from x."""
    return [q.factor.moved(x) for q in places]


def anchor(x: Fraction, lo: Fraction, hi: Fraction) -> int:
    """The node nearest x in the range from lo to hi, the site of a complex point at Re tau = x (spec 10, step 5)."""
    return min(max(math.ceil(x - Fraction(1, 2)), math.ceil(lo)), math.floor(hi))


def kernel_power(group: list[Declared]) -> tuple[Fraction, int]:
    """The exponent and the log power of the kernel's factors in group."""
    kernel = [p for p, k in group if k]
    return added(kernel), sum(p.logs for p in kernel)


def kinked(alpha: Fraction, logs: int) -> bool:
    """Whether |xi|^alpha (log|xi|)^logs is a polynomial on each side of its point: a positive integer power, no logs."""
    return logs == 0 and alpha.denominator == 1 and alpha.numerator > 0


def bends(q: Place) -> bool:
    """Whether the factors at an outside point are a polynomial in r on each side of it: a kink, which spoils only
    the stencils that straddle it (spec 9.1)."""
    return not q.factor.lift and kinked(q.factor.alpha, q.factor.logs)


def linear(f: Factor) -> bool:
    """Whether factors are |xi|, a line on each side of their point: the kinks that range ends on Uniform grids leave
    in u off their stencils. Higher powers vary faster than the steps resolve near their point (spec 9.1)."""
    return f.alpha == 1 and not f.logs and not f.lift


def spoils(q: Place, hull: tuple[int, int]) -> bool:
    """Whether an outside point in u spoils a stencil from hull[0] to hull[1]: a kink strictly inside, else within."""
    return hull[0] < q.x < hull[1] if bends(q) else hull[0] <= q.x <= hull[1]


def singular(loose: list[Place]) -> set[int]:
    """The nodes on points in u where a factor is infinite, which stencils avoid."""
    return {int(q.x) for q in loose if q.x.denominator == 1 and q.factor.singular}


def split(site: Site) -> tuple[tuple[object, ...], list[complex]]:
    """What the sites of a group share besides term, stencil and weights, and the points of this one: those of the
    factors in W with an exponent, of the logged factors and of the powers in u without a point of their own."""
    tau = {(q.x, q.factor.lift): q.tau for q in site.held}
    held = [q for q in site.held if q.factor.alpha]
    shared = (
        tuple((q.factor.alpha, q.kind) for q in held),
        tuple(bool(f.lift) for f in site.problem.logged),
        tuple(p if callable(p.at) else (p.alpha, p.odd, p.logs, bool(np.iscomplexobj(p.at))) for p in site.loose),
    )
    logged = [tau[site.held[0].x + f.at, f.lift] for f in site.problem.logged]
    return shared, [q.tau for q in held] + logged + [p.at for p in site.loose if not callable(p.at)]


def step(h: float, q: float) -> tuple[float, int]:
    """h^q as m 2^e: in double where it is a normal float, else at 40 digits."""
    with contextlib.suppress(OverflowError):
        v = h**q
        if TINY <= v <= BIG:
            return math.frexp(v)
    m, e = CTX.frexp(CTX.mpf(h) ** CTX.mpf(q))
    return float(m), int(e)


def entries(chunks: list[Chunk]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The site numbers, outputs and nodes of chunks of sites, one entry per stencil node."""
    number = [np.repeat(c.number, c.nodes.shape[1]) for c in chunks]
    output = [np.repeat(c.output, c.nodes.shape[1]) for c in chunks]
    nodes = [c.nodes.ravel() for c in chunks]
    empty = np.zeros(0, int)
    return np.concatenate([empty, *number]), np.concatenate([empty, *output]), np.concatenate([empty, *nodes])


def shape(site: Site) -> tuple[object, ...]:
    """What the sites of the terms at one place share when they merge: problem, stencil, families and the points they
    hold."""
    held = tuple((q.x, q.factor, q.data, q.rank) for q in site.held)
    return (site.problem.key, site.base, site.offsets, site.families, site.settled, site.extra, held)


def curve(m: Map, p: Power, s: np.ndarray) -> np.ndarray:
    """tau(s): the point of the factor p in t, at the targets s."""
    with np.errstate(all="ignore"):
        return np.asarray(m.inverse(p.point(m.phi(np.real(s)))), complex)


def diagonal(s: np.ndarray) -> np.ndarray:
    """tau(s) = s, where a support ends."""
    return np.asarray(s, complex)


def toeplitz_power(kernel: Kernel, grid: Grid) -> float | None:
    """The power of y in the target factor of the Toeplitz form: 0 for a difference kernel on a uniform grid, q + 1
    for a homogeneous kernel on a log grid, and None where the terms are not a function of t - s."""
    if isinstance(grid, Uniform) and kernel.difference:
        return 0.0
    if isinstance(grid, Log) and kernel.homogeneous is not None and (grid.n + 1) * grid.h < MAX_EXP:
        return kernel.homogeneous + 1
    return None


def difference_core(kernel: Kernel, u: np.ndarray) -> np.ndarray:
    """K(0, u): a difference kernel at t - s = u on a uniform grid."""
    return kernel(np.zeros(np.shape(u)), np.asarray(u, float))


def homogeneous_core(kernel: Kernel, u: np.ndarray) -> np.ndarray:
    """e^u K(1, e^u): a homogeneous kernel times phi'(t) / y^(q + 1) at t - s = u on a log grid.

    Each factor takes e^u - sigma(1) from expm1, so that the kernel keeps its digits where t - s is small. Where a
    coefficient overflows past u = 0, the core is e^((q + 1) u) K(e^-u, 1).
    """
    u = np.asarray(u, float)
    e, one = np.exp(u), np.ones(u.shape)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        if kernel.value is not None:
            out = np.where(inside(kernel.support, np.zeros(u.shape), u), kernel.value(one, e), 0.0)
        else:
            out = np.zeros(u.shape)
            for term in kernel.terms:
                factors = (factor.of(distance(factor.point(one), u, e)) for factor in term.factors)
                value = wide_product(term.coefficient_at(one, e), factors)
                out += np.where(inside(kernel.support_of(term), np.zeros(u.shape), u), value, 0.0)
        q, far = kernel.homogeneous, (u > 0) & ~np.isfinite(out)
        if q is not None and far.any():
            out[far] = np.exp(q * u[far]) * kernel(np.exp(-u[far]), one[far])
        return e * out


def distance(sigma: np.ndarray, u: np.ndarray, e: np.ndarray) -> np.ndarray:
    """e^u - sigma, as sigma (e^(u - log sigma) - 1) where sigma is real and positive."""
    if np.iscomplexobj(sigma) and np.any(sigma.imag != 0):
        return e - sigma
    sigma = sigma.real
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sigma > 0, sigma * np.expm1(u - np.log(sigma)), e - sigma)


def sides(x: Fraction, lo: Fraction, hi: Fraction) -> tuple[int, ...]:
    """The sides of a place at x that the range from lo to hi sums over."""
    return (1,) if x == lo else (-1,) if x == hi else (1, -1)


def converges(factor: Factor, on: tuple[int, ...]) -> bool:
    try:
        check_convergent(factor, on)
    except ValueError:
        return False
    return True


def exact_shift(theta: float) -> tuple[Fraction, int]:
    """theta as an exact fraction, and q such that points on multiples of 1/q snap there (spec 10, step 5)."""
    exact = Fraction(theta).limit_denominator(DENOMINATOR)
    if abs(exact - theta) > SNAP:
        return Fraction(theta), 2
    return exact, math.lcm(2, exact.denominator)
