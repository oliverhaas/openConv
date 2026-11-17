"""One local interpolant of samples on a grid, for kernels on a grid of their own, the windows of the product route and
oc.interpolate (spec 2026-11-15, Section 6.2)."""

import math
import warnings
from typing import NamedTuple

import numpy as np
from numpy.polynomial import chebyshev
from numpy.typing import ArrayLike  # noqa: TC002
from scipy import linalg, sparse

from openconv.checks import count, positive
from openconv.forms import Form
from openconv.grids import Grid
from openconv.trapezoid import EPS

MAX_DEGREE = 15  # of the local polynomials: the Lebesgue constant of a one-sided stencil grows like 2^p / p
FIT = 16  # nodes of a least-squares fit at r = 0 or below the first node, at least
MAX_FIT = 64  # nodes of such a fit
TAIL = 16  # samples at an end that show whether the samples have decayed there
GROWTH = (
    1e3  # the Chebyshev growth that a fit below the first node may reach where it extrapolates: 1000 times the rounding
)
LOWER = 2  # a fit below the first node shows its error by the fit on its nodes LOWER degrees lower
RHO = 2.0  # the fit below the first node takes the nodes up to where the Chebyshev ratio of its reach to r = 0 is this
FAMILY_DEGREE = 3  # of the polynomial that multiplies each family in a fit
ZONE = 1  # steps past the degree p within which a point near r = 0 takes the fit of the families
CHUNK = 2**16  # points per batch of rows, which bounds the memory of the stencils
GAP_POINTS = 32  # the check of a fit below the first node r0 takes r = r0 (k + 1/2) / GAP_POINTS
MACHINE = float(np.finfo(float).eps)


class Interpolant:
    """Local Lagrange polynomials of degree p in t on the p + 1 nearest nodes, a fit in t with the form's families near
    r = 0 (also where the grid starts less than p + ZONE steps past it), and a fit in r below a first node past r = 0:
    under parity (1 even, -1 odd) an even or odd polynomial, for which the gap lies between nodes and mirrors."""

    def __init__(self, grid: Grid, degree: int, form: Form | None = None, *, parity: int | None = None) -> None:
        if not 1 <= degree <= MAX_DEGREE:
            raise ValueError(f"the degree of the interpolant must be from 1 to MAX_DEGREE = {MAX_DEGREE}, got {degree}")
        if grid.n < degree + 1:
            raise ValueError(
                f"an interpolant of degree {degree} needs n >= {degree + 1} nodes, but the grid has {grid.n}",
            )
        form = Form() if form is None else form
        for f in (*form.factors, *form.extra):
            if f.at != 0:
                raise NotImplementedError(
                    f"the product route takes factors and families at r = 0 only (spec M8), but one lies at {f.at}",
                )
        self.grid, self.degree, self.families, self.parity = grid, degree, form.extra, parity
        self.weights = np.array([(-1.0) ** k * math.comb(degree, k) for k in range(degree + 1)])
        r = grid.r
        self.low = 0.0 if r[0] > 0 else float(r[0])
        self._tz = self._zero()
        self._zone = self._zone_fit(1) if self.families and math.isfinite(self._tz) else None
        self._left = self._zone_fit(-1) if self.families and r[0] < 0 < r[-1] else None
        self.fits = self._gap_fits() if r[0] > 0 else ()
        self._gap = self.fits[-1] if self.fits else None

    @property
    def below(self) -> Fit | None:
        """The fit below the first node in use, at first the widest, or None on a grid that starts at r <= 0."""
        return self._gap

    def use(self, k: int) -> None:
        """Take fit k of the fits below the first node, local first, for the rows there."""
        self._gap = self.fits[k]

    def choose(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per column of the samples, (n,) or (n, m): the index of the fit below the first node whose tail estimate plus
        its rounding is smallest at GAP_POINTS points there, that estimate and that rounding."""
        x = float(self.grid.r[0]) * (np.arange(GAP_POINTS) + 0.5) / GAP_POINTS
        v = np.asarray(samples).reshape(self.grid.n, -1)
        estimates, floors = [], []
        for fit in self.fits:
            rows, lower, lowest = self.extrapolation(x, fit)
            local = v[fit.nodes]
            sums = float(np.abs(rows).sum(axis=1).max() + np.abs(lower).sum(axis=1).max())
            d = np.abs((rows - lower) @ local).max(axis=0)
            estimates.append(d * geometric_tail(d, np.abs((lower - lowest) @ local).max(axis=0)))
            floors.append(16 * MACHINE * sums * np.abs(local).max(axis=0))
        if not estimates:
            raise ValueError("the grid starts at r <= 0, so it has no fit below its first node")
        error, floor = np.array(estimates), np.array(floors)
        k, columns = np.argmin(error + floor, axis=0), np.arange(v.shape[1])
        return k, error[k, columns], floor[k, columns]

    def extrapolation(self, r: np.ndarray, fit: Fit | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The rows at points r below the first node over the nodes of a fit there, by default the one in use: of that
        fit, and of the fits on its nodes two and four degrees lower, one and two lower in each family's polynomial,
        whose differences show its error."""
        fit = self._gap if fit is None else fit
        if fit is None:
            raise ValueError("the grid starts at r <= 0, so it has no fit below its first node")
        r = np.asarray(r, float)
        nodes = self.grid.r[fit.nodes]
        low, lowest = (
            self._fit(
                fit.nodes,
                nodes,
                fit.scale,
                max(fit.degree - 2 * k, 0),
                max(fit.family_degree - k, 0),
                parity=self.parity,
            ).at(self, r, r)
            for k in (1, 2)
        )
        return fit.at(self, r, r), low, lowest

    def rows(self, r: np.ndarray, t: np.ndarray | None = None) -> sparse.csr_array:
        """The weights of the interpolant at the points r, as rows over the nodes; t of the grid's map where given.

        Rows past the last node are zero: the caller applies the rule of the tail.
        """
        r = np.asarray(r, float).ravel()
        tt = None if t is None else np.asarray(t, float).ravel()
        parts = [
            self._rows(r[k : k + CHUNK], None if tt is None else tt[k : k + CHUNK]) for k in range(0, r.size, CHUNK)
        ]
        if not parts:
            return sparse.csr_array((0, self.grid.n))
        return sparse.vstack(parts, format="csr")

    def values(
        self,
        samples: np.ndarray,
        r: np.ndarray,
        t: np.ndarray | None = None,
        *,
        logs: bool | np.ndarray = False,
    ) -> np.ndarray:
        """The interpolant of the samples at r; with logs, a stencil whose samples share one sign and are not 0
        interpolates log |v|, so that a tail that falls by orders keeps its relative digits (spec 6.2). Logs as n - 1
        booleans take log |v| only on the intervals between nodes where they are True."""
        r = np.asarray(r, float)
        shape = r.shape
        r = r.ravel()
        tt = None if t is None else np.asarray(t, float).ravel()
        out = np.zeros(r.size, dtype=np.result_type(samples, float))
        where = self._classify(r)
        fitted = np.isin(where, (ZONE_FIT, ZONE_LEFT, GAP_FIT))
        if fitted.any():
            out[fitted] = self.rows(r[fitted], None if tt is None else tt[fitted]) @ samples
        local = np.flatnonzero(where == STENCIL)
        for k in range(0, local.size, CHUNK):
            idx = local[k : k + CHUNK]
            ti = self._t(r[idx], None if tt is None else tt[idx])
            start, w = self._stencil(ti)
            v = samples[start[:, None] + np.arange(self.degree + 1)]
            plain = (w * v).sum(axis=1)
            if np.any(logs) and not np.iscomplexobj(samples):
                one = np.all(v > 0, axis=1) | np.all(v < 0, axis=1)
                if isinstance(logs, np.ndarray):
                    grid = self.grid
                    one &= logs[np.clip(np.floor((ti - grid.t0) / grid.h).astype(np.int64), 0, grid.n - 2)]
                with np.errstate(divide="ignore"):
                    logged = np.sign(v[:, 0]) * np.exp((w * np.log(np.abs(np.where(one[:, None], v, 1.0)))).sum(axis=1))
                plain = np.where(one, logged, plain)
            out[idx] = plain
        return out.reshape(shape)

    def _classify(self, r: np.ndarray) -> np.ndarray:
        grid = self.grid
        below = r < self.low
        if below.any():
            raise ValueError(
                f"the interpolant takes points from r = {self.low:.6g} on, but r = {r[below].min():.6g} lies below",
            )
        where = np.full(r.size, STENCIL)
        where[r > grid.r[-1]] = PAST
        if self._gap is not None:
            where[r < grid.r[0]] = GAP_FIT
        if self._zone is not None:
            u0 = (self._tz - grid.t0) / grid.h
            with np.errstate(invalid="ignore"):
                u = (np.real(grid.map.inverse(np.where(where == STENCIL, r, grid.r[0]))) - grid.t0) / grid.h
            where[(where == STENCIL) & (np.abs(u - u0) <= self.degree + ZONE)] = ZONE_FIT
            if self._left is not None:
                where[(where == ZONE_FIT) & (u < u0)] = ZONE_LEFT
        return where

    def _rows(self, r: np.ndarray, t: np.ndarray | None) -> sparse.csr_array:
        n, p = self.grid.n, self.degree
        where = self._classify(r)
        rows, cols, vals = [], [], []
        local = np.flatnonzero(where == STENCIL)
        if local.size:
            start, w = self._stencil(self._t(r[local], None if t is None else t[local]))
            rows.append(np.repeat(local, p + 1))
            cols.append((start[:, None] + np.arange(p + 1)).ravel())
            vals.append(w.ravel())
        for kind, fit in ((ZONE_FIT, self._zone), (ZONE_LEFT, self._left), (GAP_FIT, self._gap)):
            idx = np.flatnonzero(where == kind)
            if not idx.size or fit is None:
                continue
            x = r[idx] if kind == GAP_FIT else self._t(r[idx], None if t is None else t[idx])
            rows.append(np.repeat(idx, fit.nodes.size))
            cols.append(np.tile(fit.nodes, idx.size))
            vals.append(fit.at(self, x, r[idx]).ravel())
        if not rows:
            return sparse.csr_array((r.size, n))
        return sparse.csr_array(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(r.size, n),
        )

    def _t(self, r: np.ndarray, t: np.ndarray | None) -> np.ndarray:
        if t is not None:
            return t
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.real(self.grid.map.inverse(r))

    def _stencil(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The first node of each point's stencil and the barycentric weights on its p + 1 nodes."""
        grid, p = self.grid, self.degree
        u = (t - grid.t0) / grid.h
        start = np.clip(np.floor(u).astype(np.int64) - p // 2, 0, grid.n - p - 1)
        d = (u - start)[:, None] - np.arange(p + 1)
        on = d == 0
        with np.errstate(divide="ignore", invalid="ignore"):
            w = self.weights / d
        w = np.where(on.any(axis=1)[:, None], on.astype(float), w)
        return start, w / w.sum(axis=1, keepdims=True)

    def _unknowns(self, degree: int, family_degree: int) -> int:
        return degree + 1 + len(self.families) * (family_degree + 1)

    def _size(self, unknowns: int, what: str) -> int:
        m = max(FIT, unknowns + 2)
        if m > MAX_FIT:
            raise ValueError(f"the fit {what} needs {m} nodes, past MAX_FIT = {MAX_FIT}: declare fewer families")
        if m > self.grid.n:
            raise ValueError(f"the fit {what} needs {m} nodes, but the grid has n = {self.grid.n}")
        return m

    def _zero(self) -> float:
        """t at r = 0 on grids through it, and with families where a real t lies less than p + ZONE steps below the
        first node; else NaN."""
        grid, r = self.grid, self.grid.r
        if r[0] <= 0 <= r[-1]:
            return float(np.real(grid.map.inverse(np.array(0.0))))
        if r[0] < 0 or not self.families:
            return math.nan
        with np.errstate(all="ignore"):
            t = complex(grid.map.inverse(np.array(0.0)))
        u0 = (t.real - grid.t0) / grid.h
        return t.real if t.imag == 0 and -(self.degree + ZONE) <= u0 < 0 else math.nan

    def _zone_fit(self, side: int) -> Fit:
        """The least-squares fit near r = 0 on the nodes from r = 0 on (side 1) or up to it (side -1): a polynomial of
        degree p in t plus each family times a cubic in t."""
        grid, p = self.grid, self.degree
        m = self._size(self._unknowns(p, FAMILY_DEGREE), "near r = 0")
        u0 = (self._tz - grid.t0) / grid.h
        first = math.ceil(u0 - 1e-9) if side > 0 else math.floor(u0 + 1e-9) - m + 1
        first = int(np.clip(first, 0, grid.n - m))
        nodes = np.arange(first, first + m)
        scale = (float(grid.t[nodes[0]]), float(grid.t[nodes[-1]]))
        return self._fit(nodes, grid.t[nodes], scale, p, FAMILY_DEGREE)

    def _gap_fits(self) -> tuple[Fit, ...]:
        """Least-squares fits in r below the first node on m nodes by strides 1, 2, 4 .. up to the widest (ratio RHO):
        q + 1 terms in r or r^2, q <= p the largest within GROWTH at r = 0, plus each family times degree min(3, q).
        Fits other than the widest need q >= LOWER, for the fit LOWER degrees lower that shows their error."""
        grid, p = self.grid, self.degree
        m = self._size(self._unknowns(p, FAMILY_DEGREE), "below the first node")
        r = grid.r
        with np.errstate(divide="ignore"):
            x = 1 + 2 * r[0] / (r - r[0]) if self.parity is None else 1 + 2 * r[0] ** 2 / (r**2 - r[0] ** 2)
        rho = x + np.sqrt(x * x - 1)
        reach = rho[m - 1 :] <= RHO
        end = m - 1 + int(np.argmax(reach)) if reach.any() else grid.n - 1
        widest = max(1, end // (m - 1))
        strides = [2**k for k in range(widest.bit_length()) if 2 ** (k + 1) <= widest]
        fits = []
        for stride in (*strides, widest):
            nodes = np.arange(m) * stride
            last = float(rho[nodes[-1]])
            q = min(p, int(math.log(GROWTH) / math.log(last))) if last > 1 else p
            if q < LOWER and stride != widest:
                continue
            nr = r[nodes]
            scale = (float(nr[0]), float(nr[-1])) if self.parity is None else (-float(nr[-1]), float(nr[-1]))
            fits.append(self._fit(nodes, nr, scale, q, min(FAMILY_DEGREE, q), parity=self.parity))
        return tuple(fits)

    def _fit(  # noqa: PLR0913
        self,
        nodes: np.ndarray,
        x: np.ndarray,
        scale: tuple[float, float],
        degree: int,
        family_degree: int,
        *,
        parity: int | None = None,
    ) -> Fit:
        """The QR factors of the fit's basis in x on the nodes; a family that is not finite at a node leaves it out."""
        basis = self._basis(x, self.grid.r[nodes], scale, degree, family_degree, parity=parity)
        keep = np.all(np.isfinite(basis), axis=1)
        cols = np.ones(basis.shape[1], dtype=bool)
        while True:
            q, upper = np.linalg.qr(basis[keep][:, cols])
            small = np.abs(np.diag(upper)) <= TINY * np.linalg.norm(basis[keep][:, cols], axis=0)
            if not small.any():
                break
            cols[np.flatnonzero(cols)[small]] = False
        qt = np.zeros((int(cols.sum()), x.size))
        qt[:, keep] = q.T
        return Fit(nodes, scale, degree, family_degree, parity, cols, upper, qt)

    def _basis(  # noqa: PLR0913
        self,
        x: np.ndarray,
        r: np.ndarray,
        scale: tuple[float, float],
        degree: int,
        family_degree: int,
        *,
        parity: int | None = None,
    ) -> np.ndarray:
        """Chebyshev polynomials in x mapped from scale onto [-1, 1], the even or odd ones under parity, and each family
        at r times the first family_degree + 1 of them: under parity those whose product with the family has it."""
        z = (2 * np.asarray(x, float) - scale[0] - scale[1]) / (scale[1] - scale[0])
        r = np.asarray(r, float)
        if parity is None:
            poly = chebyshev.chebvander(z, degree)
            return np.hstack([poly, *(f.of(r)[:, None] * poly[:, : family_degree + 1] for f in self.families)])
        full = chebyshev.chebvander(z, 2 * degree + 1)
        even, odd = full[:, 0::2], full[:, 1::2]
        families = (
            f.of(r)[:, None] * ((even if parity * (-1 if f.odd else 1) > 0 else odd)[:, : family_degree + 1])
            for f in self.families
        )
        return np.hstack([even if parity > 0 else odd, *families])


def geometric_tail(d1: float | np.ndarray, d2: float | np.ndarray) -> float | np.ndarray:
    """r / (1 - r) at r = d1 / d2, r at most 1/2: times d1, the difference of a fit to the one two degrees lower, the
    error of the fit, with d2 the difference of that one to the one two lower still, as a geometric tail (spec 6.7)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.minimum(np.where(np.asarray(d2) > 0, np.divide(d1, d2), 0.5), 0.5)
    return r / (1 - r)


STENCIL, ZONE_FIT, GAP_FIT, PAST, ZONE_LEFT = 0, 1, 2, 3, 4
TINY = (
    1e-13  # a column of a fit whose part outside the earlier columns lies below this, relative to its norm, drops out
)


class Fit(NamedTuple):
    """A least-squares fit as basis = Q R on its nodes: rows at points are basis(points) R^-1 Q^T, by a triangular
    solve, since R^-1 Q^T alone holds weights near the inverse of the smallest singular value that cancel."""

    nodes: np.ndarray
    scale: tuple[float, float]
    degree: int
    family_degree: int
    parity: int | None
    cols: np.ndarray
    upper: np.ndarray
    qt: np.ndarray

    def at(self, owner: Interpolant, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        """The rows of the fit at the points x (r), over its nodes."""
        basis = owner._basis(x, r, self.scale, self.degree, self.family_degree, parity=self.parity)  # noqa: SLF001
        basis = basis[:, self.cols]
        return linalg.solve_triangular(self.upper, basis.T, trans="T").T @ self.qt


def interpolate(  # noqa: PLR0913
    values: ArrayLike,
    grid: Grid,
    r: ArrayLike,
    form: Form | None = None,
    *,
    order: int = 6,
    eps: float = EPS,
) -> np.ndarray:
    """The samples on grid, (n,) or (n, m) as execute takes them under data=form, at r: the interpolant of spec 6.2.

    Its degree is order + 3. Past the last node it is 0 where the last 16 samples lie below eps times the largest.
    Below a first node past r = 0 each column takes the fit whose error estimate is least, and warns past eps."""
    if not isinstance(grid, Grid):
        raise TypeError(f"grid must be a grid from openconv.grids, got {grid!r}")
    if form is not None and not isinstance(form, Form):
        raise TypeError(f"form must be a Form or None, got {form!r}")
    order, eps = count("order", order, 0, MAX_DEGREE), positive("eps", eps)
    v = np.asarray(values)
    if v.dtype.kind not in "biufc":
        raise TypeError(f"values must be a numeric array, got dtype {v.dtype}")
    v = v.astype(complex if v.dtype.kind == "c" else float)
    if v.ndim not in (1, 2) or v.shape[0] != grid.n:
        raise ValueError(f"values must have shape (n,) or (n, m) with n = {grid.n}, got shape {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError("values must be finite")
    points = np.asarray(r, float)
    if not np.all(np.isfinite(points)):
        raise ValueError("r must be finite")
    if order + 3 > MAX_DEGREE:
        raise ValueError(f"order {order} takes degree {order + 3}, past MAX_DEGREE = {MAX_DEGREE}")
    interpolant = Interpolant(grid, order + 3, form)
    past = points > grid.r[-1]
    if past.any():
        tail, largest = np.abs(v[-TAIL:]).max(), np.abs(v).max()
        if tail > eps * largest:
            raise ValueError(
                f"interpolate needs the samples at r = {points[past].max():.6g}, past the last node at"
                f" r = {grid.r[-1]:.6g}, where the last {TAIL} samples are not below eps times the largest",
            )
    columns = v.reshape(grid.n, -1)
    out = interpolant.rows(points) @ columns
    _below_first(interpolant, columns, points.ravel(), out, eps)
    return out.reshape(points.shape + v.shape[1:])


def _below_first(
    interpolant: Interpolant,
    columns: np.ndarray,
    points: np.ndarray,
    out: np.ndarray,
    eps: float,
) -> None:
    """oc.interpolate into out at the points below the first node: per column the fit whose error estimate is least,
    with a warning where that estimate passes eps times the column's largest sample."""
    gap = np.flatnonzero(points < interpolant.grid.r[0])
    if not gap.size or not interpolant.fits:
        return
    x = points[gap]
    chosen, error, floor = interpolant.choose(columns)
    for k in np.unique(chosen):
        fit, which = interpolant.fits[k], np.flatnonzero(chosen == k)
        out[np.ix_(gap, which)] = fit.at(interpolant, x, x) @ columns[np.ix_(fit.nodes, which)]
    largest = np.abs(columns).max(axis=0)
    bad = np.flatnonzero(error > eps * largest + floor)
    if bad.size:
        k = int(bad[np.argmax(error[bad] / np.maximum(largest[bad], np.finfo(float).tiny))])
        warnings.warn(
            f"interpolate does not fix the samples below the first node of the grid, at r < {interpolant.grid.r[0]:.6g},"
            f" in {bad.size} of {columns.shape[1]} columns: the fits two and four degrees lower put the error at"
            f" {error[k] / largest[k]:.2g} times the largest sample of column {k}, more than eps. Causes: samples that"
            " vary too much near r = 0 or near the first nodes for the grid's start, or a family at r = 0 that the form"
            " does not declare",
            UserWarning,
            stacklevel=3,
        )
