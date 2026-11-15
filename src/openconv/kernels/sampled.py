"""Sampled kernels (spec Section 6.4): the kernel from its samples at the offsets of the plan, bound to its grid."""

import itertools
import math
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import legendre

from openconv._core.lattice import polynomial
from openconv.forms import Form
from openconv.grids import MAX_NODES, Grid, Log, Uniform
from openconv.kernels.terms import Kernel, Power, Term

PARITIES = {"even": 1, "odd": -1}
SNAP = 1e-12  # in steps, as in trapezoid: an offset this near a sample takes the sample
MAX_VALUES = 3 * MAX_NODES  # the full line under parity takes up to 3n - 1 samples
DEGREE = 16  # the FMM's equidistant polynomials between samples, checked against degree DEGREE - 2 (spec 6.4)
CHUNK = 2**16  # points per step of the interpolation, which bounds its memory
MACHINE = float(np.finfo(float).eps)
MAX_FAMILIES = 8  # extra families of the form, as for data forms: each adds rows to the absorbers at r = y
FIT = 16  # samples on each side of x = 0 that fit the coefficients of the families of a difference kernel
SPLIT = 4  # pairs of Legendre polynomials per coefficient; the fit with one pair more shows where it holds (spec 6.4)
AGREE = 1e-2  # the two fits of a coefficient agree to this, relative to it, within the reach of the split


def own(y: np.ndarray) -> np.ndarray:
    """The kernel's point r = y: one function, so that the factors of a form at it compare equal."""
    return y


@dataclass(frozen=True)
class Lattice:
    """The samples at z = start + m h for m = 0, 1, ...: z = y - r for a difference kernel, log(r / y) for a
    homogeneous one, which takes y^power too. NaN off the samples (spec 6.4)."""

    samples: np.ndarray
    start: float
    h: float
    tol: float  # in steps: the rounding of z, from the size of the points
    sign: float  # -1 per odd factor of a difference kernel: x = y - r, but the factors take r - y
    power: float | None  # None for a difference kernel
    scale: np.ndarray  # per sample: 1 or -1 where the polynomial around it takes log |values| of that sign, else 0
    held: np.ndarray  # per sample: whether the polynomial around it holds the values to eps up to half a step away
    logs: np.ndarray  # log |samples|, which the polynomial around a sample of scale 1 or -1 takes

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        y, r = np.asarray(y, float), np.asarray(r, float)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            z = y - r if self.power is None else np.log(r / y)
            out = self.sign * self.at((z - self.start) / self.h)
            return out if self.power is None else y**self.power * out

    def at(self, s: np.ndarray) -> np.ndarray:
        """The values at s steps from the first sample: the sample itself on the lattice, the polynomial between samples
        where it holds them, and NaN elsewhere, which leaves the pair to the near field of the FMM (spec 6.4)."""
        s = np.asarray(s, float)
        out = np.full(s.shape, np.nan)
        flat, got = s.reshape(-1), out.reshape(-1)
        for lo in range(0, flat.size, CHUNK):
            got[lo : lo + CHUNK] = self._at(flat[lo : lo + CHUNK])
        return out

    def _at(self, s: np.ndarray) -> np.ndarray:
        n = len(self.samples)
        with np.errstate(invalid="ignore"):
            inside = (s >= -self.tol) & (s <= n - 1 + self.tol)
        c = np.clip(np.rint(np.where(inside, s, 0.0)), 0, n - 1).astype(int)
        on = inside & (np.abs(s - c) <= self.tol)
        out = np.where(on, self.samples[c], np.nan)
        between = np.flatnonzero(inside & ~on & self.held[c])
        if len(between):
            k = self.scale[c[between]]
            p, _, _ = polynomial(self.samples, self.logs, self.scale, s[between], c[between], WEIGHTS[DEGREE])
            out[between] = np.where(k != 0, k * np.exp(p), p)
        return out


@dataclass(frozen=True, init=False)
class Sampled(Kernel):
    """A difference kernel on a Uniform grid, or a homogeneous one on a Log grid, from its samples at the offsets of
    the plan (spec 6.4); the plan binds them to its grid, and form declares the kernel's own singular structure. With
    a grid of its own, a difference kernel from its samples at x = grid.r, for any data grid (spec M8, Section 6.1)."""

    values: np.ndarray
    parity: str | None
    form: Form
    grid: Grid | None

    __eq__ = object.__eq__  # values are an array: two kernels are equal only as one object
    __hash__ = object.__hash__

    def __init__(  # noqa: PLR0913
        self,
        values: np.ndarray,
        *,
        difference: bool | None = None,
        homogeneous: float | None = None,
        parity: str | None = None,
        support: str = "all",
        form: Form | None = None,
        grid: Grid | None = None,
    ) -> None:
        if grid is not None and not isinstance(grid, Grid):
            raise TypeError(f"grid must be a grid from openconv.grids or None, got {grid!r}")
        if difference is None:
            difference = homogeneous is None
        form = Form() if form is None else form
        if not isinstance(form, Form):
            raise TypeError(f"form must be a Form or None, got {form!r}")
        super().__init__(Term(0.0, *_factors(form)), support=support, difference=difference, homogeneous=homogeneous)
        if self.difference == (self.homogeneous is not None):
            raise ValueError("a Sampled kernel needs difference=True or homogeneous=q, and not both (spec 6.4)")
        if parity is not None and (not isinstance(parity, str) or parity not in PARITIES):
            raise ValueError(f"parity must be None, 'even' or 'odd', got {parity!r}")
        if parity is not None and not self.difference:
            raise ValueError(
                "parity='even' or 'odd' is that of a difference kernel's kappa, but the kernel is homogeneous",
            )
        object.__setattr__(self, "values", _values(values))
        object.__setattr__(self, "parity", parity)
        object.__setattr__(self, "form", form)
        point = 0.0 if self.difference else 1.0
        for p in (*form.factors, *form.extra):
            if p.at != point:  # also a point that moves with y
                raise ValueError(
                    f"the form of a Sampled kernel is in its own variable, with its point at {point:g}"
                    f" ({'x = y - r' if self.difference else 'rho = r / y'}), but a factor or family lies at {p.at}",
                )
        _families(form.extra, "x" if self.difference else "rho", point)
        object.__setattr__(self, "grid", grid)
        if grid is not None:
            _own_grid(self, grid)

    def bind(  # noqa: PLR0913
        self,
        grid: Grid,
        theta: float,
        first: int = 0,
        *,
        order: int,
        eps: float,
        folded: bool = False,
        split: bool = True,
    ) -> Bound:
        """The kernel on the plan's grid, whose outputs lie theta steps past the nodes from node first on: its samples
        must hold every offset between them (spec 6.4). Folded by parity, it would take K(y, -r) too. Without split,
        as next to data factors, its extra families keep the absorbers."""
        if self.grid is not None:
            raise TypeError(
                "a Sampled kernel with a grid of its own binds to no plan grid: the plan takes it by the product route",
            )
        if self.difference and not isinstance(grid, Uniform):
            raise ValueError(
                f"a difference Sampled kernel needs a Uniform grid, got {type(grid).__name__}: the samples hold the"
                " kernel at the offsets y - r of a uniform lattice (spec 6.4)",
            )
        if not self.difference and not isinstance(grid, Log):
            raise ValueError(
                f"a homogeneous Sampled kernel needs a Log grid, got {type(grid).__name__}: the samples hold the"
                " kernel at the ratios r / y of a log lattice (spec 6.4)",
            )
        if folded:
            raise ValueError(
                "parity folds K(y, -r) into the kernel, but a homogeneous Sampled kernel holds K(1, rho) at rho > 0"
                " only (spec 7)",
            )
        n, lo = grid.n, first - (grid.n - 1)  # the offsets i - j in steps run from lo to n - 1
        m = n - 1 - lo + 1
        if self.parity is None:
            samples = self.values
            line = ", on the full line that parity takes" if first else ""
            self._check(len(samples), m, f"{m}, for the offsets from {lo} to {n - 1} steps{line}")
        else:
            if theta not in (0.0, 0.5):
                raise ValueError(
                    f"parity='{self.parity}' takes the samples at negative offsets from those at positive ones, which"
                    f" needs output_shift 0 or 0.5, got {theta!r}",
                )
            self._check(len(self.values), n, f"{n}, for the offsets from 0 to {n - 1} steps")
            d = np.arange(lo, 0)  # kappa((d + theta) h) = parity kappa((-d - theta) h), and S flips per odd factor
            odd = sum(p.odd for p in self.form.factors) % 2
            mirrored = self.values[-d - (1 if theta else 0)] * PARITIES[self.parity] * (-1) ** odd
            samples = np.concatenate([mirrored, self.values])
        h = grid.h
        if self.homogeneous is None:  # a difference kernel
            tol = SNAP * max(1.0, max(abs(grid.r[0]), abs(grid.r[-1])) / h)
            start, sign = (lo + theta) * h, -1.0 if sum(p.odd for p in self.form.factors) % 2 else 1.0
            if split and self.form.extra and not self.form.factors and self.support == "all":
                bound = _split(self, samples, start, h, tol=tol, order=order, eps=eps)
                if bound is not None:
                    return bound
            samples = _unread(samples, -(lo + theta), tol, self.form.extra)
            return _bound(self, _lattice(samples, start, h, tol=tol, sign=sign, power=None, eps=eps))
        start, tol = (-(n - 1) - theta) * h, SNAP * max(1.0, n)  # log(r / y) = (j - i - theta) h
        alpha = sum(p.alpha for p in self.form.factors)
        samples = _unread(samples, n - 1 + theta, tol, self.form.extra)
        return _bound(self, _lattice(samples, start, h, tol=tol, sign=1.0, power=self.homogeneous - alpha, eps=eps))

    def _check(self, got: int, need: int, what: str) -> None:
        if got != need:
            raise ValueError(f"the Sampled kernel has {got} values, but the plan needs {what} (spec 6.4)")


@dataclass(frozen=True, init=False)
class Bound(Kernel):
    """A Sampled kernel on the lattice of a plan: terms whose coefficient is the lattice, or the split of a difference
    kernel with extra families into g + sum c_i F_i, whose value is the lattice (spec 6.4)."""

    lattice: Lattice
    families: tuple[Power, ...]  # the form's extra families at r = y, which the planner corrects as the data's
    reach: float | None  # in x, where the split's coefficients hold; None without a split

    __eq__ = object.__eq__  # the lattice holds arrays
    __hash__ = object.__hash__


def _bound(kernel: Sampled, lattice: Lattice) -> Bound:
    """The kernel as terms: the lattice times the form's factors at r = y; the logs of a homogeneous kernel's factors
    in rho = r / y split into terms, as log|rho - 1| = log|r - y| - log y."""
    factors = [Power(p.alpha, own, p.odd, p.logs) for p in kernel.form.factors]
    if kernel.difference:
        terms = [Term(lattice, *factors)]
    else:
        terms = []
        for logs in itertools.product(*(range(p.logs + 1) for p in factors)):
            parts = [Power(p.alpha, own, p.odd, k) for p, k in zip(factors, logs, strict=True)]
            rest = tuple((math.comb(p.logs, k), p.logs - k) for p, k in zip(factors, logs, strict=True))
            terms.append(Term(LogPart(lattice, rest), *parts))
    bound = Bound(*terms, support=kernel.support, difference=kernel.difference, homogeneous=kernel.homogeneous)
    object.__setattr__(bound, "lattice", lattice)
    object.__setattr__(bound, "families", tuple(Power(p.alpha, own, p.odd, p.logs) for p in kernel.form.extra))
    object.__setattr__(bound, "reach", None)
    return bound


def _split(  # noqa: PLR0913
    kernel: Sampled,
    samples: np.ndarray,
    start: float,
    h: float,
    *,
    tol: float,
    order: int,
    eps: float,
) -> Bound | None:
    """The kernel as g + sum c_i F_i, its family members F_i as factors at r = y and g, c_i fitted from the samples
    nearest x = 0 (spec 6.4). Its value is the samples, with g(0) where the families take x = 0. None where the samples
    are too few for the fit or for the reach that the order needs: the kernel keeps the absorbers."""
    steps = start / h + np.arange(len(samples))
    members = _members(kernel.form.extra)
    nearest = _nearest(steps, tol, members, order)
    if nearest is None:
        return None
    m, near = nearest
    x, width = steps[near] * h, m * h
    fits = [_fit(x, samples[near], members, polynomials, width) for polynomials in (SPLIT, SPLIT + 1)]
    reach, member = _reach(fits, np.abs(samples[near]).max(), [np.abs(f.of(x)).max() for f in members], m)
    if reach < order + 2:
        span = f"{max(reach, 0)} step{'' if reach == 1 else 's'}"
        raise ValueError(
            f"the samples of the Sampled kernel hold the coefficient of its family member {_name(members[member])}"
            f" only {span} from x = 0, where the fits with {2 * SPLIT} and {2 * SPLIT + 2} Legendre polynomials"
            f" agree, but order {order} needs {order + 2}: a lower order, a form without the family, or a finer grid"
            " where the samples are exact, since noise or float32 rounding in the samples shortens the reach, and more"
            " so on finer grids (spec 6.4)",
        )
    g0, coefficients = fits[0]
    at = steps * h
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        g = samples - sum(legendre.legval(at / width, c) * f.of(at) for c, f in zip(coefficients, members, strict=True))
    value = np.array(samples)
    g[np.abs(steps) <= tol] = value[np.abs(steps) <= tol] = g0
    lattice = _lattice(value, start, h, tol=tol, sign=1.0, power=None, eps=eps)
    smooth = _lattice(g, start, h, tol=tol, sign=1.0, power=None, eps=eps)
    terms = [Term(_Legendre(tuple(c), width), f) for c, f in zip(coefficients, members, strict=True)]
    bound = Bound(Term(smooth), *terms, value=lattice, support=kernel.support, difference=True)
    object.__setattr__(bound, "lattice", lattice)
    object.__setattr__(bound, "families", ())
    object.__setattr__(bound, "reach", reach * h)
    return bound


def _members(extra: tuple[Power, ...]) -> list[Power]:
    """The members |x|^alpha log^j|x|, j up to logs, of the families that are not polynomials: factors at r = y."""
    out = []
    for p in extra:
        polynomial = p.alpha >= 0 and float(p.alpha).is_integer() and int(p.alpha) % 2 == 0  # g holds x^alpha
        out += [Power(p.alpha, own, odd=False, logs=j) for j in range(1 if polynomial else 0, p.logs + 1)]
    return out


def _nearest(steps: np.ndarray, tol: float, members: list[Power], order: int) -> tuple[int, np.ndarray] | None:
    """The m samples nearest x = 0 on each side, which the fits take: the polynomial of g needs 2 at least, and the
    reach, at most m steps, needs order + 2. None where a side holds fewer."""
    above, below = np.flatnonzero(steps > tol), np.flatnonzero(steps < -tol)[::-1]
    m = min(FIT, len(above), len(below))
    if m < max(2 + (SPLIT + 1) * len(members), order + 2):
        return None
    return m, np.concatenate([below[:m][::-1], above[:m]])


def _fit(
    x: np.ndarray,
    values: np.ndarray,
    members: list[Power],
    polynomials: int,
    width: float,
) -> tuple[float, list[np.ndarray]]:
    """g(0) and the Legendre series in x / width of each member's coefficient, from the least squares fit of the values
    by a polynomial plus the members times polynomials, with each column scaled to 1."""
    t = x / width
    smooth = len(x) - 2 - 2 * polynomials * len(members)
    columns = [f.of(x)[:, None] * legendre.legvander(t, 2 * polynomials - 1) for f in members]
    a = np.hstack([legendre.legvander(t, smooth - 1), *columns])
    norm = np.abs(a).max(0)
    coefficients = np.linalg.lstsq(a / norm, values, rcond=None)[0] / norm
    return float(legendre.legval(0.0, coefficients[:smooth])), np.split(coefficients[smooth:], len(members))


def _reach(fits: list[tuple[float, list[np.ndarray]]], top: float, sizes: list[float], m: int) -> tuple[int, int]:
    """The steps from x = 0 within which the two fits of each coefficient agree to AGREE, relative to the largest
    |c_i| so far or to the samples over the member (top / size); and the member that holds the least."""
    steps, out = np.arange(m + 1), (m, 0)
    for i, size in enumerate(sizes):
        for side in (1, -1):
            first, second = (legendre.legval(side * steps / m, fit[1][i]) for fit in fits)
            with np.errstate(divide="ignore", invalid="ignore"):  # samples of 0 give 0 / 0, which agrees
                d = np.abs(first - second) / np.maximum(np.maximum.accumulate(np.abs(first)), top / size)
            bad = np.flatnonzero(d > AGREE)
            if len(bad) and bad[0] - 1 < out[0]:
                out = (int(bad[0]) - 1, i)
    return out


def _name(f: Power) -> str:
    logs = "" if not f.logs else " log|x|" if f.logs == 1 else f" log^{f.logs}|x|"
    return (f"|x|^{f.alpha:g}" + logs) if f.alpha else logs.strip()


@dataclass(frozen=True)
class _Legendre:
    """A family member's coefficient: a Legendre series in x / width at x = y - r."""

    coefficients: tuple[float, ...]
    width: float

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        return legendre.legval((np.asarray(y, float) - np.asarray(r, float)) / self.width, self.coefficients)


def _unread(samples: np.ndarray, at: float, tol: float, extra: tuple[Power, ...]) -> np.ndarray:
    """The samples with 0 at the kernel's point, at steps from the first sample, where a family is infinite or takes a
    log: no sum reads the sample there (spec 6.4), but the near field of the FMM adds it and takes it off again."""
    c = round(at)
    if not any(p.alpha <= 0 or p.logs for p in extra) or abs(at - c) > tol or not 0 <= c < len(samples):
        return samples
    out = np.array(samples)
    out[c] = 0.0
    return out


def _lattice(  # noqa: PLR0913
    samples: np.ndarray,
    start: float,
    h: float,
    *,
    tol: float,
    sign: float,
    power: float | None,
    eps: float,
) -> Lattice:
    """The lattice with the scale of the polynomial around each sample, log where its samples have one sign and it
    holds them there, and where it holds the values to eps."""
    samples, n = np.ascontiguousarray(samples, float), len(samples)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(np.abs(samples))
    scale = np.zeros(n, np.int8)
    if n > DEGREE:
        lo = np.clip(np.arange(n) - DEGREE // 2, 0, n - DEGREE - 1)
        for k, side in ((1, samples > 0), (-1, samples < 0)):
            count = np.concatenate([[0], np.cumsum(side)])
            scale[count[lo + DEGREE + 1] - count[lo] == DEGREE + 1] = k
    # near a zero of the samples the linear scale holds them better
    log = (scale != 0) & _held(samples, logs, scale, eps)
    scale = np.where(log, scale, 0).astype(np.int8)
    held = log | _held(samples, logs, np.zeros(n, np.int8), eps)
    return Lattice(samples, start, h, tol, sign, power, scale, held, logs)


def _held(samples: np.ndarray, logs: np.ndarray, scale: np.ndarray, eps: float) -> np.ndarray:
    """Whether the polynomial around each sample meets the one of degree DEGREE - 2 half a step to each side, to eps
    relative to the samples, or to eps in log scale, above the rounding of the samples times its Lebesgue constant."""
    n = len(samples)
    held = np.zeros(n, bool)
    if n <= DEGREE:
        return held
    for lo in range(0, n, CHUNK):
        c = np.arange(lo, min(n, lo + CHUNK))
        ok = np.ones(len(c), bool)
        for half in (-0.5, 0.5):
            inside = (c + half > 0) & (c + half < n - 1)
            s = np.where(inside, c + half, c + 0.25)  # a point off the samples where the side lies past them
            p, lebesgue, size = polynomial(samples, logs, scale, s, c, WEIGHTS[DEGREE])
            q, _, _ = polynomial(samples, logs, scale, s, c, WEIGHTS[DEGREE - 2])
            log = scale[c] != 0
            floor = 4 * MACHINE * lebesgue * np.where(log, 1 + size, size)
            with np.errstate(invalid="ignore"):
                ok &= ~inside | (np.abs(p - q) <= np.where(log, eps, eps * size) + floor)
        held[c] = ok
    return held


WEIGHTS = {d: np.array([(-1.0) ** k * math.comb(d, k) for k in range(d + 1)]) for d in (DEGREE, DEGREE - 2)}


@dataclass(frozen=True)
class LogPart:
    """The lattice times prod c (-log y)^k: a binomial term of the logs of the factors in rho = r / y."""

    lattice: Lattice
    parts: tuple[tuple[int, int], ...]

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        out = self.lattice(y, r)
        for c, k in self.parts:
            out = out * (c * (-np.log(np.asarray(y, float))) ** k)
        return out


def _families(extra: tuple[Power, ...], variable: str, point: float) -> None:
    """The checks of the data's extra families (spec 13), in the kernel's own variable."""
    if len(extra) > MAX_FAMILIES:
        raise ValueError(f"the form of a Sampled kernel takes at most {MAX_FAMILIES} extra families, got {len(extra)}")
    for p in extra:
        z = f"{variable} - {point:g}" if point else variable
        if p.odd:
            raise NotImplementedError(
                f"extra families have no odd version: |{z}|^g sign({z}) is ({z}) |{z}|^(g - 1), so"
                f" power({p.alpha - 1:g}, at={point:g}) declares it, with the samples times {z}",
            )
        if p.logs == 0 and p.alpha >= 0 and float(p.alpha).is_integer() and int(p.alpha) % 2 == 0:
            raise ValueError(
                f"the extra family with exponent {p.alpha:g} at {variable} = {point:g} is a polynomial in"
                f" {variable}, which the samples hold: leave it out",
            )


def _own_grid(kernel: Sampled, grid: Grid) -> None:
    """The checks of a kernel on a grid of its own (spec M8, Sections 5 and 6.2)."""
    if kernel.homogeneous is not None:
        raise NotImplementedError(
            "a homogeneous Sampled kernel keeps the Log route of spec 6.4: a grid of its own takes difference kernels"
            " only (spec M8, Section 5)",
        )
    if kernel.support != "all":
        raise NotImplementedError(
            f"a Sampled kernel on a grid of its own takes support='all' in M8a, got {kernel.support!r} (spec M8)",
        )
    if len(kernel.values) != grid.n:
        raise ValueError(f"the Sampled kernel has {len(kernel.values)} samples, but its grid has n = {grid.n} nodes")
    if kernel.parity is not None and grid.r[0] < 0:
        raise ValueError(
            f"a kernel with parity takes samples at x >= 0, but its grid starts at x = {grid.r[0]:.6g}: parity"
            f" '{kernel.parity}' gives kappa at x < 0",
        )


def _factors(form: Form) -> list[Power]:
    return [Power(p.alpha, own, p.odd, p.logs) for p in form.factors]


def _values(values: np.ndarray) -> np.ndarray:
    a = np.asarray(values)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"values must be a one-dimensional array of samples, got shape {a.shape}")
    if np.iscomplexobj(a) or not np.issubdtype(a.dtype, np.number) or a.dtype == bool:
        raise ValueError(f"values must hold real numbers, got dtype {a.dtype}")
    if a.size > MAX_VALUES:
        raise ValueError(f"a Sampled kernel takes at most {MAX_VALUES} values, got {a.size}")
    out = np.array(a, float)
    if not np.all(np.isfinite(out)):
        raise ValueError(
            "values must be finite: they are kappa / S, which the form's factors S keep finite, and where an extra"
            " family is infinite at the kernel's point, the plan reads no sample there, so any finite value stands in"
            f" (spec 6.4), got {np.count_nonzero(~np.isfinite(out))} that are not",
        )
    out.flags.writeable = False
    return out
