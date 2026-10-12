"""Sampled kernels (spec Section 6.4): the kernel from its samples at the offsets of the plan, bound to its grid."""

import itertools
import math
from dataclasses import dataclass

import numpy as np

from openconv.forms import Form
from openconv.grids import MAX_NODES, Grid, Log, Uniform
from openconv.kernels.terms import Kernel, Power, Term

PARITIES = {"even": 1, "odd": -1}
SNAP = 1e-12  # in steps, as in trapezoid: an offset this near a sample takes the sample
MAX_VALUES = 3 * MAX_NODES  # the full line under parity takes up to 3n - 1 samples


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

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        y, r = np.asarray(y, float), np.asarray(r, float)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            z = y - r if self.power is None else np.log(r / y)
            out = self.sign * self.at((z - self.start) / self.h)
            return out if self.power is None else y**self.power * out

    def at(self, s: np.ndarray) -> np.ndarray:
        """The values at s steps from the first sample: the sample itself on the lattice, and NaN elsewhere, which
        leaves the pair to the near field of the FMM (spec 6.4)."""
        s = np.asarray(s, float)
        n = len(self.samples)
        with np.errstate(invalid="ignore"):
            inside = (s >= -self.tol) & (s <= n - 1 + self.tol)
        c = np.clip(np.rint(np.where(inside, s, 0.0)), 0, n - 1).astype(int)
        return np.where(inside & (np.abs(s - c) <= self.tol), self.samples[c], np.nan)


@dataclass(frozen=True, init=False)
class Sampled(Kernel):
    """A difference kernel on a Uniform grid, or a homogeneous one on a Log grid, from its samples at the offsets of
    the plan (spec 6.4); the plan binds them to its grid, and form declares the kernel's own singular structure."""

    values: np.ndarray
    parity: str | None
    form: Form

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
    ) -> None:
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
        if form.extra:
            raise NotImplementedError("the form of a Sampled kernel takes no extra families yet")

    def bind(self, grid: Grid, theta: float, first: int = 0, *, folded: bool = False) -> Bound:
        """The kernel on the plan's grid, whose outputs lie theta steps past the nodes from node first on: its samples
        must hold every offset between them (spec 6.4). Folded by parity, it would take K(y, -r) too."""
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
            scale = max(abs(grid.r[0]), abs(grid.r[-1])) / h
            start, sign = (lo + theta) * h, -1.0 if sum(p.odd for p in self.form.factors) % 2 else 1.0
            return _bound(self, Lattice(samples, start, h, SNAP * max(1.0, scale), sign, None))
        start = (-(n - 1) - theta) * h  # log(r / y) = (j - i - theta) h
        alpha = sum(p.alpha for p in self.form.factors)
        return _bound(self, Lattice(samples, start, h, SNAP * max(1.0, n), 1.0, self.homogeneous - alpha))

    def _check(self, got: int, need: int, what: str) -> None:
        if got != need:
            raise ValueError(f"the Sampled kernel has {got} values, but the plan needs {what} (spec 6.4)")


@dataclass(frozen=True, init=False)
class Bound(Kernel):
    """A Sampled kernel on the lattice of a plan: terms whose coefficient is the lattice (spec 6.4)."""

    lattice: Lattice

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
            terms.append(Term(_LogPart(lattice, rest), *parts))
    bound = Bound(*terms, support=kernel.support, difference=kernel.difference, homogeneous=kernel.homogeneous)
    object.__setattr__(bound, "lattice", lattice)
    return bound


@dataclass(frozen=True)
class _LogPart:
    """The lattice times prod c (-log y)^k: a binomial term of the logs of the factors in rho = r / y."""

    lattice: Lattice
    parts: tuple[tuple[int, int], ...]

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        out = self.lattice(y, r)
        for c, k in self.parts:
            out = out * (c * (-np.log(np.asarray(y, float))) ** k)
        return out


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
            "values must be finite: they are kappa / S, which the form's factors S keep finite (spec 6.4), got"
            f" {np.count_nonzero(~np.isfinite(out))} that are not",
        )
    out.flags.writeable = False
    return out
