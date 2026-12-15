"""The plan (spec Sections 5.3, 12 and 13): Conv checks its inputs and builds T and C once, and execute applies them."""

import dataclasses
import numbers
import threading
import warnings
from typing import Any

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002

from openconv import core, diagnostics, memory, product
from openconv import parity as mirrors
from openconv._core import Fallback
from openconv.backends import Layout, check, choose, fmm
from openconv.backends.dense import NotFiniteError
from openconv.backends.fft import SAME, TOEPLITZ
from openconv.backends.h2 import H2
from openconv.backends.separable import NotProductError
from openconv.checks import as_float, count, kind, real
from openconv.diagnostics import Estimate
from openconv.forms import Form
from openconv.grids import Grid, Log, Uniform
from openconv.kernels.fitted import Fitted
from openconv.kernels.sampled import Bound, Sampled
from openconv.kernels.terms import Kernel
from openconv.trapezoid import EPS, Sites, exact_shift, toeplitz_power

MAX_ORDER = 19
MACHINE = float(np.finfo(float).eps)
MAX_EPS = 1e-2
BIG = float(np.finfo(float).max)
EVEN = ("fft", "exp")  # the backends that take Toeplitz sums alone
CORE = core.CoreDense | core.CoreFMM | core.CoreH2 | core.CoreSeparable  # T f + C f in one call
SAMPLES = (9, 11)  # the outputs and grid points on which the flags are checked (spec Section 13)


class Conv:
    """The plan of one transform on one grid: g = conv.execute(f) computes T f + C f (spec Section 5.3)."""

    def __init__(  # noqa: PLR0913
        self,
        kernel: Kernel,
        grid: Grid,
        *,
        order: int = 6,
        output_shift: float = 0.0,
        eps: float = EPS,
        parity: str | None = None,
        backend: str = "auto",
        data: Form | None = None,
        result: Form | None = None,
    ) -> None:
        if not isinstance(kernel, Kernel):
            raise TypeError(f"kernel must be a Kernel, got {kernel!r}")
        if not isinstance(grid, Grid):
            raise TypeError(f"grid must be a grid from openconv.grids, got {grid!r}")
        for name, form in (("data", data), ("result", result)):
            if form is not None and not isinstance(form, Form):
                raise TypeError(f"{name} must be a Form or None, got {form!r}")
        order, theta, eps = _order(order, grid.n), _shift(output_shift), _eps(eps)
        check(backend)
        _nodes(grid)
        options = {
            "kernel": kernel,
            "order": order,
            "eps": eps,
            "parity": parity,
            "backend": backend,
            "data": data,
            "result": result,
        }
        untested = diagnostics.support(kernel, grid, parity)
        for message in untested + diagnostics.resolution(kernel, grid):
            warnings.warn(message, stacklevel=2)  # before a plan that might raise
        try:
            messages = self._plan(grid, theta, options)
        except ValueError as err:
            for message in untested:  # the error may lie in a built-in coefficient, which the user cannot see
                err.add_note(message)
            raise
        for message in messages:
            warnings.warn(message, stacklevel=2)

    def _plan(self, grid: Grid, theta: float, options: dict[str, Any]) -> list[str]:
        """Builds T and C, and returns the warnings where the steps of the grid do not resolve a Fitted or Sampled
        kernel, or where mixed weights lose digits (spec 13)."""
        self._grid, self._theta, self._options = grid, theta, options
        self._coarse, self._lock, self._gap = None, threading.Lock(), None
        kernel, order, eps, data = options["kernel"], options["order"], options["eps"], options["data"]
        messages = []
        clock = diagnostics.Clock()
        self.output_grid = grid.shifted(theta)
        if _routed(kernel):
            return self._plan_product(grid, theta, options, clock)
        line = mirrors.resolve(kernel, grid, options["parity"], data)
        if line.mirror is not None:
            data = mirrors.full(data)
        if isinstance(kernel, Fitted):
            fit = _fit(kernel, line.grid, theta, order, eps, folded=line.sign is not None)
            messages += diagnostics.fitted(kernel, fit, line.grid)
            kernel = fit
            clock.lap("fit")
        if isinstance(kernel, Sampled):  # data factors keep the members of a split at every distance (spec 6.4)
            folded, split = line.sign is not None, data is None or not data.factors
            kernel = kernel.bind(line.grid, theta, line.first, order=order, eps=eps, folded=folded, split=split)
            options = {**options, "kernel": kernel}  # estimate_error's plans take the same samples
            self._options = options
        sources = _sample(grid.r, SAMPLES[1])
        if line.negative:  # the flags must hold wherever the plan evaluates the kernel
            sources = np.concatenate([-sources[::-1], sources])
        if not isinstance(kernel, Bound):  # a bound kernel is a function of y - r or of r / y by construction
            kernel.check_flags(_sample(self.output_grid.r, SAMPLES[0]), sources)
        images = None
        if line.sign is not None:  # the kernel folded onto the grid: each term and its mirror image (spec 7)
            images, kernel = len(kernel.terms), mirrors.folded(kernel, line.sign)
        sites = _sites(kernel, line, theta, options, data=data, images=images)
        try:
            self._build(sites, line, options["backend"], eps, clock)
        except Fallback as err:  # the core cannot build T: the Python planner takes the whole plan (design 6.8)
            sites = _sites(kernel, line, theta, options, data=data, images=images, why=str(err))
            self._build(sites, line, options["backend"], eps, clock)
        messages += sites.messages + (self._backend.messages if isinstance(self._backend, H2 | core.CoreH2) else [])
        # leaves are near up to two leaves away
        if isinstance(kernel, Bound) and isinstance(self._backend, fmm.FMM | core.CoreFMM):
            messages += diagnostics.sampled(kernel, 2 * (self._backend.tree.size or 1))
        clock.lap("T")
        self._n, self.y = grid.n, sites.y
        self._report = diagnostics.report(sites, clock.times)
        return messages

    def _plan_product(
        self,
        grid: Grid,
        theta: float,
        options: dict[str, Any],
        clock: diagnostics.Clock,
    ) -> list[str]:
        """T and C of a Sampled kernel on a grid of its own, by the product route (spec M8, Section 6.1)."""
        if options["backend"] in EVEN:
            raise ValueError(
                f"the product route has no Toeplitz sums, which backend {options['backend']!r} needs: take backend 'auto',"
                " 'dense', 'fmm', 'h2' or 'separable'",
            )
        found = product.plan(
            options["kernel"],
            grid,
            theta,
            order=options["order"],
            eps=options["eps"],
            parity=options["parity"],
            data=options["data"],
            result=options["result"],
            why=core.reason(options),
        )
        clock.lap("kernel and C")
        planner, backend = found.planner, None
        try:
            if found.kern is not None:
                try:
                    backend = core.choose(options["backend"], found.kern, found.points, options["eps"])
                except Fallback as err:  # T in Python, which raises its own error at a kept term that is not finite
                    planner = f"product route in Python ({err})"
            self._backend = backend if backend is not None else choose(options["backend"], found.points, options["eps"])
        except NotProductError as err:
            raise _not_product(err, found.y, grid.r) from err
        clock.lap("T")
        self._n, self.y = grid.n, found.y
        self._corrections, self._mirror, self._gap = found.corrections, None, found.gap
        self._void = self._zeros = np.array([], dtype=int)
        self._report = diagnostics.Report({}, {}, clock.times, (), planner, found.lines)
        return found.messages + (self._backend.messages if isinstance(self._backend, H2 | core.CoreH2) else [])

    def _build(self, sites: Sites, line: mirrors.Parity, backend: str, eps: float, clock: diagnostics.Clock) -> None:
        """C, and T on the backend of that name: in the core for core sites, which raise Fallback where it cannot."""
        clock.lap("sites")
        rule = sites.rule()
        self._mirror = line.mirror
        void = np.array(rule.void, dtype=int)  # the void nodes of extra families; under parity, the samples they take
        self._void = void if line.mirror is None else np.unique(line.mirror[void].indices)
        zeros = np.array(rule.zeros, dtype=int)  # nodes on log families that mix no rows: the plan reads them
        self._zeros = zeros if line.mirror is None else np.unique(line.mirror[zeros].indices)
        self._corrections = rule.corrections if line.mirror is None else (rule.corrections @ line.mirror).tocsr()
        clock.lap("weights and C")
        try:
            if isinstance(sites, core.CoreSites):
                self._backend = core.backend(backend, sites, rule.points, eps)
            else:
                self._backend = choose(backend, rule.points, eps)
        except NotProductError as err:
            raise _not_product(err, sites.y, sites.grid.r) from err
        except NotFiniteError as err:
            raise sites.not_finite(err.target, err.source) from err

    def __getstate__(self) -> dict[str, Any]:
        """The plan without its lock, which copy.deepcopy cannot copy: __setstate__ gives the copy a lock of its own."""
        return {key: value for key, value in vars(self).items() if key != "_lock"}

    def __setstate__(self, state: dict[str, Any]) -> None:
        vars(self).update(state, _lock=threading.Lock())

    def execute(self, f: ArrayLike) -> np.ndarray:
        """T f + C f for samples f of shape (n,) or (n, m), real or complex; parity takes f onto the full line first."""
        f = _samples(f)
        if f.ndim not in (1, 2) or f.shape[0] != self._n:
            raise ValueError(f"f must have shape (n,) or (n, m) with n = {self._n}, got shape {f.shape}")
        bad = [j for j in self._zeros if not np.all(np.isfinite(f[j]))]
        if bad:
            row = np.ravel(f[bad[0]])
            value = row[~np.isfinite(row)][0]
            raise ValueError(
                f"the sample at r = {self._grid.r[bad[0]]:.6g} is {value}: it lies on an extra family"
                f" of the data that is 0 there and mixes no rows at order {self._options['order']}, so the plan reads"
                " the smooth part there, which numpy's 0 log 0 = nan is not",
            )
        f[self._void] = 0  # a copy of the caller's samples: the plan reads none on the void nodes of extra families
        bad = np.argwhere(~np.isfinite(f))
        if len(bad):
            j, *column = bad[0]
            where = f" in column {column[0]}" if column else ""
            hint = "; f holds f / S, so give the limit of f / S where S is 0 or infinite"
            raise ValueError(
                f"the sample at r = {self._grid.r[j]:.6g}{where} is {f[tuple(bad[0])]}: the plan reads it, so it must"
                f" be finite{hint if self._options['data'] is not None else ''}",
            )
        if self._mirror is None and isinstance(self._backend, CORE):
            return self._backend.execute(f, self._corrections)
        return self._backend.apply(f if self._mirror is None else self._mirror @ f) + self._corrections @ f

    def summary(self) -> str:
        """A text report of the plan: the backend, the memory of T and C, the sites in each weight class with where
        their moments came from, the plan timings, and the memory of the plans of estimate_error (spec Section 13)."""
        o = self._options
        head = (
            f"{diagnostics.name(o['kernel'])} on {self._grid!r}: order {o['order']}, output_shift {self._theta:g},"
            f" eps {o['eps']:.3g}, parity {o['parity']}, backend {o['backend']!r}"
        )
        for name in ("data", "result"):
            if o[name] is not None:
                head += f", {name} {o[name]!r}"
        text = diagnostics.summary(head, self._backend, self._corrections, self._mirror, self._report)
        if self._coarse is None:
            return text
        (fine, half, quarter), _ = self._coarse
        parts = [(p._backend, p._corrections, p._mirror) for p in (fine, half, quarter) if p is not None]  # noqa: SLF001
        nodes = "every second and every fourth node"
        if fine is not None:
            nodes = f"the first {fine.output_grid.n} nodes and on every second and every fourth of them"
        return f"{text}\nestimate_error: plans on {nodes}, {memory.size(memory.held(parts))}"

    def estimate_error(self, f: ArrayLike) -> Estimate:
        """The error of every fourth output and its observed order, from the transform on every second and every
        fourth node with the output shifts theta/2 and theta/4, whose outputs coincide with these (spec Section 13); on
        the product route under parity at least the error of the data's fit below a first node past 0 (spec 6.7)."""
        f = _samples(f)
        if f.ndim not in (1, 2) or f.shape[0] != self._n:
            raise ValueError(f"f must have shape (n,) or (n, m) with n = {self._n}, got shape {f.shape}")
        (fine, half, quarter), messages = self._estimators()
        m = self._n - (self._n - 1) % 4
        if m < self._n:
            warnings.warn(
                f"estimate_error uses the first {m} of the {self._n} nodes, since it needs n - 1 divisible by 4",
                stacklevel=2,
            )
        for message in messages:
            warnings.warn(
                f"estimate_error plans on every fourth node, where {message}",
                stacklevel=2,
            )
        g1, g2, g4 = fine.execute(f[:m])[::4], half.execute(f[:m:2])[::2], quarter.execute(f[:m:4])
        error, order = diagnostics.richardson(g1, g2, g4, self._options["order"], self._options["eps"])
        gap = fine._gap  # noqa: SLF001
        if gap is not None:  # the coarse plans fit the same gap alike, so their differences miss its error
            error = np.maximum(error, gap.error(f[:m], np.arange(0, m, 4)))
        return Estimate(fine.y[::4], error, order)

    def _estimators(self) -> tuple[tuple[Conv, Conv, Conv], list[str]]:
        """The plans on the leading n - 1 divisible by 4 nodes, on every second and on every fourth of them, and the
        warnings of the last."""
        with self._lock:
            if self._coarse is None:
                self._coarse = self._plan_coarse()
            (fine, half, quarter), messages = self._coarse
        return (self if fine is None else fine, half, quarter), messages

    def _plan_coarse(self) -> tuple[tuple[Conv | None, Conv, Conv], list[str]]:
        grid, k, theta = self._grid, self._options["order"], self._theta
        m = grid.n - (grid.n - 1) % 4
        if m < 4 * k + 5:
            raise ValueError(
                f"estimate_error needs n >= {4 * k + 5} nodes for order {k}, so that every fourth node leaves"
                f" {k + 2}, but the grid has n = {grid.n}",
            )
        routed = _routed(self._options["kernel"])  # the product route integrates from r = 0 on every grid
        if self._options["parity"] is not None and not routed and mirrors.start(grid) != 0:
            raise ValueError(
                "estimate_error under parity needs a grid that starts at r = 0, or a Log or DoubleExp grid: on every"
                " second node a grid that starts half a step from r = 0 starts a quarter step from it",
            )
        options = self._options
        if options["backend"] == "exp":  # whose fit can miss eps on a coarse grid alone
            options = {**options, "backend": "auto"}
        plans, messages = [], []
        for step, nodes in ((1, f"the first {m} nodes"), (2, "every second node"), (4, "every fourth node")):
            if step == 1 and m == grid.n:
                # the plan itself: kept here, it would hold itself in a cycle that only the garbage collector frees
                plans.append(None)
                continue
            plan = Conv.__new__(Conv)
            coarse = dataclasses.replace(grid, h=step * grid.h, n=(m - 1) // step + 1)
            where = f"estimate_error could not plan on {nodes} (h = {coarse.h:.3g})"
            try:
                messages = diagnostics.resolution(self._options["kernel"], coarse)
                messages += plan._plan(coarse, theta / step, options)  # noqa: SLF001
            except ValueError as err:  # the class itself: a subclass, such as the user's own, can take other arguments
                raise ValueError(f"{where}: {err}") from err
            except NotImplementedError as err:
                raise NotImplementedError(f"{where}: {err}") from err
            plans.append(plan)
        return (plans[0], plans[1], plans[2]), messages


def _routed(kernel: Kernel) -> bool:
    """Whether the plan takes the kernel by the product route: a Sampled kernel on a grid of its own."""
    return isinstance(kernel, Sampled) and kernel.grid is not None


def _fit(kernel: Fitted, grid: Grid, theta: float, order: int, eps: float, *, folded: bool) -> Kernel:  # noqa: PLR0913
    """The kernel with s fitted between the ends of the FMM's root box, which holds every pair that the plan takes.

    Folded by parity, the kernel also takes s(y + r), up to twice the far end.
    """
    if kernel.homogeneous is not None and not isinstance(grid, Log):
        raise ValueError(
            f"a homogeneous Fitted kernel needs a Log grid, got {type(grid).__name__}: s(log(r / y)) hides the point"
            " r = 0 from the corrections, and other grids can come near it. Declare the kernel with Kernel"
            " and Term instead",
        )
    if kernel.homogeneous is not None and folded:
        raise ValueError(
            "parity folds K(y, -r) into the kernel, but a homogeneous Fitted kernel takes s(log(r / y)), which r < 0"
            " leaves undefined. Declare the kernel with Kernel and Term instead",
        )
    start, width = fmm.root(Layout(grid.t0, grid.h, theta), grid.n, fmm.order(eps))
    with np.errstate(over="ignore"):
        lo, hi = (float(x) for x in grid.map.phi(np.array([start, start + width])))
    # no node lies past the floats, and the FMM sums the pairs whose samples are not finite directly
    lo, hi = max(lo, -BIG), min(hi, BIG)
    return kernel.fit(grid.r, (-hi, hi) if folded else (lo, hi), order)


def _sites(  # noqa: PLR0913
    kernel: Kernel,
    line: mirrors.Parity,
    theta: float,
    options: dict[str, Any],
    *,
    data: Form | None,
    images: int | None,
    why: str | None = None,
) -> Sites:
    """The sites of the plan (spec 10), in Python where why says why the core leaves it. The backends of EVEN refuse sums
    without a Toeplitz form here, before the weights of the sites, which take most of the time of a plan (spec 11)."""
    name = options["backend"]
    if name in EVEN and toeplitz_power(kernel, line.grid) is None:
        raise ValueError(TOEPLITZ.format(name))
    arguments = {
        "order": options["order"],
        "theta": theta,
        "eps": options["eps"],
        "data": data,
        "result": options["result"],
        "first": line.first,
        "start": line.start,
        "images": images,
        "sampled": line.sampled,
    }
    sites: Sites | None = None
    if why is None:
        why = core.reason(options)
    if why is None:
        try:
            sites = core.CoreSites(kernel, line.grid, **arguments)
        except Fallback as err:
            why = str(err)
    if sites is None:
        sites = Sites(kernel, line.grid, **arguments)
        sites.planner = f"Python ({why})"
    if name in EVEN and isinstance(lost := sites.toeplitz(sites.left_out()[0]), str):
        raise ValueError(f"{SAME.format(name)}, but {lost}: the dense and FMM backends take these sums")
    return sites


def _order(order: int, n: int) -> int:
    k = count("order", order, 0, MAX_ORDER)
    if n < k + 2:
        raise ValueError(f"order {k} needs n >= {k + 2} nodes, but the grid has n = {n}: lower the order or add nodes")
    return k


def _not_product(err: NotProductError, y: np.ndarray, r: np.ndarray) -> ValueError:
    """The error of backend "separable" on a kernel that is no product, with the pair named by its y and r."""
    if err.pair is None:
        return ValueError(str(err))
    i, j = err.pair
    return ValueError(err.at(f"y = {y[i]:.6g}", f"r = {r[j]:.6g}"))


def _nodes(grid: Grid) -> None:
    """Refuses nodes that are not finite, and nodes that repeat in float64, which the plan would take as h apart (spec
    Section 7)."""
    with np.errstate(over="ignore"):  # nodes past float64 become inf, which the check names
        r = grid.r
    finite = np.isfinite(r)
    if not finite.all():
        j = int(np.argmin(finite))
        why = "" if isinstance(grid, Uniform) else ", and the map's exponential overflows float64 there"
        raise ValueError(
            f"the node r[{j}] of the grid, at t = {grid.t[j]:.6g}, is {r[j]}: the plan needs finite nodes{why}",
        )
    same = np.flatnonzero(r[1:] <= r[:-1])
    if len(same):
        j = int(same[0])
        raise ValueError(
            f"the nodes r[{j}] and r[{j + 1}] of the grid are both {float(r[j])!r} in float64: the step {grid.h:g} lies"
            " below the spacing of the floats there",
        )


def _shift(theta: float) -> float:
    if not (real(theta) and 0 <= as_float("output_shift", theta) < 1):
        raise ValueError(f"output_shift must be a number from 0 to below 1, got {theta!r}{kind(theta)}")
    return float(exact_shift(float(theta))[0])  # where the outputs lie: a shift this near a fraction is the fraction


def _eps(eps: float) -> float:
    if not (real(eps) and MACHINE <= as_float("eps", eps) <= MAX_EPS):
        raise ValueError(f"eps must be between machine epsilon ({MACHINE!r}) and {MAX_EPS:g}, got {eps!r}{kind(eps)}")
    return float(eps)


def _sample(x: np.ndarray, m: int) -> np.ndarray:
    """m points of x, evenly spread from the first to the last."""
    return x[np.linspace(0, len(x) - 1, m).round().astype(int)]


def _samples(f: object) -> np.ndarray:
    """f as float64 or complex128; what NumPy cannot read as numbers raises TypeError (spec Section 12)."""
    try:
        a = np.asarray(f)
        if a.dtype.kind == "O":
            a = _numbers(a)
    except OverflowError as err:
        raise ValueError(f"f holds numbers beyond the range of float64, got {type(f).__name__}") from err
    except (TypeError, ValueError) as err:
        raise TypeError(f"f must be a numeric array, got {type(f).__name__}") from err
    if a.dtype.kind not in "biufc":
        raise TypeError(f"f must be a numeric array, got {type(f).__name__} of dtype {a.dtype}")
    with np.errstate(over="ignore"):
        out = a.astype(complex if a.dtype.kind == "c" else float)
    if a.dtype.itemsize > out.dtype.itemsize and np.any(np.isfinite(a) & ~np.isfinite(out)):  # long doubles
        raise ValueError(f"f holds numbers beyond the range of float64, got {type(f).__name__} of dtype {a.dtype}")
    return out


def _numbers(a: np.ndarray) -> np.ndarray:
    """An object array of numbers as a real array, or a complex one if they are complex."""
    if not all(isinstance(x, (numbers.Number, np.bool_)) for x in a.flat):
        raise TypeError("f holds objects that are not numbers")  # NumPy would read None as NaN and "1" as 1
    # NumPy's complex scalars convert to float with a warning and lose their imaginary parts.
    if any(isinstance(x, numbers.Complex) and not isinstance(x, numbers.Real) for x in a.flat):
        return a.astype(complex)
    try:
        return a.astype(float)
    except TypeError:
        return a.astype(complex)
