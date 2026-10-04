"""The plan (spec Sections 5.3, 12 and 13): Conv checks its inputs and builds T and C once, and execute applies them."""

import numbers
from typing import TYPE_CHECKING

import numpy as np

from openconv.backends import Layout, check, choose, fmm
from openconv.backends.dense import NotFiniteError
from openconv.checks import as_float, count, real
from openconv.forms import Form
from openconv.grids import Grid, Log
from openconv.kernels.fitted import Fitted
from openconv.kernels.terms import Kernel
from openconv.trapezoid import EPS, Sites

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

MAX_ORDER = 19
MACHINE = float(np.finfo(float).eps)
MAX_EPS = 1e-2
PARITIES = ("even", "odd")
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
        _parity(parity)
        check(backend)
        self.output_grid = grid.shifted(theta)
        if isinstance(kernel, Fitted):
            kernel = _fit(kernel, grid, theta, order, eps)
        kernel.check_flags(_sample(self.output_grid.r, SAMPLES[0]), _sample(grid.r, SAMPLES[1]))
        sites = Sites(kernel, grid, order=order, theta=theta, eps=eps, data=data, result=result)
        rule = sites.rule()
        try:
            self._backend = choose(backend, rule.points, eps)
        except NotFiniteError as err:
            raise sites.not_finite(err.target, err.source) from err
        self._corrections = rule.corrections
        self._n = grid.n
        self.y = sites.y

    def execute(self, f: ArrayLike) -> np.ndarray:
        """T f + C f for samples f of shape (n,) or (n, m), real or complex (spec Section 12)."""
        f = _samples(f)
        if f.ndim not in (1, 2) or f.shape[0] != self._n:
            raise ValueError(f"f must have shape (n,) or (n, m) with n = {self._n}, got shape {f.shape}")
        return self._backend.apply(f) + self._corrections @ f


def _fit(kernel: Fitted, grid: Grid, theta: float, order: int, eps: float) -> Kernel:
    """The kernel with s fitted between the ends of the FMM's root box, which holds every pair that the plan takes."""
    if kernel.homogeneous is not None and not isinstance(grid, Log):
        raise ValueError(
            f"a homogeneous Fitted kernel needs a Log grid, got {type(grid).__name__}: s(log(r / y)) hides the point"
            " r = 0 from the corrections, and other grids can come near it (spec 6.3). Declare the kernel with Kernel"
            " and Term instead",
        )
    start, width = fmm.root(Layout(grid.t0, grid.h, theta), grid.n, fmm.order(eps))
    ends = grid.map.phi(np.array([start, start + width]))
    return kernel.fit(grid.r, (float(ends[0]), float(ends[1])), order)


def _order(order: int, n: int) -> int:
    k = count("order", order, 0, MAX_ORDER)
    if n < k + 2:
        raise ValueError(f"order {k} needs n >= {k + 2} nodes, but the grid has n = {n}: lower the order or add nodes")
    return k


def _shift(theta: float) -> float:
    if not (real(theta) and 0 <= as_float("output_shift", theta) < 1):
        raise ValueError(f"output_shift must be a number from 0 to below 1, got {theta!r}")
    return float(theta)


def _eps(eps: float) -> float:
    if not (real(eps) and MACHINE <= as_float("eps", eps) <= MAX_EPS):
        raise ValueError(f"eps must be between machine epsilon ({MACHINE:.3g}) and {MAX_EPS:g}, got {eps!r}")
    return float(eps)


def _parity(parity: str | None) -> None:
    if parity is None:
        return
    if parity not in PARITIES:
        raise ValueError(f"parity must be None, 'even' or 'odd', got {parity!r}")
    raise NotImplementedError("parity arrives in M4")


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
    return a.astype(complex if a.dtype.kind == "c" else float)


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
