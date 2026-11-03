"""Which plans the compiled core takes (core design of 2026-11-01, Section 7), and the sites and T of a core plan."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from openconv._core import Fallback, dense, fmm
from openconv._core.assemble import assemble
from openconv._core.kernel import describe
from openconv._core.sites import analyse
from openconv.backends.dense import Dense
from openconv.grids import Uniform
from openconv.kernels.fitted import Fitted
from openconv.kernels.sampled import Bound, Sampled
from openconv.trapezoid import DENOMINATOR, Sites, exact_shift
from openconv.weights import stored

if TYPE_CHECKING:
    from scipy import sparse

    from openconv import parity as mirrors
    from openconv._core.kernel import Kern
    from openconv.backends import Points
    from openconv.backends.fmm import Own
    from openconv.forms import Form
    from openconv.kernels.terms import Kernel

CANDIDATES = 2**20  # pairs of output and node at a time in CoreSites.kept_pair
CORE_DENSE_LIMIT = 400  # "auto" takes the core's dense backend up to 400 sources, where it builds and runs faster


def reason(  # noqa: PLR0913
    kernel: Kernel,
    line: mirrors.Parity,
    theta: float,
    options: dict[str, Any],
    *,
    data: Form | None,
    images: int | None,
) -> str | None:
    """Why the core leaves a plan to the Python planner, the text that summary() shows, or None where it takes it."""
    result = options["result"]
    rows = (
        (lambda: stored.PURE, "OPENCONV_PURE=1"),
        (lambda: options["backend"] == "fft", "backend fft"),
        (lambda: not isinstance(line.grid, Uniform), "a mapped grid"),
        (
            lambda: line.mirror is not None or line.sign is not None or images is not None or line.first or line.start,
            "parity",
        ),
        (
            lambda: data is not None or (result is not None and (result.factors or result.extra)),
            "a data or result form",
        ),
        (lambda: isinstance(kernel, Fitted | Sampled | Bound), "a fitted or sampled kernel"),
        (lambda: kernel.value is not None, "a kernel with a value"),
        (lambda: len(kernel.terms) != 1, "a kernel of several terms"),
        (lambda: any(p.logs for term in kernel.terms for p in term.factors), "log factors"),
        (lambda: any(p.odd and p.alpha <= -1 for term in kernel.terms for p in term.factors), "a principal value"),
        (lambda: any(p.odd and p.alpha == 0 for term in kernel.terms for p in term.factors), "a jump"),
        (lambda: options["order"] == 0, "order 0"),
        (lambda: exact_shift(theta)[0].denominator > DENOMINATOR, "an output shift that does not snap"),
    )
    return next((why for applies, why in rows if applies()), None)


class CoreSites(Sites):
    """The sites of a plan of the slice, found and assembled by the core, which raises Fallback where it cannot."""

    planner = "core"

    def analyse(self) -> None:
        if self.limits:
            raise Fallback("limit rows")
        analysis = analyse(self)
        self.assembly = assemble(self, analysis)
        self.analysis, self.count = analysis, analysis.count
        self.nodes = [(int(i), int(j), int(term), share) for i, j, term, share in analysis.plain()]

    def classes(self) -> dict[str, int]:
        return dict(self.assembly.classes)

    def origins(self) -> dict[str, int]:
        return dict(self.assembly.origins)

    def left_out(self) -> tuple[np.ndarray, np.ndarray]:
        return self.assembly.weights, self.assembly.pairs

    def corrections(self) -> sparse.csr_array:
        found, plain = self.assembly, self.plain()
        if self.kernel.value is not None:  # in the order of Sites.corrections, so both raise for the same pair
            one = found.terms >= 0
            first = np.argsort(found.numbers[one], kind="stable")
            self.check_terms(found.rows[one][first], found.cols[one][first], plain)
        return self.with_plain(plain, [found.rows], [found.cols], [found.values])

    def kept_pair(self, lags: np.ndarray, weights: np.ndarray) -> tuple[int, int] | None:
        """Sites.kept_pair from the left-out pairs of the core, by NumPy on outputs in chunks of CANDIDATES pairs."""
        n, pairs = self.grid.n, self.left_out()[1]
        left = np.unique(pairs[:, 0].astype(np.int64) * n + pairs[:, 1])
        e = np.asarray(lags, np.int64)[::-1]  # j from the smallest
        step = max(1, CANDIDATES // max(len(e), 1))
        for lo in range(0, len(self.y), step):
            i = np.arange(lo, min(len(self.y), lo + step), dtype=np.int64)[:, None]
            j = i - e
            kept = (j >= 0) & (j < n)
            j = np.where(kept, j, 0)
            kept &= (weights[j] != 0) & ~np.isin(i * n + j, left)
            if kept.any():
                row, col = divmod(int(np.argmax(kept)), kept.shape[1])
                return int(i[row, 0]), int(j[row, col])
        return None


class CoreDense(Dense):
    """Dense on a core plan: its matrix built in C, and T f + C f in one call."""

    def __init__(self, kern: Kern, points: Points) -> None:
        self.matrix = dense.matrix(kern, points)

    def apply(self, f: np.ndarray) -> np.ndarray:
        return dense.execute(self.matrix, None, f)

    def execute(self, f: np.ndarray, corrections: sparse.csr_array) -> np.ndarray:
        """T f + C f, for f of shape (n,) or (n, m), real or complex."""
        return dense.execute(self.matrix, corrections, f)


@dataclass(frozen=True)
class CoreTree:
    """The depth and the points per leaf of a core FMM's tree, as diagnostics reads them."""

    depth: int
    size: int


class CoreFMM:
    """The FMM on a core plan: its tree, far pairs with their operators and near blocks, set up in C."""

    p: int
    depth: int
    size: int
    first: int
    targets: int
    sources: int
    rates: tuple[float, ...]
    top: list[int]
    left: np.ndarray
    right: np.ndarray
    up: list[np.ndarray]
    down: list[np.ndarray]
    children: np.ndarray
    steps: list[np.ndarray]
    far: list[list[dict[str, np.ndarray]]]
    near: dict[str, np.ndarray]
    shared: bool
    own: list[Own]
    bases: list[tuple[np.ndarray, np.ndarray] | None]
    h: float
    theta: float

    def __init__(self, kern: Kern, points: Points, eps: float) -> None:
        vars(self).update(fmm.setup(kern, points, eps))
        self.tree = CoreTree(self.depth, self.size)

    def apply(self, f: np.ndarray) -> np.ndarray:
        """T f for f of shape (n,) or (n, m), real or complex."""
        return fmm.run(self, f, None)

    def execute(self, f: np.ndarray, corrections: sparse.csr_array) -> np.ndarray:
        """T f + C f, for f of shape (n,) or (n, m), real or complex."""
        return fmm.run(self, f, corrections)


def backend(name: str, sites: Sites, points: Points, eps: float) -> CoreDense | CoreFMM:
    """T of a core plan in the core: the FMM for "fmm", and for "auto" past CORE_DENSE_LIMIT sources, else dense."""
    kern = describe(sites)
    if name == "fmm" or (name == "auto" and len(points.sources) > CORE_DENSE_LIMIT):
        return CoreFMM(kern, points, eps)
    return CoreDense(kern, points)
