"""Which plans the compiled core takes (core design of 2026-11-01, Section 7), and the sites and T of a core plan."""

from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Any

import numpy as np

from openconv import limits
from openconv._core import Fallback, OverBudgetError, dense, fmm, h2, separable
from openconv._core.assemble import assemble, wanting
from openconv._core.kernel import describe
from openconv._core.sites import analyse
from openconv.backends import PRODUCT, cap, last, within
from openconv.backends.dense import Dense, NotFiniteError
from openconv.backends.exp import Exp
from openconv.backends.fmm import level
from openconv.backends.separable import NotProductError, Separable
from openconv.memory import held, size
from openconv.trapezoid import Sites
from openconv.weights import stored, tables

if TYPE_CHECKING:
    from scipy import sparse

    from openconv._core.kernel import Kern
    from openconv.backends import Points
    from openconv.backends.fmm import Own
    from openconv.backends.h2 import Far, Report
    from openconv.grids import Grid
    from openconv.kernels.terms import Kernel

CANDIDATES = 2**20  # pairs of output and node at a time in CoreSites.kept_pair
CORE_DENSE_LIMIT = 400  # "auto" takes the core's dense backend up to 400 sources, where it builds and runs faster
AUTO_H2_SHARE = 0.8  # "auto" keeps the H² where it holds at most this share of the bytes of the FMM


def reason(options: dict[str, Any]) -> str | None:
    """Why the core leaves a plan to the Python planner, the text that summary() shows, or None where it takes it."""
    rows = (
        (lambda: stored.PURE, "OPENCONV_PURE=1"),
        (lambda: options["backend"] == "fft", "backend fft"),
    )
    return next((why for applies, why in rows if applies()), None)


class Primer(Sites):
    """The Python sites of the outputs whose records the store lacks, which put those records into the store (core
    design 6.5, step 4)."""

    def analyse(self) -> None:
        self.walked: set[int] = set()
        self.solved: dict[tuple[object, ...], tuple[dict[tuple[int, ...], np.ndarray], int, float]] = {}
        self.seen = 0  # the groups solved, the first of self.groups, which only grows

    def walk(self, i: int, void: set[int]) -> None:
        """Walks output i, unless walked, with the void nodes of the core so far. Fallback at an error, so that the
        Python planner raises its own first error (core design 6.9)."""
        if i in self.walked:
            return
        self.walked.add(i)
        self.void = void
        try:
            self.output(i)
        except Exception as error:
            raise Fallback("an error in a walk of the Python planner") from error

    def solve(self, direct: frozenset[bytes]) -> None:
        """Solves the weights of the groups walked since the last solve, as a group's records follow from its first
        site: a family of one site whose direct record the core lists takes the weights of its own problem first."""
        fresh, self.seen = len(self.groups) - self.seen, len(self.groups)
        try:
            for key in reversed(list(islice(reversed(self.groups), fresh))):
                group = self.groups[key]
                if group.rows and tables.direct_key(group.problem, group.offsets, len(group.offsets)) in direct:
                    group.rows, group.direct = False, True
                for chunk in group.chunks():
                    self.weights(group, chunk, self.solved)
        except Exception as error:
            raise Fallback("an error in a walk of the Python planner") from error


class CoreSites(Sites):
    """The sites of a plan of the slice, found and assembled by the core, which raises Fallback where it cannot."""

    planner = "core"
    primer: Primer | None = None

    def __init__(self, kernel: Kernel, grid: Grid, **arguments: object) -> None:
        self.arguments: tuple[Kernel, Grid, dict[str, Any]] = (kernel, grid, arguments)
        super().__init__(kernel, grid, **self.arguments[2])

    def prime(self, outputs: list[int], void: np.ndarray, direct: frozenset[bytes] | None = None) -> None:
        """Walks the given outputs by the Python planner, which puts the spacing records into the store; void holds the
        void nodes of the core so far. With the direct records of the core, also puts the weights of the groups walked
        into the store, after each walk. Fallback before a walk once the store keeps no more records."""
        store = stored.store()
        if store is None or (not outputs and self.primer is None):
            return
        if self.primer is None:
            kernel, grid, arguments = self.arguments
            self.primer = Primer(kernel, grid, **arguments)
        nodes = set(np.flatnonzero(void).tolist())
        if direct is not None:
            self.primer.solve(direct)  # the groups of the walks during the analysis
        for i in outputs:
            if store.full:
                raise Fallback("a record the store lacks")
            self.primer.walk(i, nodes)
            if direct is not None:
                self.primer.solve(direct)

    def analyse(self) -> None:
        analysis = analyse(self)
        self.prime(wanting(analysis), analysis.void(), analysis.direct())
        self.void = set(np.flatnonzero(analysis.void()).tolist())
        self.limited = limits.rows(self)  # after the errors of the other outputs, as Sites.analyse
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
        rows, cols, vals = self.limited  # first, as in Sites.corrections
        return self.with_plain(plain, [rows, found.rows], [cols, found.cols], [vals, found.values])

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
    held: dict[str, np.ndarray] | None
    shared: bool
    own: list[Own]
    bases: list[tuple[np.ndarray, np.ndarray] | None]
    against: str | None = None
    h: float
    theta: float

    def __init__(self, kern: Kern, points: Points, eps: float, budget: int | None = None) -> None:
        vars(self).update(fmm.setup(kern, level(points), eps, budget))
        self.tree = CoreTree(self.depth, self.size)

    def apply(self, f: np.ndarray) -> np.ndarray:
        """T f for f of shape (n,) or (n, m), real or complex."""
        return fmm.run(self, f, None)

    def execute(self, f: np.ndarray, corrections: sparse.csr_array) -> np.ndarray:
        """T f + C f, for f of shape (n,) or (n, m), real or complex."""
        return fmm.run(self, f, corrections)


class CoreH2:
    """The H² on a core plan (Section 6.12), set up in C: its tree and near blocks, with pooled bases and couplings, or
    on a Toeplitz form shared tables and shifts."""

    depth: int
    size: int
    first: int
    targets: int
    sources: int
    left: np.ndarray
    right: np.ndarray
    far: list[Far]
    near: tuple[np.ndarray, np.ndarray]
    ranks: dict[tuple[int, int, int], np.ndarray]
    report: Report
    messages: list[str]
    shared: bool
    bound: int
    against: str | None = None

    def __init__(self, kern: Kern, points: Points, eps: float, budget: int | None = None) -> None:
        vars(self).update(h2.setup(kern, level(points), eps, budget))
        self.tree = CoreTree(self.depth, self.size)

    def apply(self, f: np.ndarray) -> np.ndarray:
        """T f for f of shape (n,) or (n, m), real or complex."""
        return h2.run(self, f, None)

    def execute(self, f: np.ndarray, corrections: sparse.csr_array) -> np.ndarray:
        """T f + C f, for f of shape (n,) or (n, m), real or complex."""
        return h2.run(self, f, corrections)


class CoreSeparable(Separable):
    """The running sums on a core plan: the builder of the Python version on kernel values from C, applied in C."""

    def __init__(self, kern: Kern, points: Points, eps: float) -> None:
        try:
            super().__init__(points, eps, kern)
        except NotFiniteError as err:
            raise Fallback("a term that is not finite") from err
        if self.rows is not None or self.cols is not None:
            raise Fallback("points out of order")

    def apply(self, f: np.ndarray) -> np.ndarray:
        """T f for f of shape (n,) or (n, m), real or complex."""
        return separable.run(self, f, None)

    def execute(self, f: np.ndarray, corrections: sparse.csr_array) -> np.ndarray:
        """T f + C f, for f of shape (n,) or (n, m), real or complex."""
        return separable.run(self, f, corrections)


def choose(name: str, kern: Kern, points: Points, eps: float) -> CoreDense | CoreFMM | CoreH2 | CoreSeparable | Exp:
    """T on the kernel in the core: the FMM for "fmm", the H² for "h2", running sums for "separable", for "auto" past
    CORE_DENSE_LIMIT sources what automatic takes, else dense. Exponential sums read a Toeplitz form alone, in Python."""
    if name == "exp":
        return Exp(points, eps)
    if name == "separable":
        return CoreSeparable(kern, points, eps)
    if name == "h2":
        return CoreH2(kern, points, eps)
    if name == "fmm":
        return CoreFMM(kern, points, eps)
    if name == "auto" and len(points.sources) > CORE_DENSE_LIMIT:
        return automatic(kern, points, eps)
    return CoreDense(kern, points)


def automatic(kern: Kern, points: Points, eps: float) -> CoreDense | CoreFMM | CoreH2 | CoreSeparable:
    """T under "auto" past CORE_DENSE_LIMIT sources (Section 5.3 of 2026-12-15): running sums where the kernel passes
    their check, else the lighter far field within the cap, else what backends.last gives. Past the cap the Python
    planner names a term that is not finite."""
    refused = None
    try:
        sums = CoreSeparable(kern, points, eps)
    except NotProductError:
        pass
    except Fallback as err:
        refused = err
    else:
        sums.against = PRODUCT
        return sums
    kept = lighter(kern, points, eps)
    if kept is None and refused is not None:
        raise refused
    return kept or last(points, lambda: CoreDense(kern, points), "both the FMM and the H²")


def lighter(kern: Kern, points: Points, eps: float) -> CoreFMM | CoreH2 | None:
    """The H² where it holds at most AUTO_H2_SHARE of the bytes of the FMM, else the FMM, and None where both pass the
    cap; its against names the other."""
    limit = cap(points)
    by_fmm = within(limit, lambda budget: CoreFMM(kern, points, eps, budget))
    if by_fmm is None:
        by_h2 = within(limit, lambda budget: CoreH2(kern, points, eps, budget))
        if by_h2 is not None:
            by_h2.against = f"auto kept it against the FMM, stopped past {size(limit)}"
        return by_h2
    budget = int(AUTO_H2_SHARE * held(by_fmm))
    try:
        by_h2 = CoreH2(kern, points, eps, budget)
    except OverBudgetError:
        by_fmm.against = f"auto kept it against the H², stopped past {size(budget)}"
        return by_fmm
    except Fallback as err:
        by_fmm.against = f"auto kept it against an H² that the core does not build here ({err})"
        return by_fmm
    if held(by_h2) <= budget:
        by_h2.against = f"auto kept it against the FMM of {size(held(by_fmm))}"
        return by_h2
    by_fmm.against = f"auto kept it against the H² of {size(held(by_h2))}"
    return by_fmm


def backend(name: str, sites: Sites, points: Points, eps: float) -> CoreDense | CoreFMM | CoreH2 | CoreSeparable | Exp:
    """T of a core plan in the core, on the kernel of its sites."""
    return choose(name, describe(sites), points, eps)
