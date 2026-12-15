"""Build and apply times, memory, kernel values and errors per output of the Python FMM, the core FMM and the H² on the
cases of spec M10a Section 2 and the Abel transform of tables.py, one case and size per process.

Usage: python benchmarks/far_fields.py CASE N [EPS [BACKEND]], BACKEND FMM, H2 or core (its FMM, H², auto); all if none.
"""

import contextlib
import dataclasses
import importlib
import re
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

import numpy as np
from scipy.special import airy

import openconv as oc
from openconv.backends import h2
from openconv.backends.fmm import FMM
from openconv.backends.h2 import H2

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from types import ModuleType

    from openconv.backends import Points

ROOT = Path(__file__).resolve().parents[1]
ROWS = 256  # rows checked against the dense sum
APPLIES = 5


class Counted:
    """A kernel or core that counts the values it returns."""

    def __init__(self, f: Callable[..., np.ndarray]) -> None:
        self.f, self.count = f, 0

    def __call__(self, *args: np.ndarray) -> np.ndarray:
        values = self.f(*args)
        self.count += np.size(values)
        return values


class Dense(Protocol):
    """The dense sum at some rows, as `test_fmm.Reference` gives it."""

    rows: np.ndarray
    exact: np.ndarray
    plain: np.ndarray


class Row(NamedTuple):
    """One line of a table: the backend, its build in seconds, apply in seconds, bytes held, planning peak, kernel
    values, the shares of them in the pair and block checks, and the error per output."""

    name: str
    build: float
    apply: float
    held: float
    peak: float
    values: str
    checks: str
    error: str

    def line(self, case: str, n: int) -> str:
        mb = 2**20
        return (
            f"| {case} | {n:,} | {self.name} | {self.build:.3g} | {1e3 * self.apply:.3g} | {self.held / mb:.3g} | "
            f"{self.peak / mb:.3g} | {self.values} | {self.checks} | {self.error} |"
        )


def tests(name: str) -> ModuleType:
    """A module of the test suite, which holds the cases and the dense reference."""
    if str(ROOT / "tests") not in sys.path:
        sys.path.insert(0, str(ROOT / "tests"))
    return importlib.import_module(name)


def plans(case: str, n: int, eps: float) -> tuple[Points, dict | None]:
    """The points of the case and, where a kernel and grid define it, the arguments of its plan on the core."""
    if case == "abel":
        grid = importlib.import_module("tables").grid_of("Log", n)
        kernel, theta, data = oc.kernels.abel(), 0.0, None
    else:
        points = tests("test_h2").CASES[case](n, eps)
        if case.startswith("green"):
            return points, None
        offsets = tests("test_fmm").offsets
        if case.startswith("screened"):
            grid = oc.grids.Atomic(r0=0.01, h=0.0034 * 2048 / n, n=n)
            kernel = oc.kernels.screened_multipole(0, float(case.split("-")[1]))
            theta, data = 0.5, oc.Form(oc.power(2.0, at=0.0))
        elif case.startswith("sampled"):
            grid = oc.grids.Uniform(h=0.02 * 2048 / n, n=n, start=-20)
            x = offsets(grid, 0.25) * grid.h
            k = float(case.split("-")[1])
            kernel, theta, data = oc.kernels.Sampled(np.cos(k * x) / (1 + x**2 / 25)), 0.25, None
        elif case == "airy":
            grid = oc.grids.Uniform(h=0.04 * 2048 / n, n=n, start=-41)
            kernel, theta, data = oc.kernels.Fitted(lambda x: airy(x)[0], difference=True), 0.25, None
        else:
            grid = oc.grids.Uniform(h=0.01 * 2048 / n, n=n, start=-10)
            kernel = oc.kernels.riesz(0.5) if case == "riesz" else oc.kernels.gaussian(1.0)
            theta, data = 0.25, None
        return points, {"kernel": kernel, "grid": grid, "output_shift": theta, "data": data}
    points = tests("test_h2").planned(kernel, grid, theta)
    return points, {"kernel": kernel, "grid": grid, "output_shift": theta, "data": data}


def counted(points: Points) -> tuple[Points, list[Counted]]:
    """The points with their kernel and Toeplitz core counted."""
    kernel = Counted(points.kernel)
    if points.toeplitz is None:
        return dataclasses.replace(points, kernel=kernel), [kernel]
    core = Counted(points.toeplitz.core)
    return dataclasses.replace(points, kernel=kernel, toeplitz=dataclasses.replace(points.toeplitz, core=core)), [
        kernel,
        core,
    ]


@contextlib.contextmanager
def phases(spent: dict[str, int]) -> Generator[None]:
    """The kernel values the H² planners spend in their pair checks (couplings included) and block checks."""
    wrapped = [(h2.Planner, "block_checks"), (h2.Planner, "check_pairs"), (h2.SharedPlanner, "check_pairs")]
    saved = [getattr(owner, name) for owner, name in wrapped]

    def counting(f: Callable, name: str) -> Callable:
        def call(plan: h2.Planner, *args: object) -> object:
            before = plan.values
            try:
                return f(plan, *args)
            finally:
                spent[name] = spent.get(name, 0) + plan.values - before

        return call

    for (owner, name), f in zip(wrapped, saved, strict=True):
        setattr(owner, name, counting(f, name))
    try:
        yield
    finally:
        for (owner, name), f in zip(wrapped, saved, strict=True):
            setattr(owner, name, f)


def applied(apply: Callable[[np.ndarray], np.ndarray], f: np.ndarray) -> tuple[float, np.ndarray]:
    """The median time of APPLIES calls and the last result."""
    times, got = [], f
    for _ in range(APPLIES):
        start = time.perf_counter()
        got = apply(f)
        times.append(time.perf_counter() - start)
    return statistics.median(times), got


def peak(build: Callable[[], object]) -> float:
    """The planning peak of the Python heap in bytes; memory the C core allocates is not traced."""
    tracemalloc.start()
    try:
        build()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def python(kind: type[FMM | H2], points: Points, eps: float, f: np.ndarray, reference: Dense) -> Row:
    """The row of a backend that runs in Python, its kernel values counted and its error against the dense sum."""
    counting, counters, spent = *counted(points), {}
    with phases(spent):
        start = time.perf_counter()
        backend = kind(counting, eps)
        build = time.perf_counter() - start
    apply, got = applied(backend.apply, f)
    held = tests("test_fmm").nbytes(backend, set())
    error = np.abs(got[reference.rows] - reference.exact[:, 0]) / reference.plain[:, 0]
    top = peak(lambda: kind(points, eps))
    total = sum(c.count for c in counters)
    checks = f"{spent.get('check_pairs', 0) / total:.0%}, {spent.get('block_checks', 0) / total:.0%}" if spent else ""
    return Row(kind.__name__, build, apply, held, top, f"{total:,}", checks, f"{error.max():.1e}")


def matched(pattern: str, text: str) -> re.Match[str]:
    """The first match of a pattern in a plan's summary, which must hold it."""
    found = re.search(pattern, text, re.MULTILINE)
    if found is None:
        raise ValueError(f"the summary holds no {pattern!r}")
    return found


def compiled(arguments: dict, eps: float, f: np.ndarray, name: str, reference: Dense) -> Row | None:
    """The row of the core FMM, H² or auto from its plan's summary, where the core takes the plan: T's build, execute
    (T f + C f), T's memory, and the error per output of T f."""
    conv = oc.Conv(**arguments, order=0, eps=eps, backend=name)
    text = conv.summary()
    if "planner: core" not in text:
        return None
    build = float(matched(r"\bT (\S+) s", text)[1])
    kept, number, unit = matched(r"^T: (FMM|H²|running sums)[^;\n]*, (\S+) (bytes|kB|MB|GB)(?:;.*)?$", text).groups()
    held = float(number) * {"bytes": 1, "kB": 1e3, "MB": 1e6, "GB": 1e9}[unit]
    apply, _ = applied(conv.execute, f)
    got = vars(conv)["_backend"].apply(f)
    error = np.abs(got[reference.rows] - reference.exact[:, 0]) / reference.plain[:, 0]
    top = peak(lambda: oc.Conv(**arguments, order=0, eps=eps, backend=name))
    label = f"auto: core {kept}" if name == "auto" else f"core {kept}"
    return Row(label, build, apply, held, top, "in C", "", f"{error.max():.1e}")


def main(case: str, n: int, eps: float = 1e-10, backend: str = "") -> None:
    points, arguments = plans(case, n, eps)
    rng = np.random.default_rng(0)
    f = rng.uniform(-1, 1, n)
    rows = np.sort(rng.choice(n, min(ROWS, n), replace=False))
    reference = tests("test_fmm").Reference(points, f[:, None], rows)
    for kind in (FMM, H2):
        if backend in ("", kind.__name__):
            print(python(kind, points, eps, f, reference).line(case, n), flush=True)
    for name in ("fmm", "h2", "auto"):
        if (
            backend in ("", "core")
            and arguments is not None
            and (found := compiled(arguments, eps, f, name, reference))
        ):
            print(found.line(case, n), flush=True)


if __name__ == "__main__":
    case, n, *rest = sys.argv[1:]
    main(case, int(n), float(rest[0]) if rest else 1e-10, rest[1] if rest[1:] else "")
