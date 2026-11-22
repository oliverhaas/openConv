"""Diagnostics (spec Section 13): the warnings where a grid does not suit a kernel, the report of summary and the
error estimate of estimate_error."""

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np
from scipy import sparse

from openconv import meetings
from openconv import parity as mirrors
from openconv.backends.dense import Dense
from openconv.backends.fft import FFT
from openconv.backends.h2 import H2
from openconv.core import CoreH2
from openconv.grids import Atomic, DoubleExp, Log
from openconv.kernels.builtin import Builtin
from openconv.kernels.fitted import Fitted, Panels, Piece
from openconv.kernels.sampled import DEGREE, Bound, Sampled

if TYPE_CHECKING:
    from fractions import Fraction

    from openconv.backends.fmm import FMM
    from openconv.core import CoreFMM
    from openconv.grids import Grid
    from openconv.kernels.builtin import Supported
    from openconv.kernels.terms import Kernel
    from openconv.trapezoid import Sites

SLACK = 1e-6  # a step this far past a width still resolves it: the rounding of the nodes
SPREAD = 1e-3  # the error of s interpolated halfway between steps, relative to its largest value, past which it warns
CHUNK = 2**16  # samples of s per batch
SPAN = 10  # half steps from the first of the six samples of an interpolation to the last
CLASSES = ("universal", "table in n", "per site", "per site, Euler-Maclaurin", "folded", "mixed")  # spec 9.3, 9.4


def support(kernel: Kernel, grid: Grid, parity: str | None) -> list[str]:
    """A warning for a built-in on a grid that its accuracy tests do not cover (spec 6.5), and under parity its parity
    tests neither (spec 14)."""
    if not isinstance(kernel, Builtin):
        return []
    grids = kernel.grids if parity is None else kernel.grids + kernel.parity_grids
    if any(isinstance(grid, kind) and (starts is None or origin(grid) in starts) for kind, starts in grids):
        return []
    listed = names(kernel.grids)
    if parity is not None and kernel.parity_grids:
        listed += f", and under parity {names(kernel.parity_grids)}"
    message = (
        f"the accuracy tests of {kernel.name} cover {listed}, not this {type(grid).__name__} grid from"
        f" r = {grid.r[0]:.6g}, so its accuracy here is not known (spec 6.5)"
    )
    return [message]


def names(grids: Supported) -> str:
    """The grids as a message lists them."""
    out = []
    for kind, starts in grids:
        where = "" if starts is None else " from r = 0" + (" or half a step" if len(starts) > 1 else "")
        out.append(f"{kind.__name__} grids{where}")
    return ", ".join(out[:-1]) + (" and " if len(out) > 1 else "") + out[-1]


def origin(grid: Grid) -> Fraction | None:
    """Where r = 0 lies in steps from the first node, 0 or -1/2, as parity takes it; None elsewhere (spec 7)."""
    try:
        return mirrors.start(grid)
    except ValueError:
        return None


def resolution(kernel: Kernel, grid: Grid) -> list[str]:
    """Warnings for a built-in with a length scale that the steps of the grid do not resolve (spec 13)."""
    if not isinstance(kernel, Builtin):
        return []
    out = []
    for scale in kernel.scales:
        if scale.axis == "t" and isinstance(grid, DoubleExp):
            step = grid.h - math.exp(-grid.t0) * math.expm1(-grid.h)  # the first step in log r, the largest
            if step > scale.width * (1 + SLACK):
                out.append(
                    f"{kernel.name} needs steps in log r of at most {scale.rule} = {scale.width:.3g}, which keep its"
                    f" errors near 1e-3 or below at order 6, but the grid steps by {step:.3g} in log r at"
                    f" r = {grid.r[0]:.3g}: refine the grid (spec 13)",
                )
        elif scale.axis == "t" and isinstance(grid, (Log, Atomic)) and grid.h > scale.width * (1 + SLACK):
            out.append(
                f"{kernel.name} needs steps h of at most {scale.rule} = {scale.width:.3g} on {type(grid).__name__}"
                f" grids, which keep its errors near 1e-3 or below at order 6, but the grid has h = {grid.h:.3g}:"
                " refine the grid (spec 13)",
            )
        if scale.axis == "r":
            step, at = largest_step(grid)
            if step > scale.width * (1 + SLACK):
                out.append(
                    f"{kernel.name} needs steps in r of at most {scale.rule} = {scale.width:.3g}, which keep its"
                    f" errors near 1e-3 or below at order 6, but the grid steps by {step:.3g} at r = {at:.6g}:"
                    " refine the grid (spec 13)",
                )
        if scale.axis == "span":
            r = grid.map.phi(grid.t0 + grid.h * np.array([max(grid.n - 7, 0), grid.n - 1]))
            with np.errstate(divide="ignore"):
                span = float(np.log(r[1] / r[0]))
            if span > scale.width * (1 + SLACK):
                where = (
                    f"they span {span:.3g}, from r = {r[0]:.6g} to {r[1]:.6g}"
                    if np.isfinite(span)
                    else "they start at r = 0, where log r is not finite"
                )
                out.append(
                    f"{kernel.name} needs the last six steps to span at most {scale.rule} = {scale.width:.3g} in log r,"
                    f" which keeps its errors near 1e-3 or below at order 6, but {where}: refine the grid (spec 13)",
                )
    return out


def largest_step(grid: Grid) -> tuple[float, float]:
    """The largest step in r and the r where it starts: at an end of the grid, since every map steps most there."""
    r = grid.map.phi(grid.t0 + grid.h * np.array([0.0, 1.0, grid.n - 2, grid.n - 1]))
    first, last = float(r[1] - r[0]), float(r[3] - r[2])
    return (first, float(r[0])) if first > last else (last, float(r[2]))


def fitted(kernel: Fitted, fit: Kernel, grid: Grid) -> list[str]:
    """Warnings for a Fitted kernel whose s, or whose tail, changes faster than the largest step resolves (spec 13)."""
    axis = "r" if kernel.homogeneous is None else "log r"
    u = grid.r if kernel.homogeneous is None else np.log(grid.r)
    step = float(np.max(np.diff(u)))
    out = []
    spread = interpolation(cast("Piece", fit.terms[0].coefficient).panels, step)  # the terms share the panels
    if spread > SPREAD:
        out.append(
            f"s of the Fitted kernel changes faster than the grid resolves: interpolated from samples {step:.3g} apart"
            f" in {axis}, it misses its values halfway between them by up to {spread:.2g} of its largest value, past"
            f" {SPREAD:g}, where the errors near the grid ends reach about {SPREAD:g} at order 6: refine the grid"
            " (spec 13)",
        )
    if kernel.tail is not None and kernel.tail * step > 0.5 * (1 + SLACK):
        out.append(
            f"the tail {kernel.tail:.6g} of the Fitted kernel needs steps in {axis} of at most 1 / (2 tail) ="
            f" {0.5 / kernel.tail:.3g}, which keep its errors near 1e-3 or below at order 6, but the grid steps by"
            f" {step:.3g}: refine the grid (spec 13)",
        )
    return out


def sampled(kernel: Bound, reach: int) -> list[str]:
    """A warning where the FMM's polynomials miss the samples of a Sampled kernel more than reach steps from its point,
    past the near field of a leaf, and away from the ends: the FMM sums those pairs directly (spec 6.4)."""
    lattice = kernel.lattice
    n = len(lattice.held)
    c = np.arange(n)
    edge = DEGREE // 2  # the polynomials at the ends reach past the samples on one side only
    bad = ~lattice.held & (np.abs(c + lattice.start / lattice.h) > reach) & (c >= edge) & (c < n - edge)
    if not bad.any():
        return []
    z = lattice.start + c[bad] * lattice.h
    axis = "x = y - r" if kernel.difference else "log(r / y)"
    return [
        (
            f"the FMM interpolates the Sampled kernel between its samples with polynomials of degree {DEGREE}, which"
            f" miss eps at {np.count_nonzero(bad)} of its {n} samples, from {axis} = {z.min():.6g} to {z.max():.6g}:"
            " it sums the pairs there directly, which takes more time and memory. Where the kernel is smooth, samples on a"
            " finer grid avoid that; noise in the samples, float32 rounding or a kink keep the polynomials from holding"
            " them, and a larger eps lets them hold more (spec 6.4)"
        ),
    ]


def interpolation(panels: Panels, step: float) -> float:
    """The largest error of the panels interpolated on six samples a step apart, halfway between the middle two,
    relative to their largest value: the panels at every half step, each predicted from its neighbours."""
    lo, half = float(panels.edges[0]), step / 2
    count = int(float(panels.edges[-1]) / half - lo / half) + 1  # in halves: edges near the largest float
    worst = top = 0.0
    for start in range(0, count, CHUNK):
        w = panels((lo / half + np.arange(max(start - 5, 0), min(start + CHUNK + 5, count))) * half)
        top = max(top, float(np.abs(w).max()))
        if len(w) > SPAN:
            p = (3 * (w[:-10] + w[10:]) - 25 * (w[2:-8] + w[8:-2]) + 150 * (w[4:-6] + w[6:-4])) / 256
            worst = max(worst, float(np.abs(p - w[5:-5]).max()))
    return worst / top if top > 0 else 0.0


class Clock:
    """The time of each step of a plan, from one reading of the clock to the next."""

    def __init__(self) -> None:
        self.times: dict[str, float] = {}
        self.last = time.perf_counter()

    def lap(self, step: str) -> None:
        now = time.perf_counter()
        self.times[step] = now - self.last
        self.last = now


@dataclass(frozen=True)
class Report:
    """What summary takes from the planner, which the plan lets go: the sites in each weight class, where the moments
    of their problems came from, the plan timings, the listing of the meeting points, and the lines of a route that
    has no sites (spec 13)."""

    classes: dict[str, int]
    origins: dict[str, int]
    timings: dict[str, float]
    meetings: tuple[str, ...]
    planner: str
    lines: tuple[str, ...] = ()


def report(sites: Sites, timings: dict[str, float]) -> Report:
    """The report of a plan: its sites by weight class, the origins of their weights, the timings of its steps, where
    the result can turn singular, and its planner."""
    return Report(sites.classes(), sites.origins(), timings, tuple(meetings.lines(sites)), sites.planner)


def summary(
    head: str,
    backend: Dense | FMM | CoreFMM | FFT | H2 | CoreH2,
    corrections: sparse.csr_array,
    mirror: sparse.csr_array | None,
    report: Report,
) -> str:
    """The text of conv.summary() (spec 13)."""
    if isinstance(backend, Dense):
        rows, cols = backend.matrix.shape
        t = f"T: dense, a {rows:,} x {cols:,} matrix, {size(held(backend))}"
    elif isinstance(backend, FFT):
        largest = "the largest output" if backend.flat else "the largest output times R, divided by R at the output"
        t = f"T: FFT of length {backend.length:,}, {size(held(backend))}; its error scales with {largest}: a comparison"
        t += " only (spec 11)"
    elif isinstance(backend, H2 | CoreH2):
        r = backend.report
        t = f"T: H² with {r.levels} levels and {'shared' if backend.shared else 'per-box'} bases, ranks {r.ranks[0]}"
        t += f" (median) to {r.ranks[1]}, {r.checked:,} rows checked and {r.failed:,} failed, largest check error"
        t += f" {r.largest:.1e}, {r.exact:.0%} of the terms summed exactly, {size(held(backend))}"
    else:
        own = sum(len(o.a) for o in backend.own)
        t = f"T: FMM with p = {backend.p}, {backend.tree.depth} levels and {'shared' if backend.shared else 'per-pair'}"
        t += " operators" + (f", {own:,} far pairs at rates of their own" if own else "") + f", {size(held(backend))}"
    c = f"C: {corrections.nnz:,} entries, {size(held(corrections))}"
    if mirror is not None:
        c += f", and the map onto the full line, {size(held(mirror))}"
    lines = [head, t, c]
    if report.lines:
        lines += report.lines
    else:
        lines.append("sites by weight class (spec 9.3):")
        lines += [f"  {name:<28}{report.classes.get(name, 0):>12,}" for name in CLASSES]
        found = ", ".join(f"{report.origins.get(o, 0):,} {o}" for o in ("shipped", "cached", "computed"))
        lines.append(f"weights: {found}")
    lines.append(f"planner: {report.planner}")
    lines += report.meetings
    steps = ", ".join(f"{step} {seconds:.3g} s" for step, seconds in report.timings.items())
    lines.append(f"plan time {sum(report.timings.values()):.3g} s: {steps}")
    return "\n".join(lines)


def name(kernel: Kernel) -> str:
    """The kernel as summary names it."""
    if isinstance(kernel, Builtin):
        return kernel.name
    if isinstance(kernel, Fitted):
        return "a Fitted kernel"
    if isinstance(kernel, (Sampled, Bound)):
        return "a Sampled kernel"
    count = len(kernel.terms)
    return f"a declared kernel of {count} term{'s' if count > 1 else ''}"


def held(x: object, seen: set[int] | None = None) -> int:
    """The bytes of the arrays that x holds, each buffer once, however many views share it."""
    seen = set() if seen is None else seen
    while isinstance(x, np.ndarray) and isinstance(x.base, np.ndarray):
        x = x.base
    if id(x) in seen:
        return 0
    seen.add(id(x))
    if isinstance(x, np.ndarray):
        return x.nbytes
    if isinstance(x, sparse.sparray):
        parts = [getattr(x, a) for a in ("data", "indices", "indptr", "coords", "offsets") if hasattr(x, a)]
    elif isinstance(x, (list, tuple)):
        parts = list(x)
    elif isinstance(x, dict):
        parts = list(x.values())
    else:
        parts = list(vars(x).values()) if hasattr(x, "__dict__") else []
    return sum(held(y, seen) for y in parts)


def size(n: int) -> str:
    """A number of bytes as summary prints it."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= scale:
            return f"{n / scale:.3g} {unit}"
    return f"{n} bytes"


class Estimate(NamedTuple):
    """The error of every fourth output and its observed order, from reruns on every second and every fourth node."""

    y: np.ndarray
    error: np.ndarray
    order: np.ndarray


def richardson(
    fine: np.ndarray,
    half: np.ndarray,
    quarter: np.ndarray,
    k: int,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The error of the outputs fine and their observed order, from the same outputs on every second and every fourth
    node: the order q from the ratio of the differences, clipped to [1, k + 2], and errors of at least eps max |g|."""
    d1, d2 = np.abs(fine - half), np.abs(half - quarter)
    floor = eps * np.max(np.abs(fine), axis=0)  # rounding: the level the backend aims at
    with np.errstate(divide="ignore", invalid="ignore"):
        order = np.where((d1 > floor) & (d2 > floor), np.log2(d2 / d1), np.nan)
    # where only d2 is at the floor, the coarse results agree better than the fine one agrees with them: as below order 1
    q = np.clip(np.nan_to_num(order, nan=1), 1, k + 2)
    return np.maximum(d1 / (2**q - 1), floor), order
