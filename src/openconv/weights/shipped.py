"""The moments that ship with the package (spec Section 9.5): python -m openconv.weights.shipped writes them, and with
--check compares them with those computed afresh."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from openconv import grids
from openconv.kernels import builtin
from openconv.trapezoid import Sites
from openconv.weights import cache, tables
from openconv.weights.problem import axis

if TYPE_CHECKING:
    from openconv.weights.problem import Problem

ORDER = 6  # the default order, whose problems ship
STEPS = 2 * tables.FIRST_ROW_GAP  # a problem with a point this far away, rows aside, belongs to one output: none ship
STEP = 1 / 64
N = 201  # outputs enough for every gap below STEPS on each grid, and range ends past real reach
HALF = 0.5
GRIDS = {  # of n nodes and step h
    "uniform": lambda n, h: grids.Uniform(h=h, n=n),
    "uniform_half": lambda n, h: grids.Uniform(h=h, n=n, start=h / 2),
    "line": lambda n, _: grids.Uniform(h=2 / (n - 1), n=n, start=-1.0),
    "log": lambda n, h: grids.Log(r0=1e-3, h=h, n=n),
    "sinh": lambda n, h: grids.Sinh(r0=0.1, h=h, n=n),
    "sinh_half": lambda n, h: grids.Sinh(r0=0.1, h=h, n=n, t0=h / 2),
}
CASES = {  # the built-ins whose moments depend on no parameter, on the grids they support with whole or half steps
    "gaussian": (builtin.gaussian(0.3), ("uniform",), (0, HALF)),
    "exponential": (builtin.exponential(2.0), ("uniform",), (0, HALF)),
    "causal_exponential": (builtin.causal_exponential(0.5), ("uniform",), (0, HALF)),
    "running_integral": (builtin.running_integral(), ("uniform",), (0, HALF)),
    "logarithmic": (builtin.logarithmic(), ("uniform",), (0, HALF)),
    "hilbert": (builtin.hilbert(), ("uniform",), (HALF,)),  # at theta = 0 the last output lies on the grid end
    "finite_hilbert": (builtin.finite_hilbert(), ("line",), (HALF,)),
    "abel": (builtin.abel(), ("log", "uniform", "uniform_half"), (0, HALF)),
    "abel_inverse_kernel": (builtin.abel_inverse_kernel(), ("log", "uniform_half"), (0, HALF)),
    "abel_inverse_kernel at r = 0": (builtin.abel_inverse_kernel(), ("uniform",), (HALF,)),  # diverges at y = 0
    "stieltjes": (builtin.stieltjes(), ("log",), (0, HALF)),
    "kramers_kronig": (builtin.kramers_kronig(), ("log", "uniform", "sinh", "sinh_half"), (HALF,)),
    "thin_disc": (builtin.thin_disc(), ("log",), (0, HALF)),
}


def shipping(problem: Problem) -> list[Problem]:
    """The problems of tables.needed(problem) that ship: the rows, and those whose points all lie on the axis within
    STEPS. Complex points and farther points depend on parameters or on the output, axis shapes on the step."""
    out = []
    for q in map(problem.reduced, tables.powers(problem)):
        points = [*q.product, *q.lifted, *(f for e in q.earlier for f in (*e.lifted, *e.outside))]
        if any(f.lift or axis(f) for f in (q.factor, *points)):
            continue
        if tables.by_rows(problem, q):
            out += tables.row_problems(q)
        elif all(abs(f.at) < STEPS for f in points):
            out.append(q)
    return out


def problems(n: int = N, h: float = STEP) -> dict[str, Problem]:
    """The problems that ship, by key: those the built-ins of CASES need at ORDER on their grids of n nodes and step h.
    Other steps need no others, nor other sizes from 65 nodes on: on smaller grids kernel 17 has problems at its far
    end whose point at -y lies within STEPS, which differ with n and are computed at first use."""
    out = {}
    for kernel, names, thetas in CASES.values():
        for name in names:
            for theta in thetas:
                sites = Sites(kernel, GRIDS[name](n, h), order=ORDER, theta=theta)
                out |= {q.key: q for p in sites.problems() for q in shipping(p)}
    return out


def afresh() -> dict[str, list[str]]:
    """The moments of problems() computed afresh, in parallel processes, by key."""
    found = dict(sorted(problems().items()))
    with ProcessPoolExecutor(mp_context=cache.START) as pool:
        return dict(zip(found, pool.map(cache.reference, found.values()), strict=True))


def main(path: Path) -> None:
    """Writes the moments of problems(), computed afresh, with their keys to path."""
    start = time.perf_counter()
    strings = afresh()
    np.savez_compressed(
        path,
        keys=np.array(list(strings), dtype="S"),
        moments=np.array(list(strings.values()), dtype="S"),
    )
    print(f"{len(strings)} problems in {time.perf_counter() - start:.1f} s to {path}")  # noqa: T201


def check() -> int:
    """Compares the archive of the package with the moments of problems() computed afresh: 1 if a key or a value
    differs, the release check of python -m openconv.weights.shipped --check."""
    strings, archive = afresh(), cache.packaged()
    stale = archive.keys() - strings.keys() | {
        k for k, s in strings.items() if [b.decode() for b in archive.get(k, ())] != s
    }
    print(f"{len(strings)} problems, {len(stale)} differ from the archive: {sorted(stale)[:10]}")  # noqa: T201
    return 1 if stale else 0


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["--check"]:
            sys.exit(check())
        case []:
            main(Path(__file__).with_name(cache.SHIPPED))
        case [path] if not path.startswith("-"):
            main(Path(path))
        case _:
            sys.exit("usage: python -m openconv.weights.shipped [--check | PATH]")
