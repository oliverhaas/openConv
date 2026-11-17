"""Plan and execute times and errors of the Abel transform of e^(-r^2) on the built-in grids, by size and by accuracy.

Usage: python benchmarks/tables.py size [--sizes N ...] [--grids G ...] [--rounds 3] [--executes 20]
       python benchmarks/tables.py accuracy [--targets T ...] [--scan N ...] [--grids G ...] [--rounds 3]
"""

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

import openconv as oc

TOP = 8.0  # the last node of every grid
GRIDS = ("Uniform", "Log", "Sinh", "Atomic", "DoubleExp")
SIZES = (500, 1000, 2000, 5000, 10_000)
TARGETS = (1e-6, 1e-9, 1e-12)
SCAN = tuple(round(64 * 2 ** (j / 2)) for j in range(17))  # 64 to 16384, about sqrt(2) apart
FIXED_POINT = 60  # steps of t = log(TOP / r0) + e^-t, a contraction by e^-t < 0.12 at the default r0 = 1


def grid_of(name: str, n: int) -> oc.grids.Grid:
    """The grid of n nodes with the defaults of its class, from its first node to r = TOP."""
    if name == "Uniform":
        return oc.grids.Uniform(h=TOP / (n - 1), n=n)
    default = getattr(oc.grids, name)()
    r0, t0 = default.r0, default.t0
    if name == "DoubleExp":
        last = math.log(TOP / r0)
        for _ in range(FIXED_POINT):
            last = math.log(TOP / r0) + math.exp(-last)
    else:
        last = {"Log": math.log, "Sinh": math.asinh, "Atomic": math.log1p}[name](TOP / r0)
    h = (last - t0) / (n - 1)
    return oc.grids.Log(r0=r0, h=h, n=n) if name == "Log" else getattr(oc.grids, name)(r0=r0, h=h, n=n, t0=t0)


def error_of(conv: oc.Conv, g: np.ndarray) -> float:
    """The largest error over the outputs, relative to the largest output sqrt(pi)."""
    return float(np.max(np.abs(g - np.sqrt(np.pi) * np.exp(-(conv.y**2)))) / np.sqrt(np.pi))


def child(name: str, n: int, executes: int) -> dict[str, float | str]:
    """The first plan of this process, the best execute of one column, the backend and the error."""
    grid = grid_of(name, n)
    f = np.exp(-(grid.r**2))
    start = time.perf_counter()
    conv = oc.Conv(oc.kernels.abel(), grid)
    plan = time.perf_counter() - start
    best, g = math.inf, None
    for _ in range(executes):
        start = time.perf_counter()
        g = conv.execute(f)
        best = min(best, time.perf_counter() - start)
    line = next(line for line in conv.summary().splitlines() if line.startswith("T: "))
    return {"plan": plan, "execute": best, "backend": line[3:].split()[0].rstrip(","), "error": error_of(conv, g)}


def measure(cell: tuple[str, int], executes: int, cache: str) -> dict:
    """One child process with the cache folder given, and its result from the last line it prints."""
    env = {**os.environ, "OPENCONV_CACHE_DIR": cache}
    command = [sys.executable, __file__, "--child", cell[0], str(cell[1]), str(executes)]
    out = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.splitlines()[-1])


def cold(cell: tuple[str, int], executes: int, run: str) -> dict:
    """A child whose cache folder is new and empty, so that it reads the shipped tables only."""
    folder = tempfile.mkdtemp(prefix="cold-", dir=run)
    try:
        return measure(cell, executes, folder)
    finally:
        shutil.rmtree(folder)


def timed(cells: list[tuple[str, int]], args: argparse.Namespace) -> dict[tuple[str, int], dict]:
    """Fills a cache per cell with its own weights, then times each cell warm and cold, interleaved round by round, the
    least of each."""
    warm = {cell: tempfile.mkdtemp(prefix="warm-", dir=args.run_folder) for cell in cells}
    for cell in cells:
        measure(cell, 1, warm[cell])
    got: dict[tuple[str, int], list[dict]] = {}
    for _ in range(args.rounds):
        for cell in cells:
            again, fresh = measure(cell, args.executes, warm[cell]), cold(cell, args.executes, args.run_folder)
            got.setdefault(cell, []).append({**again, "cold": fresh["plan"]})
    keys = ("plan", "execute", "cold")
    return {cell: {**runs[-1], **{key: min(r[key] for r in runs) for key in keys}} for cell, runs in got.items()}


def ms(seconds: float) -> str:
    """A time in ms to 3 significant digits, without an exponent."""
    v = 1e3 * seconds
    return f"{v:.3g}" if v < 1000 else f"{v:.0f}"  # noqa: PLR2004


def least_meeting(errors: dict[int, float], target: float) -> int | None:
    """The least n from which every larger n of the scan meets the target, or None where the largest misses it."""
    found = None
    for n in sorted(errors, reverse=True):
        if errors[n] > target:
            break
        found = n
    return found


def scan(name: str, sizes: list[int]) -> dict[int, float]:
    """The error at each size of the scan, in this process."""
    out = {}
    for n in sizes:
        grid = grid_of(name, n)
        conv = oc.Conv(oc.kernels.abel(), grid)
        out[n] = error_of(conv, conv.execute(np.exp(-(grid.r**2))))
    return out


def by_size(args: argparse.Namespace) -> None:
    cells = [(name, n) for n in args.sizes for name in args.grids]
    got = timed(cells, args)
    print("| grid | n | backend | cold plan (ms) | warm plan (ms) | execute (ms) | error |")
    print("|---|---|---|---|---|---|---|")
    for (name, n), r in ((cell, got[cell]) for cell in cells):
        times = " | ".join(ms(r[key]) for key in ("cold", "plan", "execute"))
        print(f"| {name} | {n} | {r['backend']} | {times} | {r['error']:.1e} |")


def by_accuracy(args: argparse.Namespace) -> None:
    os.environ["OPENCONV_CACHE_DIR"] = tempfile.mkdtemp(prefix="scan-", dir=args.run_folder)
    errors = {name: scan(name, sorted(args.scan)) for name in args.grids}
    chosen = {(name, t): least_meeting(errors[name], t) for name in args.grids for t in args.targets}
    got = timed(sorted({(name, n) for (name, _), n in chosen.items() if n is not None}), args)
    largest = max(args.scan)
    print("| grid | target | n | backend | cold plan (ms) | warm plan (ms) | execute (ms) | error |")
    print("|---|---|---|---|---|---|---|---|")
    for (name, target), n in chosen.items():
        if n is None:
            print(f"| {name} | {target:.0e} | none up to {largest} | - | - | - | - | {errors[name][largest]:.1e} |")
            continue
        r = got[name, n]
        times = " | ".join(ms(r[key]) for key in ("cold", "plan", "execute"))
        print(f"| {name} | {target:.0e} | {n} | {r['backend']} | {times} | {errors[name][n]:.1e} |")


def main() -> None:
    if sys.argv[1:2] == ["--child"]:
        print(json.dumps(child(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))))
        return
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="table", required=True)
    for table, run in (("size", by_size), ("accuracy", by_accuracy)):
        p = sub.add_parser(table)
        p.set_defaults(run=run)
        p.add_argument("--grids", nargs="+", choices=GRIDS, default=list(GRIDS))
        p.add_argument("--rounds", type=int, default=3)
        p.add_argument("--executes", type=int, default=20, help="executes of one column per process")
    sub.choices["size"].add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    sub.choices["accuracy"].add_argument("--targets", type=float, nargs="+", default=list(TARGETS))
    sub.choices["accuracy"].add_argument("--scan", type=int, nargs="+", default=list(SCAN))
    args = parser.parse_args()
    print(f"openConv {oc.__version__}, Python {platform.python_version()}, load average {os.getloadavg()[0]:.2f}")
    with tempfile.TemporaryDirectory(prefix="openconv-tables-") as args.run_folder:
        args.run(args)
    print(f"load average after: {os.getloadavg()[0]:.2f}")


if __name__ == "__main__":
    main()
