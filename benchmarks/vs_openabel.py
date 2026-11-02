"""openConv's plans and execute against openAbel's (compiled-core design, Sections 3 and 8), each in a fresh process.

Usage: python benchmarks/vs_openabel.py [--rounds 3] [--sizes 2000 10000] [--cases 12:0 12:0.5 13:0.5]
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

L = 3.0  # openAbel's grid r_i = (i + shift) h ends at r = L
MODES = {"12": -1, "13": 2}  # openAbel's modes of kernels 12 and 13
GOAL = 3.0  # design Section 3: plans and execute take at most 3 times openAbel's


def child(args: argparse.Namespace) -> dict[str, float | str]:
    """The first plan of this process, the best of the later plans and the best execute of one column, in seconds."""
    import numpy as np

    side, name, shift, n = args.child[0], args.child[1], float(args.child[2]), int(args.child[3])
    h = L / (n - 1 + shift)
    f = np.exp(-(((shift + np.arange(n)) * h) ** 2))
    if side == "openabel":
        import openabel

        def plan():  # noqa: ANN202
            return openabel.Abel(n, MODES[name], shift, h, method=3, order=6)
    else:
        import openconv as oc

        kernel = {"12": oc.kernels.abel, "13": oc.kernels.abel_inverse_kernel}[name]
        grid = oc.grids.Uniform(h=h, n=n, start=shift * h)

        def plan():  # noqa: ANN202
            return oc.Conv(kernel(), grid, order=6)

    times = []
    for _ in range(1 + args.plans):
        start = time.perf_counter()
        made = plan()
        times.append(time.perf_counter() - start)
    best = math.inf
    for _ in range(args.executes):
        start = time.perf_counter()
        made.execute(f)
        best = min(best, time.perf_counter() - start)
    planner = "openAbel"
    if side == "openconv":
        planner = next(line for line in made.summary().splitlines() if line.startswith("planner: "))
    return {"first": times[0], "later": min(times[1:]), "execute": best, "planner": planner.removeprefix("planner: ")}


def measure(side: str, case: tuple[str, str], n: int, args: argparse.Namespace, cache: str | None = None) -> dict:
    """One child process, with the cache folder given or the user's, and its result from the last line it prints."""
    env = dict(os.environ)
    if cache is not None:
        env["OPENCONV_CACHE_DIR"] = cache
    command = [sys.executable, __file__, "--child", side, *case, str(n)]
    command += ["--plans", str(args.plans), "--executes", str(args.executes)]
    out = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.splitlines()[-1])


def cold(case: tuple[str, str], n: int, args: argparse.Namespace) -> dict:
    """openConv in a process whose cache folder is new and empty, so that it reads the shipped tables only."""
    folder = tempfile.mkdtemp(prefix="openconv-cold-")
    try:
        return measure("openconv", case, n, args, folder)
    finally:
        shutil.rmtree(folder)


def least(rounds: list[dict]) -> dict:
    """The least time of each field over the rounds, and the planner of the last round."""
    return {key: min(r[key] for r in rounds) if key != "planner" else rounds[-1][key] for key in rounds[0]}


def table(args: argparse.Namespace) -> None:
    """Fills the user's cache, times the cases interleaved round by round, and prints the rows and the goals."""
    cases = [tuple(case.split(":")) for case in args.cases]
    print(f"load average before: {os.getloadavg()[0]:.2f}")
    print(f"warm cache: {os.environ.get('OPENCONV_CACHE_DIR') or 'the user cache directory'}; cold: a new folder each")
    for n in args.sizes:
        for case in cases:
            measure("openconv", case, n, args)
    got = {}
    for _ in range(args.rounds):
        for n in args.sizes:
            for case in cases:
                for column, run in (("openabel", "openabel"), ("warm", "openconv"), ("cold", None)):
                    result = cold(case, n, args) if run is None else measure(run, case, n, args)
                    got.setdefault((case, n, column), []).append(result)
    print("kernel shift n | openAbel plan execute | openConv first later cold execute | planner | ratios")
    worst, coldest = (0.0, None), (0.0, None)
    for n in args.sizes:
        for case in cases:
            a, w, c = (least(got[case, n, column]) for column in ("openabel", "warm", "cold"))
            ratios = (
                w["first"] / a["later"],
                w["later"] / a["later"],
                c["first"] / a["later"],
                w["execute"] / a["execute"],
            )
            planner = w["planner"] if c["planner"] == w["planner"] else f"{w['planner']}, cold {c['planner']}"
            times = " ".join(f"{1e3 * x:.2f}" for x in (w["first"], w["later"], c["first"], w["execute"]))
            print(
                f"{case[0]} {case[1]} {n} | {1e3 * a['later']:.2f} {1e3 * a['execute']:.2f} | {times} | {planner} | "
                + " ".join(f"{r:.2f}" for r in ratios),
            )
            worst = max(worst, (max(ratios[0], ratios[1], ratios[3]), f"{case[0]} {case[1]} {n}"), key=lambda x: x[0])
            coldest = max(coldest, (ratios[2], f"{case[0]} {case[1]} {n}"), key=lambda x: x[0])
    verdict = "met" if worst[0] <= GOAL else f"missed, largest ratio {worst[0]:.2f} at {worst[1]}"
    print(f"goals 1 and 2: {verdict}")
    print(f"goal 3: largest cold ratio {coldest[0]:.2f} at {coldest[1]}")
    print(f"load average after: {os.getloadavg()[0]:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2000, 10_000])
    parser.add_argument("--cases", nargs="+", default=["12:0", "12:0.5", "13:0.5"], help="kernel:shift")
    parser.add_argument("--plans", type=int, default=3, help="later plans per process")
    parser.add_argument("--executes", type=int, default=20, help="executes of one column per process")
    parser.add_argument("--child", nargs=4, metavar=("SIDE", "KERNEL", "SHIFT", "N"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(child(args)))
    else:
        table(args)


if __name__ == "__main__":
    main()
