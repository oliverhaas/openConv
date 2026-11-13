"""The solved weights that ship with the package (core design 6.5): python -m openconv.weights.solved writes them."""

import sys
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from openconv._core.store import write
from openconv.trapezoid import Sites
from openconv.weights import cache, shipped, stored, tables

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

    Compute = Callable[[], tuple[tuple[int, ...], np.ndarray]]


def records(sites: Sites) -> dict[bytes, Compute]:
    """The records of the sites that ship, by key: the spacing of every problem with far points, the rows of every
    family, one site's too, and the weights of the problems whose moments ship, near reduced ones too. Mixed weights
    are not stored."""
    rows = {
        (tables.family(g.problem), g.offsets): g
        for g in sites.groups.values()
        if (g.rows or g.direct) and not g.families
    }
    out: dict[bytes, Compute] = {}
    for g in sites.groups.values():
        if tables.far_points(g.problem):
            key = tables.spacing_key(g.problem)
            out[key] = partial(tables.solved_spacing, g.problem, key)
    for g in rows.values():
        for q in tables.far_reduced(g.problem):
            key = tables.rows_key(q, g.offsets, len(g.offsets))
            out[key] = partial(tables.solved_rows, q, g.offsets, len(g.offsets))
        for q in tables.near_reduced(g.problem):
            if all(m.key in cache.packaged() for m in tables.needed(q)):
                key = tables.weights_key(q, g.offsets, len(g.offsets))
                out[key] = partial(tables.solved_weights, q, g.offsets, len(g.offsets))
    for g in sites.groups.values():
        if g.rows or g.direct or g.families:
            continue
        if all(q.key in cache.packaged() for q in tables.needed(g.problem)):
            key = tables.weights_key(g.problem, g.offsets, len(g.offsets))
            out[key] = partial(tables.solved_weights, g.problem, g.offsets, len(g.offsets))
    return out


def table(n: int = shipped.N, h: float = shipped.STEP) -> dict[bytes, Compute]:
    """The records of the cases of shipped.problems(): every kernel of CASES on each of its grids of n nodes and step h
    and at each of its thetas, at ORDER."""
    out = {}
    for kernel, names, thetas in shipped.CASES.values():
        for name in names:
            for theta in thetas:
                out |= records(Sites(kernel, shipped.GRIDS[name](n, h), order=shipped.ORDER, theta=theta))
    return out


def main(path: Path) -> None:
    """Solves the records of table() and writes them to path."""
    start = time.perf_counter()
    found = table()
    write(path, [(key, *compute()) for key, compute in sorted(found.items())])
    print(f"{len(found)} records in {time.perf_counter() - start:.1f} s to {path}")  # noqa: T201


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name(stored.SOLVED))
