"""Mixed weights of a site (spec Sections 4.3 and 9.4): exact for the smooth part of the data and for each extra family,
on a stencil wider than their conditions, from moments of 40 digits solved at 80."""

import math
from typing import TYPE_CHECKING

import numpy as np

from openconv._core.keys import encode
from openconv.weights import stored
from openconv.weights.cache import moments
from openconv.weights.problem import FORMAT, RULE
from openconv.weights.routes import CTX, DPS, LOCK, Mp
from openconv.weights.solve import mixed, quiet, rows, solver, targets
from openconv.weights.tables import powers, rounded

if TYPE_CHECKING:
    from collections.abc import Sequence
    from fractions import Fraction

    from openconv.weights.problem import Factor, Problem

END = {**dict.fromkeys(range(1, 6), 1), 6: 1.5, 7: 2, 8: 3, 9: 4, 10: 6, 11: 6, 12: 8, 13: 8, 14: 8}
END |= dict.fromkeys(range(15, 20), 12)  # one-sided sites: stencil sizes in multiples of the conditions (check U)
LINE = {**dict.fromkeys(range(1, 8), 1), 8: 1.5, 9: 2, 10: 2, 11: 3, 12: 3, 13: 3, 14: 3}
LINE |= dict.fromkeys(range(15, 20), 6)  # two-sided sites
WIDTHS = (1, 1.5, 2, 3, 4, 6, 8, 12)  # where a width is singular, the next one up serves
GUARD = 1e9  # an amplification of the samples past this leaves fewer than 7 digits: a lower order beats it
EXTRA = 2  # rows of xi^m past k for an absorber at its families, in a pair: one alone is singular round a void node


def size(families: Sequence[Factor], k: int, nodes: Sequence[Fraction], width: float, extra: int = 0) -> int:
    """The stencil size for the conditions on these nodes at a width."""
    return math.ceil(width * len(rows(families, k, nodes, extra)))


def singular(families: Sequence[Factor], k: int, nodes: Sequence[Fraction], extra: int = 0) -> bool:
    """Whether the system of mixed weights on the nodes is singular, at the precision of the solve."""
    with LOCK, CTX.extradps(DPS):
        return solver(rows(families, k, nodes, extra), tuple(nodes), CTX.prec) is None


def singular_key(families: Sequence[Factor], k: int, nodes: Sequence[Fraction], extra: int = 0) -> bytes:
    """The key of a stencil check in the store of solved weights (core design 6.5)."""
    canon = tuple(f.canon() for f in families)
    return encode(("singular", RULE, FORMAT, canon, k, tuple(str(x) for x in nodes), extra))


def stored_singular(families: Sequence[Factor], k: int, nodes: Sequence[Fraction], extra: int = 0) -> bool:
    """singular() from the store, where a record of 1 or 0 keeps it."""
    found = stored.solved(
        singular_key(families, k, nodes, extra),
        lambda: ((int(singular(families, k, nodes, extra)),), np.zeros(0)),
    )
    return bool(found[0][0])


def by_powers(  # noqa: PLR0913
    problem: Problem,
    families: Sequence[Factor],
    stencil: Sequence[int],
    k: int,
    settled: Sequence[Factor] = (),
    *,
    extra: int = 0,
) -> tuple[dict[tuple[int, ...], list[Mp]], float]:
    """The mixed weights of the reduced problems, keyed by their log powers, and their largest amplification: each set
    from the moments of the reduced problem and of it times each family's row, solved with DPS more digits than the
    moments hold (spec 9.4)."""
    nodes = [j + problem.theta for j in stencil]
    conditions = rows([*families, *settled], k, nodes, extra)
    zero, out, amplification = quiet(settled), {}, 0.0
    for p in powers(problem):
        q = problem.reduced(p)
        kinds = dict.fromkeys(f for f, _ in conditions)
        found = {f: moments(q if f is None else q.with_family(f)) for f in kinds if f not in zero}
        found |= {f: (CTX.zero,) * len(found[None]) for f in kinds if f in zero}
        with LOCK:
            with CTX.extradps(DPS):
                sets, amplified = mixed(targets(found, conditions, k), conditions, nodes)
            out[p] = [+d for d in sets]
        amplification = max(amplification, float(amplified))
    return out, amplification


def weights(  # noqa: PLR0913
    problem: Problem,
    families: Sequence[Factor],
    stencil: Sequence[int],
    k: int,
    settled: Sequence[Factor] = (),
    *,
    extra: int = 0,
) -> tuple[dict[tuple[int, ...], np.ndarray], int, float]:
    """The mixed weights rounded to double as tables.scaled: one set per tuple p of powers of the logged factors, the
    power of 2 apart, and their largest amplification of the samples."""
    found, amplification = by_powers(problem, families, stencil, k, settled, extra=extra)
    return *rounded(problem, found), amplification


def key(  # noqa: PLR0913
    problem: Problem,
    families: Sequence[Factor],
    stencil: Sequence[int],
    k: int,
    settled: Sequence[Factor] = (),
    *,
    extra: int = 0,
) -> bytes:
    """The key of the mixed weights of an absorber in the store of solved weights (core design 6.5)."""
    canons = tuple(tuple(f.canon() for f in fs) for fs in (families, settled))
    return encode(("mixed", RULE, FORMAT, problem.canon(), tuple(stencil), k, *canons, extra))


def stored_weights(  # noqa: PLR0913
    problem: Problem,
    families: Sequence[Factor],
    stencil: Sequence[int],
    k: int,
    settled: Sequence[Factor] = (),
    *,
    extra: int = 0,
) -> tuple[dict[tuple[int, ...], np.ndarray], int, float]:
    """weights() from the store: a record of twos, then the sets in the order of powers() and the amplification."""

    def compute() -> tuple[tuple[int], np.ndarray]:
        sets, twos, amplification = weights(problem, families, stencil, k, settled, extra=extra)
        return (twos,), np.concatenate([*(sets[p] for p in powers(problem)), [amplification]])

    (twos,), doubles = stored.solved(key(problem, families, stencil, k, settled, extra=extra), compute)
    sets = doubles[:-1].reshape(-1, len(stencil))
    return dict(zip(powers(problem), sets, strict=True)), twos, float(doubles[-1])


def needed(
    problem: Problem,
    families: Sequence[Factor],
    stencil: Sequence[int],
    k: int,
    settled: Sequence[Factor] = (),
) -> list[Problem]:
    """The problems whose moments weights() loads."""
    nodes = [j + problem.theta for j in stencil]
    zero = quiet(settled)
    kinds = [f for f in dict.fromkeys(f for f, _ in rows([*families, *settled], k, nodes)) if f not in zero]
    return [q if f is None else q.with_family(f) for q in map(problem.reduced, powers(problem)) for f in kinds]
