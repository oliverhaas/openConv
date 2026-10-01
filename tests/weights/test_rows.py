"""Weights interpolated in 1/n from the rows against weights solved at n (spec Section 9.3)."""

from fractions import Fraction

import pytest

from openconv.weights import Earlier, Factor, Problem, cache, moments, prefetch, solve, tables, weights
from openconv.weights.routes import CTX, value
from openconv.weights.tables import REFERENCE, ROWS, by_powers, far_points, interpolated, needed, powers, row

HALF = Fraction(1, 2)


def s_plus(k):
    return list(range(-((k - 1) // 2), k // 2 + 1))


FAMILIES = {  # the problem at n steps and theta, the stencil of k nodes, and the tolerance
    "lin": (
        lambda n, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(1, -n), Factor(-HALF, -2 * n))),
        s_plus,
        1e-20,
    ),
    "plain": (lambda n, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(-HALF, -2 * n),)), s_plus, 1e-18),
    "y2": (
        lambda n, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(-2, -n), Factor(-HALF, -2 * n))),
        s_plus,
        1e-17,
    ),
    "end": (
        lambda n, t: Problem(Factor(0), t, (-1,), earlier=(Earlier(Factor(-HALF, -n), (1,), s_plus(6)),)),
        lambda k: list(range(1 - k, 1)),
        1e-17,
    ),
}
SAMPLE = ((1, 10, 19), (32, Fraction(65, 2), 1000, 5000))
FULL = (
    range(1, 20),
    (32, Fraction(65, 2), 33, 37, Fraction(181, 4), 50, 77, 100, 128, 129, 200, 333, 1000, 5000, 100000),
)


def interpolation_error(family, theta, ks, ns):
    """The largest difference over k and n, in units of the largest weight or the far factors at the site."""
    make, stencil, _ = FAMILIES[family]
    problems = [make(n, theta) for n in ns]
    prefetch([row(problems[0], Fraction(i, REFERENCE)) for i in range(ROWS)] + problems)
    worst = 0
    for p in problems:
        far = far_points(p)
        for k in ks:
            direct = solve(moments(p), stencil(k), theta, k)
            unit = max(value(far, CTX.zero), *(abs(d) for d in direct))
            got = interpolated(p, tuple(stencil(k)), k)
            worst = max(worst, max(abs(a - b) for a, b in zip(got, direct, strict=True)) / unit)
    return worst


@pytest.mark.parametrize(("family", "theta"), [("lin", HALF), ("end", 0)])
def test_rows_match_the_solved_weights(family, theta):
    assert interpolation_error(family, theta, *SAMPLE) < FAMILIES[family][2]


@pytest.mark.slow
@pytest.mark.parametrize("theta", [0, HALF])
@pytest.mark.parametrize("family", FAMILIES)
def test_rows_match_the_solved_weights_everywhere(family, theta):
    assert interpolation_error(family, theta, *FULL) < FAMILIES[family][2]


LOGS = {  # far logs, which take their distance as unit in the rows: the problem, the stencil and the tolerance
    "outside": (
        lambda n, t: Problem(Factor(-HALF, logs=1), t, (1,), outside=(Factor(-HALF, -2 * n, logs=2),)),
        s_plus,
        1e-19,
    ),
    "end": (
        lambda n, t: Problem(Factor(0), t, (-1,), earlier=(Earlier(Factor(-HALF, -n, logs=2), (1,), s_plus(6)),)),
        lambda k: list(range(1 - k, 1)),
        1e-18,
    ),
}


@pytest.mark.parametrize("theta", [0, HALF])
@pytest.mark.parametrize("family", LOGS)
def test_rows_with_far_logs_match_the_solved_weights(family, theta):
    """Every tuple of log powers, turned from the distance as unit into unit 1 (spec 9.3)."""
    make, stencil, tolerance = LOGS[family]
    problems = [make(n, theta) for n in SAMPLE[1]]
    prefetch([q for p in problems for q in needed(p)] + [p.reduced(w) for p in problems for w in powers(p)])
    for p in problems:
        for k in SAMPLE[0]:
            got = by_powers(p, tuple(stencil(k)), k)
            direct = {w: solve(moments(p.reduced(w)), stencil(k), theta, k) for w in powers(p)}
            unit = max(abs(value(far_points(p), CTX.zero)), *(abs(d) for ds in direct.values() for d in ds))
            assert max(abs(a - b) for w in direct for a, b in zip(got[w], direct[w], strict=True)) / unit < tolerance


@pytest.mark.parametrize(
    "problem",
    [
        FAMILIES["lin"][0](40, HALF),
        Problem(Factor(-HALF, logs=1), HALF),
        FAMILIES["end"][0](3, 0),
        LOGS["outside"][0](40, HALF),
        LOGS["end"][0](40, 0),
    ],
    ids=["rows", "logs", "solved", "far logs", "far logs at an end"],
)
def test_needed_lists_the_moments_weights_loads(problem, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(tables, "_ROWS", {})
    prefetch(needed(problem))

    def fail(p):
        raise AssertionError(f"not prefetched: {p}")

    monkeypatch.setattr(cache, "work", fail)
    weights(problem, s_plus(6))
