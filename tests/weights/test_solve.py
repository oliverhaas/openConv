"""Weights from moments (spec Section 4.1): exact on polynomials, minimum-norm on wide stencils."""

import contextlib
import importlib
import os
import threading
import time
from fractions import Fraction

import numpy as np
import pytest
from mpmath.libmp import from_man_exp

from openconv._core import moments as core
from openconv.weights import Factor, Problem, moments, routes, solve
from openconv.weights.routes import CTX, num
from openconv.weights.solve import CHECK, MOVED, rows, solver

THIRD, HALF = Fraction(1, 3), Fraction(1, 2)
PREC, MIXED_PREC = 136, 269
PLAIN = {
    "square": (range(-2, 4), THIRD, 6),
    "minimum norm": (range(-4, 4), THIRD, 4),
    "one-sided": (range(1, 13), Fraction(0), 12),
}
MIXED = {
    "square family": (Factor(HALF), 4, range(10), HALF, 2),
    "logs and units": (Factor(-HALF, at=THIRD, logs=1, unit=2), 3, range(-6, 6), Fraction(0), 0),
    "odd": (Factor(HALF, at=Fraction(1, 4), odd=True), 4, range(-6, 6), Fraction(0), 0),
    "lifted": (Factor(-HALF, at=1, lift=HALF), 4, range(-6, 6), Fraction(0), 0),
    "positive exponent on a node": (Factor(Fraction(3, 2), at=2), 4, range(8), Fraction(0), 0),
}
ONE = ((None, 0),)
PATHS = {"compiled": contextlib.nullcontext, "reference": routes.reference}
solving = importlib.import_module("openconv.weights.solve")


@pytest.fixture(scope="module")
def z():
    """The moments of a one-sided site with theta = 1/3, from the session's cache (tests/conftest.py)."""
    return moments(Problem(Factor(-THIRD), THIRD, (1,)))


def conditions(d, stencil, k):
    return [CTX.fsum(x * num(j + THIRD) ** m for x, j in zip(d, stencil, strict=True)) for m in range(k)]


def test_weights_are_exact_on_polynomials_below_k(z):
    stencil = range(-2, 4)
    got = conditions(solve(z, stencil, THIRD), stencil, 6)
    assert max(abs(c + m) / abs(m) for c, m in zip(got, z[:6], strict=True)) < 1e-35


def test_a_wide_stencil_gives_the_minimum_norm_weights(z):
    stencil = range(-4, 4)
    d = solve(z, stencil, THIRD, 4)
    assert max(abs(c + m) / abs(m) for c, m in zip(conditions(d, stencil, 4), z[:4], strict=True)) < 1e-35
    a = np.array([[float(j + THIRD) ** m for j in stencil] for m in range(4)])
    least = np.linalg.lstsq(a, [-float(m) for m in z[:4]], rcond=None)[0]
    assert np.allclose([float(x) for x in d], least, rtol=1e-10, atol=0)


@pytest.mark.parametrize(
    ("stencil", "k", "message"),
    [([0, 0, 1], None, "distinct"), ([0, 1], 0, "k must"), ([0, 1], 3, "k must")],
)
def test_solve_rejects(z, stencil, k, message):
    with pytest.raises(ValueError, match=message):
        solve(z, stencil, THIRD, k)


def worst(got, reference):
    return max(abs(a - b) / max(abs(b), CTX.mpf(10) ** -30) for a, b in zip(got, reference, strict=True))


def parts(conditions):
    return tuple((None if f is None else (f.at, f.alpha, f.logs, f.unit, f.lift, f.odd), m) for f, m in conditions)


def pairs(z):
    return [(-man if sign else man, exp) for sign, man, exp, _ in (x._mpf_ for x in z)]


def numbers(found):
    return [CTX.make_mpf(from_man_exp(m, e)) for m, e in found]


def right_side(n):
    return [CTX.mpf((-1) ** i) / (i + 2) for i in range(n)]


def mixed_case(name):
    family, k, stencil, theta, extra = MIXED[name]
    nodes = tuple(j + theta for j in stencil)
    return rows([family], k, nodes, extra), nodes


def mixed_system(name):
    conditions, nodes = mixed_case(name)
    return core.system(parts(conditions), nodes, MIXED_PREC, CHECK, MOVED), len(conditions)


def plain_reference(z, stencil, theta, k, prec):
    with routes.reference(), CTX.workprec(prec):
        return solve(z, stencil, theta, k)


def mixed_reference(conditions, nodes, z, prec):
    with routes.reference(), CTX.workprec(prec):
        found = solver(conditions, nodes, prec)
        assert found is not None
        return found(z)


@pytest.mark.parametrize("name", PLAIN)
def test_compiled_plain_systems_meet_mpmath(name):
    stencil, theta, k = PLAIN[name]
    z = right_side(k)
    found = core.system(tuple((None, m) for m in range(k)), tuple(j + theta for j in stencil), PREC, 0, 0.0)
    assert found is not None
    got = numbers(found.solve(pairs(z)))
    want, exact = (plain_reference(z, stencil, theta, k, p) for p in (PREC, PREC + 64))
    assert worst(got, exact) <= max(4 * worst(want, exact), CTX.mpf(2) ** (10 - PREC))


@pytest.mark.parametrize("name", MIXED)
def test_compiled_mixed_systems_meet_mpmath(name):
    conditions, nodes = mixed_case(name)
    found, n = mixed_system(name)
    z = right_side(n)
    got = numbers(found.solve(pairs(z)))
    want, exact = (mixed_reference(conditions, nodes, z, p) for p in (MIXED_PREC, MIXED_PREC + 64))
    assert worst(got, exact) <= max(4 * worst(want, exact), CTX.mpf(2) ** (10 - MIXED_PREC))


@pytest.mark.parametrize(
    ("at", "k", "nodes", "extra", "expected"),
    [
        (Fraction(1), 2, range(-1, 3), 0, False),
        (HALF, 3, range(-2, 4), 0, True),
        (HALF, 5, range(-5, 7), 2, True),
    ],
)
def test_system_tells_singular_systems_from_regular_ones(at, k, nodes, extra, expected):
    nodes = tuple(Fraction(j) for j in nodes)
    conditions = parts(rows([Factor(HALF, at=at)], k, nodes, extra))
    assert (core.system(conditions, nodes, MIXED_PREC, CHECK, MOVED) is None) is expected


def test_system_rejects_a_node_on_a_singular_point():
    conditions = parts(((Factor(-HALF, at=1), 0),))
    with pytest.raises(ValueError, match="weight is infinite"):
        core.system(conditions, (Fraction(0), Fraction(1)), MIXED_PREC, CHECK, MOVED)


def test_system_of_a_zero_row_is_none():
    assert core.system(((None, 1),), (Fraction(0),), MIXED_PREC, CHECK, MOVED) is None


@pytest.mark.parametrize(
    ("conditions", "nodes", "prec", "message"),
    [
        (ONE, (Fraction(0),), 1, "precision"),
        (ONE, (Fraction(0),), core.MAX_PREC + 1, "precision"),
        (((None, 0), (None, 1)), (Fraction(0),), PREC, "rows"),
        (ONE, tuple(Fraction(j) for j in range(core.MAX_SYSTEM + 1)), PREC, "nodes"),
        (((None, -1),), (Fraction(0),), PREC, "power"),
        (((None, core.MAX_SYSTEM + 1),), (Fraction(0),), PREC, "power"),
    ],
)
def test_system_rejects(conditions, nodes, prec, message):
    with pytest.raises(ValueError, match=message):
        core.system(conditions, nodes, prec, 0, 0.0)


def test_system_solve_rejects_a_wrong_count_of_pairs():
    found = core.system(ONE, (Fraction(1),), PREC, 0, 0.0)
    assert found is not None
    with pytest.raises(ValueError, match="pairs"):
        found.solve([(1, 0), (1, 0)])


def test_systems_give_the_same_bits_from_threads():
    found, n = mixed_system("square family")
    z = pairs(right_side(n))
    results = []

    def run():
        results.extend(mixed_system("square family")[0].solve(z) for _ in range(20))

    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [found.solve(z)] * 80


@pytest.mark.parametrize("path", PATHS.values(), ids=PATHS)
def test_a_zero_row_is_singular_on_both_paths(path):
    with path():
        assert solver(((None, 1),), (Fraction(0),), PREC) is None


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference solves every system")
def test_compiled_solve_rejects_a_moment_that_is_not_finite(z):
    with pytest.raises(ArithmeticError, match="not finite"):
        solve([CTX.inf, *z[1:6]], range(-2, 4), THIRD)


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference solves every system")
def test_reference_takes_the_mpmath_systems():
    conditions, nodes = mixed_case("square family")
    with routes.reference():
        assert isinstance(solver(conditions, nodes, MIXED_PREC), solving.Solver)
    assert isinstance(solver(conditions, nodes, MIXED_PREC), solving.Compiled)


def test_compiled_systems_are_faster():
    conditions, nodes = mixed_case("square family")
    z = right_side(len(conditions))

    def best(build):
        times = []
        for _ in range(3):
            start = time.perf_counter()
            with CTX.workprec(MIXED_PREC):
                build()(z)
            times.append(time.perf_counter() - start)
        return min(times)

    fast = best(lambda: solving.compiled.__wrapped__(conditions, nodes, MIXED_PREC, CHECK))
    slow = best(lambda: solving.factored.__wrapped__(conditions, nodes, MIXED_PREC))
    assert slow >= 10 * fast
