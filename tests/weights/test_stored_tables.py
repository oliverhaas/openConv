"""Criterion 1: the engine regenerates every stored table for k = 1 to 19 (spec Sections 3 and 9.6)."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from openconv.weights import Earlier, Factor, Problem, moments, prefetch, solve
from openconv.weights.routes import CTX

DATA = Path(__file__).parent.parent / "data"
ORDERS = range(1, 20)
SAMPLE_ORDERS = (2, 19)
HALF = Fraction(1, 2)
FAMILIES = {
    "lin": ("openabel/coeffs_inv_sqrt_diff_sq_lin_sing", lambda nu: (Factor(1, -nu), Factor(-HALF, -2 * nu))),
    "plain": ("openabel/coeffs_inv_sqrt_diff_sq_sing", lambda nu: (Factor(-HALF, -2 * nu),)),
    "y2": ("openabel/coeffs_inv_sqrt_diff_sq_y2_over_r2_sing", lambda nu: (Factor(-2, -nu), Factor(-HALF, -2 * nu))),
}


def s_plus(k):
    return list(range(-((k - 1) // 2), k // 2 + 1))


def s_minus(k):
    return list(range(-(k // 2), (k - 1) // 2 + 1))


def load(name, k):
    return np.load(DATA / f"{name}_{k:02d}.npy")


def weights(problem, stencil):
    return solve(moments(problem), stencil, problem.theta)


def assert_row(got, row):
    """The weights rounded to double equal the stored row; entries stored as 0 or below 1e-150 are below 1e-40."""
    assert len(got) == len(row)
    for d, x in zip(got, row, strict=True):
        if abs(x) < 1e-150:
            assert abs(d) < 1e-40
        else:
            assert float(d) == x


def abel(family, nu):
    """An Abel family at the gap nu = y/h: x^(-1/2) at the site and the outside points of the family."""
    return Problem(Factor(-HALF), 0, (1,), outside=FAMILIES[family][1](nu))


def abel_row(family, nu, k):
    """A row of an Abel table at the gap nu: the rule, except the notebook's constructions at small gaps."""
    if family == "y2" and nu == 0:
        return [CTX.one if j == 0 else CTX.zero for j in s_plus(k)]
    d = weights(abel(family, nu), s_plus(k))
    return [nu**2 * x for x in d] if family == "y2" else d


def min_norm_row(n, k):
    """The notebook's plain rows for n <= k // 2: minimum norm in the basis (n + xi)^i, i = 1, ..., k - 1."""
    if k == 1:
        return [CTX.zero]
    if n == 0:
        z = [CTX.zeta(1 - i) for i in range(1, k)]
    else:
        zq = moments(abel("plain", n))
        z = [CTX.fsum(CTX.binomial(i, q) * CTX.mpf(n) ** (i - q) * zq[q] for q in range(i + 1)) for i in range(1, k)]
    a = CTX.matrix([[CTX.mpf(n + j) ** i for j in s_plus(k)] for i in range(1, k)])
    return list(a.T * CTX.lu_solve(a * a.T, CTX.matrix([-x for x in z])))


def small_problems(family, gaps):
    return [abel(family, nu) for nu in gaps if not (nu == 0 and family != "lin")]


def check_small(family, rows, k, *, half_shift=False):
    suffix = "_small_half_shift" if half_shift else "_small"
    table = load(FAMILIES[family][0] + suffix, k)
    for n in rows:
        nu = n + HALF if half_shift else Fraction(n)
        if family == "plain" and not half_shift and n <= k // 2:
            got, row = min_norm_row(n, k), table[n]
            assert np.max(np.abs(np.array([float(x) for x in got]) - row)) <= 3e-16 * np.max(np.abs(row))
        else:
            assert_row(abel_row(family, nu, k), table[n])


def large_scale(family, n):
    root = CTX.sqrt(2 * CTX.mpf(n))
    return {"lin": 2 / root, "plain": root, "y2": CTX.mpf(n) ** 2 * root}[family]


def check_large(family, rows, k):
    table = load(FAMILIES[family][0] + "_large", k)
    for i in rows:
        if i == 0:
            assert_row(weights(Problem(Factor(-HALF), 0, (1,)), s_plus(k)), table[0])
            continue
        n = Fraction(32768, i)
        d = weights(abel(family, n), s_plus(k))
        scale = large_scale(family, n.numerator / CTX.mpf(n.denominator))
        assert_row([scale * x for x in d], table[i])


def nonsing(big_n, k):
    """A grid end N steps from the point of x^(-1/2), after the point's own correction; row 0 the regular end."""
    if big_n == 0:
        return Problem(Factor(0), 0, (-1,))
    return Problem(Factor(0), 0, (-1,), earlier=(Earlier(Factor(-HALF, -big_n), (1,), s_plus(k)),))


def nonsing_row(big_n, k):
    """sqrt(N) d - delta_j0 / 2 on S-, the stored form of the nonsing tables."""
    d = weights(nonsing(big_n, k), s_minus(k))
    root = CTX.sqrt(big_n.numerator / CTX.mpf(big_n.denominator)) if big_n else CTX.one
    return [root * x - (CTX.one / 2 if j == 0 else 0) for x, j in zip(d, s_minus(k), strict=True)]


def check_nonsing(rows, k, *, large=False):
    table = load("openabel/coeffs_inv_sqrt_nonsing_" + ("large" if large else "small"), k)
    for i in rows:
        big_n = (Fraction(32512, i) if i else Fraction(0)) if large else Fraction(i + 1)
        assert_row(nonsing_row(big_n, k), table[i])


def check_universal(k):
    d = weights(Problem(Factor(-HALF), 0, (1,)), s_minus(k))
    assert_row(d, load("openabel/coeffs_inv_sqrt_sing", k))
    d = weights(Problem(Factor(0), 0, (1,)), s_plus(k))[::-1]
    smooth = np.array([float(x - (CTX.one / 2 if j == 0 else 0)) for x, j in zip(d, s_minus(k), strict=True)])
    for name in ("coeffs_smooth_", "coeffs_smooth_halfShift"):
        stored = np.load(DATA / "openconv_2020" / f"{name}{k:02d}.npy")
        assert np.max(np.abs(smooth - stored)) <= 2e-17


SMALL_SAMPLE = (0, 1, 2, 9, 10, 29, 30, 128)
LARGE_SAMPLE = (0, 1, 7, 256)
NONSING_SAMPLE = (0, 1, 22, 29, 126)


@pytest.mark.parametrize("k", SAMPLE_ORDERS)
def test_universal_tables(k):
    check_universal(k)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("k", SAMPLE_ORDERS)
def test_small_tables_sample(family, k):
    prefetch(small_problems(family, [Fraction(n) for n in SMALL_SAMPLE]))
    prefetch(small_problems(family, [n + HALF for n in SMALL_SAMPLE]))
    check_small(family, SMALL_SAMPLE, k)
    check_small(family, SMALL_SAMPLE, k, half_shift=True)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("k", SAMPLE_ORDERS)
def test_large_tables_sample(family, k):
    check_large(family, LARGE_SAMPLE, k)


@pytest.mark.parametrize("k", SAMPLE_ORDERS)
def test_nonsing_tables_sample(k):
    prefetch([nonsing(Fraction(i + 1), k) for i in NONSING_SAMPLE])
    check_nonsing(NONSING_SAMPLE, k)
    check_nonsing(LARGE_SAMPLE, k, large=True)


@pytest.mark.slow
def test_universal_tables_all_orders():
    for k in ORDERS:
        check_universal(k)


@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
def test_small_tables_all(family):
    prefetch(small_problems(family, [Fraction(n) for n in range(129)] + [n + HALF for n in range(129)]))
    for k in ORDERS:
        check_small(family, range(129), k)
        check_small(family, range(129), k, half_shift=True)


@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
def test_large_tables_all(family):
    prefetch(abel(family, Fraction(32768, i)) for i in range(1, 257))
    for k in ORDERS:
        check_large(family, range(257), k)


@pytest.mark.slow
def test_nonsing_tables_all():
    prefetch([nonsing(Fraction(n), 1) for n in range(1, 128)] + [nonsing(Fraction(32512, i), 1) for i in range(1, 257)])
    for k in ORDERS:
        check_nonsing(range(127), k)
        check_nonsing(range(257), k, large=True)
