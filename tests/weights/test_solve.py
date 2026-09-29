"""Weights from moments (spec Section 4.1): exact on polynomials, minimum-norm on wide stencils."""

from fractions import Fraction

import numpy as np
import pytest

from openconv.weights import Factor, Problem, moments, solve
from openconv.weights.routes import CTX, num

THIRD = Fraction(1, 3)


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
