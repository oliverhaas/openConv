"""Mixed weights of extra families of the data (spec Sections 4.3 and 9.4)."""

from fractions import Fraction

import pytest

from openconv.weights import Factor, Problem, mixed, moments
from openconv.weights.routes import CTX, num, value

HALF = Fraction(1, 2)
K = 4


@pytest.mark.parametrize(
    ("at", "k", "nodes", "extra", "expected"),
    [
        (Fraction(1), 2, range(-1, 3), 0, False),  # two rows tie for the pivot: rounding picks either
        (Fraction(1, 2), 3, range(-2, 4), 0, True),  # symmetric nodes: four even rows, three even dimensions
        (Fraction(1, 2), 5, range(-5, 7), 2, True),  # seven even rows, six even dimensions, and no pivot is zero
    ],
)
def test_singular_tells_singular_systems_from_regular_ones(at, k, nodes, extra, expected):
    family = Factor(Fraction(1, 2), at=at)
    assert mixed.singular([family], k, [Fraction(j) for j in nodes], extra) is expected


@pytest.mark.parametrize(("families", "settled", "extra"), [((Factor(HALF),), (), 2), ((), (Factor(HALF),), 0)])
def test_mixed_weights_meet_each_row(families, settled, extra):
    """A grid end at the family's point, between nodes: exact for the smooth part below k and for the family, zero on
    the extra rows of xi^m, and zero on the rows of a family that earlier sites settled."""
    site = Problem(Factor(0), HALF, (1,))
    stencil = range(10)
    d = mixed.by_powers(site, families, stencil, K, settled, extra=extra)[0][()]
    nodes = [num(j + HALF) for j in stencil]
    smooth, family = moments(site), moments(site.with_family(Factor(HALF)))
    for m in range(K + extra):
        target = -smooth[m] if m < K else 0
        assert abs(CTX.fsum(w * x**m for w, x in zip(d, nodes, strict=True)) - target) < 1e-30
    for m in range(K):
        target = -family[m] if families else 0
        got = CTX.fsum(w * value([Factor(HALF)], x) * x**m for w, x in zip(d, nodes, strict=True))
        assert abs(got - target) < 1e-30
