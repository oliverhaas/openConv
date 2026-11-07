import math
from fractions import Fraction

import pytest

from openconv._core import Fallback, sites
from openconv._core.sites import ratio_ops
from openconv.weights.problem import tied

CASES = [
    (Fraction(2**62 + 1, 3), Fraction(-(2**61), 7)),
    (Fraction(0.123456789) + 199, Fraction(1, 2**60)),
    (Fraction(2**100 + 1, 2**64), Fraction(-(2**100), 2**64 + 1)),
    (Fraction(10**30) + Fraction(1, 10**12), Fraction(-(10**30))),
    (Fraction(1e-5) + Fraction(0.99999), Fraction(2**70 + 1, 2**70)),
]


def text(x):
    return f"{x.numerator:x}/{x.denominator:x}"


def whole(x):
    return str(x) if -(2**63) < x < 2**63 else "past int64"


def reference(a, b):
    return [
        str(a + b),
        str(a - b),
        str(a * b),
        str((a > b) - (a < b)),
        whole(math.floor(a)),
        whole(math.ceil(a)),
        repr(float(a)),
        str(tied(a)),
        str(1 / a),
        str(a == b),
        str(-a),
    ]


@pytest.mark.parametrize(("a", "b"), CASES)
def test_big_ratios_compute_as_fractions(a, b):
    assert ratio_ops([text(a), text(b)]) == reference(a, b)


@pytest.mark.parametrize(("a", "b"), CASES)
def test_equal_big_ratios_compare_equal(a, b):
    assert ratio_ops([text(a), text(a)])[3] == "0"
    assert ratio_ops([text(a), text(a)])[9] == "True"
    assert ratio_ops([text(b), text(b)])[9] == "True"


def test_a_stale_handle_marks_the_flag():
    a, b = CASES[0]
    assert ratio_ops([text(a), text(b)], stale=True) == ["flag"]


@pytest.mark.parametrize(("cap", "value"), [("MAX_CORE_RATIOS", 1), ("MAX_RATIO_BITS", 64)])
def test_a_full_arena_names_the_cap(monkeypatch, cap, value):
    monkeypatch.setattr(sites, cap, value)
    a, b = CASES[2]
    with pytest.raises(Fallback, match=f"a plan past {cap}"):
        ratio_ops([text(a), text(b)])
