"""Kernel declarations (spec Section 6.1): factors, terms, supports and the flags checked on samples."""

import re
from decimal import Decimal

import numpy as np
import pytest

from openconv.grids import Log, Uniform
from openconv.kernels import Kernel, Power, Term, log, power
from openconv.kernels.builtin import abel, erdelyi_kober, hilbert, logarithmic, riesz
from openconv.weights.problem import MAX_LOGS

Y = np.array([[0.3], [1.1], [2.0]])
R = np.array([[0.1, 0.7, 1.1, 1.6, 2.4]])


def test_power_is_a_factor_at_a_point():
    f = power(-0.5, at=1.0)
    assert f == Power(-0.5, 1.0, odd=False, logs=0)
    assert np.allclose(f(Y, R), np.abs(R - 1.0) ** -0.5, rtol=1e-15, atol=0)


def test_log_is_power_zero_with_one_log():
    assert log(at=0.5) == power(0, at=0.5, logs=1)
    assert np.allclose(log(at=0.5)(Y, R), np.log(np.abs(R - 0.5)), rtol=1e-15, atol=0)


def test_log_factor_below_a_positive_power_is_0_at_its_point():
    """|d| log^2|d| tends to 0 at d = 0, where the floats give 0 times infinity."""
    r = np.array([[0.1, 0.5, 1.1]])
    expected = np.array([[0.4 * np.log(0.4) ** 2, 0.0, 0.6 * np.log(0.6) ** 2]])
    assert np.allclose(power(1, at=0.5, logs=2)(Y, r), expected, rtol=1e-14, atol=0)


def test_odd_factor_carries_the_sign():
    f = power(0.5, at=1.1, odd=True)
    assert np.allclose(f(Y, R), np.sign(R - 1.1) * np.abs(R - 1.1) ** 0.5, rtol=1e-15, atol=0)


def test_factor_at_a_moving_point():
    f = power(-0.5, at=lambda y: -y, logs=2)
    expected = np.abs(R + Y) ** -0.5 * np.log(np.abs(R + Y)) ** 2
    assert np.allclose(f(Y, R), expected, rtol=1e-14, atol=0)
    assert np.array_equal(f.point(Y), -Y)
    assert np.array_equal(power(1, at=2.0).point(Y), np.full(Y.shape, 2.0))


def test_complex_point_stands_for_the_conjugate_pair():
    s = 0.4 + 0.3j
    pair = ((R - s) * (R - np.conj(s))).real
    assert np.allclose(power(-2, at=s)(Y, R), pair**-1, rtol=1e-14, atol=0)
    assert np.allclose(log(at=s)(Y, R), 0.5 * np.log(pair), rtol=1e-14, atol=0)


def test_an_odd_factor_at_a_callable_complex_point_names_the_point():
    kernel = Kernel(Term(1.0, power(-0.5, at=lambda y: y + 0.5j, odd=True)))
    with pytest.raises(ValueError, match=r"the odd version needs a real point, got 0\.5\+0\.5j at y = 0\.5"):
        kernel(np.array([0.5]), np.array([0.25]))


def test_term_is_the_coefficient_times_its_factors():
    term = Term(lambda _y, _r: 2.0, power(1, at=0), power(-0.5, at=lambda y: y))
    with np.errstate(divide="ignore"):
        expected = 2 * np.abs(R) * np.abs(R - Y) ** -0.5
    assert term(Y, R).shape == (3, 5)
    assert np.allclose(term(Y, R), expected, rtol=1e-15, atol=0)
    assert np.allclose(Term(3.0)(Y, R), 3.0, rtol=0, atol=0)
    assert np.allclose(Term(lambda y, r: y * r)(Y, R), Y * R, rtol=0, atol=0)


def test_kernel_sums_its_terms_within_their_supports():
    kernel = Kernel(
        Term(1.0, power(-0.5, at=lambda y: y)),
        Term(lambda _, r: r, support="all"),
        support="r > y",
    )
    with np.errstate(divide="ignore"):
        expected = np.where(R > Y, np.abs(R - Y) ** -0.5, 0.0) + R
    assert np.allclose(kernel(Y, R), expected, rtol=1e-15, atol=0)
    assert np.all(np.isfinite(kernel(Y, R)))  # the pole at r = y lies outside the support "r > y"
    below = Kernel(Term(1.0), support="r < y")
    assert np.array_equal(below(Y, R), np.where(R < Y, 1.0, 0.0))


def test_kernel_is_value_within_its_support():
    """value gives the kernel, and by_terms the sum of the terms, which T and the sites use near the points."""
    kernel = Kernel(Term(1.0), value=lambda y, r: (r - y) ** 2, support="r < y")
    assert np.allclose(kernel(Y, R), np.where(R < Y, (R - Y) ** 2, 0.0), rtol=1e-15, atol=0)
    assert np.array_equal(kernel.by_terms(Y, R), np.where(R < Y, 1.0, 0.0))
    assert np.array_equal(Kernel(Term(1.0), value=lambda _y, _r: 2.0)(Y, R), np.full((3, 5), 2.0))


def test_true_flags_pass_on_samples():
    y, r = np.linspace(0.05, 2.0, 9), np.linspace(0.02, 2.5, 11)
    Kernel(Term(lambda y, r: np.exp(-((y - r) ** 2))), difference=True).check_flags(y, r)
    abel = Kernel(
        Term(2.0, power(1, at=0), power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)),
        support="r > y",
        homogeneous=0,
    )
    abel.check_flags(y, r)


def test_flags_pass_where_rounding_moves_a_zero_of_the_kernel():
    """Near a zero of the kernel, rounding y - r moves its value by more than the value: that is no mismatch."""
    r = np.arange(61) * 0.1
    Kernel(Term(1.0, log(at=lambda y: y)), difference=True).check_flags(r, r)


@pytest.mark.parametrize("factor", [power(-1, at=lambda y: y, odd=True), log(at=lambda y: y)], ids=["pole", "log"])
def test_difference_flag_passes_where_the_move_rounds_y_minus_r(factor):
    """A true difference kernel passes on samples ten decades apart, mirrored to r < 0 as parity's are."""
    r = np.array([1.0, 1e10])
    y = np.exp(5 * np.log(10) / 799) * r  # half a step of h = 10 ln 10 / 799
    Kernel(Term(1.0, factor), difference=True).check_flags(y, np.concatenate([-r[::-1], r]))


@pytest.mark.parametrize("kernel", [riesz(0.5), hilbert(), logarithmic()], ids=["riesz", "hilbert", "logarithmic"])
def test_difference_flag_passes_on_outputs_closer_to_the_nodes_than_the_move_rounds(kernel):
    """At output_shift 5e-12 the outputs lie 1.25e-13 past the nodes, below the rounding of y + c and r + c."""
    r = Uniform(h=0.025, n=41).r
    kernel.check_flags(r + 0.025 * 5e-12, r)


@pytest.mark.parametrize(
    ("kernel", "grid"),
    [
        (abel(), Uniform(h=1e-3, n=100, start=1e8)),
        (erdelyi_kober(0.5), Uniform(h=1e-2, n=100, start=1e12)),
        (abel(), Log(r0=1.0, h=1e-12, n=100)),
    ],
    ids=["abel-at-1e8", "erdelyi-kober-at-1e12", "abel-at-step-1e-12"],
)
def test_homogeneous_flag_passes_where_r_minus_y_is_small_against_y(kernel, grid):
    """Where r - y is small against y, rounding 1.25 y and 1.25 r moves their difference; 2 y and 2 r are exact."""
    kernel.check_flags(grid.r, grid.r)


@pytest.mark.parametrize(
    ("kernel", "y", "r", "message"),
    [
        (
            Kernel(Term(lambda y, _r: 1 + 3e-6 * np.log(y)), homogeneous=0),
            1.0,
            0.5,
            "homogeneous=0 does not hold: K(1, 0.5) = 1 but K(2, 1) / 2^0 = 1.0000020794415416",
        ),
        (
            Kernel(Term(lambda y, _r: 1 + 1e-5 * y), difference=True),
            1.0,
            0.5,
            "difference=True does not hold: K(1, 0.5) = 1.0000100000000001 but K(1.225, 0.725) = 1.0000122499999999",
        ),
        (
            Kernel(Term(lambda y, _r: y), homogeneous=0),
            1e8,
            1e8 + 1e-3,
            "K(100000000, 100000000.001) = 1e+08 but K(200000000, 200000000.002) / 2^0 = 2e+08",
        ),
    ],
    ids=["homogeneous", "difference", "far-samples"],
)
def test_false_flags_print_apart_what_differs(kernel, y, r, message):
    """Numbers that differ but tie in 6 digits print with 17: the two values, and y and r."""
    with pytest.raises(ValueError, match=re.escape(message)):
        kernel.check_flags(np.array([y]), np.array([r]))


@pytest.mark.parametrize(
    ("kernel", "message"),
    [
        (Kernel(Term(lambda y, r: np.exp(-(y**2) - r**2)), difference=True), "difference=True does not hold"),
        (Kernel(Term(1.0, power(-0.5, at=lambda y: y)), homogeneous=0), "homogeneous=0 does not hold"),
    ],
)
def test_false_flags_are_named(kernel, message):
    with pytest.raises(ValueError, match=message):
        kernel.check_flags(np.linspace(0.05, 2.0, 9), np.linspace(0.02, 2.5, 11))


@pytest.mark.parametrize(
    ("make", "args", "kwargs", "error", "message"),
    [
        (power, (np.nan,), {"at": 0}, ValueError, "alpha must be a finite real number"),
        (power, (1j,), {"at": 0}, ValueError, "alpha must be a finite real number"),
        (power, (True,), {"at": 0}, ValueError, "alpha must be a finite real number, got True"),
        (power, (10**400,), {"at": 0}, ValueError, "alpha lies beyond the range of float64"),
        (power, (1,), {"at": "y"}, TypeError, "at must be a number or a callable"),
        (power, (1,), {"at": True}, TypeError, "at must be a number or a callable of y, got True"),
        (power, (1,), {"at": np.inf}, ValueError, "at must be finite"),
        (power, (1,), {"at": -(10**400)}, ValueError, "at lies beyond the range of float64"),
        (power, (-1,), {"at": 1j, "odd": True}, ValueError, "the odd version needs a real point"),
        (power, (1,), {"at": 0, "odd": "no"}, TypeError, "odd must be True or False, got 'no'"),
        (power, (1,), {"at": 0, "logs": -1}, ValueError, "logs must be an integer from 0 to 10, got -1"),
        (power, (1,), {"at": 0, "logs": 1.5}, ValueError, "logs must be an integer from 0 to 10, got 1.5"),
        (power, (1,), {"at": 0, "logs": 11}, ValueError, "logs must be an integer from 0 to 10, got 11"),
        (power, (1,), {"at": 0, "logs": 10**400}, ValueError, "logs must be an integer from 0 to 10"),
        (Term, (1.0, "r"), {}, TypeError, "factors of a term must come from power"),
        (Term, (1j,), {}, ValueError, "coefficient must be a real number or a callable"),
        (Term, (True,), {}, ValueError, "coefficient must be a real number or a callable of \\(y, r\\), got True"),
        (Term, (10**400,), {}, ValueError, "the coefficient lies beyond the range of float64"),
        (Term, (Decimal("2.5"),), {}, ValueError, r"got Decimal\('2\.5'\) \(a real number is .* or Decimal\)$"),
        (Term, (1.0,), {"support": "r >= y"}, ValueError, "support must be"),
        (Term, (1.0, *(power(1, at=m) for m in range(17))), {}, ValueError, "a term takes at most 16 factors, got 17"),
        (Kernel, (), {}, ValueError, "a kernel needs at least one term"),
        (Kernel, (lambda _y, _r: 1.0,), {}, TypeError, "the terms of a kernel must come from Term"),
        (Kernel, (Term(1.0),), {"value": 1.0}, TypeError, "value must be a callable"),
        (Kernel, (Term(1.0),), {"support": "left"}, ValueError, "support must be"),
        (Kernel, (Term(1.0),) * 1001, {}, ValueError, "a kernel takes at most 1000 terms, .* got 1001"),
        (Kernel, (Term(1.0),), {"difference": 1}, TypeError, "difference must be True or False"),
        (Kernel, (Term(1.0),), {"homogeneous": np.inf}, ValueError, "homogeneous must be None or a finite real"),
        (Kernel, (Term(1.0),), {"homogeneous": 10**400}, ValueError, "homogeneous lies beyond the range of float64"),
        (
            Kernel,
            (Term(1.0),),
            {"homogeneous": 1 + 0j},
            ValueError,
            r"real number, got \(1\+0j\) \(a real number is .* or Decimal\)$",
        ),
    ],
)
def test_declarations_reject(make, args, kwargs, error, message):
    with pytest.raises(error, match=message):
        make(*args, **kwargs)


def test_power_takes_up_to_10_log_factors():
    assert power(-0.5, at=0, logs=MAX_LOGS).logs == MAX_LOGS == 10


def test_flags_take_numpy_booleans():
    assert power(-1, at=0, odd=np.True_).odd is True
    assert Kernel(Term(1.0), difference=np.True_).difference is True


def test_coefficient_must_return_real_values():
    with pytest.raises(ValueError, match="kernels are real"):
        Term(lambda y, _r: 1j * y)(Y, R)


def test_value_must_return_real_values():
    with pytest.raises(ValueError, match="value returned complex values, but kernels are real"):
        Kernel(Term(1.0), value=lambda y, r: (r - y) * 1j)(Y, R)
