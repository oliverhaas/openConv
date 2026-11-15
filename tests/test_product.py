import re

import numpy as np
import pytest
from scipy.special import k1

import openconv as oc
from openconv.kernels import Sampled
from openconv.product import Kappa
from openconv.trapezoid import EPS

FAMILY = oc.Form(extra=[oc.power(2, at=0, logs=1)])
SINH = oc.grids.Sinh(r0=0.5, h=1 / 64, n=365)  # to r = 73


def ga(x: np.ndarray) -> np.ndarray:
    """2 x K1(x), the Abel transform of e^-r, with its limit 2 at x = 0."""
    x = np.abs(x)
    return np.where(x > 0, 2 * x * k1(np.where(x > 0, x, 1.0)), 2.0)


@pytest.mark.parametrize(
    ("kwargs", "error", "words"),
    [
        ({"homogeneous": 0.0}, NotImplementedError, "M8"),
        ({"difference": True, "support": "r > y"}, NotImplementedError, "M8"),
        ({"difference": True, "values": np.ones(5)}, ValueError, "samples"),
        (
            {"difference": True, "parity": "even", "grid": oc.grids.Uniform(h=0.1, n=21, start=-1.0)},
            ValueError,
            "x >= 0",
        ),
        ({"difference": True, "grid": "own"}, TypeError, "grid"),
    ],
)
def test_sampled_on_its_own_grid_checks_its_arguments(kwargs, error, words):
    arguments = {"values": np.exp(-np.arange(21) / 10), "grid": oc.grids.Uniform(h=0.1, n=21, start=0.0), **kwargs}
    with pytest.raises(error, match=words):
        Sampled(arguments.pop("values"), **arguments)


def test_sampled_on_its_own_grid_keeps_the_grid():
    grid = oc.grids.Uniform(h=0.1, n=21, start=0.0)
    assert Sampled(np.exp(-grid.r), grid=grid).grid is grid
    assert Sampled(np.ones(5)).grid is None


def test_sampled_on_its_own_grid_binds_to_no_plan_grid():
    grid = oc.grids.Uniform(h=0.1, n=21, start=0.0)
    with pytest.raises(TypeError, match="product route"):
        Sampled(np.exp(-grid.r), grid=grid).bind(grid, 0.0, order=6, eps=EPS)


def test_kernel_keeps_relative_digits_in_its_tail():
    own = oc.grids.Log(r0=1e-6, h=1 / 64, n=1010)  # to r = 7
    kappa = Kappa(Sampled(np.exp(-(own.r**2)), grid=own, difference=True, parity="even"), 9, EPS)
    x = own.shifted(0.5).r[:-1][(own.r > 5.5)[:-1]]
    assert np.abs(kappa(x) / np.exp(-(x**2)) - 1).max() <= 2e-13  # log |v| = -49 at x = 7 rounds to 1e-13 at the end


def test_odd_kernel_changes_sign_at_negative_x():
    x = SINH.shifted(0.5).r[:-1]
    kappa = Kappa(Sampled(SINH.r * np.exp(-SINH.r), grid=SINH, difference=True, parity="odd"), 9, EPS)
    assert np.all(kappa(-x) == -kappa(x))
    assert np.abs(kappa(x) - x * np.exp(-x)).max() <= 1e-12


def test_kernel_form_factors_multiply_the_samples():
    form = oc.Form(oc.power(-0.5, at=0))
    kappa = Kappa(Sampled(np.exp(-SINH.r), grid=SINH, parity="even", form=form), 9, EPS)
    x = SINH.shifted(0.5).r[:-1]
    assert np.abs(kappa(-x) / (np.exp(-x) / np.sqrt(x)) - 1).max() <= 1e-12


def test_kernel_past_its_grid_is_nan_unless_the_samples_decayed():
    own = oc.grids.Uniform(h=1 / 16, n=161, start=0.0)  # to x = 10
    slow = Kappa(Sampled(np.exp(-own.r), grid=own, parity="even"), 9, EPS)
    fast = Kappa(Sampled(np.exp(-(own.r**2)), grid=own, parity="even"), 9, EPS)
    assert np.isnan(slow(np.array([11.0, -11.0]))).all()
    assert slow.reach() == (-10.0, 10.0)
    assert np.all(fast(np.array([11.0, -11.0])) == 0.0)
    assert fast.reach() == (-np.inf, np.inf)


def test_kernel_without_parity_is_nan_below_its_grid():
    own = oc.grids.Uniform(h=1 / 16, n=161, start=-5.0)  # x from -5 to 5
    kappa = Kappa(Sampled(np.exp(-np.abs(own.r)), grid=own), 9, EPS)
    assert np.isnan(kappa(np.array([-6.0, 6.0]))).all()
    assert kappa.reach() == (-5.0, 5.0)


def test_check_warns_for_a_kink():
    own = oc.grids.Uniform(h=1 / 16, n=65, start=0.0)  # to x = 4
    text = Kappa(Sampled(np.maximum(1 - own.r, 0.0), grid=own, parity="even"), 9, 1e-12).check()
    assert text is not None
    assert "kink" in text
    found = re.search(r"x = ([-+0-9.e]+)", text)
    assert found is not None
    assert abs(float(found.group(1)) - 1) <= 1 / 16


def test_check_stays_silent_for_ga_with_its_family():
    kernel = Sampled(ga(SINH.r), grid=SINH, parity="even", form=FAMILY)
    assert Kappa(kernel, 9, 1e-12).check() is None


@pytest.mark.xfail(strict=True, reason="Conv does not plan kernels on a grid of their own yet")
def test_check_warns_on_noisy_samples_and_plans():
    """g_a from an Abel plan at the default eps holds noise: the plan warns once and still plans."""
    samples = oc.Conv(oc.kernels.abel(), SINH, result=FAMILY).execute(np.exp(-SINH.r))
    kernel = Sampled(samples, grid=SINH, parity="even", form=FAMILY)
    data_grid = oc.grids.Sinh(r0=0.5, h=1 / 64, n=319)  # to r = 36
    with pytest.warns(UserWarning, match="noise") as record:
        conv = oc.Conv(kernel, data_grid, parity="even", data=FAMILY)
    assert len(record) == 1
    assert np.all(np.isfinite(conv.execute(ga(data_grid.r))))
