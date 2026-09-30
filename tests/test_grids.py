"""Grids and maps (spec Section 7): nodes, maps, complex inverses, difference quotients and output grids."""

from fractions import Fraction

import numpy as np
import pytest

from openconv import grids

GRIDS = [
    grids.Uniform(h=0.1, n=12, start=-0.4),
    grids.Log(r0=1e-3, h=0.2, n=12),
    grids.Sinh(r0=0.05, h=0.2, n=12, t0=0.3),
    grids.Atomic(r0=0.05, h=0.2, n=12, t0=0.1),
    grids.Mapped(np.sinh, np.cosh, np.arcsinh, h=0.2, n=12, t0=-1.0),
]
IDS = ["uniform", "log", "sinh", "atomic", "mapped"]


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_nodes_are_uniform_in_t_and_mapped_to_r(grid):
    assert np.allclose(grid.t, grid.t0 + grid.h * np.arange(grid.n), rtol=0, atol=1e-15)
    assert np.array_equal(grid.r, grid.map.phi(grid.t))
    assert np.all(np.diff(grid.r) > 0)


def test_each_grid_has_its_map():
    t = np.array([0.0, 0.5])
    assert np.array_equal(grids.Uniform(start=2.0).r[:2], [2.0, 2.01])
    assert np.allclose(grids.Log(r0=2.0).map.phi(t), 2.0 * np.exp(t))
    assert np.allclose(grids.Sinh(r0=2.0).map.phi(t), 2.0 * np.sinh(t))
    assert np.allclose(grids.Atomic(r0=2.0).map.phi(t), 2.0 * np.expm1(t))


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_derivative_matches_a_central_difference(grid):
    t, d = grid.t, 1e-6
    fd = (grid.map.phi(t + d) - grid.map.phi(t - d)) / (2 * d)
    assert np.allclose(grid.map.dphi(t), fd, rtol=1e-8, atol=0)


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_inverse_undoes_the_map_on_real_and_complex_points(grid):
    assert np.allclose(grid.map.inverse(grid.r), grid.t, rtol=0, atol=1e-13)
    z = np.array([0.3 + 0.2j, -1.7 + 0.1j, 2.5 - 0.4j])
    assert np.allclose(grid.map.phi(grid.map.inverse(z)), z, rtol=1e-13, atol=0)


def test_points_below_the_range_of_the_map_go_to_complex_t():
    assert np.allclose(grids.Log(r0=1.0).map.inverse(np.array([-2.0])), np.log(2.0) + 1j * np.pi)
    assert np.allclose(grids.Atomic(r0=1.0).map.inverse(np.array([-3.0])), np.log(2.0) + 1j * np.pi)
    assert grids.Log(r0=1.0).map.inverse(np.array([0.0]))[0] == -np.inf
    assert grids.Atomic(r0=1.0).map.inverse(np.array([-1.0]))[0] == -np.inf


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_ratio_is_the_difference_quotient_and_the_derivative_where_points_meet(grid):
    t, tau = grid.t[:, None], grid.t[None, 3:5] + 0.07
    naive = (grid.map.phi(t) - grid.map.phi(tau)) / (t - tau)
    assert np.allclose(grid.map.ratio(t, tau), naive, rtol=1e-12, atol=0)
    assert np.allclose(grid.map.ratio(grid.t, grid.t), grid.map.dphi(grid.t), rtol=1e-15, atol=0)


@pytest.mark.parametrize("grid", GRIDS[:4], ids=IDS[:4])
def test_ratio_keeps_full_precision_for_close_points(grid):
    tau = grid.t[5]
    t = tau + 1e-9
    exact = grid.map.dphi(tau + 0.5e-9)  # the quotient of an analytic map, to O(d^2)
    assert abs(grid.map.ratio(np.array([t]), np.array([tau]))[0] / exact - 1) < 1e-15


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_output_grid_sits_theta_steps_on(grid):
    out = grid.shifted(0.5)
    assert type(out) is type(grid)
    assert (out.h, out.n) == (grid.h, grid.n)
    assert np.allclose(out.r, grid.map.phi(grid.t + 0.5 * grid.h), rtol=1e-14, atol=0)


def test_log_output_grid_is_a_fixed_ratio():
    out = grids.Log(r0=1e-3, h=0.2, n=12).shifted(0.5)
    assert out.r0 == pytest.approx(1e-3 * np.exp(0.1), rel=1e-15)
    assert out.t0 == 0.0


@pytest.mark.parametrize(
    ("make", "kwargs", "error", "message"),
    [
        (grids.Uniform, {"h": 0.0}, ValueError, "h must be a positive finite number"),
        (grids.Uniform, {"h": np.inf}, ValueError, "h must be a positive finite number"),
        (grids.Uniform, {"h": True}, ValueError, "h must be a positive finite number, got True"),
        (grids.Uniform, {"h": "0.1"}, ValueError, "h must be a positive finite number, got '0.1'"),
        (grids.Uniform, {"h": 10**400}, ValueError, "h lies beyond the range of float64"),
        (grids.Uniform, {"n": 1}, ValueError, "n must be an integer from 2 to 100,000,000,000, got 1"),
        (grids.Uniform, {"n": 2.5}, ValueError, "n must be an integer from 2 to 100,000,000,000, got 2.5"),
        (grids.Uniform, {"n": 10**11 + 1}, ValueError, "from 2 to 100,000,000,000, got 100000000001"),
        (grids.Uniform, {"n": 2**63}, ValueError, "n must be an integer from 2 to 100,000,000,000"),
        (grids.Log, {"n": 10**400}, ValueError, "n must be an integer from 2 to 100,000,000,000"),
        (grids.Uniform, {"start": np.nan}, ValueError, "start must be a finite real number"),
        (grids.Uniform, {"start": 1j}, ValueError, r"start must be a finite real number, got 1j"),
        (grids.Uniform, {"start": -(10**400)}, ValueError, "start lies beyond the range of float64"),
        (grids.Log, {"r0": 0.0}, ValueError, "r0 must be a positive finite number"),
        (grids.Log, {"r0": None}, ValueError, "r0 must be a positive finite number, got None"),
        (grids.Log, {"r0": Fraction(10**400, 3)}, ValueError, "r0 lies beyond the range of float64"),
        (grids.Sinh, {"r0": -1.0}, ValueError, "r0 must be a positive finite number"),
        (grids.Sinh, {"t0": False}, ValueError, "t0 must be a finite real number, got False"),
        (grids.Atomic, {"t0": np.inf}, ValueError, "t0 must be a finite real number"),
        (grids.Mapped, {"phi": np.sinh, "dphi": 1.0, "inverse": np.arcsinh}, TypeError, "must be callables"),
        (grids.Mapped, {"phi": np.negative, "dphi": np.negative, "inverse": np.negative}, ValueError, "increasing"),
    ],
)
def test_grid_rejects(make, kwargs, error, message):
    with pytest.raises(error, match=message):
        make(**kwargs)


def test_a_grid_takes_up_to_10_to_the_11_nodes():
    """The nodes alone take 800 GB at the limit, so no grid comes near it by mistake."""
    assert grids.Uniform(n=10**11).n == grids.MAX_NODES == 10**11


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_nodes_are_computed_once_and_read_only(grid):
    assert grid.t is grid.t
    assert grid.r is grid.r
    with pytest.raises(ValueError, match="read-only"):
        grid.t[0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        grid.r[0] = 1.0
