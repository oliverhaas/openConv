"""Grids and maps (spec Section 7): nodes, maps, complex inverses, difference quotients and output grids."""

from decimal import Decimal
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest

from openconv import grids

GRIDS = [
    grids.Uniform(h=0.1, n=12, start=-0.4),
    grids.Log(r0=1e-3, h=0.2, n=12),
    grids.Sinh(r0=0.05, h=0.2, n=12, t0=0.3),
    grids.Atomic(r0=0.05, h=0.2, n=12, t0=0.1),
    grids.Mapped(np.sinh, np.cosh, np.arcsinh, h=0.2, n=12, t0=-1.0),
    grids.DoubleExp(r0=0.5, h=0.2, n=12, t0=-2.0),
]
IDS = ["uniform", "log", "sinh", "atomic", "mapped", "doubleexp"]
PHI = [  # the maps of GRIDS in mpmath
    lambda t: t,
    lambda t: 1e-3 * mp.exp(t),
    lambda t: 0.05 * mp.sinh(t),
    lambda t: 0.05 * mp.expm1(t),
    mp.sinh,
    lambda t: 0.5 * mp.exp(t - mp.exp(-t)),
]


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
    assert np.allclose(grids.DoubleExp(r0=2.0).map.phi(t), 2.0 * np.exp(t - np.exp(-t)))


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


def double_exponential_inverse(r):
    """t = s + W0(e^-s) with s = log r, the inverse of r = exp(t - e^-t) that spec 6.8 names, at 30 digits."""
    with mp.workdps(30):
        s = mp.log(mp.mpc(r))
        return complex(s + mp.lambertw(mp.exp(-s)))


def test_double_exponential_inverse_at_the_edges():
    """Spec 6.8: r = 0 at t = -inf, no overflow of e^-s for tiny r, W0 on the negative axis from its own half plane,
    also between e r0 and e^2 r0, where scipy's omega takes W_-1."""
    m = grids.double_exponential(1.0)
    assert m.inverse(np.array([0.0]))[0] == -np.inf
    real = np.array([5e-324, 1e-300, 1e-12, 0.5, 1.0, 7.0, 1e5, 1e300])
    z = np.array(
        [-1e-15, -1e-6, -0.5, -3, -5, -7.38, -10, 0.3 + 0.2j, -1.7 + 0.1j, -1.7 - 0.1j, 2.5 - 0.4j, 1e-12 + 1e-13j],
    )
    z = z + 0j
    for points in (real, z):
        t = m.inverse(points)
        exact = np.array([double_exponential_inverse(complex(r)) for r in points])
        assert np.all(np.abs(t - exact) <= 1e-14 * np.maximum(1, np.abs(exact)))
    assert abs(m.inverse(np.array([-10 + 0j]))[0] - (2.1907525338 + np.pi * 1j)) < 1e-9
    assert np.array_equal(m.inverse(np.array([-10.0, -5.0, -1e-6])), m.inverse(np.array([-10.0, -5.0, -1e-6]) + 0j))
    off = z[z.imag != 0]
    assert np.array_equal(m.inverse(np.conj(off)), np.conj(m.inverse(off)))


def test_double_exponential_quotient_far_apart_and_complex():
    """Over the span of 715 in t that floats hold, e^-d overflows; next to the first node e^-tau is large and tau may be
    complex."""
    m = grids.double_exponential(1.0)
    t = np.array([-6.0, -5.0, 0.0, 709.0])
    tau = np.array([709.0, -5.0 + 1e-9, -2.5 + 0.1j, -6.0])
    got = m.ratio(t, tau)
    with mp.workdps(50):
        phi = lambda x: mp.exp(x - mp.exp(-x))  # noqa: E731
        exact = [
            complex((phi(mp.mpf(a)) - phi(mp.mpc(b))) / (mp.mpf(a) - mp.mpc(b))) for a, b in zip(t, tau, strict=True)
        ]
    assert np.all(np.isfinite(got))
    assert np.allclose(got, exact, rtol=1e-13, atol=0)


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_ratio_is_the_difference_quotient_and_the_derivative_where_points_meet(grid):
    t, tau = grid.t[:, None], grid.t[None, 3:5] + 0.07
    naive = (grid.map.phi(t) - grid.map.phi(tau)) / (t - tau)
    assert np.allclose(grid.map.ratio(t, tau), naive, rtol=1e-12, atol=0)
    assert np.allclose(grid.map.ratio(grid.t, grid.t), grid.map.dphi(grid.t), rtol=1e-15, atol=0)


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_ratio_keeps_full_precision_for_close_points(grid):
    tau = grid.t[7]  # where the map of Mapped is not nearly linear
    t = tau + 1e-9
    exact = grid.map.dphi(tau + 0.5e-9)  # the quotient of an analytic map, to O(d^2)
    assert abs(grid.map.ratio(np.array([t]), np.array([tau]))[0] / exact - 1) < 1e-15


@pytest.mark.parametrize(("grid", "phi"), list(zip(GRIDS, PHI, strict=True)), ids=IDS)
def test_ratio_takes_complex_points(grid, phi):
    """u holds |Q(t, tau)|^alpha for a complex point tau (spec Section 10): 1e-7 to 1.5 off the axis, 1e-7 to 2 away."""
    worst = 0.0
    with mp.workdps(40):
        for tau in (1.0 + 1e-6j, 1.0 + 3e-3j, 0.3 + 1.5j, 2.0 + 0.01j, 1e-7j):
            for d in (1e-7, 1e-4, 0.1, 2.0, -3e-6):
                t = tau.real + d
                exact = complex((phi(mp.mpf(t)) - phi(mp.mpc(tau))) / (mp.mpf(t) - mp.mpc(tau)))
                worst = max(worst, abs(grid.map.ratio(np.array([t]), np.array([tau]))[0] / exact - 1))
    assert worst < 1e-14


POLES = [  # the poles lie 0.36 and 0.22 steps past the last node
    grids.Mapped(lambda t: t / (1 - t), lambda t: 1 / (1 - t) ** 2, lambda r: r / (1 + r), h=0.088, n=12),
    grids.Mapped(np.tan, lambda t: 1 / np.cos(t) ** 2, np.arctan, h=0.14, n=12),
]


@pytest.mark.parametrize(("grid", "phi"), list(zip(POLES, [lambda t: t / (1 - t), mp.tan], strict=True)))
def test_ratio_of_a_user_map_keeps_full_precision_next_to_a_pole(grid, phi):
    """Gauss-Legendre takes the differences that cancel digits, and only those: on a segment that nears the pole it
    loses them (spec 7)."""
    worst = 0.0
    for lift in (0.0, 1e-6, 0.02):
        got = grid.map.ratio(grid.t[:, None], grid.t[None, :] + 1j * lift if lift else grid.t[None, :])
        with mp.workdps(40):
            for (j, i), q in np.ndenumerate(got):
                t, tau = mp.mpf(grid.t[j]), mp.mpc(grid.t[i], lift)
                if t != tau:
                    worst = max(worst, abs(complex(q) / complex((phi(t) - phi(tau)) / (t - tau)) - 1))
    assert worst < 1e-14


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
        (
            grids.Uniform,
            {"h": Decimal("0.05")},
            ValueError,
            r"number, got Decimal\('0\.05'\) \(a real number is .* or Decimal\)$",
        ),
        (grids.Uniform, {"h": 10**400}, ValueError, "h lies beyond the range of float64"),
        (grids.Uniform, {"n": 1}, ValueError, "n must be an integer from 2 to 100,000,000,000, got 1"),
        (grids.Uniform, {"n": 2.5}, ValueError, "n must be an integer from 2 to 100,000,000,000, got 2.5"),
        (grids.Uniform, {"n": 10**11 + 1}, ValueError, "from 2 to 100,000,000,000, got 100000000001"),
        (grids.Uniform, {"n": 2**63}, ValueError, "n must be an integer from 2 to 100,000,000,000"),
        (grids.Log, {"n": 10**400}, ValueError, "n must be an integer from 2 to 100,000,000,000"),
        (grids.Uniform, {"start": np.nan}, ValueError, "start must be a finite real number"),
        (grids.Uniform, {"start": 1j}, ValueError, r"start must be a finite real number, got 1j"),
        (
            grids.Uniform,
            {"start": Decimal("0.5")},
            ValueError,
            r"real number, got Decimal\('0\.5'\) \(a real number is .* or Decimal\)$",
        ),
        (grids.Uniform, {"start": -(10**400)}, ValueError, "start lies beyond the range of float64"),
        (grids.Log, {"r0": 0.0}, ValueError, "r0 must be a positive finite number"),
        (grids.Log, {"r0": None}, ValueError, "r0 must be a positive finite number, got None"),
        (grids.Log, {"r0": Fraction(10**400, 3)}, ValueError, "r0 lies beyond the range of float64"),
        (grids.Sinh, {"r0": -1.0}, ValueError, "r0 must be a positive finite number"),
        (grids.Sinh, {"t0": False}, ValueError, "t0 must be a finite real number, got False"),
        (grids.Atomic, {"t0": np.inf}, ValueError, "t0 must be a finite real number"),
        (grids.DoubleExp, {"t0": -7.0}, ValueError, "underflow"),
        (grids.DoubleExp, {"t0": 705.0}, ValueError, "overflows"),
        (grids.DoubleExp, {"t0": -6.6}, ValueError, "underflow"),
        (grids.DoubleExp, {"r0": 0.0}, ValueError, "r0 must be a positive finite number"),
        (grids.DoubleExp, {"t0": np.nan}, ValueError, "t0 must be a finite real number"),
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
