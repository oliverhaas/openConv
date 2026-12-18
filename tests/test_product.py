import copy
import pickle
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from radial import FAMILY, chain, ga
from scipy import integrate
from test_fmm import TINY

import openconv as oc
from openconv import core, product
from openconv._core import Fallback
from openconv._core import product as core_product
from openconv.kernels import Sampled
from openconv.product import Folded, Kappa
from openconv.trapezoid import EPS
from openconv.weights import stored

if TYPE_CHECKING:
    from openconv.interpolant import Interpolant

SINH = oc.grids.Sinh(r0=0.5, h=1 / 64, n=365)  # to r = 73
G = oc.grids.Sinh(r0=0.5, h=1 / 64, n=319)  # to r = 36
SINH_HALF = oc.grids.Sinh(r0=0.5, h=1 / 64, n=365, t0=1 / 128)
G_HALF = oc.grids.Sinh(r0=0.5, h=1 / 64, n=319, t0=1 / 128)
LOG = oc.grids.Log(r0=1e-13, h=1 / 64, n=2032)  # to r = 6
LOG_W = oc.grids.Log(r0=1e-13, h=1 / 64, n=2042)  # to x = 7, where e^-x^2 has decayed
COARSE = oc.grids.Log(r0=1e-13, h=1 / 32, n=1016)  # LOG at twice the step: a quarter of the time of Python plans
COARSE_W = oc.grids.Log(r0=1e-13, h=1 / 32, n=1030)  # to x = 9: the last stencils reach back twice as far


def gaussian(y: np.ndarray) -> np.ndarray:
    """e^-x^2 convolved with e^-r^2 on the full line."""
    return np.sqrt(np.pi / 2) * np.exp(-(y**2) / 2)


@pytest.mark.parametrize(
    ("kwargs", "error", "words"),
    [
        (
            {"homogeneous": 0.0},
            NotImplementedError,
            "^a grid of its own takes difference kernels only: pass a homogeneous Sampled kernel without grid",
        ),
        ({"difference": True, "support": "r > y"}, NotImplementedError, "takes support='all'"),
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
    arguments: dict[str, Any] = {
        "values": np.exp(-np.arange(21) / 10),
        "grid": oc.grids.Uniform(h=0.1, n=21, start=0.0),
        **kwargs,
    }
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


@pytest.mark.parametrize("ulps", [1, 4])
def test_check_stays_silent_for_ga_with_its_family_and_rounding_noise(ulps):
    for seed in range(10):
        noise = 1 + ulps * np.finfo(float).eps * np.random.default_rng(seed).uniform(-1, 1, SINH.n)
        kernel = Sampled(ga(SINH.r) * noise, grid=SINH, parity="even", form=FAMILY)
        assert Kappa(kernel, 9, 1e-12).check() is None


def test_plan_stays_silent_where_a_smooth_kernel_holds_eps_below_its_first_node():
    own = oc.grids.Uniform(h=1 / 32, n=385, start=0.3)
    kernel = Sampled(np.exp(-(own.r**2)), grid=own, parity="even")
    conv = oc.Conv(kernel, oc.grids.Uniform(h=1 / 32, n=129, start=0.0), parity="even", eps=1e-10)
    line = next(line for line in conv.summary().splitlines() if "kernel below the first node of W" in line)
    assert line.endswith("check passed")


def test_plan_warns_where_the_samples_do_not_fix_the_kernel_below_its_first_node():
    own = oc.grids.Uniform(h=1 / 32, n=1201, start=0.3)
    kernel = Sampled(np.exp(-own.r), grid=own, parity="even")
    data = oc.grids.Uniform(h=1 / 32, n=129, start=0.0)
    with pytest.warns(UserWarning, match="below the first node of its grid W"):
        conv = oc.Conv(kernel, data, parity="even")
    assert "kernel below the first node of W" in conv.summary()


def test_kernel_is_zero_below_its_grid_where_its_first_samples_decayed():
    own = oc.grids.Uniform(h=1 / 128, n=1025, start=0.3)
    shell = Sampled(np.exp(-((own.r - 1) ** 2) / 0.01), grid=own, parity="even")
    assert np.all(Kappa(shell, 9, 1e-10)(np.linspace(-0.29, 0.29, 59)) == 0)


def test_kernel_below_its_grid_keeps_a_shell_past_it_out_of_the_fit():
    own = oc.grids.Uniform(h=1 / 128, n=1025, start=0.3)
    kernel = Sampled(np.exp(-(own.r**2)) + np.exp(-(((own.r - 1) / 0.1) ** 2)), grid=own, parity="even")
    x = np.linspace(-0.29, 0.29, 59)
    assert np.abs(Kappa(kernel, 9, 1e-6)(x) - np.exp(-(x**2))).max() < 1e-6


@pytest.mark.filterwarnings("ignore:the accuracy tests of abel")
def test_check_warns_on_noisy_samples_and_plans():
    """g_a from an Abel plan at the default eps holds noise: the plan warns once and still plans."""
    samples = oc.Conv(oc.kernels.abel(), SINH, result=FAMILY).execute(np.exp(-SINH.r))
    kernel = Sampled(samples, grid=SINH, parity="even", form=FAMILY)
    data_grid = oc.grids.Sinh(r0=0.5, h=1 / 64, n=319)  # to r = 36
    with pytest.warns(UserWarning, match="noise") as record:
        conv = oc.Conv(kernel, data_grid, parity="even", data=FAMILY)
    assert len(record) == 1
    assert np.all(np.isfinite(conv.execute(ga(data_grid.r))))


@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_exact_samples_give_the_e_r_chain_on_a_sinh_grid(backend):
    kernel = Sampled(ga(SINH.r), grid=SINH, parity="even", form=FAMILY)
    conv = oc.Conv(kernel, G, parity="even", data=FAMILY, backend=backend, eps=1e-12)
    keep = G.r < 30
    assert np.abs(conv.execute(ga(G.r)) - chain(G.r))[keep].max() <= 1e-12


@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_exact_samples_give_the_e_r_chain_from_half_a_step(backend):
    kernel = half_family()
    conv = oc.Conv(kernel, G_HALF, parity="even", data=FAMILY, backend=backend, eps=1e-12)
    keep = G_HALF.r < 30
    assert np.abs(conv.execute(ga(G_HALF.r)) - chain(G_HALF.r))[keep].max() <= 1e-12


def test_output_shift_matches_reference():
    kernel = Sampled(ga(SINH.r), grid=SINH, parity="even", form=FAMILY)
    conv = oc.Conv(kernel, G, output_shift=0.5, parity="even", data=FAMILY, eps=1e-12)
    keep = conv.y < 30
    assert conv.y[0] > G.r[0]
    assert np.abs(conv.execute(ga(G.r)) - chain(conv.y))[keep].max() <= 1e-12


@pytest.fixture(scope="module")
def log_plan():
    """The Gaussian on a Log grid from r = 1e-13 under parity: the gap [0, r0] and outputs near r = 0."""
    kernel = Sampled(np.exp(-(LOG_W.r**2)), grid=LOG_W, parity="even")
    return oc.Conv(kernel, LOG, parity="even", eps=1e-12)


def test_small_outputs_under_parity(log_plan):
    small = log_plan.y < 1e-6
    assert small.sum() > 1000
    assert np.abs(log_plan.execute(np.exp(-(LOG.r**2))) - gaussian(log_plan.y))[small].max() <= 1e-12


@pytest.mark.parametrize("grid", ["uniform", "log"])
def test_gap_under_parity(grid, log_plan):
    if grid == "log":
        conv, data = log_plan, LOG
    else:
        data = oc.grids.Uniform(h=1 / 32, n=193, start=1 / 64)  # to r = 6
        kernel = Sampled(np.exp(-(data.r**2)), grid=data, parity="even")
        conv = oc.Conv(kernel, data, parity="even", eps=1e-12)
    assert np.abs(conv.execute(np.exp(-(data.r**2))) - gaussian(conv.y)).max() <= 1e-12


def test_zero_window_without_parity():
    data = oc.grids.Uniform(h=1 / 16, n=1153, start=-36.0)
    own = oc.grids.Uniform(h=1 / 16, n=2337, start=-73.0)
    conv = oc.Conv(Sampled(ga(own.r), grid=own, form=FAMILY), data, data=FAMILY, eps=1e-8)
    keep = np.abs(data.r) < 30
    assert np.abs(conv.execute(ga(data.r)) - chain(np.abs(data.r)))[keep].max() <= 1e-8


def test_kernel_without_parity_needs_negative_x():
    own = oc.grids.Uniform(h=1 / 16, n=129, start=0.0)
    data = oc.grids.Uniform(h=1 / 16, n=65, start=0.0)
    with pytest.raises(ValueError, match="x < 0"):
        oc.Conv(Sampled(np.exp(-(own.r**2)), grid=own), data)


def test_short_kernel_grid_raises():
    own = oc.grids.Uniform(h=1 / 16, n=641, start=0.0)  # to x = 40, where e^-x/4 has not decayed
    with pytest.raises(ValueError, match=rf"{2 * G.r[-1]:.6g}.* 40\b"):
        oc.Conv(Sampled(np.exp(-own.r / 4), grid=own, parity="even"), G, parity="even")


@pytest.mark.parametrize("backend", ["fft", "exp"])
def test_backends_for_toeplitz_sums_raise(backend):
    kernel = Sampled(np.exp(-(SINH.r**2)), grid=SINH, parity="even")
    with pytest.raises(ValueError, match=rf"no Toeplitz sums, which backend '{backend}' needs: .*'h2' or 'separable'"):
        oc.Conv(kernel, G, parity="even", backend=backend)


def test_a_product_route_plan_on_h2_matches_its_dense_plan(monkeypatch):
    kernel = Sampled(np.exp(-((SINH.r / 6) ** 2)), grid=SINH, parity="even")
    with monkeypatch.context() as m:
        m.setattr(stored, "PURE", True)
        dense = oc.Conv(kernel, G, parity="even", backend="dense", eps=1e-10)
    h2 = oc.Conv(kernel, G, parity="even", backend="h2", eps=1e-10)
    f = np.exp(-(G.r**2))
    want = dense.execute(f)
    np.testing.assert_allclose(h2.execute(f), want, rtol=1e-9, atol=TINY)


def test_summary_names_the_product_route():
    kernel = Sampled(np.exp(-(SINH.r**2)), grid=SINH, parity="even")
    text = oc.Conv(kernel, G, parity="even").summary()
    assert "route: product" in text
    assert "degree 9" in text


def test_product_plan_survives_deepcopy():
    kernel = Sampled(np.exp(-(SINH.r**2)), grid=SINH, parity="even")
    conv = oc.Conv(kernel, G, parity="even", backend="fmm")
    f = np.exp(-G.r)
    assert np.array_equal(copy.deepcopy(conv).execute(f), conv.execute(f))


def test_estimate_error_under_parity_on_a_grid_from_half_a_step():
    data = oc.grids.Uniform(h=1 / 32, n=193, start=1 / 64)
    kernel = Sampled(np.exp(-(data.r**2)), grid=data, parity="even")
    estimate = oc.Conv(kernel, data, parity="even", eps=1e-12).estimate_error(np.exp(-(data.r**2)))
    assert estimate.error.max() <= 1e-10


def test_estimate_error_holds_the_fit_below_the_first_node():
    data = oc.grids.Uniform(h=1 / 32, n=201, start=0.3)
    kernel = Sampled(np.exp(-(GAP_W.r**2)), grid=GAP_W, parity="even")
    conv = oc.Conv(kernel, data, parity="even", data=oc.Form(extra=[oc.power(0.5, at=0)]))
    f = np.sqrt(data.r) * np.exp(-(data.r**2))
    got, estimate = conv.execute(f), conv.estimate_error(f)
    for k in range(0, 112, 12):
        y = data.r[k]
        exact = sum(
            integrate.quad(
                lambda r, y=y: np.exp(-((y - r) ** 2) - r**2) * np.sqrt(abs(r)),
                a,
                b,
                epsabs=0,
                epsrel=1e-13,
            )[0]
            for a, b in ((-np.inf, 0.0), (0.0, y), (y, np.inf))
        )
        assert estimate.error[k // 4] >= abs(got[k] - exact)
    both = conv.estimate_error(np.stack([f, 2 * f], axis=1))
    np.testing.assert_allclose(both.error, np.stack([estimate.error, 2 * estimate.error], axis=1), rtol=1e-3)
    assert np.array_equal(copy.deepcopy(conv).estimate_error(f).error, estimate.error)
    assert "data below the first node" in conv.summary()


def test_product_route_fits_a_family_below_the_first_node_under_parity():
    data = oc.grids.Uniform(h=1 / 32, n=201, start=0.3)
    kernel = Sampled(np.exp(-(GAP_W.r**2)), grid=GAP_W, parity="even")
    conv = oc.Conv(kernel, data, parity="even", data=oc.Form(extra=[oc.power(0.5, at=0)]))
    y = data.r[0]
    exact = sum(
        integrate.quad(lambda r: np.exp(-((y - r) ** 2) - r**2) * np.sqrt(abs(r)), a, b, epsabs=0, epsrel=1e-13)[0]
        for a, b in ((-np.inf, 0.0), (0.0, y), (y, np.inf))
    )
    assert abs(conv.execute(np.sqrt(data.r) * np.exp(-(data.r**2)))[0] - exact) < 1e-6


@pytest.mark.parametrize("start", [0.3, 0.6])
def test_estimate_error_tracks_the_fit_below_the_first_node_of_smooth_data(start):
    data = oc.grids.Uniform(h=1 / 32, n=201, start=start)
    conv = oc.Conv(Sampled(np.exp(-(GAP_W.r**2)), grid=GAP_W, parity="even"), data, parity="even")
    f = np.exp(-(data.r**2))
    err = np.abs(conv.execute(f)[:12:4] - np.sqrt(np.pi / 2) * np.exp(-(data.r[:12:4] ** 2) / 2))
    estimate = conv.estimate_error(f).error[:3]
    assert np.all(estimate >= err)
    assert np.all(estimate <= 30 * err)


@pytest.mark.parametrize("parity", ["odd", "even"])
def test_product_route_fits_an_odd_family_below_the_first_node(monkeypatch, parity):
    data = oc.grids.Uniform(h=1 / 32, n=201, start=0.3)
    kernel = Sampled(np.exp(-(GAP_W.r**2)), grid=GAP_W, parity="even")

    def f(r):
        return np.sign(r) * np.sqrt(np.abs(r)) * (1 if parity == "odd" else r) * np.exp(-(r**2))

    for conv in plans(monkeypatch, kernel, data, parity=parity, data=oc.Form(extra=[oc.power(0.5, at=0, odd=True)])):
        got = conv.execute(f(data.r))
        for k in (0, 4, 8):
            y = data.r[k]
            exact = sum(
                integrate.quad(lambda r, y=y: np.exp(-((y - r) ** 2)) * f(r), a, b, epsabs=0, epsrel=1e-13)[0]
                for a, b in ((-np.inf, 0.0), (0.0, y), (y, np.inf))
            )
            assert abs(got[k] - exact) < 1e-6


def test_fit_below_the_first_node_takes_the_nodes_its_unknowns_need():
    from openconv.interpolant import Interpolant  # noqa: PLC0415

    fit = Interpolant(oc.grids.Uniform(h=1 / 512, n=4096, start=0.3), 9, parity=1).below
    assert fit is not None
    assert fit.nodes.size == 16


def test_estimate_error_computes_the_weights_below_the_first_node_once(monkeypatch):
    data = oc.grids.Uniform(h=1 / 32, n=201, start=0.3)
    conv = oc.Conv(Sampled(np.exp(-(GAP_W.r**2)), grid=GAP_W, parity="even"), data, parity="even")
    f = np.exp(-(data.r**2))
    first = conv.estimate_error(f).error
    calls = []
    weights = product.Gap.weights

    def counted(self, outputs):
        calls.append(outputs.size)
        return weights(self, outputs)

    monkeypatch.setattr(product.Gap, "weights", counted)
    second = conv.estimate_error(2 * f).error
    assert calls == []
    np.testing.assert_allclose(second, 2 * first, rtol=1e-3)


def half_power(y: float, a, b) -> float:
    """2 int_0^inf a(u^2) (b(y - u^2) + b(y + u^2)) du: a convolution with a factor |x|^-1/2, smooth in u = |x|^1/2."""

    def g(u: float) -> float:
        return 2 * a(u * u) * (b(y - u * u) + b(y + u * u))

    split = np.sqrt(y)
    return sum(
        integrate.quad(g, lo, hi, epsabs=1e-13, epsrel=1e-13, limit=200)[0] for lo, hi in ((0, split), (split, 8))
    )


def test_data_factor_at_zero_enters_t_and_the_windows():
    kernel = Sampled(np.exp(-(SINH.r**2)), grid=SINH, parity="even")
    conv = oc.Conv(kernel, G, parity="even", data=oc.Form(oc.power(-0.5, at=0)), eps=1e-12)
    out = conv.execute(np.exp(-G.r))
    pick = np.flatnonzero(G.r < 30)[::4]
    exact = [half_power(y, lambda r: np.exp(-r), lambda x: np.exp(-(x**2))) for y in G.r[pick]]
    assert np.abs(out[pick] - exact).max() <= 1e-11


def test_kernel_factor_at_zero_enters_the_windows_at_r_equal_y():
    kernel = Sampled(np.exp(-(SINH.r**2)), grid=SINH, parity="even", form=oc.Form(oc.power(-0.5, at=0)))
    conv = oc.Conv(kernel, G, parity="even", eps=1e-12)
    out = conv.execute(np.exp(-(G.r**2)))
    pick = np.flatnonzero(G.r < 6)[::4]
    exact = [half_power(y, lambda x: np.exp(-(x**2)), lambda r: np.exp(-(r**2))) for y in G.r[pick]]
    assert np.abs(out[pick] - exact).max() <= 1e-11


def test_result_factor_divides_each_output():
    data = oc.grids.Uniform(h=1 / 32, n=193, start=1 / 64)
    kernel = Sampled(np.exp(-(data.r**2)), grid=data, parity="even")
    f = np.exp(-(data.r**2))
    plain = oc.Conv(kernel, data, parity="even", eps=1e-12)
    scaled = oc.Conv(kernel, data, parity="even", result=oc.Form(oc.power(1, at=0)), eps=1e-12)
    assert np.allclose(scaled.execute(f) * scaled.y, plain.execute(f), rtol=1e-13, atol=0)


def test_result_factor_zero_at_an_output_raises():
    kernel = Sampled(np.exp(-(SINH.r**2)), grid=SINH, parity="even")
    with pytest.raises(NotImplementedError, match="takes no limit rows"):
        oc.Conv(kernel, G, parity="even", result=oc.Form(oc.power(1, at=0)))


def test_data_form_at_other_points_raises():
    kernel = Sampled(np.exp(-(SINH.r**2)), grid=SINH, parity="even")
    with pytest.raises(NotImplementedError, match="at r = 0 only"):
        oc.Conv(kernel, G, parity="even", data=oc.Form(oc.power(-0.5, at=1.0)))


@pytest.mark.parametrize(
    ("name", "value", "eps"),
    [("MAX_WINDOWS", 1, EPS), ("MAX_HALF_WIDTH", 8, EPS), ("MAX_PIECE_NODES", 64, 1e-12)],
)
def test_limits_raise(monkeypatch, name, value, eps):
    monkeypatch.setattr(product, name, value)
    kernel = Sampled(np.exp(-(SINH.r**2)), grid=SINH, parity="even")
    with pytest.raises(ValueError, match=name):
        oc.Conv(kernel, G, parity="even", eps=eps)


HALF = oc.grids.Uniform(h=1 / 32, n=193, start=1 / 64)  # to r = 6, from half a step
OWN = oc.grids.Uniform(h=1 / 32, n=225, start=0.0)  # to x = 7


@pytest.mark.parametrize(
    ("kernel_factors", "data_factors", "grid", "error", "words"),
    [
        ([oc.power(-1, at=0, odd=True)], [], HALF, NotImplementedError, "principal value"),
        ([oc.power(-1, at=0)], [], HALF, ValueError, "diverges"),
        ([], [oc.power(-1, at=0)], HALF, ValueError, "diverges"),
        ([oc.power(-0.3, at=0)], [oc.power(-0.7, at=0)], OWN, ValueError, "output_shift"),
    ],
    ids=["kernel-pv", "kernel", "data", "meeting-at-y-0"],
)
def test_integrals_that_diverge_raise(kernel_factors, data_factors, grid, error, words):
    parity = "odd" if kernel_factors and kernel_factors[0].odd else "even"
    kernel = Sampled(np.exp(-(OWN.r**2)), grid=OWN, parity=parity, form=oc.Form(*kernel_factors))
    with pytest.raises(error, match=words):
        oc.Conv(kernel, grid, parity="even", data=oc.Form(*data_factors), eps=1e-12)


def test_meeting_off_the_outputs_plans():
    kernel = Sampled(np.exp(-(OWN.r**2)), grid=OWN, parity="even", form=oc.Form(oc.power(-0.3, at=0)))
    conv = oc.Conv(kernel, OWN, parity="even", data=oc.Form(oc.power(-0.7, at=0)), eps=1e-12, output_shift=0.5)
    assert np.all(np.isfinite(conv.execute(np.exp(-(OWN.r**2)))))


def odd_gaussian(y: np.ndarray) -> np.ndarray:
    """r e^-r^2 convolved with e^-x^2, or e^-r^2 with x e^-x^2, on the full line."""
    return y / 2 * np.sqrt(np.pi / 2) * np.exp(-(y**2) / 2)


def test_odd_data_factor_flips_the_parity_of_the_samples():
    kernel = Sampled(np.exp(-(OWN.r**2)), grid=OWN, parity="even")
    conv = oc.Conv(kernel, HALF, parity="odd", data=oc.Form(oc.power(1, at=0, odd=True)), eps=1e-12)
    assert np.abs(conv.execute(np.exp(-(HALF.r**2))) - odd_gaussian(conv.y)).max() <= 1e-12


def test_odd_kernel_factor_flips_the_parity_of_the_samples():
    own = oc.grids.Log(r0=1e-2, h=1 / 64, n=421)  # to x = 7
    kernel = Sampled(np.exp(-(own.r**2)), grid=own, parity="odd", form=oc.Form(oc.power(1, at=0, odd=True)))
    conv = oc.Conv(kernel, HALF, parity="even", eps=1e-12)
    assert np.abs(conv.execute(np.exp(-(HALF.r**2))) - odd_gaussian(conv.y)).max() <= 1e-12


ON = oc.grids.Uniform(h=1 / 32, n=400, start=0.0)
TWO_SIDED = oc.grids.Uniform(h=1 / 32, n=641, start=-10.0)
ATOMIC = oc.grids.Atomic(r0=0.5, h=1 / 32, n=300)
DE_W = oc.grids.DoubleExp(r0=1.0, h=1 / 32, n=400, t0=-3.0)
GAP = oc.grids.Log(r0=1e-3, h=1 / 32, n=500)
SHORT = oc.grids.Uniform(h=1 / 32, n=200, start=0.0)
MAPPED = oc.grids.Mapped(np.sinh, np.cosh, np.arcsinh, h=1 / 64, n=300, t0=0.0)
TWO_FAMILIES = oc.Form(extra=[oc.power(0.5, at=0), oc.power(1.5, at=0)])


def spread(top: float, low: float = 1e-12) -> np.ndarray:
    """Points on both sides of 0 out to top, dense near 0 and even across."""
    x = np.geomspace(low, top, 600)
    return np.concatenate([-x[::-1], [0.0], x, np.linspace(-top, top, 397)])


def two_families(x: np.ndarray) -> np.ndarray:
    a = np.abs(x)
    return np.exp(-(x**2)) * (1 + np.sqrt(a) + a**1.5)


def sinh_family() -> Sampled:
    return Sampled(ga(SINH.r), grid=SINH, parity="even", form=FAMILY)


def half_family() -> Sampled:
    return Sampled(ga(SINH_HALF.r), grid=SINH_HALF, parity="even", form=FAMILY)


KAPPA_CASES = {
    "uniform": lambda: (Sampled(np.exp(-(ON.r**2)), grid=ON, parity="even"), spread(14)),
    "log tail": lambda: (Sampled(np.exp(-(LOG_W.r**2)), grid=LOG_W, parity="even"), spread(8, 1e-14)),
    "sinh family": lambda: (sinh_family(), spread(80)),
    "families from half a step": lambda: (half_family(), spread(80)),
    "atomic odd": lambda: (
        Sampled(ATOMIC.r * np.exp(-ATOMIC.r), grid=ATOMIC, parity="odd"),
        spread(1.1 * ATOMIC.r[-1]),
    ),
    "doubleexp": lambda: (Sampled(np.exp(-DE_W.r), grid=DE_W, parity="even"), spread(1.1 * DE_W.r[-1])),
    "zone and left fits": lambda: (
        Sampled(two_families(TWO_SIDED.r), grid=TWO_SIDED, form=TWO_FAMILIES),
        np.concatenate([spread(10.5), np.linspace(-0.6, 0.6, 101)]),
    ),
    "gap fit": lambda: (Sampled(np.exp(-GAP.r), grid=GAP), spread(1.1 * GAP.r[-1], 1e-6)),
    "gap fit under parity": lambda: (
        Sampled(np.exp(-GAP.r), grid=GAP, parity="even"),
        spread(1.1 * GAP.r[-1], 1e-6),
    ),
    "kernel factor": lambda: (
        Sampled(np.exp(-(SINH.r**2)), grid=SINH, parity="even", form=oc.Form(oc.power(-0.5, at=0))),
        spread(80),
    ),
    "not decayed": lambda: (Sampled(np.exp(-SHORT.r), grid=SHORT, parity="even"), spread(10)),
    "decayed": lambda: (Sampled(np.exp(-(SHORT.r**2)), grid=SHORT, parity="even"), spread(10)),
    "on a node": lambda: (sinh_family(), np.concatenate([SINH.r[[1, 17, 100]], -SINH.r[[1, 17, 100]]])),
    "at zero": lambda: (sinh_family(), np.array([0.0, -0.0])),
    "at the last node": lambda: (
        sinh_family(),
        np.array([SINH.r[-1], -SINH.r[-1], np.nextafter(SINH.r[-1], np.inf)]),
    ),
}


FIT_NOISE = {"log tail": 0.0, "zone and left fits": 1e-10}


def agrees(core: np.ndarray, python: np.ndarray, noise: float = 1e-13) -> None:
    """Equal where not finite; else within 1e-12 of each value plus noise times the largest."""
    finite = np.isfinite(python)
    np.testing.assert_array_equal(core[~finite], python[~finite])
    scale = np.abs(python[finite]).max()
    assert np.all(np.abs(core[finite] - python[finite]) <= 1e-12 * np.abs(python[finite]) + noise * scale)


@pytest.mark.parametrize("case", KAPPA_CASES)
def test_core_kernel_agrees_with_kappa(case):
    kernel, x = KAPPA_CASES[case]()
    kappa = Kappa(kernel, 9, 1e-12)
    assert kernel.grid is not None
    core = core_product.kern(kappa, None, kernel.grid).in_r(x[None, :], np.zeros((1, 1)))[0, :, 0]
    agrees(core, kappa(x), FIT_NOISE.get(case, 1e-13))


@pytest.mark.parametrize("sign", [1, -1])
def test_core_kernel_folds_by_parity(sign):
    kappa = Kappa(sinh_family(), 9, 1e-12)
    y, r = G.shifted(0.5).r, G.r
    core = core_product.kern(kappa, sign, G).in_r(y[None, :], r[None, :])[0]
    agrees(core, Folded(kappa, sign)(y[:, None], r), 1e-12)


@pytest.mark.parametrize("where", ["kernel", "data"])
def test_core_kernel_takes_no_mapped_grid(where):
    own, data = (MAPPED, G) if where == "kernel" else (SINH, MAPPED)
    kappa = Kappa(Sampled(np.exp(-(own.r**2)), grid=own, parity="even"), 9, 1e-12)
    with pytest.raises(Fallback, match="a Mapped grid"):
        core_product.kern(kappa, None, data)


ZONE_DATA = oc.grids.Uniform(h=1 / 32, n=321, start=-5.0)
WIDE = oc.grids.Sinh(r0=0.5, h=1 / 64, n=500)
GAP_W = oc.grids.Uniform(h=1 / 32, n=641, start=0.0)
GAP_DATA = oc.grids.Uniform(h=1 / 32, n=200, start=0.3)
SIX_STEPS = oc.grids.Uniform(h=1 / 16, n=100, start=6 / 16)
PLAN_CASES = {
    "sinh family": lambda: (sinh_family(), G, {"parity": "even", "data": FAMILY}, ga(G.r)),
    "families from half a step": lambda: (half_family(), G_HALF, {"parity": "even", "data": FAMILY}, ga(G_HALF.r)),
    "log tail": lambda: (
        Sampled(np.exp(-(COARSE_W.r**2)), grid=COARSE_W, parity="even"),
        COARSE,
        {"parity": "even", "output_shift": 0.5},
        np.exp(-(COARSE.r**2)),
    ),
    "atomic odd": lambda: (
        Sampled(ATOMIC.r * np.exp(-ATOMIC.r), grid=ATOMIC, parity="odd"),
        ATOMIC,
        {"parity": "odd"},
        ATOMIC.r * np.exp(-ATOMIC.r),
    ),
    "zone without parity": lambda: (
        Sampled(two_families(TWO_SIDED.r), grid=TWO_SIDED, form=TWO_FAMILIES),
        ZONE_DATA,
        {"eps": 1e-8},
        np.exp(-(ZONE_DATA.r**2)),
    ),
    "data family on a gap": lambda: (
        Sampled(np.exp(-(GAP_W.r**2)), grid=GAP_W, parity="even"),
        GAP_DATA,
        {"parity": "even", "data": oc.Form(extra=[oc.power(0.5, at=0)])},
        np.exp(-(GAP_DATA.r**2)) * (1 + np.sqrt(GAP_DATA.r)),
    ),
    "families above a gap of six steps": lambda: (
        Sampled(np.exp(-(ON.r**2)), grid=ON, parity="even"),
        SIX_STEPS,
        {"data": FAMILY},
        np.exp(-(SIX_STEPS.r**2)) * (1 + SIX_STEPS.r**2 * np.log(SIX_STEPS.r)),
    ),
}
PLAN_NOISE = {"zone without parity": 1e-10, "data family on a gap": 1e-8}


@pytest.mark.parametrize("h", [1 / 64, 1 / 128])
def test_product_route_below_the_first_node_holds_as_the_step_shrinks(monkeypatch, h):
    data = oc.grids.Uniform(h=h, n=round(6.4 / h) + 1, start=0.3)
    kernel = Sampled(np.exp(-(GAP_W.r**2)), grid=GAP_W, parity="even")
    near = data.r < 4
    for conv in plans(monkeypatch, kernel, data, parity="even"):
        got = conv.execute(np.exp(-(data.r**2)))
        assert np.abs(got - np.sqrt(np.pi / 2) * np.exp(-(data.r**2) / 2))[near].max() < 1e-10


def planner(conv: oc.Conv) -> str:
    return next(line for line in conv.summary().splitlines() if line.startswith("planner: "))


def plans(monkeypatch: pytest.MonkeyPatch, kernel: Sampled, grid: oc.grids.Grid, **options: Any) -> tuple:
    """The plan in Python under OPENCONV_PURE=1 and the default plan."""
    with monkeypatch.context() as m:
        m.setattr(stored, "PURE", True)
        python = oc.Conv(kernel, grid, **options)
    return python, oc.Conv(kernel, grid, **options)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("case", PLAN_CASES)
@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_core_plan_matches_the_python_plan(monkeypatch, backend, case):
    kernel, grid, options, f = PLAN_CASES[case]()
    python, conv = plans(monkeypatch, kernel, grid, backend=backend, **{"eps": 1e-12, **options})
    assert planner(python) == "planner: product route in Python (OPENCONV_PURE=1)"
    assert planner(conv) == "planner: product route in the core"
    want = python.execute(f)
    noise = PLAN_NOISE.get(case, 1e-12)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=noise * np.abs(want).max())


@pytest.mark.skipif(stored.PURE, reason="pure mode names itself as the reason")
def test_product_route_plans_in_python_on_a_mapped_grid():
    conv = oc.Conv(sinh_family(), MAPPED, parity="even", data=FAMILY, eps=1e-12)
    keep = MAPPED.r < 30
    assert planner(conv) == "planner: product route in Python (a Mapped grid)"
    assert np.abs(conv.execute(ga(MAPPED.r)) - chain(MAPPED.r))[keep].max() <= 1e-12


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_core_plan_leaves_out_the_singular_diagonal(monkeypatch, backend):
    kernel, _ = KAPPA_CASES["kernel factor"]()
    python, conv = plans(monkeypatch, kernel, G, parity="even", backend=backend, eps=1e-12)
    f = np.exp(-(G.r**2))
    want = python.execute(f)
    assert planner(conv) == "planner: product route in the core"
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-12 * np.abs(want).max())


def test_a_term_that_is_not_finite_takes_the_python_route(monkeypatch):
    kernel = Sampled(np.exp(-SHORT.r), grid=SHORT, parity="even")
    data = oc.grids.Uniform(h=1 / 32, n=129, start=0.0)
    monkeypatch.setattr(product, "_reach", lambda *_: None)
    with monkeypatch.context() as m:
        m.setattr(stored, "PURE", True)
        with pytest.raises(ValueError, match="not finite") as python:
            oc.Conv(kernel, data, parity="even")
    with pytest.raises(ValueError, match="not finite") as default:
        oc.Conv(kernel, data, parity="even")
    assert str(default.value) == str(python.value)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:backend h2: ")
@pytest.mark.parametrize(("backend", "kind"), [("dense", core.CoreDense), ("fmm", core.CoreFMM), ("h2", core.CoreH2)])
def test_core_product_plan_survives_deepcopy_and_pickle(backend, kind):
    kernel = Sampled(np.exp(-(SINH.r**2)), grid=SINH, parity="even")
    conv = oc.Conv(kernel, G, parity="even", backend=backend)
    f = np.exp(-G.r)
    want = conv.execute(f)
    plan = vars(conv)
    backend = pickle.loads(pickle.dumps(plan["_backend"]))  # noqa: S301
    assert isinstance(backend, kind)
    assert np.array_equal(backend.execute(f, plan["_corrections"]), want)
    assert np.array_equal(copy.deepcopy(conv).execute(f), want)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_auto_takes_the_core_fmm_past_400_nodes():
    kernel = Sampled(np.exp(-(SINH.r**2)), grid=SINH, parity="even")
    assert isinstance(vars(oc.Conv(kernel, G, parity="even"))["_backend"], core.CoreDense)
    assert isinstance(vars(oc.Conv(kernel, WIDE, parity="even"))["_backend"], core.CoreFMM)


DE_DATA = oc.grids.DoubleExp(r0=1.0, h=1 / 32, n=300, t0=-3.0)
WINDOW_CASES = {
    "plain": lambda: (sinh_family(), G, {"parity": "even", "data": FAMILY}),
    "odd": lambda: (KAPPA_CASES["atomic odd"]()[0], ATOMIC, {"parity": "odd"}),
    "zero without parity": lambda: (
        KAPPA_CASES["zone and left fits"]()[0],
        ZONE_DATA,
        {"data": oc.Form(extra=[oc.power(0.5, at=0)]), "eps": 1e-8},
    ),
    "gap under parity": lambda: (KAPPA_CASES["log tail"]()[0], LOG, {"parity": "even"}),
    "data factor": lambda: (
        Sampled(np.exp(-(SINH.r**2)), grid=SINH, parity="even"),
        G,
        {"parity": "even", "data": oc.Form(oc.power(-0.5, at=0))},
    ),
    "kernel factor": lambda: (KAPPA_CASES["kernel factor"]()[0], G, {"parity": "even"}),
    "shifted": lambda: (sinh_family(), G, {"parity": "even", "data": FAMILY, "theta": 0.5}),
    "ends": lambda: (KAPPA_CASES["doubleexp"]()[0], DE_DATA, {"parity": "even"}),
}


def assembly_arguments(monkeypatch: pytest.MonkeyPatch, kernel: Sampled, grid: oc.grids.Grid, **options: Any) -> list:
    """The arguments of each _Assembly that product.plan builds on the Python route, with the outputs and the windows
    of each call of its rows and the rows it returned."""
    seen = []

    class Recorder(product._Assembly):  # noqa: SLF001
        def __init__(self, *args: Any) -> None:
            super().__init__(*args)
            self.args = args

        def rows(self, outputs: np.ndarray, spans: list) -> Any:
            out = super().rows(outputs, spans)
            seen.append((self.args, outputs, spans, out))
            return out

    monkeypatch.setattr(product, "_Assembly", Recorder)
    settings: dict[str, Any] = {
        "order": 6,
        "eps": 1e-12,
        "parity": None,
        "data": None,
        "result": None,
        "theta": 0.0,
        **options,
    }
    theta = settings.pop("theta")
    product.plan(kernel, grid, theta, why="recorded", **settings)
    return seen


def smooth_samples(interpolant: Interpolant) -> np.ndarray:
    """Samples of smooth functions in the space of the interpolant's fits: a Gaussian of its parity, and that Gaussian
    times each family."""
    r = interpolant.grid.r
    base = np.exp(-((r / (np.abs(r).max() / 4)) ** 2))
    bases = {None: [base, r * base], 1: [base], -1: [r * base]}[interpolant.parity]
    return np.stack(bases + [bases[0] * np.nan_to_num(f.of(r)) for f in interpolant.families], axis=1)


@pytest.mark.parametrize("case", WINDOW_CASES)
def test_core_windows_agree_with_python(monkeypatch, case):
    kernel, grid, options = WINDOW_CASES[case]()
    for args, outputs, spans, python in assembly_arguments(monkeypatch, kernel, grid, **options):
        folded = args[1]
        kern = core_product.kern(folded.kappa, folded.sign, grid)
        core = core_product.Windows(kern, *args[2:11], grid).rows(outputs, spans)
        samples = smooth_samples(args[2])
        want, got = python @ samples, core @ samples
        assert np.all(np.abs(got - want) <= 1e-12 * (abs(python) @ np.abs(samples)))
