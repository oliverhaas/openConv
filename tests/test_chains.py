"""Chains of Abel transforms and a convolution on every grid: goals 2 and 3 of spec M8."""

import contextlib

import numpy as np
import pytest
from radial import FAMILY, chain, de_grid, ga
from scipy import integrate

import openconv as oc

pytestmark = pytest.mark.filterwarnings("ignore:the accuracy tests of abel")

MACHINE = np.finfo(float).eps
GRIDS = ["uniform", "sinh", "atomic", "log", "de"]
BOUND = {"uniform": 2e-8, "sinh": 1e-12, "atomic": 1e-12, "log": 1e-12, "de": 1e-13}  # goal 2


def grid(name: str, reach: float) -> oc.grids.Grid:
    """The grid of spec Section 2 from r = 0, or from r0, to at least reach."""
    if name == "uniform":
        return oc.grids.Uniform(h=1 / 8, n=int(np.ceil(reach * 8)) + 1, start=0.0)
    if name == "sinh":
        return oc.grids.Sinh(r0=0.5, h=1 / 64, n=int(np.ceil(np.arcsinh(reach / 0.5) * 64)) + 1)
    if name == "atomic":
        return oc.grids.Atomic(r0=0.5, h=1 / 64, n=int(np.ceil(np.log1p(reach / 0.5) * 64)) + 1)
    if name == "log":
        return oc.grids.Log(r0=1e-13, h=1 / 64, n=int(np.ceil(np.log(reach / 1e-13) * 64)) + 1)
    return de_grid(reach, 1 / 128)


def setting(name: str) -> tuple[oc.grids.Grid, oc.grids.Grid, oc.Form | None, float]:
    """The data grid to r = 36, the kernel grid to x = 73, the form of g_a and eps on the grid name."""
    form = FAMILY if name in ("uniform", "sinh", "atomic") else None
    return grid(name, 36), grid(name, 73), form, 1e-8 if name == "uniform" else 1e-12


def convolve(samples, data, name, form=None, eps=1e-12):
    """The even convolution of the data on the data grid of name with the kernel samples on its kernel grid."""
    data_grid, kernel_grid, _, _ = setting(name)
    kernel = oc.kernels.Sampled(samples, grid=kernel_grid, difference=True, parity="even", form=form)
    conv = oc.Conv(kernel, data_grid, parity="even", data=form, eps=eps)
    return conv.y, conv.execute(data)


@pytest.mark.parametrize("name", GRIDS)
def test_exact_e_r_chain(name):
    data_grid, kernel_grid, form, eps = setting(name)
    y, out = convolve(ga(kernel_grid.r), ga(data_grid.r), name, form, eps)
    assert np.abs(out - chain(y))[y < 30].max() <= BOUND[name]


@pytest.mark.parametrize("name", GRIDS)
def test_abel_then_convolve_e_r_chain(name):
    data_grid, kernel_grid, form, eps = setting(name)
    fa = oc.Conv(oc.kernels.abel(), data_grid, result=form).execute(np.exp(-data_grid.r))
    samples = oc.Conv(oc.kernels.abel(), kernel_grid, result=form).execute(np.exp(-kernel_grid.r))
    y, out = convolve(samples, fa, name, form, eps)
    assert np.abs(out - chain(y))[y < 30].max() <= 10 * np.abs(fa - ga(data_grid.r)).max()


@pytest.mark.parametrize("name", GRIDS)
def test_abel_then_convolve_gaussian_chain(name):
    """f = g = e^-r^2: f_a = sqrt(pi) e^-y^2. Abel steps on Uniform at h = 1/8 err past eps = 1e-8: the plan warns."""
    data_grid, kernel_grid, _, eps = setting(name)
    fa = oc.Conv(oc.kernels.abel(), data_grid).execute(np.exp(-(data_grid.r**2)))
    samples = oc.Conv(oc.kernels.abel(), kernel_grid).execute(np.exp(-(kernel_grid.r**2)))
    noisy = pytest.warns(UserWarning, match="noise") if name == "uniform" else contextlib.nullcontext()
    with noisy:
        y, out = convolve(samples, fa, name, eps=eps)
    exact = np.pi * np.sqrt(np.pi / 2) * np.exp(-(y**2) / 2)
    bound = 10 * np.abs(fa - np.sqrt(np.pi) * np.exp(-(data_grid.r**2))).max() + 1e-14
    assert np.abs(out - exact)[y < 30].max() <= bound


@pytest.mark.parametrize("builtin", [oc.kernels.gaussian(1.0), oc.kernels.exponential(1.0)], ids=["gaussian", "exp"])
def test_sampled_agrees_with_its_builtin(builtin):
    data_grid = oc.grids.Uniform(h=1 / 16, n=257, start=0.0)
    kernel_grid = oc.grids.Uniform(h=1 / 16, n=513, start=0.0)
    f = np.exp(-(data_grid.r**2) / 2)
    sampled = oc.kernels.Sampled(
        builtin(kernel_grid.r, 0 * kernel_grid.r),
        grid=kernel_grid,
        difference=True,
        parity="even",
    )
    a = oc.Conv(builtin, data_grid, parity="even", eps=1e-12)
    b = oc.Conv(sampled, data_grid, parity="even", eps=1e-12)
    estimate = max(a.estimate_error(f).error.max(), b.estimate_error(f).error.max())
    out = a.execute(f)
    assert np.abs(out - b.execute(f)).max() <= 10 * estimate + 100 * MACHINE * np.abs(out).max()


def test_route_a_reference_for_a_kernel_without_closed_form():
    """g = 1 / (1 + r^2)^2 has g_a = pi / (2 (1 + x^2)^(3/2)); quad splits each output's integral at r = y."""

    def gk(x):
        return np.pi / (2 * (1 + x * x) ** 1.5)

    data_grid, kernel_grid, _, _ = setting("sinh")
    y, out = convolve(gk(kernel_grid.r), ga(data_grid.r), "sinh", FAMILY)
    inside = np.flatnonzero(y < 30)
    pick = inside[:: len(inside) // 12][:12]

    def integrand(r, at):
        return ga(np.array([r]))[0] * (gk(at - r) + gk(at + r))

    for i in pick:
        pieces = [(0, y[i]), (y[i], 36)] if y[i] > 0 else [(0, 36)]
        reference = sum(
            integrate.quad(integrand, lo, hi, args=(y[i],), epsabs=1e-15, epsrel=1e-13, limit=400)[0]
            for lo, hi in pieces
        )
        assert abs(out[i] - reference) <= 1e-12
