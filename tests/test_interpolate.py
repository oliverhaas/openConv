import numpy as np
import pytest
from radial import de_grid

import openconv as oc
from openconv import interpolant

MACHINE = float(np.finfo(float).eps)
GRIDS = {  # each reaches r = 12 at a step where the degree-9 interpolant of a Gaussian holds 1e-11
    "uniform": oc.grids.Uniform(h=1 / 16, n=193, start=0.0),
    "sinh": oc.grids.Sinh(r0=0.5, h=1 / 32, n=125),
    "atomic": oc.grids.Atomic(r0=0.5, h=1 / 32, n=107),
    "log": oc.grids.Log(r0=1e-6, h=1 / 32, n=525),
    "de": de_grid(12.0, 1 / 32),
}
HALF = {
    "uniform from h/2": oc.grids.Uniform(h=1 / 16, n=193, start=1 / 32),
    "sinh from h/2": oc.grids.Sinh(r0=0.5, h=1 / 32, n=125, t0=1 / 64),
    "atomic from h/2": oc.grids.Atomic(r0=0.5, h=1 / 32, n=107, t0=1 / 64),
}
SHIFTED = oc.grids.Mapped(
    lambda t: 0.3 + 0.01 * np.exp(t),
    lambda t: 0.01 * np.exp(t),
    lambda r: np.log((np.asarray(r) - 0.3) / 0.01 + 0j),
    h=1 / 16,
    n=120,
)
FAMILY = oc.Form(extra=[oc.power(2, at=0, logs=1)])


def gaussian(r: np.ndarray) -> np.ndarray:
    return np.exp(-(r**2) / 2)


@pytest.mark.parametrize("name", GRIDS)
def test_interpolate_gives_the_samples_at_the_nodes(name):
    grid = GRIDS[name]
    v = gaussian(grid.r)
    assert np.abs(oc.interpolate(v, grid, grid.r) - v).max() <= 4 * MACHINE


@pytest.mark.parametrize("name", GRIDS)
def test_interpolate_is_accurate_at_midpoints(name):
    grid = GRIDS[name]
    mid = grid.shifted(0.5).r[:-1]
    got = oc.interpolate(gaussian(grid.r), grid, mid)
    assert np.abs(got - gaussian(mid)).max() <= 1e-11


@pytest.mark.parametrize(
    ("name", "bound"),
    [
        ("uniform", 1e-9),
        ("sinh", 1e-10),
        ("atomic", 1e-10),
        ("uniform from h/2", 1e-9),
        ("sinh from h/2", 1e-10),
        ("atomic from h/2", 1e-10),
    ],
)
def test_interpolate_with_its_form_resolves_r2_log_r(name, bound):  # h = 1/16 on uniform: the cubic of cos r limits
    grid = {**GRIDS, **HALF}[name]

    def f(r: np.ndarray) -> np.ndarray:
        return np.exp(-r) + r**2 * np.log(np.where(r > 0, r, 1.0)) * np.cos(r)

    mid = grid.shifted(0.5).r[:16]
    plain = np.abs(oc.interpolate(f(grid.r), grid, mid) - f(mid)).max()
    fitted = np.abs(oc.interpolate(f(grid.r), grid, mid, FAMILY) - f(mid)).max()
    assert fitted <= bound
    assert plain >= 100 * fitted


@pytest.mark.parametrize("steps", [6, 9])
def test_interpolate_with_its_form_holds_above_a_gap(steps):
    grid = oc.grids.Uniform(h=1 / 16, n=193, start=steps / 16)
    mid = grid.shifted(0.5).r[:16]
    f = np.exp(-grid.r) + grid.r**2 * np.log(grid.r) * np.cos(grid.r)
    want = np.exp(-mid) + mid**2 * np.log(mid) * np.cos(mid)
    assert np.abs(oc.interpolate(f, grid, mid, FAMILY) - want).max() <= 1e-9


def test_interpolate_keeps_the_samples_above_a_wide_gap():
    grid = oc.grids.Uniform(h=1 / 16, n=193, start=0.7)
    v = np.exp(-grid.r)
    assert np.abs(oc.interpolate(v, grid, grid.r, FAMILY) - v).max() <= 4 * MACHINE


def test_interpolate_takes_no_zone_on_a_map_that_never_reaches_zero():
    r = np.concatenate([SHIFTED.r[:20], SHIFTED.shifted(0.5).r[:20]])
    f = np.exp(-SHIFTED.r) + SHIFTED.r**2 * np.log(SHIFTED.r) * np.cos(SHIFTED.r)
    want = np.exp(-r) + r**2 * np.log(r) * np.cos(r)
    assert np.abs(oc.interpolate(f, SHIFTED, r, FAMILY) - want).max() <= 1e-13


def test_interpolate_fills_the_gap_below_a_log_grid():
    grid = GRIDS["log"]
    r = np.array([0.0, 2.5e-7, 9e-7])
    assert np.abs(oc.interpolate(np.cos(grid.r), grid, r) - np.cos(r)).max() <= 1e-13


@pytest.mark.parametrize("h", [1 / 32, 1 / 64, 1 / 128])
def test_interpolate_below_the_first_node_holds_as_the_step_shrinks(h):
    grid = oc.grids.Uniform(h=h, n=round(6 / h), start=0.3)
    x = np.linspace(0.01, 0.29, 15)
    with pytest.warns(UserWarning, match="below the first node"):
        got = oc.interpolate(np.exp(-grid.r), grid, x)
    assert np.abs(got - np.exp(-x)).max() < 1e-6


@pytest.mark.parametrize("h", [1 / 128, 1 / 512])
def test_interpolate_below_the_first_node_keeps_a_bump_past_it_out_of_the_fit(h):
    grid = oc.grids.Uniform(h=h, n=round(12 / h), start=0.3)
    x = np.linspace(0.005, 0.295, 30)
    columns = np.stack([np.exp(-((grid.r - 1) ** 2) / 0.01), np.exp(-grid.r)], axis=1)
    got = oc.interpolate(columns, grid, x, eps=1e-5)
    assert np.abs(got[:, 0] - np.exp(-((x - 1) ** 2) / 0.01)).max() < 1e-12
    assert np.abs(got[:, 1] - np.exp(-x)).max() < 1e-6


def test_interpolate_warns_where_no_fit_holds_the_samples_below_the_first_node():
    grid = oc.grids.Uniform(h=1 / 128, n=12 * 128, start=0.3)
    with pytest.warns(UserWarning, match="below the first node"):
        oc.interpolate(np.cos(20 * grid.r), grid, np.array([0.1]))


def test_interpolate_past_the_end_is_zero_where_the_samples_decayed():
    grid = GRIDS["uniform"]
    assert oc.interpolate(gaussian(grid.r), grid, np.array([13.0]))[0] == 0.0


def test_interpolate_past_the_end_raises_where_they_did_not():
    grid = GRIDS["uniform"]
    with pytest.raises(ValueError, match=r"13.*12"):
        oc.interpolate(np.exp(-grid.r / 4), grid, np.array([1.0, 13.0]))


def test_interpolate_raises_below_the_grid():
    grid = oc.grids.Uniform(h=1 / 16, n=193, start=-1.0)
    with pytest.raises(ValueError, match="below"):
        oc.interpolate(gaussian(grid.r), grid, np.array([-2.0]))


def test_interpolate_takes_complex_samples_and_columns():
    grid = GRIDS["sinh"]
    v = gaussian(grid.r)
    mid = grid.shifted(0.5).r[:-1]
    got = oc.interpolate(np.stack([(1 + 2j) * v, v], axis=1), grid, mid)
    assert got.shape == (mid.size, 2)
    assert np.abs(got[:, 0] - (1 + 2j) * gaussian(mid)).max() <= 3e-11
    assert np.abs(got[:, 1] - gaussian(mid)).max() <= 1e-11


def test_interpolate_rejects_forms_at_other_points():
    grid = GRIDS["uniform"]
    with pytest.raises(NotImplementedError, match="at r = 0 only"):
        oc.interpolate(gaussian(grid.r), grid, grid.r, oc.Form(oc.power(-0.5, at=1.0)))


def test_interpolate_order_past_max_degree_raises():
    grid = GRIDS["uniform"]
    with pytest.raises(ValueError, match="MAX_DEGREE"):
        oc.interpolate(gaussian(grid.r), grid, grid.r, order=13)


def test_fit_past_max_fit_raises(monkeypatch):
    monkeypatch.setattr(interpolant, "MAX_FIT", 8)
    grid = GRIDS["uniform"]
    with pytest.raises(ValueError, match="MAX_FIT"):
        oc.interpolate(gaussian(grid.r), grid, grid.r, FAMILY)
