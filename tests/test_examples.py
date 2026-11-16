"""The examples (spec Sections 14 and 15): one per built-in and the chains, each with its plot and its docs page."""

import inspect
import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy import special

import openconv as oc
from openconv.kernels.builtin import Builtin

pyplot = pytest.importorskip("matplotlib.pyplot")  # only the examples need it: the wheel tests run without it

ROOT = Path(__file__).parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("example*.py"))
KERNELS = [path for path in EXAMPLES if path.name.startswith("example0")]  # 0NN: kernel NN, 1NN: a how-to, 2NN: a chain
BOUND = 1e-8  # the bound on the largest error of an example against its reference
CHAIN = ROOT / "examples" / "example201_plane_convolution.py"


def run(path, tmp_path, monkeypatch):
    """The names an example leaves, run in tmp_path, and for each plot it shows whether it saved the plot first."""
    monkeypatch.chdir(tmp_path)
    pyplot.switch_backend("Agg")
    shown = []
    monkeypatch.setattr(pyplot, "show", lambda: shown.append((tmp_path / f"{path.stem}.png").is_file()))
    try:
        return runpy.run_path(str(path), run_name="__main__"), shown
    except ModuleNotFoundError as err:
        if err.name != "openabel":
            raise
        pytest.skip("it checks against openAbel, an optional test dependency, which is not installed")
    finally:
        pyplot.close("all")


def declared_kernel(_names, out):
    """Each declaration that leaves out one part gets the message for that part."""
    messages = dict(line.split(": ", 1) for line in out.splitlines() if line.startswith("without"))
    assert "power" in messages["without the point y"]
    assert "diverges" in messages["without the zero at 0"]
    assert "support" in messages["without the continuation"]


def fitted_black_box(names, _out):
    assert len(names["offsets"]) == names["calls"]


def backends(names, _out):
    relative = names["relative"]
    assert max(relative["dense"].max(), relative["fmm"].max()) < 1e-14
    assert 50 < relative["fft"].max() < 1000


def error_estimate(names, _out):
    assert 6.5 < np.nanmedian(names["estimate"].order) < 8
    assert np.nanmedian(names["undeclared_estimate"].order) < 2.5


def sampled_on_its_grid(names, out):
    assert "not smooth" in next(line for line in out.splitlines() if line.startswith("without the kernel family"))
    assert names["error"].max() < 1e-12
    assert names["moved_error"].max() < 1e-12
    assert 2.5 < np.nanmedian(names["estimate"].order) < 3.5


def chains_on_every_grid(names, _out):
    errors = names["errors"]
    assert max(errors[name].max() for name in ("Sinh", "Atomic", "Log", "DoubleExp")) < 1e-11


LESSONS = {
    "101": declared_kernel,
    "102": fitted_black_box,
    "105": backends,
    "106": error_estimate,
    "107": sampled_on_its_grid,
    "203": chains_on_every_grid,
}


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_plots_its_result_against_its_reference(path, tmp_path, monkeypatch, capsys):
    """A kernel example plans the built-in it is named after, and a how-to example shows what its page says. Each saves
    its plot before it shows it: an interactive backend closes the figure with its window."""
    names, shown = run(path, tmp_path, monkeypatch)
    assert shown == [True]
    assert names["error"].max() < BOUND
    if path in KERNELS:
        assert names["conv"].summary().startswith(f"{path.stem.split('_', 1)[1]}(")
    if lesson := LESSONS.get(path.stem.split("_")[0].removeprefix("example")):
        lesson(names, capsys.readouterr().out)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_has_its_docs_page(path):
    page = ROOT / "docs" / "examples" / f"{path.stem.split('_')[0]}.md"
    assert f'--8<-- "examples/{path.name}"' in page.read_text()


def test_every_builtin_has_its_example():
    builtins = [
        name for name in oc.kernels.__all__ if inspect.signature(getattr(oc.kernels, name)).return_annotation is Builtin
    ]
    assert sorted(path.stem.split("_", 1)[1] for path in KERNELS) == sorted(builtins)


def exact_projection(x):
    """P = 2|x| K_1(|x|), the Abel transform of e^-r."""
    a = np.abs(x)
    return np.where(a == 0, 2.0, 2 * a * special.k1(np.where(a == 0, 1.0, a)))


def exact_derivative(r):
    """P' = -2 r K_0(|r|), odd."""
    a = np.abs(r)
    return np.where(a == 0, 0.0, -2 * r * special.k0(np.where(a == 0, 1.0, a)))


def test_chain_example_1_reaches_the_accuracy_of_its_single_plans(tmp_path, monkeypatch):
    """Criterion 6: the chain misses its reference by no more than its least accurate plan misses on exact data."""
    names, _ = run(CHAIN, tmp_path, monkeypatch)
    grid, form, slope, conv = names["grid"], names["form"], names["slope"], names["conv"]
    x, r = names["wide"].r[: 2 * grid.n - 1], grid.r
    convolved = -(np.pi**2 / 4) * r * (1 + r) * np.exp(-r)  # F' = P' * P
    kernel = oc.kernels.Sampled(exact_projection(x), parity="even", form=form)
    plan = oc.Conv(kernel, grid, parity="odd", data=oc.Form(extra=slope.extra))
    errors = [
        np.abs(names["projection"][: 2 * grid.n - 1] - exact_projection(x)).max(),
        np.abs(names["derivative"] - exact_derivative(r)).max(),
        np.abs(plan.execute(exact_derivative(r)) - convolved).max(),
        np.abs(-conv.execute(convolved) / np.pi - names["reference"]).max(),
    ]
    assert names["error"].max() <= max(errors)


@pytest.mark.parametrize(
    ("family", "data", "lowest", "highest"),
    [(True, True, 6, 8), (False, True, 1, 3.5), (True, False, 1, 3.5)],
    ids=["declared", "without-kernel-family", "without-data-family"],
)
def test_chain_example_1_estimate_shows_the_lower_order_of_a_family_left_out(family, data, lowest, highest):
    """Criterion 6: plan 3 of chain example 1 on [0, 16] at h = 1/32. The median order that estimate_error shows is 6.6
    with both families, 2.0 without x^2 log|x| of P and 3.0 without log|r| of P'."""
    grid = oc.grids.Uniform(h=1 / 32, n=513)
    form = oc.Form(extra=[oc.power(2, at=0, logs=1)]) if family else None
    kernel = oc.kernels.Sampled(exact_projection(np.arange(2 * grid.n - 1) * grid.h), parity="even", form=form)
    conv = oc.Conv(kernel, grid, parity="odd", data=oc.Form(extra=[oc.log(at=0)]) if data else None)
    assert lowest < np.nanmedian(conv.estimate_error(exact_derivative(grid.r)).order) < highest
