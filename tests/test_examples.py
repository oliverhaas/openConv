"""The examples (spec Sections 14 and 15): one per built-in, each with its plot and its docs page."""

import inspect
import runpy
from pathlib import Path

import pytest

import openconv as oc
from openconv.kernels.builtin import Builtin

pyplot = pytest.importorskip("matplotlib.pyplot")  # only the examples need it: the wheel tests run without it

ROOT = Path(__file__).parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("example*.py"))
BOUND = 1e-8  # the largest error a kernel example may show against its reference


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_plots_its_kernel_against_its_reference(path, tmp_path, monkeypatch):
    """It plans the built-in it is named after, and saves its plot before it shows it: an interactive backend closes
    the figure with its window."""
    monkeypatch.chdir(tmp_path)
    pyplot.switch_backend("Agg")
    shown = []
    monkeypatch.setattr(pyplot, "show", lambda: shown.append((tmp_path / f"{path.stem}.png").is_file()))
    try:
        names = runpy.run_path(str(path), run_name="__main__")
    finally:
        pyplot.close("all")
    assert shown == [True]
    assert names["conv"].summary().startswith(f"{path.stem.split('_', 1)[1]}(")
    assert names["error"].max() < BOUND


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_has_its_docs_page(path):
    page = ROOT / "docs" / "examples" / f"{path.stem.split('_')[0]}.md"
    assert f'--8<-- "examples/{path.name}"' in page.read_text()


def test_every_builtin_has_its_example():
    builtins = [
        name for name in oc.kernels.__all__ if inspect.signature(getattr(oc.kernels, name)).return_annotation is Builtin
    ]
    assert sorted(path.stem.split("_", 1)[1] for path in EXAMPLES) == sorted(builtins)
