"""The openAbel cross-check (spec Sections 3 and 14): the Abel plans against openAbel's transforms, mode -2 included."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch, stored

openabel = pytest.importorskip("openabel")

N, L = 101, 3.0  # openAbel's grid r_i = (i + shift) h, ending at r = L
DATA = {
    -1: lambda r: np.exp(-(r**2)),
    2: lambda r: -2 * np.sqrt(np.pi) * r * np.exp(-(r**2)),  # the derivative of sqrt(pi) exp(-r^2)
    -2: lambda r: np.exp(-(r**2)),
}
CASES = [  # openAbel's mode (forward_backward), its shift, the order, and 5 times the measured difference, rounded up
    (-1, 0.0, 2, 1e-8),
    (-1, 0.0, 6, 1e-6),
    (-1, 0.0, 10, 1e-10),
    (-1, 0.5, 2, 1e-13),
    (-1, 0.5, 6, 1e-6),
    (-1, 0.5, 10, 1e-10),
    (2, 0.5, 2, 1e-13),
    (2, 0.5, 6, 1e-7),
    (2, 0.5, 10, 1e-11),
    (-2, 0.0, 2, 1e-3),
    (-2, 0.0, 6, 1e-6),
    (-2, 0.0, 10, 1e-9),
    (-2, 0.5, 2, 1e-3),
    (-2, 0.5, 6, 1e-6),
    (-2, 0.5, 10, 1e-9),
]


def uniform(shift):
    h = L / (N - 1 + shift)
    return oc.grids.Uniform(h=h, n=N, start=shift * h)


def transform(mode):
    """The kernel, data form and result form for openAbel's mode, and the factor that turns the result into its."""
    if mode == -1:  # the forward transform
        return oc.kernels.abel(), None, None, 1.0
    if mode == 2:  # the backward transform of the derivative supplied: -1/pi times kernel 13
        return oc.kernels.abel_inverse_kernel(), None, None, -1 / np.pi
    kernel = oc.Kernel(  # the modified forward transform, as in spec Section 8
        oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
        support="r > y",
    )
    return kernel, oc.Form(oc.power(-2, at=0)), oc.Form(oc.power(-2, at=0), extra=[oc.power(4, at=0, logs=1)]), 1.0


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of the plans below, computed in parallel: Conv computes what is missing one by one."""
    prefetch(
        [
            p
            for mode, shift, k, _ in CASES
            for kernel, data, result, _ in [transform(mode)]
            for p in Sites(kernel, uniform(shift), order=k, data=data, result=result).needed()
        ],
    )


@pytest.mark.parametrize(("mode", "shift", "k", "tolerance"), CASES)
def test_agrees_with_openabel(mode, shift, k, tolerance):
    """Per output, relative to openAbel's, but at y = L, where both are 0. The rules agree for k = 2 (but at y = 0 in
    mode -1, and in mode -2 where the end at L holds the steep r^-2 at 0), and above it the far ends differ by about
    the error of each."""
    grid = uniform(shift)
    kernel, data, result, factor = transform(mode)
    f = DATA[mode](grid.r)
    ours = factor * oc.Conv(kernel, grid, order=k, data=data, result=result).execute(f)
    theirs = openabel.Abel(N, mode, shift, grid.h, order=k).execute(f)
    assert np.max(np.abs(ours - theirs)[:-1] / np.abs(theirs[:-1])) < tolerance


SCRIPT = Path(__file__).parents[1] / "benchmarks" / "vs_openabel.py"


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_timing_script_prints_the_ratios_of_goals_1_to_3():
    args = ["--rounds", "1", "--sizes", "300", "--cases", "12:0.5", "--plans", "1", "--executes", "1"]
    out = subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True, check=True)  # noqa: S603
    rows = [line for line in out.stdout.splitlines() if line.split()[:3] == ["12", "0.5", "300"]]
    assert len(rows) == 1
    fields = rows[0].split("|")
    assert fields[3].strip() == "core"
    ratios = [float(x) for x in fields[4].split()]
    assert len(ratios) == 4
    assert all(r > 0 for r in ratios)
    assert any(line.startswith("goals 1 and 2: ") for line in out.stdout.splitlines())
