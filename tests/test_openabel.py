"""The openAbel cross-check (spec Sections 3 and 14): the Abel plans against openAbel's transforms, mode -2 included."""

import numpy as np
import pytest

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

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
