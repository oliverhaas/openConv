"""How-to example 7: a kernel from its samples on a grid of its own. The projection 2|x| K1(|x|) of e^-r, sampled on an
Atomic grid, convolved with itself on a Sinh grid, with the family x^2 log|x| at x = 0 declared and left out."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import k1

import openconv as oc


def projection(x):
    """2|x| K1(|x|), the Abel transform of e^-r, with its value 2 at x = 0."""
    a = np.abs(x)
    return np.where(a > 0, 2 * a * k1(np.where(a > 0, a, 1.0)), 2.0)


def chain(y):
    """The convolution of the projection with itself on the line."""
    return np.pi**2 / 4 * np.exp(-y) * (3 + 3 * y + y**2)


own = oc.grids.Atomic(r0=0.5, h=1 / 64, n=321)  # the kernel's grid W, x from 0 to 74
grid = oc.grids.Sinh(r0=0.5, h=1 / 64, n=321)  # the data grid, r from 0 to 37: the plan reads the kernel up to y + r
family = oc.Form(extra=[oc.power(2, at=0, logs=1)])  # x^2 log|x| at x = 0, in the kernel and in the data
# The accuracy of the samples and of their interpolant on the steps of W. At the default eps, 10 times the machine
# epsilon, the check of the samples warns here: the interpolant of degree 9 holds them to about 1e-13.
eps = 1e-12


def plan(kernel_form, data_form):
    kernel = oc.kernels.Sampled(projection(own.r), grid=own, difference=True, parity="even", form=kernel_form)
    return oc.Conv(kernel, grid, parity="even", data=data_form, eps=eps)


conv = plan(family, family)
lines = conv.summary().splitlines()
print("\n".join(line for line in lines if line.startswith(("route", "windows", "interpolation", "planner"))))
result = conv.execute(projection(grid.r))
y = conv.y
error = np.abs(result - chain(y))
print(f"declared: largest error {error.max():.1e}")

# Without the family in the kernel form the samples are not smooth at x = 0, and the check of the samples warns.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    no_kernel_family = plan(None, family)
print(f"without the kernel family: {caught[0].message}")
kernel_error = np.abs(no_kernel_family.execute(projection(grid.r)) - chain(y))
print(f"without the kernel family: largest error {kernel_error.max():.1e}")

# Without the family in the data form nothing warns, but the estimate shows the low order of the family left out.
no_data_family = plan(family, None)
data_error = np.abs(no_data_family.execute(projection(grid.r)) - chain(y))
estimate = no_data_family.estimate_error(projection(grid.r))
print(
    f"without the data family: largest error {data_error.max():.1e}, estimated {estimate.error.max():.1e},"
    f" median order {np.nanmedian(estimate.order):.1f}",
)

# The result moved onto a Uniform grid, for a next plan that takes one.
uniform = oc.grids.Uniform(h=1 / 8, n=241)  # from 0 to 30
moved = oc.interpolate(result, conv.output_grid, uniform.r, order=6, eps=eps)
moved_error = np.abs(moved - chain(uniform.r))
print(f"on a Uniform grid: largest error {moved_error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.semilogy(y, error, label="declared")
top.semilogy(y, kernel_error, label="without the kernel family")
(line,) = top.semilogy(y, data_error, "--", label="without the data family")
top.semilogy(estimate.y, estimate.error, ".", color=line.get_color(), label="its estimate")
top.set_ylabel("error")
top.legend()
bottom.plot(estimate.y, estimate.order, ".", color=line.get_color())
bottom.set_ylim(0, 6)
bottom.set_xlabel("y")
bottom.set_ylabel("order without the data family")
plt.savefig("example107_sampled_on_its_grid.png", dpi=150)
plt.show()
