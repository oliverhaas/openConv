"""Chain example 3: the projections of e^-r, each the result of an Abel transform, convolved on the line, on each of the
five grids. The kernel is a Sampled kernel on a grid of its own."""

import warnings

import matplotlib.pyplot as plt
import numpy as np

import openconv as oc

# The Abel transform of e^-r has the family y^2 log y at y = 0. Grids whose map is linear at r = 0 need it in the forms,
# Log and DoubleExp grids do not: their nodes crowd towards r = 0, where the family is below rounding.
family = oc.Form(extra=[oc.power(2, at=0, logs=1)])
# Per grid: the data grid to about 36, where e^-r is below rounding, the kernel's own grid to about 73, since the plan
# reads the kernel up to y + r, the form, and eps, the accuracy of the samples on the steps of the kernel's grid.
cases = {
    "Uniform": (oc.grids.Uniform(h=1 / 16, n=577), oc.grids.Uniform(h=1 / 16, n=1169), family, 1e-10),
    "Sinh": (oc.grids.Sinh(r0=0.5, h=1 / 64, n=320), oc.grids.Sinh(r0=0.5, h=1 / 64, n=365), family, 1e-12),
    "Atomic": (oc.grids.Atomic(r0=0.5, h=1 / 64, n=276), oc.grids.Atomic(r0=0.5, h=1 / 64, n=321), family, 1e-12),
    "Log": (oc.grids.Log(r0=1e-13, h=1 / 64, n=2147), oc.grids.Log(r0=1e-13, h=1 / 64, n=2192), None, 1e-12),
    "DoubleExp": (
        oc.grids.DoubleExp(r0=0.5, h=1 / 128, n=935),
        oc.grids.DoubleExp(r0=0.5, h=1 / 128, n=1023),
        None,
        1e-12,
    ),
}

ys, results, errors = {}, {}, {}
for name, (grid, own, form, eps) in cases.items():
    # abel() warns on the Sinh and DoubleExp grids, which its accuracy tests do not cover: the closed form checks it here.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "the accuracy tests of abel")
        projection = oc.Conv(oc.kernels.abel(), grid, result=form).execute(np.exp(-grid.r))
        samples = oc.Conv(oc.kernels.abel(), own, result=form).execute(np.exp(-own.r))
    # The projection 2|x| K1(|x|) is even, so the samples cover x >= 0, and so do the data.
    kernel = oc.kernels.Sampled(samples, grid=own, difference=True, parity="even", form=form)
    conv = oc.Conv(kernel, grid, parity="even", data=form, eps=eps)
    results[name] = conv.execute(projection)
    # The convolution of the projection with itself on the line.
    y = ys[name] = conv.y
    reference = np.pi**2 / 4 * np.exp(-y) * (3 + 3 * y + y**2)
    errors[name] = np.abs(results[name] - reference)
    print(f"{name}: {grid.n} nodes, largest error {errors[name].max():.1e}")
error = np.concatenate(list(errors.values()))

y = np.linspace(0, 36, 721)
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.semilogy(y, np.pi**2 / 4 * np.exp(-y) * (3 + 3 * y + y**2), color="black", label="reference")
for name in cases:
    top.semilogy(ys[name], np.abs(results[name]), "--", label=name)
    bottom.semilogy(ys[name], errors[name], label=name)
top.set_ylabel("result")
top.legend()
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example203_chains_on_every_grid.png", dpi=150)
plt.show()
