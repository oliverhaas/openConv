"""Chain example 1: the self-convolution of e^-r in the plane, from its projections, in four plans."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import kn

import openconv as oc

grid = oc.grids.Uniform(h=1 / 32, n=1025)  # from r = 0 to 32, where e^-r is below rounding
wide = oc.grids.Uniform(h=grid.h, n=2 * grid.n + 31)  # to 65: P takes the offsets of the full line, up to 64

# 1. The projection P = 2y K1(y) of f = e^-r, the Abel transform, with the family y^2 log y at y = 0.
form = oc.Form(extra=[oc.power(2, at=0, logs=1)])
projection = oc.Conv(oc.kernels.abel(), wide, result=form).execute(np.exp(-wide.r))

# 2. Its derivative P' = 2y times the integral of f'(r) / sqrt(r^2 - y^2) for r > y, here -2y K0(y).
# The result form 1/y returns y times the integral, as openAbel's mode -2 does, with the family log y at y = 0.
slope = oc.Form(oc.power(-1, at=0), extra=[oc.log(at=0)])
derivative = oc.Conv(oc.kernels.abel_inverse_kernel(), grid, result=slope).execute(-2 * np.exp(-grid.r))

# 3. The derivative of P * P is P' * P on the full line: P' is odd, P an even Sampled kernel.
# The data are the samples P' that plan 2 returns, so the data form takes its families without its factor 1/y.
kernel = oc.kernels.Sampled(projection[: 2 * grid.n - 1], parity="even", form=form)
convolved = oc.Conv(kernel, grid, parity="odd", data=oc.Form(extra=slope.extra)).execute(derivative)

# 4. The inverse Abel transform, -1/pi times the integral of the derivative over sqrt(r^2 - y^2) for r > y.
# The outputs lie half a step off the nodes: at y = 0 the kernel is 1/r, whose integral diverges for most data.
result_form = oc.Form(extra=[oc.power(4, at=0, logs=1)])  # the family r^4 log r, for a next plan
conv = oc.Conv(oc.kernels.abel_inverse_kernel(), grid, output_shift=0.5, result=result_form)
result = -conv.execute(convolved) / np.pi

# The self-convolution of e^-r in the plane is pi r^2 K2(r) / 4.
y = conv.y
reference = np.pi * y**2 * kn(2, y) / 4
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example201_plane_convolution.png", dpi=150)
plt.show()
