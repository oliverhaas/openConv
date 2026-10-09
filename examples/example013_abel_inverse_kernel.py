"""Kernel 13: the kernel 1 / sqrt(r^2 - y^2) for r > y applied to e^-r on a Log grid, against the Bessel K_0(y)."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import k0

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=341)  # from r = 0.001 to 41, where e^-r is below rounding
conv = oc.Conv(oc.kernels.abel_inverse_kernel(), grid)
result = conv.execute(np.exp(-grid.r))

# The integral of e^-r / sqrt(r^2 - y^2) over r from y to infinity is K_0(y).
y = conv.y
reference = k0(y)
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.semilogx(y, reference, label="reference")
top.semilogx(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.loglog(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example013_abel_inverse_kernel.png", dpi=150)
plt.show()
