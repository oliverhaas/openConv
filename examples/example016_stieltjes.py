"""Kernel 16: the Stieltjes kernel 1 / (y + r) applied to r e^-r on a Log grid, against exponential integrals."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import exp1

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 16, n=171)  # from r = 0.001 to 41
conv = oc.Conv(oc.kernels.stieltjes(), grid)
result = conv.execute(grid.r * np.exp(-grid.r))

# The integral of r e^-r / (y + r) over the grid, from a to b.
y, a, b = conv.y, grid.r[0], grid.r[-1]
reference = np.exp(-a) - np.exp(-b) - y * np.exp(y) * (exp1(a + y) - exp1(b + y))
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
plt.savefig("example016_stieltjes.png", dpi=150)
plt.show()
