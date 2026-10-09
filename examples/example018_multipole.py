"""Kernel 18: the multipole kernel r_<^l / r_>^(l + 1) applied to r^(l + 2) exp(-r^2) on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gamma, gammainc

import openconv as oc

l = 2  # noqa: E741
grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)  # from r = 0.001 to 8.1, where the data are below rounding
conv = oc.Conv(oc.kernels.multipole(l), grid)
result = conv.execute(grid.r ** (l + 2) * np.exp(-(grid.r**2)))

# The potential of the charge density r^l exp(-r^2) in the l-th multipole. The charge from the grid start a to y,
# seen from outside, gives the lower incomplete gamma function. The charge beyond y is seen from inside.
y, a = conv.y, grid.r[0]
s = l + 1.5
inner = gamma(s) * (gammainc(s, y**2) - gammainc(s, a**2)) / (2 * y ** (l + 1))
outer = y**l * np.exp(-(y**2)) / 2
reference = inner + outer
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.loglog(y, reference, label="reference")
top.loglog(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.loglog(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example018_multipole.png", dpi=150)
plt.show()
