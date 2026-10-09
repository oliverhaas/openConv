"""Kernel 14: the Cormack kernel 2r T_n(y / r) / sqrt(r^2 - y^2) for r > y applied to r^n exp(-r^2) on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np

import openconv as oc

n = 3  # the reference below holds for n = 3
grid = oc.grids.Log(r0=1e-3, h=1 / 64, n=577)  # from r = 0.001 to 8.1, where the data are below rounding
conv = oc.Conv(oc.kernels.cormack(n), grid)
result = conv.execute(grid.r**n * np.exp(-(grid.r**2)))

# With u^2 = r^2 - y^2 the transform is the integral of 2 r^n T_n(y / r) exp(-y^2 - u^2) over u > 0. Here
# r^3 T_3(y / r) = y^3 - 3 y u^2, which gives sqrt(pi) exp(-y^2) times the Hermite polynomial H_3(y) / 8.
y = conv.y
reference = np.sqrt(np.pi) * y * (y**2 - 1.5) * np.exp(-(y**2))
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
plt.savefig("example014_cormack.png", dpi=150)
plt.show()
