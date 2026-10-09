"""Kernel 12: the Abel transform, with the kernel 2r / sqrt(r^2 - y^2) for r > y, of exp(-r^2) on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)  # from r = 0.001 to 8.1, where the data are below rounding
conv = oc.Conv(oc.kernels.abel(), grid)
result = conv.execute(np.exp(-(grid.r**2)))

# The integral of 2r exp(-r^2) / sqrt(r^2 - y^2) over r from y to infinity.
y = conv.y
reference = np.sqrt(np.pi) * np.exp(-(y**2))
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
plt.savefig("example012_abel.png", dpi=150)
plt.show()
