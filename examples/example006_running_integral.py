"""Kernel 6: the running integral, 1 for r < y, applied to exp(-r^2) on [0, 3], against sqrt(pi) erf(y) / 2."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

import openconv as oc

grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
conv = oc.Conv(oc.kernels.running_integral(), grid)
result = conv.execute(np.exp(-(grid.r**2)))

y = conv.y
reference = np.sqrt(np.pi) / 2 * erf(y)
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
plt.savefig("example006_running_integral.png", dpi=150)
plt.show()
