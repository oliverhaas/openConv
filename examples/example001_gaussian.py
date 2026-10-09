"""Kernel 1: the Gaussian exp(-(y - r)^2 / (2 sigma^2)) applied to exp(-r^2) on [0, 3], against the closed form."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

import openconv as oc

sigma = 0.5
grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
conv = oc.Conv(oc.kernels.gaussian(sigma), grid)
result = conv.execute(np.exp(-(grid.r**2)))

# The integral of exp(-(y - r)^2 / (2 sigma^2) - r^2) over r from 0 to 3.
y = conv.y
c, m = 1 + 1 / (2 * sigma**2), y / (1 + 2 * sigma**2)
reference = np.exp(-c * m * (y - m)) * np.sqrt(np.pi / c) / 2 * (erf(np.sqrt(c) * (3 - m)) + erf(np.sqrt(c) * m))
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
plt.savefig("example001_gaussian.png", dpi=150)
plt.show()
