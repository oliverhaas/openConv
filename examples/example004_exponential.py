"""Kernel 4: exp(-kappa |y - r|) applied to exp(-r^2) on [0, 3], against the closed form in erfc."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc

import openconv as oc

kappa = 2.0
grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
conv = oc.Conv(oc.kernels.exponential(kappa), grid)
result = conv.execute(np.exp(-(grid.r**2)))

# The integral of exp(-kappa |y - r| - r^2) over r from 0 to 3, below y and above it.
y = conv.y
below = np.exp(-kappa * y) * (erfc(kappa / 2 - y) - erfc(kappa / 2))
above = np.exp(kappa * y) * (erfc(y + kappa / 2) - erfc(3 + kappa / 2))
reference = np.sqrt(np.pi) / 2 * np.exp(kappa**2 / 4) * (below + above)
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
plt.savefig("example004_exponential.png", dpi=150)
plt.show()
