"""Kernel 5: exp(-(y - r) / tau) for r < y applied to exp(-r^2) on [0, 3], against the closed form in erf."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

import openconv as oc

tau = 0.5
grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
conv = oc.Conv(oc.kernels.causal_exponential(tau), grid)
result = conv.execute(np.exp(-(grid.r**2)))

# The integral of exp(-(y - r) / tau - r^2) over r from 0 to y. Its exponent is -(r - s)^2 + s^2 - y / tau.
y = conv.y
s = 1 / (2 * tau)
reference = np.exp(s**2 - y / tau) * np.sqrt(np.pi) / 2 * (erf(y - s) + erf(s))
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
plt.savefig("example005_causal_exponential.png", dpi=150)
plt.show()
