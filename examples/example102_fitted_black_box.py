"""How-to example 2: a Fitted kernel from a black-box function. The equation u_t + u_xxx = 0 takes u(x, 0) = exp(-x^2)
at t = 1/3 to its convolution with the Airy function Ai, which the kernel takes from SciPy, a black box to the plan."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import airy

import openconv as oc

offsets = []


def ai(x):
    """Ai at the offsets x = y - r, which it records."""
    offsets.append(np.array(x).ravel())
    return airy(x)[0]


grid = oc.grids.Uniform(h=1 / 16, n=257, start=-8.0)  # from x = -8 to 8, where the data are below rounding
conv = oc.Conv(oc.kernels.Fitted(ai, difference=True), grid)
calls = len(offsets)
result = conv.execute(np.exp(-(grid.r**2)))
sampled = np.concatenate(offsets)
print(f"the plan calls Ai {calls} times, at {sampled.size} offsets; the execute calls it {len(offsets) - calls} times")

# The convolution of Ai with exp(-x^2).
y = conv.y
reference = np.sqrt(np.pi) * np.exp(y / 4 + 1 / 96) * airy(y + 1 / 16)[0]
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (kernel, top, bottom) = plt.subplots(3, 1, figsize=(6.4, 7.2), layout="constrained")
x = np.linspace(sampled.min(), sampled.max(), 2001)
kernel.plot(x, airy(x)[0], label="Ai")
kernel.plot(sampled, airy(sampled)[0], ".", markersize=2, label="the offsets of the plan")
kernel.set_xlabel("x")
kernel.legend()
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example102_fitted_black_box.png", dpi=150)
plt.show()
