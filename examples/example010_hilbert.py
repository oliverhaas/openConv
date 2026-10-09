"""Kernel 10: the Hilbert kernel 1 / (pi (y - r)) applied to e^r on [0, 3], against exponential integrals."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expi

import openconv as oc

grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
# The principal value needs both sides of y, so the outputs lie half a step past the nodes, the last one past r = 3.
conv = oc.Conv(oc.kernels.hilbert(), grid, output_shift=0.5)
result = conv.execute(np.exp(grid.r))

y = conv.y
reference = -np.exp(y) / np.pi * (expi(3 - y) - expi(-y))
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
plt.savefig("example010_hilbert.png", dpi=150)
plt.show()
