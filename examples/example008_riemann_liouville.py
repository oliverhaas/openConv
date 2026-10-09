"""Kernel 8: the Riemann-Liouville integral of order nu applied to e^r on [0, 3], against the incomplete gamma P."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammainc

import openconv as oc

nu = 0.5
grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
conv = oc.Conv(oc.kernels.riemann_liouville(nu), grid)
result = conv.execute(np.exp(grid.r))

# The integral of (y - r)^(nu - 1) e^r / Gamma(nu) over r from 0 to y: e^y times the regularized gamma function P.
y = conv.y
reference = np.exp(y) * gammainc(nu, y)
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
plt.savefig("example008_riemann_liouville.png", dpi=150)
plt.show()
