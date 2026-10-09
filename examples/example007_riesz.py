"""Kernel 7: the Riesz kernel |y - r|^(-alpha) applied to e^r on [0, 3], against an incomplete gamma and 1F1."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gamma, gammainc, hyp1f1

import openconv as oc

alpha = 0.5
grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
conv = oc.Conv(oc.kernels.riesz(alpha), grid)
result = conv.execute(np.exp(grid.r))

# Over r from 0 to y, the integral of |y - r|^(-alpha) e^r is e^y times the lower incomplete gamma function. Over r
# from y to 3 it is e^y times a Kummer function.
y = conv.y
a, x = 1 - alpha, 3 - y
reference = np.exp(y) * (gamma(a) * gammainc(a, y) + x**a / a * hyp1f1(a, a + 1, x))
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
plt.savefig("example007_riesz.png", dpi=150)
plt.show()
