"""Kernel 17: the Kramers-Kronig kernel (2 / pi) r / (r^2 - y^2) applied to r e^-r on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import exp1, expi

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 16, n=171)  # from r = 0.001 to 41
# The principal value needs both sides of y, so the outputs lie half a step past the nodes, the last one past b.
conv = oc.Conv(oc.kernels.kramers_kronig(), grid, output_shift=0.5)
result = conv.execute(grid.r * np.exp(-grid.r))

# The principal value of the integral of (2 / pi) r^2 e^-r / (r^2 - y^2) from a to b. The pole at y and its mirror
# image at -y each give exponential integrals.
y, a, b = conv.y, grid.r[0], grid.r[-1]
pole = np.exp(-y) * (expi(y - b) - expi(y - a))
mirror = np.exp(y) * (exp1(a + y) - exp1(b + y))
reference = (2 * (np.exp(-a) - np.exp(-b)) + y * (pole - mirror)) / np.pi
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
plt.savefig("example017_kramers_kronig.png", dpi=150)
plt.show()
