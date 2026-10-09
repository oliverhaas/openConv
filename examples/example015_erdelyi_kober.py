"""Kernel 15: the Erdelyi-Kober kernel 2r (r^2 - y^2)^(nu - 1) / Gamma(nu) applied to exp(-r^2) on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np

import openconv as oc

nu = 0.25
grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)  # from r = 0.001 to 8.1, where the data are below rounding
conv = oc.Conv(oc.kernels.erdelyi_kober(nu), grid)
result = conv.execute(np.exp(-(grid.r**2)))

# With s = r^2 - y^2 the transform is the integral of s^(nu - 1) exp(-y^2 - s) / Gamma(nu) over s > 0: exp(-y^2).
y = conv.y
reference = np.exp(-(y**2))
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
plt.savefig("example015_erdelyi_kober.png", dpi=150)
plt.show()
