"""Kernel 3: the soft Coulomb kernel ((y - r)^2 + eps^2)^(-1/2) applied to exp(-r^2) on [-6, 6], against quadrature."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

import openconv as oc

eps = 0.1  # the branch points y +- i eps lie 1.6 steps from the axis
grid = oc.grids.Uniform(h=1 / 16, n=193, start=-6.0)
conv = oc.Conv(oc.kernels.soft_coulomb(eps), grid)
result = conv.execute(np.exp(-(grid.r**2)))


def quadrature(y):
    """The integral over [-6, 6] with r = y + eps sinh(v), where the integrand is exp(-r^2) and smooth in v."""
    f = lambda v: np.exp(-((y + eps * np.sinh(v)) ** 2))  # noqa: E731
    ends = np.arcsinh((np.array([-6.0, 6.0]) - y) / eps)
    return quad(f, *ends, points=[np.arcsinh(-y / eps)], epsabs=0, epsrel=1e-13, limit=200)[0]


y = conv.y
reference = np.array([quadrature(x) for x in y])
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
plt.savefig("example003_soft_coulomb.png", dpi=150)
plt.show()
