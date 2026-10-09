"""Kernel 20: the thin-disc kernel 4r / (r + y) K(4ry / (r + y)^2) applied to 1 on a Log grid: a uniform annulus."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ellipe, ellipk

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=257)  # from r = 0.001 to 2.98
conv = oc.Conv(oc.kernels.thin_disc(), grid, output_shift=0.5)
result = conv.execute(np.ones(grid.n))


def disc(c, y):
    """The integral of the kernel over r from 0 to c: the potential at y in the plane of a uniform disc of radius c."""
    m = np.minimum(y / c, c / y) ** 2  # below 1, since the outputs lie between the nodes
    return np.where(y < c, 4 * c * ellipe(m), 4 * y * (ellipe(m) - (1 - m) * ellipk(m)))


y, a, b = conv.y, grid.r[0], grid.r[-1]
reference = disc(b, y) - disc(a, y)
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
plt.savefig("example020_thin_disc.png", dpi=150)
plt.show()
