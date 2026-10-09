"""Kernel 19: the screened multipole kernel for l = 0 applied to r^2 exp(-r^2) on an Atomic grid, against erf."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

import openconv as oc

kappa = 3.0
grid = oc.grids.Atomic(r0=0.01, h=1 / 32, n=200)  # from r = 0 to 5, with steps in r below 1 / (2 kappa)
# The data vanish like r^2 at r = 0, which the grid reaches. The form declares the factor r^2, and the samples are
# those of the rest.
conv = oc.Conv(oc.kernels.screened_multipole(0, kappa), grid, data=oc.Form(oc.power(2, at=0)))
result = conv.execute(np.exp(-(grid.r**2)))


def moment(beta, p, q):
    """The integral of r exp(-r^2 + beta r) over r from p to q."""
    g = lambda r: np.exp(-(r**2) + beta * r)  # noqa: E731
    gauss = np.exp(beta**2 / 4) * np.sqrt(np.pi) / 2 * (erf(q - beta / 2) - erf(p - beta / 2))
    return (g(p) - g(q)) / 2 + beta / 2 * gauss


# The kernel is sinh(kappa r_<) exp(-kappa r_>) / (kappa r_< r_>), so the transform is the Yukawa potential of the
# charge density exp(-r^2). Its two parts hold the charge from 0 to y and from y to b.
y, b = conv.y, grid.r[-1]
inner = np.exp(-kappa * y) * (moment(kappa, 0, y) - moment(-kappa, 0, y)) / 2
outer = np.sinh(kappa * y) * moment(-kappa, y, b)
reference = (inner + outer) / (kappa * np.where(y > 0, y, 1))
reference[y == 0] = moment(-kappa, 0, b)  # sinh(kappa y) / (kappa y) is 1 at y = 0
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
plt.savefig("example019_screened_multipole.png", dpi=150)
plt.show()
