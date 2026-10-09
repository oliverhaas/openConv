"""Kernel 2: the Lorentzian a / (pi ((y - r)^2 + a^2)) applied to exp(-r^2) on [-6, 6], against the Voigt profile."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import wofz

import openconv as oc

a = 0.1  # the poles y +- i a lie 1.6 steps from the axis
grid = oc.grids.Uniform(h=1 / 16, n=193, start=-6.0)
conv = oc.Conv(oc.kernels.lorentzian(a), grid)
result = conv.execute(np.exp(-(grid.r**2)))

# exp(-r^2) is below rounding past |r| = 6, so the reference is the integral over the line. That is the real part of
# the Faddeeva function w(y + i a).
y = conv.y
reference = wofz(y + 1j * a).real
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
plt.savefig("example002_lorentzian.png", dpi=150)
plt.show()
