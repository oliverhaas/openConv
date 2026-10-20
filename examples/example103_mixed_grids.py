"""How-to example 3: the mixed grids. The potential of a density with shells at the scales 1/2 and 1/60 on an Atomic
grid r0 (e^(jh) - 1), which steps by about r0 h near r = 0 and grows like a Log grid beyond r0, and on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np

import openconv as oc

charges = [1, 30]  # half the 1s shell of each nuclear charge z, 2 z^3 r^2 exp(-2zr), which holds the charge 1/2


def shells(r):
    """The density divided by r^2."""
    return sum(2 * z**3 * np.exp(-2 * z * r) for z in charges)


def potential(y):
    """The charge within y seen from outside, and the charge beyond y from inside; z / 2 for each shell at y = 0."""
    safe = np.where(y == 0, 1, y)
    return sum(np.where(y == 0, 2 * z, -np.expm1(-2 * z * y) / safe) - z * np.exp(-2 * z * y) for z in charges) / 2


# From r = 0, 1/max(r, y) meets the data at y = 0: their zero r^2 makes the integral converge.
atomic = oc.grids.Atomic(r0=1 / 64, h=1 / 32, n=236)  # from r = 0 to 24, where the data are below rounding
conv = oc.Conv(oc.kernels.multipole(0), atomic, data=oc.Form(oc.power(2, at=0)))
result = conv.execute(shells(atomic.r))
y = conv.y
reference = potential(y)
error = np.abs(result - reference)
print(f"Atomic grid, {atomic.n} points: largest error {error.max():.1e}")

# A Log grid leaves out the charge below r0, whose potential, 2 z^3 r0^2 / 3 at y = r0, bounds its error.
log = oc.grids.Log(r0=1e-6, h=1 / 32, n=544)  # from r = 1e-6 to 23
log_conv = oc.Conv(oc.kernels.multipole(0), log)
log_result = log_conv.execute(log.r**2 * shells(log.r))
log_error = np.abs(log_result - potential(log_conv.y))
print(f"Log grid, {log.n} points: largest error {log_error.max():.1e}")

fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(6.4, 7.2), layout="constrained")
top.semilogx(y[1:], reference[1:], label="reference")
top.semilogx(y[1:], result[1:], "--", label="openConv")
top.set_xlabel("y")
top.set_ylabel("potential")
top.legend()
middle.loglog(atomic.r[1:], np.diff(atomic.r), label="Atomic")
middle.loglog(log.r[1:], np.diff(log.r), label="Log")
middle.set_xlabel("r")
middle.set_ylabel("step")
middle.legend()
bottom.loglog(y[1:], error[1:], label="Atomic")
bottom.loglog(log_conv.y, log_error, label="Log")
bottom.set_xlabel("y")
bottom.set_ylabel("error")
bottom.legend()
plt.savefig("example103_mixed_grids.png", dpi=150)
plt.show()
