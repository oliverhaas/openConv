"""How-to example 4: parity. The Hilbert transform of the odd function r exp(-r^2) on the whole line, from its samples
on r >= 0: parity="odd" takes f(r) on r < 0 as -f(-r), on a Uniform grid and folded into the kernel on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import dawsn

import openconv as oc


def odd(r):
    """r exp(-r^2), which is odd."""
    return r * np.exp(-(r**2))


def transform(y):
    """The principal value of the integral of r exp(-r^2) / (pi (y - r)) over the whole line."""
    return (2 * y * dawsn(y) - 1) / np.sqrt(np.pi)


# The principal value needs both sides of y, so the outputs lie half a step past the nodes.
uniform = oc.grids.Uniform(h=1 / 16, n=129)  # from r = 0 to 8, where the data are below rounding
conv = oc.Conv(oc.kernels.hilbert(), uniform, parity="odd", output_shift=0.5)
result = conv.execute(odd(uniform.r))
y = conv.y
reference = transform(y)
error = np.abs(result - reference)
print(f"Uniform grid: largest error {error.max():.1e}")

# Without parity, the plan integrates over r >= 0 only.
half = oc.Conv(oc.kernels.hilbert(), uniform, output_shift=0.5).execute(odd(uniform.r))
print(f"Uniform grid without parity: largest error {np.abs(half - reference).max():.1e}")

# A Log grid leaves out [-r0, r0], where the odd data are below r0.
log = oc.grids.Log(r0=1e-9, h=1 / 16, n=365)  # from r = 1e-9 to 7.6
log_conv = oc.Conv(oc.kernels.hilbert(), log, parity="odd", output_shift=0.5)
log_error = np.abs(log_conv.execute(odd(log.r)) - transform(log_conv.y))
print(f"Log grid: largest error {log_error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label='parity="odd"')
top.plot(y, half, ":", label="without parity")
top.set_xlabel("y")
top.set_ylabel("result")
top.legend()
bottom.loglog(y, error, label="Uniform")
bottom.loglog(log_conv.y, log_error, label="Log")
bottom.set_xlabel("y")
bottom.set_ylabel("error")
bottom.legend()
plt.savefig("example104_parity.png", dpi=150)
plt.show()
