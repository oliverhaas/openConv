"""How-to example 6: the error estimate. The running integral of sqrt(r) exp(-r), planned with the zero sqrt(r) of the
data declared and without it: estimate_error gives the error of each and the order at which it falls with the step."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gamma, gammainc

import openconv as oc

grid = oc.grids.Uniform(h=1 / 16, n=257)  # from r = 0 to 16
r = grid.r
# Declared, the data are sqrt(r) times the samples that execute takes.
conv = oc.Conv(oc.kernels.running_integral(), grid, data=oc.Form(oc.power(0.5, at=0)))
result = conv.execute(np.exp(-r))
estimate = conv.estimate_error(np.exp(-r))
undeclared = oc.Conv(oc.kernels.running_integral(), grid)
undeclared_result = undeclared.execute(np.sqrt(r) * np.exp(-r))
undeclared_estimate = undeclared.estimate_error(np.sqrt(r) * np.exp(-r))

# The integral of sqrt(r) exp(-r) from 0 to y.
y = conv.y
reference = gamma(1.5) * gammainc(1.5, y)
error = np.abs(result - reference)
undeclared_error = np.abs(undeclared_result - reference)
for name, errors, estimated in [("declared", error, estimate), ("undeclared", undeclared_error, undeclared_estimate)]:
    print(
        f"{name}: largest error {errors.max():.1e}, estimated {estimated.error.max():.1e},"
        f" median order {np.nanmedian(estimated.order):.1f}",
    )

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
for name, errors, estimated in [("declared", error, estimate), ("undeclared", undeclared_error, undeclared_estimate)]:
    (line,) = top.loglog(y[1:], errors[1:], label=f"{name}: error")
    top.loglog(estimated.y[1:], estimated.error[1:], ".", color=line.get_color(), label=f"{name}: estimate")
    bottom.semilogx(estimated.y[1:], estimated.order[1:], ".", label=name)
top.set_ylabel("error")
top.legend(loc="center right")
bottom.set_xlabel("y")
bottom.set_ylabel("order")
bottom.legend()
plt.savefig("example106_error_estimate.png", dpi=150)
plt.show()
