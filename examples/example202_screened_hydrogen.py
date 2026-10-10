"""Chain example 2: openAbel's mode -2 on the field of a hydrogen atom, the field summed across the line of sight."""

import matplotlib.pyplot as plt
import numpy as np
import openabel
from scipy.special import k0, k1

import openconv as oc

grid = oc.grids.Uniform(h=1 / 16, n=321)  # from r = 0 to 20
conv = oc.Conv(
    oc.Kernel(  # 2 / sqrt(r^2 - y^2) for r > y
        oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
        support="r > y",
    ),
    grid,
    order=10,
    data=oc.Form(oc.power(-2, at=0)),  # execute takes h, where the field is h / r^2
    result=oc.Form(oc.power(-2, at=0), extra=[oc.power(4, at=0, logs=1)]),  # it returns H, finite at y = 0
)
h = np.exp(-2 * grid.r) * (1 + 2 * grid.r + 2 * grid.r**2)  # the charge within r: the proton and its 1s electron
result = conv.execute(h)

# H(y) = 2x K1(x) + x^2 K0(x) with x = 2y, and the limit H(0) = 2 h(0) = 2.
y = conv.y
x = 2 * y[1:]
reference = np.concatenate([[2.0], 2 * x * k1(x) + x**2 * k0(x)])
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")
theirs = openabel.Abel(grid.n, -2, 0.0, grid.h, order=10).execute(h)
print(f"largest difference from openAbel {np.abs(result - theirs).max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example202_screened_hydrogen.png", dpi=150)
plt.show()
