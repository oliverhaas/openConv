"""How-to example 1: declaring your own kernel. The integral of f(sqrt(x^2 + y^2)) cos(omega x) over the line, which
takes the kernel 2r cos(omega sqrt(r^2 - y^2)) / sqrt(r^2 - y^2) for r > y, declared by its singular points."""

import matplotlib.pyplot as plt
import numpy as np

import openconv as oc

omega = 2


def coefficient(y, r):
    """2 cos(omega s) with s = sqrt(r^2 - y^2), and past the support r > y its smooth continuation 2 cosh(omega s)."""
    z = r**2 - y**2
    s = np.sqrt(np.abs(z))
    return 2 * np.where(z >= 0, np.cos(omega * s), np.cosh(omega * np.where(z < 0, s, 0.0)))


# r / sqrt(r^2 - y^2) is r |r - y|^(-1/2) |r + y|^(-1/2): a factor at each of the points 0, y and -y.
kernel = oc.Kernel(
    oc.Term(coefficient, oc.power(1, at=0), oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
    support="r > y",
)
grid = oc.grids.Uniform(h=1 / 32, n=193)  # from r = 0 to 6, where the data are below rounding
conv = oc.Conv(kernel, grid)
result = conv.execute(np.exp(-(grid.r**2)))

# The integral of exp(-x^2 - y^2) cos(omega x) over x.
y = conv.y
reference = np.sqrt(np.pi) * np.exp(-(y**2) - omega**2 / 4)
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

# Three declarations that each leave out one part of the one above.
wrong = {
    "without the point y": oc.Kernel(
        oc.Term(
            lambda y, r: coefficient(y, r) / np.sqrt(np.abs(r - y)),
            oc.power(1, at=0),
            oc.power(-0.5, at=lambda y: -y),
        ),
        support="r > y",
    ),
    "without the zero at 0": oc.Kernel(
        oc.Term(lambda y, r: r * coefficient(y, r), oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
        support="r > y",
    ),
    "without the continuation": oc.Kernel(
        oc.Term(
            lambda y, r: 2 * np.cos(omega * np.sqrt(r**2 - y**2)),
            oc.power(1, at=0),
            oc.power(-0.5, at=lambda y: y),
            oc.power(-0.5, at=lambda y: -y),
        ),
        support="r > y",
    ),
}
for name, declared in wrong.items():
    try:
        with np.errstate(divide="ignore", invalid="ignore"):  # the plan reads these coefficients at r = y and r < y
            oc.Conv(declared, grid)
    except ValueError as exception:
        print(f"{name}: {exception}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example101_declared_kernel.png", dpi=150)
plt.show()
