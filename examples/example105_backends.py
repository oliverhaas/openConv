"""How-to example 5: the backends and their timing. The Gaussian of example 1 on [0, 8], planned on each backend for
grids of 257 to 4097 points, with the time to plan and to execute, and the error of each backend at every output."""

import time
import timeit
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

import openconv as oc

sigma = 0.5
sizes = [257, 513, 1025, 2049, 4097]
backends = ["dense", "fmm", "fft"]  # "auto" takes the dense backend up to n = 2000 and the FMM above
planned = {backend: [] for backend in backends}
executed = {backend: [] for backend in backends}
results = {}
for n in sizes:
    grid = oc.grids.Uniform(h=8 / (n - 1), n=n)
    f = np.exp(-(grid.r**2))
    for backend in backends:
        start = time.perf_counter()
        conv = oc.Conv(oc.kernels.gaussian(sigma), grid, backend=backend)
        planned[backend].append(time.perf_counter() - start)
        executed[backend].append(timeit.timeit(partial(conv.execute, f), number=10) / 10)
        results[backend] = conv.execute(f)
        print(f"n = {n}, {backend}: plan {planned[backend][-1]:.3f} s, execute {executed[backend][-1] * 1e3:.3f} ms")
print(conv.summary().splitlines()[1])  # T of the last plan, on the FFT

# The integral of exp(-(y - r)^2 / (2 sigma^2) - r^2) over r from 0 to 8, as in example 1.
y = conv.y
c, m = 1 + 1 / (2 * sigma**2), y / (1 + 2 * sigma**2)
reference = np.exp(-c * m * (y - m)) * np.sqrt(np.pi / c) / 2 * (erf(np.sqrt(c) * (8 - m)) + erf(np.sqrt(c) * m))
error = np.abs(results["fmm"] - reference)
print(f"largest error {error.max():.1e}")
relative = {backend: np.abs(results[backend] - reference) / reference for backend in backends}
for backend in backends:
    print(f"{backend}: largest error divided by the result {relative[backend].max():.1e}")

fig, axes = plt.subplot_mosaic([["plan", "execute"], ["error", "error"]], layout="constrained")
for backend in backends:
    axes["plan"].loglog(sizes, planned[backend], "o-", label=backend)
    axes["execute"].loglog(sizes, executed[backend], "o-", label=backend)
    axes["error"].semilogy(y, relative[backend], label=backend)
for name in ["plan", "execute"]:
    axes[name].set_xticks(sizes[::2], [str(n) for n in sizes[::2]])
    axes[name].minorticks_off()
    axes[name].set_xlabel("n")
    axes[name].set_ylabel(f"time to {name} in s")
axes["execute"].legend()
axes["error"].set_xlabel("y")
axes["error"].set_ylabel("error divided by the result")
plt.savefig("example105_backends.png", dpi=150)
plt.show()
