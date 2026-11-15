"""Grids and functions of the radial chains of the product route (spec 2026-11-15, Section 2)."""

import numpy as np
from scipy.special import k1

import openconv as oc

R0 = 0.5  # the r0 of the DoubleExp grids
FAMILY = oc.Form(extra=[oc.power(2, at=0, logs=1)])  # r^2 log r of g_a at r = 0


def ga(x: np.ndarray) -> np.ndarray:
    """2 |x| K1(|x|), the Abel transform of e^-r, with its limit 2 at x = 0."""
    x = np.abs(x)
    return np.where(x > 0, 2 * x * k1(np.where(x > 0, x, 1.0)), 2.0)


def chain(y: np.ndarray) -> np.ndarray:
    """g_a convolved with itself on the full line."""
    return np.pi**2 / 4 * np.exp(-y) * (3 + 3 * y + y**2)


def de_grid(rmax: float, h: float) -> oc.grids.DoubleExp:
    """The DoubleExp grid from r = 1e-15 to rmax, with a node at rmax."""
    lo, hi = (float(oc.grids.double_exponential(R0).inverse(np.asarray(r))) for r in (1e-15, rmax))
    n = int(np.ceil((hi - lo) / h)) + 1
    return oc.grids.DoubleExp(r0=R0, h=h, n=n, t0=hi - (n - 1) * h)
