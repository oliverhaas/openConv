"""Grids and functions of the radial chains of the product route (spec 2026-11-15, Section 2)."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import k1, lambertw

import openconv as oc

R0 = 0.5  # the DE map r = R0 exp(t - e^-t) of the probes
FAMILY = oc.Form(extra=[oc.power(2, at=0, logs=1)])  # r^2 log r of g_a at r = 0


def ga(x: np.ndarray) -> np.ndarray:
    """2 |x| K1(|x|), the Abel transform of e^-r, with its limit 2 at x = 0."""
    x = np.abs(x)
    return np.where(x > 0, 2 * x * k1(np.where(x > 0, x, 1.0)), 2.0)


def chain(y: np.ndarray) -> np.ndarray:
    """g_a convolved with itself on the full line."""
    return np.pi**2 / 4 * np.exp(-y) * (3 + 3 * y + y**2)


def de_phi(t: np.ndarray) -> np.ndarray:
    return R0 * np.exp(t - np.exp(-t))


def de_dphi(t: np.ndarray) -> np.ndarray:
    return de_phi(t) * (1 + np.exp(-t))


def de_inverse(r: np.ndarray) -> np.ndarray:
    """t = s + W0(e^-s) with s = log(r / R0): complex for points off the positive axis, and r = 0 at t = -inf."""
    r = np.asarray(r)
    off = np.iscomplexobj(r) or bool(np.any(np.real(r) < 0))
    with np.errstate(all="ignore"):
        s = np.log(r.astype(complex) / R0)
        t = s + lambertw(np.exp(-s))
    t = np.where(r == 0, -np.inf, t)
    return t if off else np.real(t)


def de_grid(rmax: float, h: float) -> oc.grids.Mapped:
    """The DE map from r = 1e-15 to rmax, with a node at rmax."""
    lo = brentq(lambda t: de_phi(t) - 1e-15, -6.0, 0.0)
    hi = float(de_inverse(np.asarray(rmax)))
    n = int(np.ceil((hi - lo) / h)) + 1
    return oc.grids.Mapped(de_phi, de_dphi, de_inverse, h=h, n=n, t0=hi - (n - 1) * h)
