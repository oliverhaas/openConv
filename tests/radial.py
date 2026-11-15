"""Grids and functions of the radial chains of the product route (spec 2026-11-15, Section 2)."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw

import openconv as oc

R0 = 0.5  # the DE map r = R0 exp(t - e^-t) of the probes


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
    hi = float(de_inverse(rmax))
    n = int(np.ceil((hi - lo) / h)) + 1
    return oc.grids.Mapped(de_phi, de_dphi, de_inverse, h=h, n=n, t0=hi - (n - 1) * h)
