# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The interpolant of the product route in C (spec 2026-11-15, Section 6.2): its grid's map, stencils and fits."""

import math

import numpy as np

from openconv._core import Fallback
from openconv.grids import Atomic, DoubleExp, Log, Sinh, Uniform

MAPS = ((Uniform, LINEAR), (Log, EXPONENTIAL), (Sinh, HYPERBOLIC), (Atomic, SHIFTED), (DoubleExp, DOUBLE))


def map_of(grid):
    """The kind of the grid's map and its r0; a Mapped grid takes the Python route."""
    for cls, kind in MAPS:
        if type(grid) is cls:
            return kind, 0.0 if kind == LINEAR else float(grid.r0)
    raise Fallback("a Mapped grid")


cdef int set_power(power_t *f, power) except -1:
    f.alpha, f.odd, f.logs = float(power.alpha), bool(power.odd), int(power.logs)
    return 0


cdef int set_fit(fit_t *F, fit, list keep) except -1:
    cdef const double[:, ::1] upper = np.ascontiguousarray(fit.upper, float)
    cdef const double[:, ::1] qt = np.ascontiguousarray(fit.qt, float)
    cols = np.flatnonzero(fit.cols)
    if cols.size > MAX_FIT or fit.nodes.size > MAX_FIT:
        raise ValueError(f"a fit of {fit.nodes.size} nodes and {cols.size} columns, past MAX_FIT = {MAX_FIT}")
    nodes = np.asarray(fit.nodes)
    steps = np.diff(nodes)
    if steps.size and (steps != steps[0]).any():
        raise ValueError("the nodes of a fit must be equally spaced")
    F.first, F.stride, F.m = int(nodes[0]), int(steps[0]) if steps.size else 1, int(nodes.size)
    F.lo, F.hi = float(fit.scale[0]), float(fit.scale[1])
    F.degree, F.family_degree, F.parity = int(fit.degree), int(fit.family_degree), int(fit.parity or 0)
    F.k = int(cols.size)
    for i in range(F.k):
        F.cols[i] = int(cols[i])
    F.upper, F.qt = &upper[0, 0], &qt[0, 0]
    keep.extend([upper, qt])
    return 0


cdef class Interp:
    """An Interpolant of interpolant.py as C data; its grid's map one of the five of grids.py."""

    def __init__(self, interpolant):
        cdef interp_t *I = &self.c
        grid = interpolant.grid
        I.map.kind, I.map.r0 = map_of(grid)
        if len(interpolant.families) > MAX_FAMILIES:
            raise ValueError(f"{len(interpolant.families)} families, past MAX_FAMILIES = {MAX_FAMILIES}")
        I.n, I.p = grid.n, interpolant.degree
        I.t0, I.h = float(grid.t0), float(grid.h)
        I.low, I.r_first, I.r_last = float(interpolant.low), float(grid.r[0]), float(grid.r[grid.n - 1])
        tz = interpolant._tz
        I.u0 = (tz - grid.t0) / grid.h if math.isfinite(tz) else math.nan
        for k in range(I.p + 1):
            I.weights[k] = float(interpolant.weights[k])
        I.nfamilies = len(interpolant.families)
        for k, f in enumerate(interpolant.families):
            set_power(&I.families[k], f)
        self.keep = []
        I.zone, I.left, I.gap = (
            interpolant._zone is not None, interpolant._left is not None, interpolant._gap is not None,
        )
        if I.zone:
            set_fit(&I.zone_fit, interpolant._zone, self.keep)
        if I.left:
            set_fit(&I.left_fit, interpolant._left, self.keep)
        if I.gap:
            set_fit(&I.gap_fit, interpolant._gap, self.keep)
