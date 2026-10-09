"""Diagnostics (spec Section 13): the warnings where a grid does not suit a kernel."""

from typing import TYPE_CHECKING

import numpy as np

from openconv import parity as mirrors
from openconv.grids import Atomic, Log
from openconv.kernels.builtin import Builtin

if TYPE_CHECKING:
    from fractions import Fraction

    from openconv.grids import Grid
    from openconv.kernels.builtin import Supported
    from openconv.kernels.terms import Kernel

SLACK = 1e-6  # a step this far past a width still resolves it: the rounding of the nodes


def support(kernel: Kernel, grid: Grid, parity: str | None) -> list[str]:
    """A warning for a built-in on a grid that its accuracy tests do not cover (spec 6.5), and under parity its parity
    tests neither (spec 14)."""
    if not isinstance(kernel, Builtin):
        return []
    grids = kernel.grids if parity is None else kernel.grids + kernel.parity_grids
    if any(isinstance(grid, kind) and (starts is None or origin(grid) in starts) for kind, starts in grids):
        return []
    listed = names(kernel.grids)
    if parity is not None and kernel.parity_grids:
        listed += f", and under parity {names(kernel.parity_grids)}"
    message = (
        f"the accuracy tests of {kernel.name} cover {listed}, not this {type(grid).__name__} grid from"
        f" r = {grid.r[0]:.6g}, so its accuracy here is not known (spec 6.5)"
    )
    return [message]


def names(grids: Supported) -> str:
    """The grids as a message lists them."""
    out = []
    for kind, starts in grids:
        where = "" if starts is None else " from r = 0" + (" or half a step" if len(starts) > 1 else "")
        out.append(f"{kind.__name__} grids{where}")
    return ", ".join(out[:-1]) + (" and " if len(out) > 1 else "") + out[-1]


def origin(grid: Grid) -> Fraction | None:
    """Where r = 0 lies in steps from the first node, 0 or -1/2, as parity takes it; None elsewhere (spec 7)."""
    try:
        return mirrors.start(grid)
    except ValueError:
        return None


def resolution(kernel: Kernel, grid: Grid) -> list[str]:
    """Warnings for a built-in with a length scale that the steps of the grid do not resolve (spec 13)."""
    if not isinstance(kernel, Builtin):
        return []
    out = []
    for scale in kernel.scales:
        if scale.axis == "t" and isinstance(grid, (Log, Atomic)) and grid.h > scale.width * (1 + SLACK):
            out.append(
                f"{kernel.name} needs steps h of at most {scale.rule} = {scale.width:.3g} on {type(grid).__name__}"
                f" grids, which keep its errors near 1e-3 or below at order 6, but the grid has h = {grid.h:.3g}:"
                " refine the grid (spec 13)",
            )
        if scale.axis == "r":
            step, at = largest_step(grid)
            if step > scale.width * (1 + SLACK):
                out.append(
                    f"{kernel.name} needs steps in r of at most {scale.rule} = {scale.width:.3g}, which keep its"
                    f" errors near 1e-3 or below at order 6, but the grid steps by {step:.3g} at r = {at:.6g}:"
                    " refine the grid (spec 13)",
                )
    return out


def largest_step(grid: Grid) -> tuple[float, float]:
    """The largest step in r and the r where it starts: at an end of the grid, since every map steps most there."""
    r = grid.map.phi(grid.t0 + grid.h * np.array([0.0, 1.0, grid.n - 2, grid.n - 1]))
    first, last = float(r[1] - r[0]), float(r[3] - r[2])
    return (first, float(r[0])) if first > last else (last, float(r[2]))
