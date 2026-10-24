"""Input checks shared by grids, kernels and plans (spec Section 13): numbers raise ValueError, flags TypeError."""

import math
import numbers
import operator
from typing import TypeGuard

import numpy as np

KINDS = " (a real number is an int, float, Fraction, or a NumPy or mpmath real; not a bool, complex or Decimal)"


def real(x: object) -> TypeGuard[numbers.Real]:
    """Whether x is a real number other than a bool: NumPy's and mpmath's reals count, Decimal does not."""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def kind(x: object) -> str:
    """The end of a message about x: which numbers count as real, where x does not."""
    return "" if real(x) else KINDS


def as_float(name: str, x: numbers.Real) -> float:
    """x as a float, with a ValueError rather than an OverflowError for a number beyond the range of float64."""
    try:
        return float(x)
    except OverflowError:
        raise ValueError(f"{name} lies beyond the range of float64") from None


def finite(name: str, x: float) -> float:
    v = as_float(name, x) if real(x) else math.nan
    if not math.isfinite(v):
        raise ValueError(f"{name} must be a finite real number, got {x!r}{kind(x)}")
    return v


def positive(name: str, x: float) -> float:
    v = as_float(name, x) if real(x) else math.nan
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{name} must be a positive finite number, got {x!r}{kind(x)}")
    return v


def count(name: str, n: int, least: int, most: int) -> int:
    """n as an int: an integer other than a bool, from least to most."""
    try:
        k = operator.index(n)
    except TypeError:
        k = least - 1
    if isinstance(n, bool) or not least <= k <= most:
        raise ValueError(f"{name} must be an integer from {least} to {most:,}, got {n!r}")
    return k


def flag(name: str, x: object) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise TypeError(f"{name} must be True or False, got {x!r}")
    return bool(x)
