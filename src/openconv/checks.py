"""Input checks shared by grids, kernels and plans (spec Section 13): numbers raise ValueError, flags TypeError."""

import math
import numbers
import operator
from typing import TypeGuard

import numpy as np


def real(x: object) -> TypeGuard[numbers.Real]:
    """Whether x is a real number other than a bool: NumPy's and mpmath's reals count, Decimal does not."""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def finite(name: str, x: float) -> float:
    if not (real(x) and math.isfinite(x)):
        raise ValueError(f"{name} must be a finite real number, got {x!r}")
    return float(x)


def positive(name: str, x: float) -> float:
    if not (real(x) and math.isfinite(x) and float(x) > 0):
        raise ValueError(f"{name} must be a positive finite number, got {x!r}")
    return float(x)


def count(name: str, n: int, least: int) -> int:
    """n as an int: an integer other than a bool, and at least least."""
    try:
        k = operator.index(n)
    except TypeError:
        k = least - 1
    if isinstance(n, bool) or k < least:
        raise ValueError(f"{name} must be an integer >= {least}, got {n!r}")
    return k


def flag(name: str, x: object) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise TypeError(f"{name} must be True or False, got {x!r}")
    return bool(x)
