"""Data and result forms (spec Section 8): power and log factors at constant points, and extra families."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from openconv.kernels.terms import MAX_FACTORS, Power


def _constant(factors: Iterable[Power]) -> tuple[Power, ...]:
    factors = tuple(factors)
    for f in factors:
        if not isinstance(f, Power):
            raise TypeError(f"the factors of a form must come from power or log, got {f!r}")
        if callable(f.at):
            raise TypeError(f"forms need constant points, got a callable in {f!r}")
    return factors


@dataclass(frozen=True, init=False)
class Form:
    """S(r) or R(y) as a product of factors; extra lists the families the function still carries (spec 8)."""

    factors: tuple[Power, ...]
    extra: tuple[Power, ...]

    def __init__(self, *factors: Power, extra: Iterable[Power] = ()) -> None:
        if len(factors) > MAX_FACTORS:
            raise ValueError(f"a form takes at most {MAX_FACTORS} factors, got {len(factors)}")
        if not isinstance(extra, Iterable):
            raise TypeError(f"extra must be an iterable of factors from power or log, got {extra!r}")
        object.__setattr__(self, "factors", _constant(factors))
        object.__setattr__(self, "extra", _constant(extra))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """The product of the factors at x."""
        x = np.asarray(x, float)
        out = np.ones(x.shape)
        for f in self.factors:
            out = out * f(np.zeros(x.shape), x)
        return out
