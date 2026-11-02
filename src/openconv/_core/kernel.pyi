import numpy as np

from openconv.kernels.terms import Power
from openconv.trapezoid import Sites

class Kern:
    def outer(self, s: np.ndarray, t: np.ndarray) -> np.ndarray: ...

def affine(power: Power, y: np.ndarray) -> tuple[float, float]: ...
def describe(sites: Sites) -> Kern: ...
