from typing import Any

import numpy as np
from scipy import sparse

from openconv._core.kernel import Kern
from openconv.backends import Points
from openconv.backends import h2 as python
from openconv.backends.fmm import Tree

REASONS: dict[int, str]

class Pool:
    rank: np.ndarray
    at: np.ndarray
    skeleton: np.ndarray
    cols: np.ndarray
    table_at: np.ndarray
    tables: np.ndarray
    bound: np.ndarray
    def __init__(
        self,
        rank: np.ndarray,
        at: np.ndarray,
        skeleton: np.ndarray,
        cols: np.ndarray,
        table_at: np.ndarray,
        tables: np.ndarray,
        bound: np.ndarray,
    ) -> None: ...

def empty(size: int) -> Pool: ...

class Couplings:
    a: np.ndarray
    b: np.ndarray
    side: np.ndarray
    at: np.ndarray
    values: np.ndarray
    def __init__(self, a: np.ndarray, b: np.ndarray, side: np.ndarray, at: np.ndarray, values: np.ndarray) -> None: ...

class Plan(python.Planner):
    def __init__(self, kern: Kern, points: Points, eps: float, tree: Tree) -> None: ...

class SharedPlan(python.SharedPlanner):
    lags: np.ndarray
    composed: dict[tuple[int, int, int], np.ndarray]
    def __init__(self, points: Points, eps: float, tree: Tree) -> None: ...

def shared(points: Points, eps: float, tree: Tree) -> dict[str, Any]: ...
def setup(kern: Kern, points: Points, eps: float) -> dict[str, Any]: ...
def run(backend: object, f: np.ndarray, corrections: sparse.csr_array | None) -> np.ndarray: ...
