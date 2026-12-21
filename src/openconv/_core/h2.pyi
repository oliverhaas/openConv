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

class Shifted:
    delta: np.ndarray
    side: np.ndarray
    starts: np.ndarray
    a: np.ndarray
    at: np.ndarray
    values: np.ndarray
    def __init__(
        self,
        delta: np.ndarray,
        side: np.ndarray,
        starts: np.ndarray,
        a: np.ndarray,
        at: np.ndarray,
        values: np.ndarray,
    ) -> None: ...

def shared_check(
    lags: np.ndarray,
    shift: int,
    target_skeleton: np.ndarray,
    source_skeleton: np.ndarray,
    target_composed: np.ndarray,
    source_composed: np.ndarray,
    ti: np.ndarray,
    sj: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    cond: float,
    eps: float,
    theta: float,
) -> tuple[bool, float, np.ndarray | None, int, int, float]: ...

class Plan(python.Planner):
    def __init__(self, kern: Kern, points: Points, eps: float, tree: Tree, budget: int | None = None) -> None: ...

class SharedPlan(python.SharedPlanner):
    lags: np.ndarray
    composed: dict[tuple[int, int, int], np.ndarray]
    def __init__(self, points: Points, eps: float, tree: Tree, budget: int | None = None) -> None: ...

def shared(points: Points, eps: float, tree: Tree, budget: int | None = None) -> dict[str, Any]: ...
def setup(kern: Kern, points: Points, eps: float, budget: int | None = None) -> dict[str, Any]: ...
def run(backend: object, f: np.ndarray, corrections: sparse.csr_array | None) -> np.ndarray: ...
