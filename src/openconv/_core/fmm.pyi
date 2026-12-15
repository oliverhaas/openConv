import numpy as np
from scipy import sparse

from openconv._core.kernel import Kern
from openconv.backends import Curve, Layout, Points, Toeplitz
from openconv.backends.fmm import Chebyshev, Own, Tree
from openconv.core import CoreFMM
from openconv.memory import Budget

CHUNK: int
MAX_BLAS: int
SIGNS: dict[str, float]
EDGES: np.ndarray

class Line:
    def __init__(self, kern: Kern, targets: np.ndarray) -> None: ...
    def line(self, side: int, u: np.ndarray) -> np.ndarray: ...

def setup(kern: Kern, points: Points, eps: float, budget: int | None = None) -> dict[str, object]: ...
def bases(chebyshev: Chebyshev, tree: Tree, lay: Layout, level: int) -> tuple[np.ndarray, np.ndarray]: ...
def steps(chebyshev: Chebyshev, tree: Tree, lam: float, top: int) -> np.ndarray: ...
def traverse(
    kern: Kern,
    points: Points,
    tree: Tree,
    chebyshev: Chebyshev,
    rates: tuple[float, ...],
    sides: tuple[int, int],
    size: float,
    eps: float,
    budget: Budget,
) -> tuple[list[list[dict[str, np.ndarray]]], list[Own], tuple[np.ndarray, np.ndarray]]: ...
def admit(
    kern: Kern,
    tree: Tree,
    chebyshev: Chebyshev,
    rates: tuple[float, ...],
    sides: tuple[int, int],
    size: float,
    eps: float,
    level: int,
    a: np.ndarray,
    b: np.ndarray,
    held: np.ndarray,
    budget: Budget,
    form: Toeplitz | None = None,
) -> tuple[np.ndarray, list[dict[str, np.ndarray]], Own]: ...
def admit_shared(
    form: Toeplitz,
    chebyshev: Chebyshev,
    size: float,
    eps: float,
    level: int,
    w: float,
    x: np.ndarray,
    shifts: np.ndarray,
    rates: tuple[float, ...],
    a: np.ndarray,
    b: np.ndarray,
    rate: np.ndarray,
    usable: np.ndarray,
    todo: np.ndarray,
    budget: Budget,
) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]: ...
def shared_batch(
    core: Curve,
    w: float,
    *,
    level: int,
    size: float,
    eps: float,
    x: np.ndarray,
    coefficients: np.ndarray,
    shifts: np.ndarray,
    offsets: np.ndarray,
    d: np.ndarray,
    rate: np.ndarray,
    usable: np.ndarray,
    cleared: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]: ...
def batch(
    kern: Kern,
    start: float,
    w: float,
    *,
    depth: int,
    level: int,
    size: float,
    eps: float,
    x: np.ndarray,
    coefficients: np.ndarray,
    shifts: np.ndarray,
    rates: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    rate: np.ndarray,
    usable: np.ndarray,
    general: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]: ...
def blocks(kern: Kern, points: Points, tree: Tree, near: tuple[np.ndarray, np.ndarray]) -> dict[str, np.ndarray]: ...
def diagonals(points: Points, tree: Tree, near: tuple[np.ndarray, np.ndarray]) -> dict[str, np.ndarray]: ...
def run(backend: CoreFMM, f: np.ndarray, corrections: sparse.csr_array | None) -> np.ndarray: ...
