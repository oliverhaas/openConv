import numpy as np
from scipy import sparse

from openconv._core.kernel import Kern
from openconv.forms import Form
from openconv.grids import Grid
from openconv.interpolant import Interpolant
from openconv.product import Kappa

class ProductKern(Kern): ...

class Windows:
    def __init__(
        self,
        kern: ProductKern,
        data: Interpolant,
        form: Form | None,
        rule: tuple[np.ndarray, np.ndarray, np.ndarray],
        em: np.ndarray,
        s: int,
        tau: np.ndarray,
        y: np.ndarray,
        r: np.ndarray,
        jac: np.ndarray,
        grid: Grid,
    ) -> None: ...
    def rows(self, outputs: np.ndarray, spans: list[list[tuple[int, int]]]) -> sparse.csr_array: ...

def kern(kappa: Kappa, sign: int | None, grid: Grid) -> ProductKern: ...
