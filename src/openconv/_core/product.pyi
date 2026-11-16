from openconv._core.kernel import Kern
from openconv.grids import Grid
from openconv.product import Kappa

class ProductKern(Kern): ...

def kern(kappa: Kappa, sign: int | None, grid: Grid) -> ProductKern: ...
