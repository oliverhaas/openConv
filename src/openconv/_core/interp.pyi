from openconv.grids import Grid
from openconv.interpolant import Interpolant

class Interp:
    def __init__(self, interpolant: Interpolant) -> None: ...

def map_of(grid: Grid) -> tuple[int, float]: ...
