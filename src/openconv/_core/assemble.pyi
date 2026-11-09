import numpy as np

from openconv._core.sites import Analysis
from openconv.trapezoid import Sites

RATIOS: int
REASONS: tuple[str | None, ...]

class Assembly:
    rows: np.ndarray
    cols: np.ndarray
    values: np.ndarray
    numbers: np.ndarray
    terms: np.ndarray
    weights: np.ndarray
    pairs: np.ndarray
    classes: dict[str, int]
    origins: dict[str, int]

def assemble(sites: Sites, analysis: Analysis) -> Assembly: ...
def wanting(analysis: Analysis) -> list[int]: ...
