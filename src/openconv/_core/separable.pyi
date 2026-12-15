import numpy as np
from scipy import sparse

def run(backend: object, f: np.ndarray, corrections: sparse.csr_array | None) -> np.ndarray: ...
