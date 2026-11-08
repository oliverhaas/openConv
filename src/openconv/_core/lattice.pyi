import numpy as np

MAX_WEIGHTS: int

def polynomial(
    samples: np.ndarray,
    logs: np.ndarray,
    scale: np.ndarray,
    s: np.ndarray,
    c: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
