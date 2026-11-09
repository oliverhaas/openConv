import os
from collections.abc import Iterable

import numpy as np

FORMAT: int
FILE: str
MAX_CORE_CACHE: int
MAX_INTS: int
MAX_DOUBLES: int

class Store:
    def __init__(
        self,
        shipped: str | os.PathLike[str] | None,
        folder: str | os.PathLike[str] | None,
        limit: int = ...,
    ) -> None: ...
    def get(self, key: bytes) -> tuple[tuple[int, ...], np.ndarray] | None: ...
    def put(self, key: bytes, ints: tuple[int, ...], doubles: np.ndarray) -> None: ...
    def origin(self, key: bytes) -> str | None: ...
    def __len__(self) -> int: ...
    @property
    def full(self) -> bool: ...

def write(path: str | os.PathLike[str], records: Iterable[tuple[bytes, tuple[int, ...], np.ndarray]]) -> None: ...
