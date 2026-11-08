from collections.abc import Sequence
from fractions import Fraction

MAX_PREC: int
MAX_PARTS: int
MAX_DEGREES: int
MAX_LOGS: int
MAX_NODE_SETS: int

def abel_plana(
    parts: Sequence[tuple[Fraction | int, Fraction | int, int, Fraction | int]],
    a: Fraction | int,
    alpha: Fraction | int,
    logs: int,
    origin: Fraction | int,
    s: int,
    sgn: int,
    prec: int,
    degrees: int,
) -> list[tuple[int, int]]: ...
