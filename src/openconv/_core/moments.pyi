from collections.abc import Sequence
from fractions import Fraction

MAX_PREC: int
MAX_PARTS: int
MAX_DEGREES: int
MAX_LEGENDRE: int
MAX_GRADES: int
MAX_LOGS: int
MAX_NODE_SETS: int
MAX_NODES: int
MAX_POINTS: int
MAX_HEAD_TERMS: int
MAX_EM_TERMS: int
MAX_TAYLOR_TERMS: int
MAX_ZETA_SETS: int
MAX_SYSTEM: int
ZETAS: int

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
    legendre: int,
) -> list[tuple[int, int]]: ...
def head(
    own: tuple[Fraction | int, int, Fraction | int] | None,
    rest: Sequence[tuple[Fraction | int, Fraction | int, int, Fraction | int, Fraction | int, bool]],
    points: Sequence[Fraction | int],
    sgn: int,
    prec: int,
    degrees: int,
) -> list[tuple[int, int]]: ...
def head_series(
    own: tuple[Fraction | int, int, Fraction | int] | None,
    rest: Sequence[tuple[Fraction | int, Fraction | int, int, Fraction | int, Fraction | int, bool]],
    end: Fraction | int,
    sgn: int,
    prec: int,
) -> list[tuple[int, int]] | None: ...
def node_sums(
    rest: Sequence[tuple[Fraction | int, Fraction | int, int, Fraction | int, Fraction | int, bool]],
    theta: Fraction | int,
    j0: int,
    j1: int,
    prec: int,
) -> list[tuple[int, int]]: ...
def weighted_sums(
    rest: Sequence[tuple[Fraction | int, Fraction | int, int, Fraction | int, Fraction | int, bool]],
    xs: Sequence[Fraction | int],
    weights: Sequence[tuple[int, int]],
    prec: int,
) -> list[tuple[int, int]]: ...
def beta(a0: Fraction | int, a1: Fraction | int, length: Fraction | int, prec: int) -> list[tuple[int, int]]: ...
def shifted(values: Sequence[tuple[int, int]], origin: Fraction | int, prec: int) -> list[tuple[int, int]]: ...
def hurwitz(alpha: Fraction | int, a: Fraction | int, logs: int, prec: int) -> list[tuple[int, int]]: ...
def series(
    parts: Sequence[tuple[Fraction | int, Fraction | int, int, Fraction | int, Fraction | int]],
    a: Fraction | int,
    alpha: Fraction | int,
    logs: int,
    sgn: int,
    prec: int,
) -> list[tuple[int, int] | None]: ...
def taylor(
    parts: Sequence[tuple[Fraction | int, Fraction | int, int, Fraction | int, Fraction | int]],
    count: int,
    prec: int,
) -> tuple[list[tuple[int, int]], tuple[int, int]]: ...
def em_tail(
    parts: Sequence[tuple[Fraction | int, Fraction | int, int, Fraction | int, Fraction | int]],
    terms: int,
    sgn: int,
    prec: int,
) -> list[tuple[int, int]]: ...

class System:
    @property
    def scales(self) -> list[tuple[int, int]]: ...
    def solve(self, z: Sequence[tuple[int, int]]) -> list[tuple[int, int]]: ...

def system(
    rows: Sequence[tuple[tuple[Fraction | int, Fraction | int, int, Fraction | int, Fraction | int, bool] | None, int]],
    nodes: Sequence[Fraction | int],
    prec: int,
    check: int,
    moved: float,
) -> System | None: ...
