"""Fitted kernels (spec Section 6.3): a smooth part from a black box, fitted at plan time with Chebyshev series."""

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from openconv.checks import as_float, kind, positive, real
from openconv.kernels.terms import Kernel, Power, Term
from openconv.weights.problem import tied

DEGREE = 24  # Chebyshev coefficients that a panel keeps
SAMPLES = 2 * DEGREE  # samples per panel: the coefficients past DEGREE measure its error
FIRST = 32 * math.sqrt(2)  # in steps: the first panel on each side of 0, then doubling; irrational, so that no edge
# lies on a kink of s, such as at x = 1, which the halving then finds
FINE = 1024  # panels narrower than a step / FINE hold g to their largest sample, and must resolve it
MAX_PANELS = 10**6  # on each side of 0: 200 MB of coefficients
CHUNK = 4096  # panels per batch of samples
SMALL = 128  # points up to which a series is summed in closed form, past which Clenshaw is faster
MACHINE = float(np.finfo(float).eps)
TINY = float(np.finfo(float).tiny)
MAX_TOL = 1e-2
NOISE = (  # the end of both errors where s is not smooth
    "noise past tol relative to s reads as roughness too, as an absolute error does where s decays: compute s to"
    " tol relative to its values, or raise tol"
)

type Smooth = Callable[[np.ndarray], np.ndarray]


def _transform() -> np.ndarray:
    """Values at the SAMPLES Chebyshev points of the first kind to the coefficients of T_0 to T_(SAMPLES - 1)."""
    k = np.arange(SAMPLES)
    angles = np.outer(k, 2 * k + 1) % (4 * SAMPLES)  # reduced as integers: cos of the large angles loses digits
    c = 2 / SAMPLES * np.cos(angles * np.pi / (2 * SAMPLES))
    c[0] /= 2
    return c


NODES = np.cos((2 * np.arange(SAMPLES) + 1) * np.pi / (2 * SAMPLES))  # decreasing, never the ends of a panel
TRANSFORM = _transform()
ORDERS = np.arange(DEGREE)


@dataclass(frozen=True)
class Panels:
    """A piecewise Chebyshev series: one row of DEGREE coefficients for each panel between consecutive edges."""

    edges: np.ndarray
    coefficients: np.ndarray

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """The series at x, which must lie within the edges."""
        e = self.edges
        i = np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 2)
        a, b = e[i], e[i + 1]
        xi = np.clip((x - a / 2 - b / 2) / (b / 2 - a / 2), -1.0, 1.0)  # in halves: edges near the largest float
        if np.size(x) <= SMALL:  # T_k(xi) = cos(k arccos xi): few operations for the nodes of a stencil
            return np.sum(np.cos(np.arccos(xi)[..., None] * ORDERS) * self.coefficients[i], axis=-1)
        columns = self.coefficients.T  # Clenshaw, which needs no DEGREE values per point
        b1, b2 = np.zeros(np.shape(x)), np.zeros(np.shape(x))
        for k in range(DEGREE - 1, 0, -1):
            b1, b2 = columns[k][i] + 2 * xi * b1 - b2, b1
        return columns[0][i] + xi * b1 - b2


@dataclass(frozen=True)
class Piece:
    """The coefficient of a term of a fit: the series at the offset x times e^(-rate x) from lo to hi, NaN elsewhere."""

    panels: Panels
    rate: float
    lo: float
    hi: float
    power: float | None  # None: x = y - r; else x = log(r / y), and the coefficient takes y^power

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
            x = y - r if self.power is None else np.log(r / y)
            within = (x >= self.lo) & (x <= self.hi)
            x = np.where(within, x, 0.0)
            out = np.where(within, self.panels(x) * np.exp(-self.rate * x), np.nan)
            return out if self.power is None else y**self.power * out


@dataclass(frozen=True)
class Declared:
    """The coefficient of a Fitted kernel before its fit: s at the offset x, from the black box."""

    smooth: Smooth
    power: float | None  # as in Piece

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        y, r = np.asarray(y, float), np.asarray(r, float)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            x = y - r if self.power is None else np.log(r / y)
            out = _values(self.smooth, x)
            return out if self.power is None else y**self.power * out


@dataclass(frozen=True, init=False)
class Fitted(Kernel):
    """s(y - r) prod F_c, or y^(q - sum alpha_c) s(log(r / y)) prod F_c, with s from a vectorized black box (spec 6.3).

    execute never calls s; estimate_error and each new plan fit it again.
    tail=kappa declares a kink s = G(x) e^(-kappa |x|).
    """

    smooth: Smooth
    tail: float | None
    tol: float

    def __init__(  # noqa: PLR0913
        self,
        smooth: Smooth,
        *factors: Power,
        difference: bool = False,
        homogeneous: float | None = None,
        support: str = "all",
        tail: float | None = None,
        tol: float = 1e-14,
    ) -> None:
        if not callable(smooth):
            raise TypeError(f"smooth must be a vectorized callable of x, got {smooth!r}")
        super().__init__(Term(0.0, *factors), support=support, difference=difference, homogeneous=homogeneous)
        if self.difference == (self.homogeneous is not None):
            raise ValueError("a Fitted kernel needs difference=True or homogeneous=q, and not both (spec 6.3)")
        kappa = None if tail is None else positive("tail", tail)
        if not (real(tol) and MACHINE <= as_float("tol", tol) <= MAX_TOL):
            raise ValueError(
                f"tol must be between machine epsilon ({MACHINE!r}) and {MAX_TOL:g}, got {tol!r}{kind(tol)}",
            )
        power = None if self.homogeneous is None else self.homogeneous - sum(p.alpha for p in factors)
        object.__setattr__(self, "terms", (Term(Declared(smooth, power), *factors),))
        object.__setattr__(self, "smooth", smooth)
        object.__setattr__(self, "tail", kappa)
        object.__setattr__(self, "tol", float(tol))

    def fit(self, r: np.ndarray, ends: tuple[float, float], order: int) -> Kernel:
        """The kernel with s fitted for points from ends[0] to ends[1] and stencils of order nodes on the nodes r, of a
        Log grid if the kernel is homogeneous. Each side of 0 is fitted on its own, and continued past 0 by the other
        side's fit (spec 6.2, rule 4)."""
        r = np.asarray(r, float)
        factors, power = self.terms[0].factors, _power(self.terms[0])
        if self.homogeneous is None:
            u, extent, plus = r, ends[1] - ends[0], "r < y"  # x = y - r > 0 where r < y
        else:
            u, extent, plus = np.log(r), math.log(ends[1]) - math.log(ends[0]), "r > y"  # x = log(r / y)
        if not math.isfinite(extent):
            raise ValueError(
                f"the offsets x that the plan takes reach {extent}, beyond float64: take units of r in which the grid"
                " spans less than the largest float",
            )
        minus = "r > y" if plus == "r < y" else "r < y"
        inner = {1: self.support in ("all", plus), -1: self.support in ("all", minus)}  # the sides in the support
        steps = np.diff(u)
        step, reach = float(steps.min()), (order + 1) * float(steps.max())
        if not step > 0:
            raise ValueError(
                f"steps of the grid round to 0 in float64 at r = {r[np.argmin(steps)]:.6g}, and the fit of s takes its"
                " scale from the smallest step: shift or rescale the grid so that its points stay apart",
            )
        wide = max(extent, reach)
        lo, hi = -wide if inner[-1] else -reach, wide if inner[1] else reach
        kappa = self.tail or 0.0
        if kappa and inner[1] and inner[-1]:
            _check_pieces(factors, r)
        # g = s e^(kappa |x|) on the sides in the support; on a side outside it, the other side's e^(kappa |x|) goes on
        rates = (kappa if inner[1] else -kappa, kappa if inner[-1] else -kappa)
        _check_across(self.smooth, reach, step, rates, self.tol, _hint(kappa, both=inner[1] and inner[-1]))
        panels = fit_panels(self.smooth, (lo, hi), step, rates, self.tol)
        if not kappa:
            terms = [Term(Piece(panels, 0.0, lo, hi, power), *factors)]
        else:
            terms = [Term(Piece(panels, kappa, -reach, hi, power), *factors, support=plus)] if inner[1] else []
            terms += [Term(Piece(panels, -kappa, lo, reach, power), *factors, support=minus)] if inner[-1] else []
        return Kernel(*terms, support=self.support, difference=self.difference, homogeneous=self.homogeneous)


def _power(term: Term) -> float | None:
    """The power of y that the declared coefficient takes."""
    declared = term.coefficient
    if not isinstance(declared, Declared):
        raise TypeError(f"a Fitted kernel's term takes the declared s, got {declared!r}")
    return declared.power


def _hint(kappa: float, *, both: bool) -> str:
    """What makes s smooth across 0, for a support with both sides of 0 or one."""
    if not both:
        return "pass s with its smooth continuation past 0, outside the support"
    if kappa:
        return "tail=kappa needs s = G(x) e^(-kappa |x|) with G smooth across 0, so drop it for a smooth s"
    return "pass tail=kappa for a kink e^(-kappa |x|) there"


def _check_pieces(factors: tuple[Power, ...], r: np.ndarray) -> None:
    """With a tail, each side of r = y is a term of its own, on which a factor at y must be integrable."""
    for p in factors:
        with np.errstate(all="ignore"):
            at_y = bool(np.all(p.point(r) == r))
        if at_y and (alpha := tied(Fraction(p.alpha))) <= -1:
            raise ValueError(
                f"with tail, a Fitted kernel fits each side of r = y as a term of its own, and the factor with exponent"
                f" {float(alpha):g} at r = y diverges on each side alone: declare the kernel with Kernel and Term instead",
            )


def _values(smooth: Smooth, x: np.ndarray) -> np.ndarray:
    """s at x from the black box, as real numbers of the shape of x."""
    try:
        s = np.asarray(smooth(x))
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"smooth failed on an array of x ({type(err).__name__}: {err}): Fitted calls smooth with numpy arrays, so"
            " it needs numpy functions such as np.exp and np.where in place of math.exp and if",
        ) from err
    if np.iscomplexobj(s):
        raise ValueError("smooth returned complex values, but kernels are real")
    if s.dtype.kind == "f" and s.dtype.itemsize < np.dtype(float).itemsize:
        raise ValueError(f"smooth must return float64 values, got {s.dtype}: the fit needs their 16 digits")
    try:
        return np.broadcast_to(s.astype(float), np.shape(x))
    except ValueError:
        raise ValueError(
            f"smooth must return values of the shape of x, got shape {s.shape} for {np.shape(x)}",
        ) from None


def fit_panels(
    smooth: Smooth,
    span: tuple[float, float],
    step: float,
    rates: tuple[float, float],
    tol: float,
) -> Panels:
    """Panels of g = s e^(rate |x|) from span[0] <= 0 to span[1] >= 0, the rate of x > 0 first: each side on its own,
    on panels of at least step / FINE."""
    ep, cp = _fit_side(smooth, 1, span[1], step, rates[0], tol)
    em, cm = _fit_side(smooth, -1, -span[0], step, rates[1], tol)
    signs = (-1.0) ** ORDERS  # T_k(-xi) = (-1)^k T_k(xi): the panels of z = -x as panels of x
    return Panels(np.concatenate([-em[::-1], ep[1:]]), np.concatenate([cm[::-1] * signs, cp]))


def _samples(smooth: Smooth, x: np.ndarray, exponent: np.ndarray) -> np.ndarray:
    """g = s(x) e^exponent at the points x."""
    with np.errstate(all="ignore"):
        s = _values(smooth, x)
        half = np.exp(exponent / 2)  # in two halves, so that a tiny s times a huge e^exponent is finite
        g = np.where(s == 0, 0.0, s * half * half)
    bad = ~np.isfinite(g)
    if bad.any():
        raise ValueError(f"smooth is not finite at x = {x[bad][0]:.6g}, where the plan fits it (spec 6.3)")
    return g


def _resolved(  # noqa: PLR0913, PLR0917
    g: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    tol: float,
    low: float,
    least: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The kept coefficients of each panel's samples g, and whether the rest fall below tol times its smallest sample,
    or its largest where the samples change sign or the panel is narrower than low, or below the float64 noise."""
    c = g @ TRANSFORM.T
    a = np.abs(g)
    width = hi - lo
    one = (np.all(g > 0, axis=1) | np.all(g < 0, axis=1)) & (width > low)
    size = np.where(one, a.min(1), a.max(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        log = np.log(a)
        spread = np.where(one, log.max(1) - log.min(1), (g.max(1) - g.min(1)) / np.where(size > 0, size, 1.0))
    condition = (np.abs(lo / 2 + hi / 2) + width) / width  # the size of the coordinates, in panel widths
    floor = np.maximum(max(tol, 4 * MACHINE), (condition * spread + 1) * MACHINE)
    tail = np.abs(c[:, DEGREE:]).max(1)
    return c[:, :DEGREE], tail <= np.maximum(floor * size, least)


def _check_across(  # noqa: PLR0913, PLR0917
    smooth: Smooth,
    reach: float,
    step: float,
    rates: tuple[float, float],
    tol: float,
    hint: str,
) -> None:
    """Raises unless g is smooth across 0: resolved, or smooth to the rounding of its largest sample, on one panel from
    -w to w for some w from reach down to a step, or vanishing on the narrowest. A panel whose samples lie below the
    float64 range to tol says nothing, since a kink can hide between them."""
    w, vanishes = reach, False
    while w >= step:
        x = w * NODES[None, :]
        exponent = np.where(x > 0, rates[0] * x, -rates[1] * x)
        g = _samples(smooth, x, exponent)
        with np.errstate(over="ignore", under="ignore"):
            least = TINY * np.exp(exponent.min(1))
        vanishes = bool(np.abs(g).max() * tol <= least[0])
        rounding = np.abs((g @ TRANSFORM.T)[0, DEGREE:]).max() <= 8 * MACHINE * np.abs(g).max()
        if not vanishes and (rounding or _resolved(g, np.array([-w]), np.array([w]), tol, step / FINE, least)[1][0]):
            return
        w /= 2
    if vanishes:  # s vanishes around 0 on the scale of a step
        return
    weight = {(True, True): " e^(tail |x|)", (True, False): " e^(tail x)", (False, True): " e^(-tail x)"}
    raise ValueError(
        f"s{weight.get((rates[0] > 0, rates[1] > 0), '')} is not smooth across x = 0 on the scale of the grid steps,"
        f" where the stencils at r = y take each side's fit past 0 (spec 6.2, rule 4): {hint}, declare its singular"
        f" factor at r = y with power or log, or refine the grid for features narrower than a step; {NOISE}",
    )


def _fit_side(  # noqa: PLR0913, PLR0917
    smooth: Smooth,
    side: int,
    extent: float,
    step: float,
    rate: float,
    tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The edges and coefficients of panels of s(side z) e^(rate z) on 0 <= z <= extent: FIRST steps wide at 0,
    doubling out to extent, then halved until each is resolved."""
    edges = [0.0]
    while edges[-1] < extent:
        edges.append(min(extent, max(FIRST * step, 2 * edges[-1])))
    todo = list(itertools.pairwise(edges))
    done: list[tuple[float, float, np.ndarray]] = []
    low = step / FINE
    while todo:
        if len(done) + len(todo) > MAX_PANELS:
            raise ValueError(f"the fit of s needs more than MAX_PANELS = {MAX_PANELS:,} panels: s is not smooth enough")
        batch, todo = todo[:CHUNK], todo[CHUNK:]
        lo, hi = (np.array(v) for v in zip(*batch, strict=True))
        z = (lo / 2 + hi / 2)[:, None] + (hi - lo)[:, None] / 2 * NODES
        g = _samples(smooth, side * z, rate * z)
        with np.errstate(over="ignore", under="ignore"):
            least = TINY * np.exp(np.minimum(rate * lo, rate * hi))
        c, ok = _resolved(g, lo, hi, tol, low, least)
        done += [(lo[j], hi[j], c[j]) for j in np.flatnonzero(ok)]
        for j in np.flatnonzero(~ok):
            mid = lo[j] / 2 + hi[j] / 2
            if hi[j] - lo[j] <= max(low, 128 * MACHINE * hi[j]):
                raise ValueError(
                    f"s is not smooth near x = {side * mid:.6g} on the scale of the grid steps, where the plan fits it"
                    " (spec 6.3): pass its singular points as factors, declare a kink with Kernel and Term (spec 6.2,"
                    f" rules 1 and 5), or refine the grid for features narrower than a step; {NOISE}",
                )
            todo += [(lo[j], mid), (mid, hi[j])]
    done.sort(key=lambda p: p[0])
    return np.array([p[0] for p in done] + [done[-1][1]]), np.array([p[2] for p in done])
