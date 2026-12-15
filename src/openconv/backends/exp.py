"""Exponential sums (M11, Section 5.4): T of a Toeplitz form with a sum of exponentials for the far lags on each side of
the diagonal. The sources enter it box by box and each step from box to box multiplies it, so apply costs O(n)."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import linalg, sparse

from openconv.backends.fft import SAME, balanced, on_lags
from openconv.backends.fmm import MACHINE, TINY

if TYPE_CHECKING:
    from openconv.backends import Points

BOX = 48  # targets per box
NEAR = 5  # lags closer to the diagonal than this many steps are summed directly
SHORT = 128  # a side with fewer far lags than this is summed directly
SPAN = 16  # the last lag of a window over its first
SAMPLES, MAX_SAMPLES = 600, 2400  # lags that a window takes, at first and at most
MAX_RATES = 400  # rates of all windows of a side
FLIP = 3.14  # a rate whose phase turns by more per sample is rounding, and its sine is 0 at the samples
GROWTH = 300  # a rate that grows by more than e^GROWTH over its window is rounding
LARGE = 700  # a term that grows by more than e^LARGE against the envelope leaves the floats
LEAST = 1e-13  # the check and the rates ask for no less
MOST = 1e-2  # no eps above it, so a larger error names none
FLOOR = TINY / MACHINE  # values below this share of the largest count as this share
UNFIT = (
    "no sum of exponentials fits this kernel on this grid: hundreds of waves, noise, features of a few steps and a rise"
    " or fall like a Gaussian's cause that. Take another backend"
)


@dataclass(frozen=True)
class Side:
    """The sum of one side: into takes the sources of a box to its terms, step[k] carries them over k boxes, and out
    takes them to the targets of a box. Complex terms lie as real and imaginary parts next to each other in into and
    out. error is the largest over all lags, against the envelope."""

    into: np.ndarray
    step: np.ndarray
    out: np.ndarray
    error: float

    @property
    def terms(self) -> int:
        return self.step.shape[1]


class Exp:
    """T by one exponential sum per side of the diagonal and direct sums of the near lags; apply changes no state."""

    def __init__(self, points: Points, eps: float) -> None:
        z, lay = points.toeplitz, points.layout
        if z is None or lay is None:
            raise ValueError(f"{SAME.format('exp')}, and these points have no Toeplitz form on a layout")
        core, rows, cols = on_lags(points, z, lay)
        left, core, right = balanced(z, lay, core, "exp")
        (left, high), (core, wide) = unit(left), unit(core)
        fits = min(high + wide, 1023 - unit(right)[1])  # right times f then has the size of the terms where it can
        self.left, self.right = np.ldexp(left, high + wide - fits), np.ldexp(right, fits)
        m, n = len(points.targets), len(points.sources)
        ahead = lay.first + lay.theta  # the pairs at lag i - j lie i - j + ahead steps from the diagonal
        lo, hi = max(1 - n, math.ceil(NEAR - ahead)), min(m - 1, math.floor(-NEAR - ahead))  # each side's first far lag
        self.lo, self.hi = lo if m - lo >= SHORT else m, hi if n + hi >= SHORT else -n
        rows, cols = dropped(core, rows, cols, np.asarray(points.weights) != 0, range(self.hi + 1, self.lo))
        self.targets, self.boxes = m, -(-m // BOX)
        self.lower = side(core[self.lo + n - 1 :], self.lo + ahead, eps)
        self.upper = side(core[: self.hi + n][::-1], -self.hi - ahead, eps)
        self.error = float(np.max([s.error if s is not None else 0.0 for s in (self.lower, self.upper)]))
        if not self.error <= max(eps, LEAST):  # nan misses it too
            raise ValueError(missed(self.error, eps))
        # the sources that no state of a box holds: those of the far sums end before the first lag of any target
        lag = np.arange(BOX)[:, None] - np.arange(BOX + self.lo - self.hi - 2) + self.lo - 1
        self.near = np.where((lag > -n) & (lag < m), core[np.clip(lag + n - 1, 0, m + n - 2)], 0.0)
        self.left_out = sparse.csr_array((-core[rows - cols + n - 1], (rows, cols)), shape=(m, n))

    def apply(self, f: np.ndarray) -> np.ndarray:
        """T f for f of shape (n,) or (n, m), real or complex."""
        f = np.asarray(f)
        x = f.reshape(len(f), -1)
        if np.iscomplexobj(x):
            x = np.concatenate([x.real, x.imag], axis=1)
        g = np.ascontiguousarray((self.right[:, None] * x).T)
        total = np.zeros((len(g), self.boxes, BOX))
        for a in range(0, self.near.shape[1], BOX):
            block = self.near[:, a : a + BOX]
            total += boxes(g, 1 - self.lo + a, self.boxes)[:, :, : block.shape[1]] @ block.T
        if self.lower is not None:
            before = max(0, -self.lo // BOX)  # boxes of sources before those of the first targets
            x = boxes(g, 1 - self.lo - (1 + before) * BOX, self.boxes + before)
            total += self.far(self.lower, x[:, :, ::-1])
        if self.upper is not None:
            first = BOX - 1 - self.hi
            x = boxes(g, first, max(self.boxes, -(-(g.shape[1] - first) // BOX)))
            total += self.far(self.upper, x[:, ::-1])[:, ::-1, ::-1]
        out = (total.reshape(len(g), -1)[:, : self.targets].T + self.left_out @ g.T) * self.left[:, None]
        if np.iscomplexobj(f):
            half = len(g) // 2
            out = out[:, :half] + 1j * out[:, half:]
        return out.reshape((len(out), *f.shape[1:]))

    def far(self, one: Side, x: np.ndarray) -> np.ndarray:
        """What the sources x, box by box towards the last target of the side, add to the targets of each box."""
        z = carried((np.ascontiguousarray(x) @ one.into).view(one.step.dtype), one.step)
        return reals(z[:, -self.boxes :]) @ one.out.T


def dropped(
    core: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    live: np.ndarray,
    near: range,
) -> tuple[np.ndarray, np.ndarray]:
    """The left-out pairs that are not yet 0 in core, after the near lags that every pair leaves out are: taking such a
    lag off again would leave its rounding in small sums."""
    n = len(live)
    m = len(core) - n + 1
    keep = live[cols]  # a weight of 0 adds nothing
    rows, cols = rows[keep], cols[keep]
    lag, count = np.unique(rows - cols, return_counts=True)
    for e, c in zip(lag, count, strict=True):
        if int(e) in near and c == np.count_nonzero(live[max(0, -e) : min(n, m - e)]):
            core[e + n - 1] = 0.0
    keep = core[rows - cols + n - 1] != 0
    return rows[keep], cols[keep]


def missed(error: float, eps: float) -> str:
    """The message of a plan whose sums miss eps."""
    if not error < MOST:
        return UNFIT
    digit = 10.0 ** math.floor(math.log10(error))
    return (
        f"the sum of exponentials reaches {error:.1e} on this kernel, above eps = {eps:.3g}: pass"
        f" eps={min(MOST, math.ceil(error / digit * 1.0001) * digit):.0e} or larger, or another backend"
    )


def side(v: np.ndarray, start: float, eps: float) -> Side | None:
    """The exponential sum for the values v, the first of them start steps from the diagonal, or None where all are 0.

    A fit at eps and, where that misses it, one at LEAST: the better of the two.
    """
    top = float(np.abs(v).max(initial=0.0))
    if top == 0:
        return None
    v = v / top
    env, bar = envelope(v), max(eps, LEAST)
    found = None
    for goal in sorted({bar, LEAST}, reverse=True):
        try:
            rho, c = fit(v, env, start, goal)
        except ValueError:
            if found is None:
                raise
            break  # the error of the first fit tells more
        new = summed(v, env, rho, c, top)
        if found is None or not found.error <= new.error:
            found = new
        if found.error <= bar:
            break
    return found


def summed(v: np.ndarray, env: np.ndarray, rho: np.ndarray, c: np.ndarray, top: float) -> Side:
    """The sum with these rates and coefficients, and its error at every lag through the steps of apply."""
    if not rho.imag.any():
        rho, c = rho.real, c.real
    power = np.exp(np.outer(np.arange(BOX), rho))
    count = -(-len(v) // BOX)
    step = np.exp(np.outer(BOX * np.arange(math.isqrt(count - 1) + 2), rho))
    out = np.conj(c * power)
    one = np.zeros((1, count, len(rho)), power.dtype)
    one[0, 0] = 1
    got = reals(carried(one, step)) @ reals(out).T
    error = float((np.abs(got.ravel()[: len(v)] - v) / env).max())
    return Side(reals(power), step, top * reals(out), error)


def envelope(v: np.ndarray) -> np.ndarray:
    """At each lag the smaller of the largest values at closer and at farther lags, no less than FLOOR."""
    a = np.abs(v)
    return np.maximum(np.minimum(np.maximum.accumulate(a), np.maximum.accumulate(a[::-1])[::-1]), FLOOR)


def fit(v: np.ndarray, env: np.ndarray, start: float, goal: float) -> tuple[np.ndarray, np.ndarray]:
    """The rates rho and coefficients c with v[k] about the real part of the sum of c e^(rho k), within goal of env.

    Windows that reach twice as far each time give the rates, pivoted QR picks those that the fit needs, and weighted
    least squares gives the coefficients at the lags of all windows.
    """
    n, hi, end, found, lags = len(v), 0, SPAN * start, [], []
    while hi < n:
        lo, hi = int(end / SPAN - start), min(n, int(end - start) + 1)
        some, k = window(v, env, lo, hi, goal)
        found.append(some)
        lags.append(k)
        end *= 2
        if sum(map(len, found)) > MAX_RATES:
            raise ValueError(
                f"the sum of exponentials takes more than {MAX_RATES} rates on this kernel at eps = {goal:.3g}, as noise"
                " in the kernel and features of a few steps do: pass a larger eps, or another backend",
            )
    rho, k = np.unique(np.concatenate(found)), np.unique(np.concatenate(lags))
    q = n // 4
    grown = math.log(env[-1] / env[q]) / (n - 1 - q)
    rho = rho[rho.real <= max(0.0, grown) + 20 / n]  # a rate past the growth of v would outgrow it
    rho = rho[(np.outer(k, rho.real) - np.log(env[k])[:, None]).max(axis=0) < LARGE]
    if not len(rho):
        raise ValueError(UNFIT)
    a = columns(rho, k) / env[k][:, None]
    _, r, order = linalg.qr(a / np.maximum(np.abs(a).max(axis=0), TINY), mode="economic", pivoting=True)
    size = np.abs(np.diag(r))
    of = np.concatenate([np.arange(len(rho)), np.flatnonzero(rho.imag > 0)])  # the rate of each column
    rho = rho[np.unique(of[order[: len(size)][size > goal / 10 * size[0]]])]
    x = solve(rho, k, v[k], 1 / env[k])
    c = x[: len(rho)].astype(complex)
    c[rho.imag > 0] -= 1j * x[len(rho) :]
    return rho, c


def window(v: np.ndarray, env: np.ndarray, lo: int, hi: int, goal: float) -> tuple[np.ndarray, np.ndarray]:
    """The rates of v from lag lo to before hi, and the lags that gave them: more of them until they also give v between
    these lags. The slope of the envelope is taken out first, so that the small end of a steep window counts."""
    stride = -(-(hi - lo) // SAMPLES)
    while True:
        k = np.arange(lo, hi, stride)
        slope = math.log(env[k[-1]] / env[lo]) / (k[-1] - lo)
        y = v[k] * np.exp(-slope * (k - lo))
        size = np.abs(y).max()
        if size <= FLOOR:
            return np.zeros(0, complex), k
        rho = np.unique(rates(y / size, stride, max(1e-3 * goal, min(goal / 10, LEAST))))
        rho = rho[rho.real * (k[-1] - lo) < GROWTH]
        if stride == 1:
            return rho + slope, k
        mid = k[:-1] + stride // 2
        got = columns(rho, mid - lo) @ solve(rho, k - lo, y / size, np.ones(len(k)))
        miss = np.abs(got - v[mid] * np.exp(-slope * (mid - lo)) / size).max()
        if miss > MOST and 2 * len(k) > MAX_SAMPLES:
            raise ValueError(UNFIT)
        if miss < max(1e-10, goal / 10) or 2 * len(k) > MAX_SAMPLES:
            return rho + slope, k
        stride = -(-stride // 2)


def rates(y: np.ndarray, stride: int, tol: float) -> np.ndarray:
    """The rates of the exponentials in y, whose samples lie stride lags apart: as many as its Hankel matrix has
    singular values above tol, from the shift between its rows. A complex pair comes twice as its rate with the positive
    imaginary part."""
    m = (len(y) + 1) // 2
    u, s, _ = linalg.svd(y[np.add.outer(np.arange(m), np.arange(len(y) - m + 1))], full_matrices=False)
    r = max(1, min(m - 1, int((s > tol * s[0]).sum())))
    lam = linalg.eigvals(linalg.lstsq(u[:-1, :r], u[1:, :r])[0]).astype(complex)
    rho = np.log(lam[(lam != 0) & (np.abs(np.angle(lam)) < FLIP)]) / stride
    return rho.real + 1j * np.abs(rho.imag)


def columns(rho: np.ndarray, k: np.ndarray) -> np.ndarray:
    """The real part of e^(rho k) at the lags k per rate, and after them the imaginary parts of the complex rates."""
    size, angle = np.exp(np.outer(k, rho.real)), np.outer(k, rho.imag)
    return np.concatenate([size * np.cos(angle), (size * np.sin(angle))[:, rho.imag > 0]], axis=1)


def solve(rho: np.ndarray, k: np.ndarray, v: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The weighted least-squares coefficients of the columns for the values v at the lags k."""
    a = columns(rho, k) * weights[:, None]
    size = np.abs(a).max(axis=0)
    size[size == 0] = 1
    return linalg.lstsq(a / size, v * weights, cond=1e-15)[0] / size


def carried(x: np.ndarray, step: np.ndarray) -> np.ndarray:
    """z[k] = step[1] z[k - 1] + x[k] along axis 1, in groups of s = len(step) - 1 boxes and then over the groups: each
    term takes about 2 s steps at most, so roundings do not add up. Padding after the last box can overflow."""
    c, count, terms = x.shape
    s = len(step) - 1
    z = np.zeros((c, -(-count // s), s, terms), x.dtype)
    z.reshape(c, -1, terms)[:, :count] = x
    with np.errstate(over="ignore", invalid="ignore"):
        for j in range(1, s):
            z[:, :, j] += step[1] * z[:, :, j - 1]
        ends = z[:, :, -1].copy()
        for p in range(1, ends.shape[1]):
            ends[:, p] += step[-1] * ends[:, p - 1]
        z[:, 1:] += step[1:] * ends[:, :-1, None]
    return z.reshape(c, -1, terms)[:, :count]


def boxes(x: np.ndarray, start: int, count: int) -> np.ndarray:
    """count boxes of the columns x from source start on, with zeros outside x."""
    out = np.zeros((len(x), count * BOX))
    lo, hi = max(start, 0), min(start + count * BOX, x.shape[1])
    if hi > lo:
        out[:, lo - start : hi - start] = x[:, lo:hi]
    return out.reshape(len(x), count, BOX)


def unit(x: np.ndarray) -> tuple[np.ndarray, int]:
    """x over the power of 2 above its largest value, and the exponent of that power."""
    power = int(np.frexp(np.abs(x).max(initial=0.0))[1])
    return np.ldexp(x, -power), power


def reals(x: np.ndarray) -> np.ndarray:
    """The real and imaginary parts next to each other, or x where it is real."""
    return np.ascontiguousarray(x).view(float)
