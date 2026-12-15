"""The FFT backend (spec Section 11): T of a Toeplitz form by scipy.fft. Its error scales with the largest output, so
it is a comparison only, and "auto" never takes it."""

from typing import TYPE_CHECKING

import numpy as np
from scipy import fft, sparse

from openconv.backends.dense import NotFiniteError
from openconv.backends.fmm import outer
from openconv.kernels.terms import inside

if TYPE_CHECKING:
    from openconv.backends import Layout, Points, Toeplitz

TOEPLITZ = (
    "backend {!r} takes Toeplitz sums only: difference kernels on Uniform grids and homogeneous kernels on Log"
    " grids of span (n + 1) h below 709.78"
)
SAME = "backend {!r} needs the same terms at every output"
SPREAD = 10.0  # the sums off the grid, which the FFT drops, may reach SPREAD times the largest output on it


class FFT:
    """T as one circular convolution of the core at every lag with right f, long enough that no term wraps around;
    apply changes no state."""

    def __init__(self, points: Points) -> None:
        z, lay = points.toeplitz, points.layout
        if z is None or lay is None:
            raise ValueError(f"{SAME.format('fft')}, and these points have no Toeplitz form on a layout")
        core, rows, cols = on_lags(points, z, lay)
        m, n = len(points.targets), len(points.sources)
        left, core, right = balanced(z, lay, core, "fft")
        lag = np.arange(-(n - 1), m)  # i - j
        self.length = fft.next_fast_len(m + n - 1, real=True)
        wrapped = np.zeros(self.length)
        wrapped[lag % self.length] = core
        self.spectrum = fft.rfft(wrapped)
        bound = fft.irfft(fft.rfft(np.abs(wrapped)) * fft.rfft(np.abs(right), self.length), self.length)
        spread(bound[:, None], m, "with |f| = 1")
        self.left_out = sparse.csr_array((-core[rows - cols + n - 1], (rows, cols)), shape=(m, n))
        self.left, self.right = left, right
        scale = points.scale
        self.flat = scale is None or bool(np.all(scale == scale[0]))  # else summary names the result form

    def apply(self, f: np.ndarray) -> np.ndarray:
        """T f for f of shape (n,) or (n, m), real or complex."""
        f = np.asarray(f)
        x = f.reshape(len(f), -1)
        if np.iscomplexobj(x):
            x = np.concatenate([x.real, x.imag], axis=1)
        g = self.right[:, None] * x
        out = fft.irfft(self.spectrum[:, None] * fft.rfft(g, self.length, axis=0), self.length, axis=0)
        spread(out, len(self.left), "for these data")
        out = (out[: len(self.left)] + self.left_out @ g) * self.left[:, None]
        if np.iscomplexobj(f):
            out = out[:, : x.shape[1] // 2] + 1j * out[:, x.shape[1] // 2 :]
        return out.reshape((len(out), *f.shape[1:]))


def on_lags(points: Points, z: Toeplitz, lay: Layout) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The core at the lags i - j from 1 - n to m - 1, 0 outside the support, and the rows and columns of the pairs left
    out, each once. NotFiniteError at a term that the sum keeps."""
    m, n = len(points.targets), len(points.sources)
    lag = np.arange(-(n - 1), m)
    u = (-lag - lay.first - lay.theta) * lay.h  # t - s at each lag
    with np.errstate(all="ignore"):
        core = np.asarray(z.core(u), float)
    core[~inside(points.support, np.zeros_like(u), u)] = 0.0
    w = np.asarray(points.weights, float)
    left_out = np.unique(np.asarray(points.left_out[0], np.int64) * n + points.left_out[1])
    found = [] if (pair := outer(z.left, z.right, points)) is None else [pair]
    for e in lag[~np.isfinite(core)]:
        i = np.arange(max(e, 0), min(m, n + e))
        kept = (w[i - e] != 0) & ~np.isin(i * n + i - e, left_out)
        found += [(int(i[kept][0]), int(i[kept][0] - e))] if kept.any() else []
    if found:
        raise NotFiniteError(*min(found))
    core[~np.isfinite(core)] = 0.0
    return core, left_out // n, left_out % n


def balanced(z: Toeplitz, lay: Layout, core: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """left, the core at every lag and right, with y^power out of left and in the other two: the core of a homogeneous
    kernel then grows no more with the lag, and left spans no more than the result form."""
    left, right = np.asarray(z.left, float), np.asarray(z.right, float)
    if not z.power:
        return left, core, right
    m, n = len(left), len(right)
    middle = (n - 1) / 2
    left = tilted(left, -z.power * lay.h * (np.arange(m) - middle))
    right = tilted(right, z.power * lay.h * (np.arange(n) - middle))
    core = tilted(core, z.power * lay.h * np.arange(-(n - 1), m))
    if not (np.isfinite(left).all() and np.isfinite(right).all() and np.isfinite(core).all()):
        raise ValueError(
            f"backend {name!r} moves the factor y^{z.power:g} of the targets into the terms, and on this grid of {n}"
            f" nodes with steps of {lay.h:.3g} they leave the floats: the dense and FMM backends take it",
        )
    return left, core, right


def spread(sums: np.ndarray, m: int, data: str) -> None:
    """Raise where the circular sums of a column past row m, the outputs off the grid that the FFT drops, exceed
    SPREAD times the largest on it: their error spreads to every output."""
    past, at = np.abs(sums[m:]).max(axis=0, initial=0.0), np.abs(sums[:m]).max(axis=0, initial=0.0)
    if (bad := past > SPREAD * at).any():
        ratio = np.divide(past, at, out=np.full(past.shape, np.inf), where=at > 0)[bad].max()
        raise ValueError(
            f"backend 'fft' also sums outputs off the grid, which it drops: {data} they reach {ratio:.1e} times the"
            " largest output on the grid, and their error spreads to every output: the dense and FMM backends take"
            " it",
        )


def tilted(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    """x e^a from the logarithm of |x|, so that e^a does not overflow where x is small."""
    with np.errstate(divide="ignore", over="ignore"):
        return np.sign(x) * np.exp(np.log(np.abs(x)) + a)
