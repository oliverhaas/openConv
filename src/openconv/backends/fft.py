"""The FFT backend (spec Section 11): T of a Toeplitz form by scipy.fft. Its error scales with the largest output, so
it is a comparison only, and "auto" never takes it."""

from typing import TYPE_CHECKING

import numpy as np
from scipy import fft, sparse

from openconv.backends.dense import NotFiniteError
from openconv.backends.fmm import outer
from openconv.kernels.terms import inside

if TYPE_CHECKING:
    from openconv.backends import Points

TOEPLITZ = (
    "backend 'fft' takes Toeplitz sums only: difference kernels on Uniform grids and homogeneous kernels on Log"
    " grids (spec 11)"
)
SAME = (
    "backend 'fft' needs the same terms at every output: limit rows of the result form, singular curves that move with"
    " the output and target factors that are not finite break them (spec 11)"
)


class FFT:
    """T as one circular convolution of the core at every lag with right f, long enough that no term wraps around;
    apply changes no state."""

    def __init__(self, points: Points) -> None:
        z, lay = points.toeplitz, points.layout
        if z is None or lay is None:
            raise ValueError(SAME)
        m, n = len(points.targets), len(points.sources)
        lag = np.arange(-(n - 1), m)  # i - j
        u = (-lag - lay.first - lay.theta) * lay.h  # t - s at each lag
        with np.errstate(all="ignore"):
            core = np.asarray(z.core(u), float)
        core[~inside(points.support, np.zeros_like(u), u)] = 0.0
        w = np.asarray(points.weights, float)
        pairs = np.asarray(points.left_out[0], np.int64) * n + points.left_out[1]
        left_out = np.unique(pairs)  # a pair listed twice once
        rows, cols = left_out // n, left_out % n
        found = [] if (pair := outer(z.left, z.right, points)) is None else [pair]
        for e in lag[~np.isfinite(core)]:
            i = np.arange(max(e, 0), min(m, n + e))
            kept = (w[i - e] != 0) & ~np.isin(i * n + i - e, left_out)
            found += [(int(i[kept][0]), int(i[kept][0] - e))] if kept.any() else []
        if found:
            raise NotFiniteError(*min(found))
        core[~np.isfinite(core)] = 0.0
        left, right = np.asarray(z.left, float), np.asarray(z.right, float)
        if z.power:  # y^power leaves left for core and right: a core that grows with the lag spoils every output
            middle = (n - 1) / 2
            left = tilted(left, -z.power * lay.h * (np.arange(m) - middle))
            right = tilted(right, z.power * lay.h * (np.arange(n) - middle))
            core = tilted(core, z.power * lay.h * lag)
            if not (np.isfinite(left).all() and np.isfinite(right).all() and np.isfinite(core).all()):
                raise ValueError(
                    f"backend 'fft' moves the factor y^{z.power:g} of the targets into the terms, and on this grid of"
                    f" {n} steps of {lay.h:.3g} they leave the floats: the dense and FMM backends take it (spec 11)",
                )
        self.length = fft.next_fast_len(m + n - 1, real=True)
        wrapped = np.zeros(self.length)
        wrapped[lag % self.length] = core
        self.spectrum = fft.rfft(wrapped)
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
        out = (out[: len(self.left)] + self.left_out @ g) * self.left[:, None]
        if np.iscomplexobj(f):
            out = out[:, : x.shape[1] // 2] + 1j * out[:, x.shape[1] // 2 :]
        return out.reshape((len(out), *f.shape[1:]))


def tilted(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    """x e^a from the logarithm of |x|, so that e^a does not overflow where x is small."""
    with np.errstate(divide="ignore", over="ignore"):
        return np.sign(x) * np.exp(np.log(np.abs(x)) + a)
