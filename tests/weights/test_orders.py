"""Order and accuracy of the corrected rule with the engine's weights (checks B, C, D and F of the notes)."""

import math
from fractions import Fraction

import pytest

from openconv.weights import Factor, Problem, prefetch, weights
from openconv.weights.problem import MAX_LOGS
from openconv.weights.routes import CTX, num

HALF = Fraction(1, 2)
K = 6


def s_plus(k):
    return list(range(-((k - 1) // 2), k // 2 + 1))


def order(coarse, fine):
    return math.log2(coarse / fine)


def tolerance(measured):
    """5 times the measured error, rounded up to a power of ten (spec Section 14)."""
    return 10.0 ** math.ceil(math.log10(5 * measured))


def corrections(sets, h, u, stencil):
    """sum_j (sum_p (log h)^p set[p][j]) u(j): the weights in double, as the engine returns them, at the site's log."""
    return CTX.fsum(
        sum(CTX.log(h) ** sum(p) * CTX.mpf(s[i]) for p, s in sets.items()) * u(j) for i, j in enumerate(stencil)
    )


def end_error(alpha, theta, logs, steps):
    """int_0^inf x^alpha (log x)^logs e^(-x) cos(x/2) dx with the site at the end x = 0 (check B)."""
    h, al, t = CTX.mpf(1) / steps, num(alpha), num(theta)

    def u(j):
        x = (j + t) * h
        return CTX.exp(-x) * CTX.cos(x / 2)

    total = CTX.fsum(num(j + theta) ** al * CTX.log((j + t) * h) ** logs * u(j) for j in range(theta == 0, 100 * steps))
    sets = weights(Problem(Factor(alpha, logs=logs), theta, (1,)), s_plus(K))
    rule = h ** (1 + al) * (total + corrections(sets, h, u, s_plus(K)))
    exact = CTX.re(CTX.diff(lambda a: CTX.gamma(a + 1) * CTX.mpc(1, -0.5) ** (-a - 1), al, logs))
    return abs(rule / exact - 1)


@pytest.mark.parametrize(
    ("alpha", "theta", "logs"),
    [
        (-HALF, 0, 0),
        (-HALF, HALF, 0),
        (Fraction(-1, 3), 0, 0),
        (HALF, Fraction(1, 3), 0),
        (0, 0, 1),
        (-HALF, 0, 1),
        (-HALF, 0, MAX_LOGS),
    ],
)
def test_order_at_an_end_with_logs(alpha, theta, logs):
    """Criterion 2 at a site with p log factors, up to the most a factor takes: the order of the error over |log h|^p."""
    errors = [end_error(alpha, theta, logs, steps) / math.log(steps) ** logs for steps in (16, 32)]
    assert order(*errors) >= K + 1 + alpha - 0.3


def mapped_error(k, steps):
    """int_y^inf e^(-r) (r - y)^(-1/2) dr = sqrt(pi) e^(-y) on the grid r = (e^t - 1)/10, y at t = 2.4 (check C)."""
    h, s = CTX.mpf(1) / steps, CTX.mpf(12) / 5

    def phi(t):
        return CTX.expm1(t) / 10

    def u(j):  # e^(-r) r'(t) [(r - y)/(t - s)]^(-1/2) at t = s + j h
        t = s + j * h
        slope = CTX.exp(s) / 10 if j == 0 else (phi(t) - phi(s)) / (t - s)
        return CTX.exp(-phi(t)) * CTX.exp(t) / 10 / CTX.sqrt(slope)

    total = CTX.fsum(u(j) / CTX.sqrt(j) for j in range(1, 8 * steps))
    d = weights(Problem(Factor(-HALF), 0, (1,)), s_plus(k))[()]
    rule = CTX.sqrt(h) * (total + CTX.fsum(CTX.mpf(x) * u(j) for x, j in zip(d, s_plus(k), strict=True)))
    return abs(rule / (CTX.sqrt(CTX.pi) * CTX.exp(-phi(s))) - 1)


@pytest.mark.parametrize("k", [4, 8])
def test_a_mapped_grid_keeps_the_order(k):
    assert order(mapped_error(k, 20), mapped_error(k, 40)) >= k + HALF - 0.3


def abel_error(n, family):
    """int_y^inf e^(-r^2) K (r^2 - y^2)^(-1/2) dr, y = n/64, K = 1 with universal weights or K = r with the lin family."""
    h = CTX.mpf(1) / 64

    def u(j):
        r = (n + j) * h
        return CTX.exp(-(r**2)) * (1 if family == "lin" else 1 / CTX.sqrt(r + n * h))

    if family == "lin":
        w, problem = (lambda j: (n + j) / CTX.sqrt(j * (j + 2 * n))), lin(n)
        exact = CTX.sqrt(CTX.pi) / 2 * CTX.exp(-((n * h) ** 2))
    else:
        w, problem = (lambda j: 1 / CTX.sqrt(j * h)), Problem(Factor(-HALF), 0, (1,))
        exact = CTX.exp(-((n * h) ** 2) / 2) * CTX.besselk(0, (n * h) ** 2 / 2) / 2
    d = weights(problem, s_plus(K))[()]
    scale = 1 if family == "lin" else 1 / CTX.sqrt(h)
    rule = h * CTX.fsum(w(j) * u(j) for j in range(1, 640)) + h * scale * CTX.fsum(
        CTX.mpf(x) * u(j) for x, j in zip(d, s_plus(K), strict=True)
    )
    return abs(rule / exact - 1)


def lin(n):
    return Problem(Factor(-HALF), 0, (1,), outside=(Factor(1, -n), Factor(-HALF, -2 * n)))


UNIVERSAL = {2: 1.4e-5, 4: 1.9e-7, 8: 2.9e-9, 16: 4.5e-11, 32: 1.1e-12, 64: 7.0e-13}
TABLES = {0: 4.9e-14, 1: 8.6e-14, 2: 1.1e-13, 3: 1.3e-13, 4: 1.5e-13, 8: 1.9e-13, 16: 1.9e-13, 64: 9.1e-13}


@pytest.mark.parametrize("n", UNIVERSAL)
def test_universal_weights_fail_near_the_second_singularity(n):
    """Check D: with -y in u the error grows as y = n h shrinks; the numbers of the notes within a factor 2."""
    assert UNIVERSAL[n] / 2 < abel_error(n, "universal") < 2 * UNIVERSAL[n]


def test_tables_in_n_keep_the_accuracy_uniform():
    """Check F and criterion 3: the Abel kernel with the lin family's weights, k = 6 and h = 1/64, at every n."""
    prefetch([lin(n) for n in TABLES if n < 32])
    assert all(abel_error(n, "lin") < tolerance(TABLES[n]) for n in TABLES)
