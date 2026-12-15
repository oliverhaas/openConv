"""The dense backend (spec Sections 10, step 8, and 11): points in, the sum of w_j K(s_i, t_j) f_j out."""

import numpy as np
import pytest

from openconv.backends import DENSE_LIMIT, Layout, Points, Toeplitz, choose
from openconv.backends.dense import Dense, NotFiniteError, terms
from openconv.backends.fmm import FMM

S = np.array([0.05, 0.35, 0.65])
T = np.linspace(0.0, 1.0, 5)
W = np.array([0.0, 0.25, 0.25, 0.25, 0.0])
NONE = (np.array([], int), np.array([], int))
EPS = 10 * np.finfo(float).eps


def kernel(s, t):
    with np.errstate(divide="ignore"):
        return np.abs(s - t) ** -0.5


def points(targets=S, sources=T, weights=W, left_out=NONE):
    return Points(targets, sources, weights, kernel, left_out)


def test_matrix_holds_weighted_kernel_values():
    expected = kernel(S[:, None], T[None, :]) * W
    assert np.array_equal(Dense(points()).matrix, expected)


def test_left_out_pairs_and_weightless_columns_hold_zero_even_where_the_kernel_is_infinite():
    s = np.array([0.0, 0.5])  # on the sources 0 and 2
    dense = Dense(points(targets=s, left_out=(np.array([1]), np.array([2]))))
    assert np.all(np.isfinite(dense.matrix))
    assert dense.matrix[1, 2] == 0.0
    assert np.all(dense.matrix[:, [0, 4]] == 0.0)


def test_non_finite_value_at_a_kept_pair_names_it():
    with pytest.raises(NotFiniteError, match=r"target 1 and source 2") as err:
        Dense(points(targets=np.array([0.0, 0.5])))
    assert (err.value.target, err.value.source) == (1, 2)


@pytest.mark.parametrize("support", ["r > y", "r < y"])
def test_terms_outside_the_support_are_zero_whatever_the_kernel_gives_there(support):
    """The kernel is finite a little past its support and has no value further out."""
    sign = 1.0 if support == "r > y" else -1.0

    def shifted_root(s, t):
        with np.errstate(invalid="ignore"):
            return np.sqrt(sign * (t - s) + 0.2)

    dense = Dense(Points(S, T, W, shifted_root, NONE, support=support))
    y, r = S[:, None], T[None, :]
    assert np.array_equal(dense.matrix, np.where(sign * (r - y) > 0, shifted_root(y, r) * W, 0.0))


def test_scale_multiplies_each_target_row():
    scale = np.array([1.0, -2.0, 0.5])
    expected = scale[:, None] * kernel(S[:, None], T[None, :]) * W
    assert np.array_equal(Dense(Points(S, T, W, kernel, NONE, scale=scale)).matrix, expected)


@pytest.mark.parametrize("first", [0, 2])
def test_toeplitz_form_gives_the_values_by_index_difference(first):
    """With a Toeplitz form the terms are left[i] core((j - first - i - theta) h) right[j], as the FMM computes them."""

    def unused(_s, _t):
        raise AssertionError("the dense backend evaluates the Toeplitz form")

    n, h, theta = 6, 0.1, 0.25
    i, j = np.arange(n - first), np.arange(n)
    left, right = np.linspace(1.0, 2.0, n - first), np.linspace(0.5, 1.5, n)
    toeplitz = Toeplitz(np.cos, left, right, ())
    layout = Layout(0.0, h, theta, first)
    pts = Points((first + i + theta) * h, j * h, right, unused, NONE, layout=layout, toeplitz=toeplitz)
    expected = left[:, None] * np.cos((j[None, :] - first - i[:, None] - theta) * h) * right
    assert np.array_equal(Dense(pts).matrix, expected)


def test_terms_of_some_rows_are_those_rows_of_the_terms():
    """On points with a scale and on a Toeplitz form, in the order the rows come."""
    n, h, theta = 6, 0.1, 0.25
    i = np.arange(n)
    left, right = np.linspace(1.0, 2.0, n), np.linspace(0.5, 1.5, n)
    form = Points(
        (i + theta) * h,
        i * h,
        right,
        kernel,
        NONE,
        layout=Layout(0.0, h, theta),
        toeplitz=Toeplitz(np.cos, left, right, ()),
    )
    scaled = Points(S, T, W, kernel, NONE, scale=np.array([1.0, -2.0, 0.5]))
    rows = np.array([2, 0])
    with np.errstate(divide="ignore"):
        for pts in (scaled, form):
            assert np.array_equal(terms(pts, rows), terms(pts)[rows])


def test_apply_takes_real_complex_and_column_data():
    dense = Dense(points())
    f = np.array([1.0, 2.0, -1.0, 0.5, 3.0])
    assert np.allclose(dense.apply(f), dense.matrix @ f, rtol=1e-15, atol=0)
    assert np.allclose(dense.apply(1j * f + f), (1 + 1j) * dense.apply(f), rtol=1e-15, atol=0)
    columns = np.stack([f, 2 * f], axis=1)
    assert np.allclose(dense.apply(columns), np.stack([dense.apply(f), 2 * dense.apply(f)], axis=1), rtol=1e-15, atol=0)


def test_auto_takes_dense_up_to_the_limit():
    n = DENSE_LIMIT
    big = points(sources=(np.arange(n) + 0.5) / n, weights=np.full(n, 1 / n))
    assert isinstance(choose("auto", big, EPS), Dense)


def test_auto_takes_the_fmm_above_the_limit():
    n = DENSE_LIMIT + 1
    big = points((np.arange(n) + 0.25) / n, (np.arange(n) + 0.5) / n, np.full(n, 1 / n))
    assert isinstance(choose("auto", big, EPS), FMM)
    assert isinstance(choose("dense", big, EPS), Dense)


def test_fmm_on_a_few_points_gives_the_dense_sum():
    f = np.array([1.0, -2.0, 0.5, 3.0, 1.0])
    fmm = choose("fmm", points(), EPS)
    assert isinstance(fmm, FMM)
    assert np.allclose(fmm.apply(f), Dense(points()).apply(f), rtol=1e-14, atol=0)


@pytest.mark.parametrize(
    ("name", "n", "error", "message"),
    [
        ("fft", 5, ValueError, "backend 'fft' needs the same terms at every output"),
        ("direct", 5, ValueError, "backend must be one of 'auto', 'dense', 'fmm', 'fft', 'h2', 'separable'"),
    ],
)
def test_choose_rejects(name, n, error, message):
    big = points(sources=np.linspace(0, 1, n), weights=np.ones(n))
    with pytest.raises(error, match=message):
        choose(name, big, EPS)
