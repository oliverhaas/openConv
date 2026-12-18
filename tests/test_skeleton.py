"""The generator and the decomposition of the H² backend (M10a, Sections 6.3 to 6.5)."""

import numpy as np
import pytest
from scipy import linalg

from openconv._core import skeleton as core_skeleton
from openconv.backends import h2, skeleton
from openconv.backends.skeleton import Basis
from openconv.weights import stored

CORE = pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")


@pytest.fixture(params=[skeleton, pytest.param(core_skeleton, marks=CORE)], ids=["python", "core"])
def module(request):
    return request.param


def test_the_draws_are_fixed(module):
    assert hex(int(module.mix(np.uint64(0)))) == "0xe220a8397b1dcdaf"
    state = module.key(3, 5, 0, 1, 2, 0, 0)
    assert int(state) == 0x4EFBA43D87AD1ED1
    assert module.draw(state[None], np.array([1000]), 4).tolist() == [[135, 459, 663, 844]]
    assert module.draw(state[None], np.array([1000]), 8).tolist() == [[7, 122, 135, 327, 418, 459, 663, 844]]
    assert module.draw(state[None], np.array([5]), 8).tolist() == [[0, 1, 2, 3, 4, -1, -1, -1]]
    many = module.key(3, np.arange(50), 0, 1, 2, 0, 0)
    sizes = np.arange(50) * 37
    assert np.array_equal(module.draw(many, sizes, 16), skeleton.draw(many, sizes, 16))
    assert int(module.key(-1)) == int(module.key(np.uint64(2**64 - 1)))


@CORE
def test_the_c_generator_draws_the_rows_of_numpy():
    rng = np.random.default_rng(0)
    level, box = rng.integers(2, 20, 200), rng.integers(0, 10**6, 200)
    states = skeleton.key(level, box, 0, 1, 2, 0, 0)
    assert np.array_equal(core_skeleton.key(level, box, 0, 1, 2, 0, 0), states)
    for size in (1, 3, 4, 5, 8, 100, 10**6):
        sizes = np.full(states.shape, size)
        for count in (4, 8, 512):
            assert np.array_equal(core_skeleton.draw(states, sizes, count), skeleton.draw(states, sizes, count))
    for state in states[:10]:
        for m in [*range(1, 301), 10**5]:
            assert np.array_equal(core_skeleton.checked(m, state), h2.checked(m, state))


def cauchy(values=lambda s, t: 1 / (s - t)):
    s = np.random.default_rng(0).uniform(3, 10, 200)
    t = np.linspace(0, 1, 40)
    return values(s[:, None], t[None, :])


def held_out(k, found):
    error = np.abs(k - k[:, found.skeleton] @ found.table)
    return (error / np.abs(k).max(axis=1, keepdims=True)).max()


def test_a_basis_reproduces_held_out_rows(module):
    k = cauchy()
    found = module.basis(k[:60], 1e-10, 1.0)
    assert isinstance(found, Basis)
    assert held_out(k[60:], found) <= 1e-11
    assert len(found.skeleton) <= 15


def kahan(n=60, c=0.285):
    """Kahan's matrix, its diagonal raised by 1000 u (n - i) so that column pivots keep its order under any rounding."""
    s = np.sqrt(1 - c * c)
    m = np.diag(s ** np.arange(n)) @ (np.eye(n) - c * np.triu(np.ones((n, n)), 1))
    return m + 1000 * np.finfo(float).eps * np.diag(np.arange(n, 0, -1.0))


def test_the_table_stays_within_two_where_column_pivots_do_not(module):
    m = kahan()
    _, r, pivots = linalg.qr(m, mode="economic", pivoting=True)
    assert np.array_equal(pivots, np.arange(60))
    assert np.abs(linalg.solve_triangular(r[:59, :59], r[:59, 59:])).max() > 1e5
    d = np.abs(np.diag(r)) / abs(r[0, 0])
    found = module.identify(m, (d[58] + d[59]) / 2)
    assert found is not None
    skeleton_, table = found
    assert len(skeleton_) == 59
    assert np.abs(table).max() <= 2
    assert np.abs(m - m[:, skeleton_] @ table).max() <= 1e-6


def test_row_scales_leave_the_basis_and_column_scales_keep_its_table_within_two(module):
    k = cauchy()
    rng = np.random.default_rng(1)
    rows = 2.0 ** rng.integers(-300, 301, 200)[:, None]
    cols = 2.0 ** rng.integers(-100, 101, 40)
    plain = module.basis(k[:60], 1e-10, 0.0)
    moved = module.basis((k * rows)[:60], 1e-10, 0.0)
    both = module.basis((k * rows * cols)[:60], 1e-10, 1.0)
    assert isinstance(plain, Basis)
    assert isinstance(moved, Basis)
    assert isinstance(both, Basis)
    assert np.array_equal(plain.skeleton, moved.skeleton)
    assert np.array_equal(plain.table, moved.table)
    assert held_out((k * rows)[60:], moved) <= 1e-11
    assert held_out((k * rows * cols)[60:], both) <= 1e-11
    assert np.abs(both.table).max() <= 2


def gauss_block():
    s = np.random.default_rng(5).uniform(1.0, 1.25, 40)
    t = np.linspace(0, 0.25, 64)
    return np.exp(-(((s[:, None] - t[None, :]) / 0.05) ** 2))


def test_a_basis_reproduces_its_samples_in_the_norm_they_are_checked_in(module):
    k = gauss_block()
    found = module.basis(k, 1e-10, 1.0)
    assert isinstance(found, Basis)
    check = module.tolerance(1e-10, len(found.skeleton), module.floor(k, 1.0))
    fail, _ = module.compare(k, k[:, found.skeleton] @ found.table, check)
    assert not fail.any()
    assert found.bound <= 2


def test_rows_of_both_signs_with_positions_are_held_to_their_hull_or_to_what_rounding_the_positions_makes(module):
    x = np.linspace(1.0, 1.5, 66)
    fall = np.exp(-(((x - 1) / 0.1) ** 2) / 2) * np.cos(x / 0.02)
    full = np.stack([fall, fall[::-1]])
    exact, beyond = full[:, 1:-1], full[:, [0, -1]]
    approx = exact.copy()
    approx[0, 61] += 1e-12
    check = np.full(2, 1e-11)
    assert not module.compare(exact, approx, check)[0].any()
    assert module.compare(exact, approx, check, along=(x, beyond))[0].tolist() == [True, False]
    assert not module.compare(exact, approx, check, along=(x + 1e7, beyond))[0].any()
    for at in (x, x + 1e7):
        assert np.array_equal(
            module.misses(exact, approx, check, along=(at, beyond))[1],
            skeleton.misses(exact, approx, check, along=(at, beyond))[1],
        )


def test_an_entry_next_to_a_much_larger_one_is_held_to_the_slope_on_its_smaller_side(module):
    at = 1e7 + np.arange(-1.0, 9.0)
    exact = np.array([[1e-8, -1, 1, -1, 1, -1, 1, -1], [1, -1, 1, -1, 1e-4, 1e-8, 1e-12, 1e-16]])
    approx = exact + np.array([[1e-13, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1e-13, 0, 0]])
    check = np.full(2, 1e-11)
    small, large = np.array([[1e-16, 1.0], [1.0, 0.0]]), np.array([[1.0, 1.0], [1.0, 0.0]])
    assert module.compare(exact, approx, check, along=(at, small))[0].tolist() == [True, True]
    assert module.compare(exact, approx, check, along=(at, large))[0].tolist() == [False, True]
    for beyond in (small, large):
        assert np.array_equal(
            module.misses(exact, approx, check, along=(at, beyond))[1],
            skeleton.misses(exact, approx, check, along=(at, beyond))[1],
        )


def test_an_entry_at_a_peak_of_its_row_is_held_to_the_slope_across_the_peak(module):
    at = 1e7 + np.arange(-1.0, 9.0)
    tail = 1e-6 * np.cos(0.5 * np.arange(-2.0, 5.0))
    exact = np.array([[1, -1, *tail[:6]], [-1, 1, -1, 1, -1, 1, -1, 1]])
    approx = exact + np.array([[0, 0, 0, 0, 1e-15, 0, 0, 0], np.zeros(8)])
    beyond = np.array([[1.0, tail[6]], [1.0, -1.0]])
    assert module.compare(exact, approx, np.full(2, 1e-11), along=(at, beyond))[0].tolist() == [True, False]
    assert np.array_equal(
        module.misses(exact, approx, np.full(2, 1e-11), along=(at, beyond))[1],
        skeleton.misses(exact, approx, np.full(2, 1e-11), along=(at, beyond))[1],
    )


def test_zero_columns_and_values_below_the_smallest_normal_float_drop_out(module):
    k = cauchy()[:60]
    k[:, 7] = 0.0
    tiny = k.copy()
    tiny[3, 11] = 1e-310
    zero = k.copy()
    zero[3, 11] = 0.0
    a = module.basis(tiny, 1e-10, 1.0)
    b = module.basis(zero, 1e-10, 1.0)
    assert isinstance(a, Basis)
    assert isinstance(b, Basis)
    assert np.array_equal(a.skeleton, b.skeleton)
    assert np.array_equal(a.table, b.table)
    assert 7 not in a.skeleton
    assert not a.table[:, 7].any()


def needs_a_swap(k=20):
    s = np.sqrt(1 - 0.285**2)
    r = np.hstack([kahan(k) * (1 - 1e-6) ** np.arange(k), 0.5 * s ** (k - 1) * np.eye(k)[:, -1:]])
    return np.hstack([np.ones((64, 1)), linalg.hadamard(64)[:, 1 : k + 1] / 8 @ r]), k + 1


def test_a_block_takes_no_basis_for_each_limit(module, monkeypatch):
    k = cauchy()[:60]
    nan = k.copy()
    nan[5, 5] = np.nan
    assert module.basis(nan, 1e-10, 1.0) == "not finite"
    low = np.random.default_rng(2).standard_normal((30, 5)) @ np.random.default_rng(3).standard_normal((5, 20))
    five = module.basis(low, 1e-10, 1.0)
    assert isinstance(five, Basis)
    assert len(five.skeleton) == 5
    block, rank = needs_a_swap()
    _, r, _ = linalg.qr(block, mode="economic", pivoting=True)
    assert np.abs(linalg.solve_triangular(r[:rank, :rank], r[:rank, rank:])).max() > 2
    found = module.basis(block, 1e-10, 1.0)
    assert isinstance(found, Basis)
    assert len(found.skeleton) == rank
    assert found.bound <= 2
    monkeypatch.setattr(skeleton, "MAX_RANK", 3)
    assert module.basis(low, 1e-10, 1.0) == "MAX_RANK"
    monkeypatch.setattr(skeleton, "MAX_SWAPS", 0)
    assert module.basis(block, 1e-10, 1.0) == "MAX_SWAPS"


def test_complex_blocks_take_a_basis():
    k = cauchy(lambda s, t: np.exp(10j * np.abs(s - t)) / (s - t))
    found = skeleton.basis(k[:60], 1e-10, 1.0)
    assert isinstance(found, Basis)
    assert found.table.dtype == complex
    assert held_out(k[60:], found) <= 1e-11


def test_the_floor_grows_with_the_spread_of_samples_of_one_sign(module):
    k = cauchy()[:60]
    u = np.finfo(float).eps
    assert np.all(module.floor(k, 1.0) == 4 * u)
    assert module.floor(k, 1e6).min() > 1e3 * 4 * u
    assert np.array_equal(module.floor(-k, 1e6), module.floor(k, 1e6))
    assert np.all(module.floor(k * np.exp(1j), 1e6) == 4 * u)


def test_the_floor_takes_the_spread_of_each_row_across_the_candidates_at_its_own_condition(module):
    u = np.finfo(float).eps
    k = np.exp(-np.linspace(0, 20, 30))[:, None] * np.ones(8)
    k[3, 0] *= np.e
    condition = np.full(30, 1e6)
    condition[5] = 1e9
    floor = module.floor(k, condition)
    assert floor[3] == pytest.approx((1e6 + 1) * u, rel=1e-9)
    assert np.all(np.delete(floor, 3) == 4 * u)


def test_each_row_is_resolved_to_its_own_rounding(module):
    k = cauchy()
    noisy = k[:60] * (1 + 1e-9 * np.random.default_rng(4).standard_normal((60, 40)))
    block = np.concatenate([noisy, k[60:90]])
    condition = np.concatenate([np.full(60, 1e9), np.ones(30)])
    found = module.basis(block, 1e-14, condition)
    assert isinstance(found, Basis)
    assert len(found.skeleton) < 30
    assert held_out(k[60:90], found) <= 1e-14
    assert held_out(noisy, found) <= 1e-7


def blocks():
    rng = np.random.default_rng(0)
    k = cauchy()[:60]
    scaled = k * 2.0 ** rng.integers(-300, 301, 60)[:, None] * 2.0 ** rng.integers(-300, 301, 40)
    s, t = rng.uniform(1, 2, 60), np.linspace(0, 0.5, 40)
    decaying = np.exp(-100 * np.abs(s[:, None] - t[None, :]))
    return [(k, 1.0), (kahan(), 1.0), (scaled, 1.0), (decaying, np.full(60, 1e3))]


@CORE
@pytest.mark.parametrize(("block", "condition"), blocks(), ids=["cauchy", "kahan", "scaled", "decaying"])
def test_c_and_numpy_take_the_same_basis(block, condition):
    a = core_skeleton.basis(block, 1e-10, condition)
    b = skeleton.basis(block, 1e-10, condition)
    assert isinstance(a, Basis)
    assert isinstance(b, Basis)
    assert np.array_equal(a.skeleton, b.skeleton)
    assert np.abs(a.table - b.table).max(initial=0.0) <= 1e-13 * max(1.0, np.abs(b.table).max(initial=0.0))
    assert a.floor == pytest.approx(b.floor, rel=1e-14)
    assert a.bound == pytest.approx(b.bound, rel=1e-14)
