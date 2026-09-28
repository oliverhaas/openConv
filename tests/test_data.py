"""The reference tables in tests/data are complete, finite float64 arrays of the documented shapes."""

from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data"
ORDERS = range(1, 20)

# Each family: its directory, its file name pattern and its number of rows (None for tables of shape (k,)).
FAMILIES = [
    ("openconv_2020", "coeffs_smooth_{k:02d}.npy", None),
    ("openconv_2020", "coeffs_smooth_halfShift{k:02d}.npy", None),
    ("openabel", "coeffs_inv_sqrt_sing_{k:02d}.npy", None),
    ("openabel", "coeffs_inv_sqrt_nonsing_small_{k:02d}.npy", 127),
    ("openabel", "coeffs_inv_sqrt_nonsing_large_{k:02d}.npy", 257),
    ("openabel", "coeffs_inv_sqrt_diff_sq_sing_small_{k:02d}.npy", 129),
    ("openabel", "coeffs_inv_sqrt_diff_sq_sing_small_half_shift_{k:02d}.npy", 129),
    ("openabel", "coeffs_inv_sqrt_diff_sq_sing_large_{k:02d}.npy", 257),
    ("openabel", "coeffs_inv_sqrt_diff_sq_lin_sing_small_{k:02d}.npy", 129),
    ("openabel", "coeffs_inv_sqrt_diff_sq_lin_sing_small_half_shift_{k:02d}.npy", 129),
    ("openabel", "coeffs_inv_sqrt_diff_sq_lin_sing_large_{k:02d}.npy", 257),
    ("openabel", "coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_small_{k:02d}.npy", 129),
    ("openabel", "coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_small_half_shift_{k:02d}.npy", 129),
    ("openabel", "coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_large_{k:02d}.npy", 257),
]


@pytest.mark.parametrize("k", ORDERS)
@pytest.mark.parametrize(("directory", "pattern", "rows"), FAMILIES)
def test_table_is_finite_float64_of_documented_shape(directory, pattern, rows, k):
    table = np.load(DATA / directory / pattern.format(k=k))
    assert table.dtype == np.float64
    assert table.shape == ((k,) if rows is None else (rows, k))
    assert np.isfinite(table).all()


@pytest.mark.parametrize("directory", ["openconv_2020", "openabel"])
def test_directory_holds_only_the_listed_tables(directory):
    expected = {pattern.format(k=k) for d, pattern, _ in FAMILIES if d == directory for k in ORDERS}
    assert {path.name for path in (DATA / directory).iterdir()} == expected


@pytest.mark.parametrize("k", ORDERS)
def test_2020_half_shift_tables_are_copies_of_the_smooth_tables(k):
    smooth = np.load(DATA / "openconv_2020" / f"coeffs_smooth_{k:02d}.npy")
    half_shift = np.load(DATA / "openconv_2020" / f"coeffs_smooth_halfShift{k:02d}.npy")
    assert np.array_equal(half_shift, smooth)
