# Reference tables

End-correction weight tables from earlier code. The table tests compare the weight engine against them (design spec
Section 9.6). Nothing in the package reads them. `NN` is the order k, from 01 to 19; every table is a float64 array
whose last axis has length k.

| Directory | Copied from | Files |
| --- | --- | --- |
| `openconv_2020/` | openConv commit 0d44c57, `openConv/coeffsData/` | `coeffs_smooth_NN.npy`, `coeffs_smooth_halfShiftNN.npy` |
| `openabel/` | openAbel commit 8c0b104 (0.7.0), `src/openabel/abel/coeffs_data/` | the 11 families below other than `coeffs_inv_sqrt_sing` |
| `openabel/` | openAbel commit 38ce15f, `src/openabel/abel/coeffs_data/` | `coeffs_inv_sqrt_sing_NN.npy`, which 0.7.0 dropped as unused |

| Family | Shape | Kernel |
| --- | --- | --- |
| `coeffs_smooth` | (k,) | smooth data at a grid end |
| `coeffs_smooth_halfShift` | (k,) | byte copies of `coeffs_smooth` |
| `coeffs_inv_sqrt_sing` | (k,) | r^(-1/2) at a grid end |
| `coeffs_inv_sqrt_nonsing_small` | (127, k) | a grid end N = 1 to 127 steps from the point of r^(-1/2) |
| `coeffs_inv_sqrt_nonsing_large` | (257, k) | the same at N = 32512/i in row i; row 0 is the limit N to infinity |
| `coeffs_inv_sqrt_diff_sq_sing_small` | (129, k) | forward Abel, 1/sqrt(r^2 - y^2), outputs at node n = 0 to 128 |
| `coeffs_inv_sqrt_diff_sq_lin_sing_small` | (129, k) | forward Abel, r/sqrt(r^2 - y^2) |
| `coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_small` | (129, k) | forward Abel, y^2/(r^2 sqrt(r^2 - y^2)) |
| `*_sing_small_half_shift` | (129, k) | the three Abel families on the grid r = (i + 1/2) h, outputs at y = (n + 1/2) h |
| `*_sing_large` | (257, k) | the three Abel families at n = 32768/i in row i; row 0 is the limit n to infinity |

## Plan digests

`plan_digests.npz` holds, for the eight plans of `tests/test_plan_digests.py`, the sha256 of their problem keys and the
parts of their rule: the corrections as a CSR matrix, the void and zero rows, and the points of T. It was written from
the Python planner at commit bafd0d4 with `uv run python tests/test_plan_digests.py`. The test compares the integer parts
bit for bit and the others within 1e-12. The compiled planner of M7 reproduces it; a change that alters plans on purpose
writes it again and says so in its commit.
