# Examples

The scripts live in the [`examples/`](https://github.com/oliverhaas/openConv/tree/master/examples) folder of the
repository and need matplotlib, which `uv sync` installs in a checkout. `uv run python examples/example001_gaussian.py`
runs the first, and each saves its plot in the working folder. Examples 7, 8, 15, 19, 103, 106, 201 and 202 compute
moments that the package does not ship, for their parameters, and cache them, so their first run takes 30 to 90 s, and
longer on a busy machine.

## Kernel examples

Each transforms the reference function of one built-in kernel on its natural grid, and plots the result against the
reference and the error.

- [example001_gaussian](example001.md): kernel 1, the Gaussian.
- [example002_lorentzian](example002.md): kernel 2, the Lorentzian.
- [example003_soft_coulomb](example003.md): kernel 3, the soft Coulomb kernel.
- [example004_exponential](example004.md): kernel 4, the exponential.
- [example005_causal_exponential](example005.md): kernel 5, the causal exponential.
- [example006_running_integral](example006.md): kernel 6, the running integral.
- [example007_riesz](example007.md): kernel 7, the Riesz kernel.
- [example008_riemann_liouville](example008.md): kernel 8, the Riemann-Liouville integral.
- [example009_logarithmic](example009.md): kernel 9, the logarithm.
- [example010_hilbert](example010.md): kernel 10, the Hilbert transform.
- [example011_finite_hilbert](example011.md): kernel 11, the finite Hilbert transform.
- [example012_abel](example012.md): kernel 12, the Abel transform.
- [example013_abel_inverse_kernel](example013.md): kernel 13, the kernel of the inverse Abel transform.
- [example014_cormack](example014.md): kernel 14, the Cormack kernel.
- [example015_erdelyi_kober](example015.md): kernel 15, the Erdélyi-Kober kernel.
- [example016_stieltjes](example016.md): kernel 16, the Stieltjes transform.
- [example017_kramers_kronig](example017.md): kernel 17, the Kramers-Kronig kernel.
- [example018_multipole](example018.md): kernel 18, the multipole kernel.
- [example019_screened_multipole](example019.md): kernel 19, the screened multipole kernel.
- [example020_thin_disc](example020.md): kernel 20, the thin disc.

## How-to examples

Each shows one task on a problem with a closed form, and plots what the task shows.

- [example101_declared_kernel](example101.md): how-to example 1, a kernel of your own, declared by its singular
  points, and what the plan says to three declarations that each leave out one part.
- [example102_fitted_black_box](example102.md): how-to example 2, a `Fitted` kernel from a function of SciPy, which the
  plan calls only while it fits.
- [example103_mixed_grids](example103.md): how-to example 3, an Atomic grid and a Log grid for a density with two
  scales.
- [example104_parity](example104.md): how-to example 4, data on the whole line from their samples on $r \ge 0$, with
  and without parity.
- [example105_backends](example105.md): how-to example 5, the backends and their timing, with the error of the FFT at
  every output.
- [example106_error_estimate](example106.md): how-to example 6, the estimate of the error and of its order, with and
  without a declared zero of the data.
- [example107_sampled_on_its_grid](example107.md): how-to example 7, a kernel from its samples on a grid of its own,
  with its family declared and left out, and the result moved onto another grid.

## Chain examples

Each declares the singular forms of its data and of its result, so that the next plan in a chain can take the result
as its data, and plots the result against a closed form and the error.

- [example201_plane_convolution](example201.md): chain example 1, the self-convolution of $e^{-r}$ in the plane
  through its projections, in four plans.
- [example202_screened_hydrogen](example202.md): chain example 2, openAbel's mode $-2$ on the field of a hydrogen
  atom. It also needs openAbel, which `uv sync` installs as well.
- [example203_chains_on_every_grid](example203.md): chain example 3, two Abel transforms and a convolution on each of
  the five grids, with a kernel from samples on a grid of its own.
