# Examples

Each example transforms the reference function of one built-in kernel on its natural grid, and plots the result
against the reference and the error. The scripts live in the
[`examples/`](https://github.com/oliverhaas/openConv/tree/master/examples) folder of the repository and need
matplotlib, which `uv sync` installs in a checkout. `uv run python examples/example001_gaussian.py` runs the first, and
each saves its plot in the working folder.

Examples 7, 15 and 19 compute moments that the package does not ship, for their kernel parameters, and cache them, so
their first run takes up to a minute.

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
