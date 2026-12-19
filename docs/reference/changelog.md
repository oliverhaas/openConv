# Changelog

## 0.1.1 (December 2026)

### Examples and documentation

- The formulas of the README render on PyPI, as plain text. Its introduction covers singular points in the weights, the
  order you choose and grids such as DoubleExp. The README and getting started install with `uv add openconv`.

## 0.1.0 (December 2026)

### Plans and backends

- `oc.Conv(kernel, grid, ...)` plans one transform on one grid, and `execute` applies it to samples of shape `(n,)` or
  `(n, m)`, real or complex. The plan corrects the trapezoidal sum near the singular points of the kernel and of the
  data and at the grid ends, at orders 0 to 19, with weights from regularized moments that mpmath computes at 40 digits.
- Three backends: a dense matrix up to 2000 nodes, a fast multipole method with Chebyshev interpolation above, and an
  FFT for difference kernels on Uniform grids and homogeneous kernels on Log grids, as an opt-in comparison only.
- `estimate_error` estimates the error and its order from the transform on every second and every fourth node, and
  `summary` reports the backend, the memory, the sites of the corrections, the meeting points and the plan times.
- Where `estimate_error` cannot plan on every second or every fourth node, its error names those nodes and their step.
- The moments of the built-in kernels that depend on no parameter ship with the package for their natural grids, and
  other moments go to a cache on disk, in `$OPENCONV_CACHE_DIR` or the user cache folder. The weights solved from the
  moments are kept as well: the package ships those of the built-ins, and other weights go to one file in the cache
  folder that parallel processes share, so a plan whose weights an earlier run solved solves none. The file stops
  growing at 64 MiB; past it each process keeps the weights it solves in memory.
- Plans of one-term kernels on uniform grids (the Abel transform, its inverse kernel, Cormack and Erdélyi-Kober kernels
  without logs, Stieltjes) now find their sites and build C in compiled code, from weights that the package ships or
  that an earlier plan stored. `summary()` names the planner on a new line. No action is needed.
- Plans that the compiled core takes build T and run `execute` in C: T at n = 2000 takes 7.7 ms instead of 0.2 s, and
  `execute` of one column 0.14 ms. `summary()` names the planner as before.
- Plans that the compiled core takes need less time: the Abel transform at n = 2000 plans in 16 ms in a fresh process
  and 11 ms after, instead of 23 and 19 ms. No action is needed.
- Plans of difference kernels of one term (the Gaussian, the causal exponential, the running integral, Riesz and
  Riemann-Liouville kernels) now run in the compiled core: a later plan at n = 2000 takes 6 to 15 ms instead of 0.28 to
  0.53 s, and `execute` of one column 0.10 to 0.21 ms. `summary()` names the planner as before. No action is needed.
- Plans of kernels of several terms and kernels with a value (the exponential, Cormack kernels of order 2 and more, the
  multipole kernels and the screened ones) now run in the compiled core: a later plan at n = 2000 takes 13 to 42 ms
  instead of 0.63 to 1.5 s, and 0.24 s instead of 2.0 s for the screened multipole kernel. `summary()` names the planner
  as before. No action is needed.
- Plans of principal values and jumps (the Hilbert transforms, the Kramers-Kronig kernel, and user kernels with odd
  powers of exponent -1 or 0) now run in the compiled core: a later plan at n = 2000 takes 9 to 20 ms instead of 0.48
  to 1.0 s. `summary()` names the planner as before. No action is needed.
- Plans of kernels with log factors (the logarithmic kernel, the thin disc on uniform grids, and user kernels with
  `logs`) now run in the compiled core: a later plan at n = 2000 takes 11 to 21 ms instead of 0.49 to 0.76 s.
  `summary()` names the planner as before. No action is needed.
- Plans with data and result forms (data factors such as `data=Form(power(1, at=0))`, result forms and their limit
  rows) now run in the compiled core: a later plan at n = 2000 takes 12 to 14 ms instead of 0.70 to 1.5 s.
  `summary()` names the planner as before. No action is needed.
- Plans of data forms with extra families, such as `data=Form(extra=[power(0.5, at=a)])`, now run in the compiled
  core: a later plan at n = 2000 takes 11 to 14 ms instead of 1.0 to 1.2 s. A plan whose mixed weights amplify the
  rounding of the samples past 1e9 still plans in Python, which warns. `summary()` names the planner as before and
  counts the mixed weights that a later plan reads as cached. No action is needed.
- Plans with a singular point between nodes, such as `data=Form(power(1, at=1.0))` a third of a step past a node, and
  plans with an output shift such as 1/1024 now run in the compiled core: a later plan at n = 2000 takes 22 to 25 ms
  instead of 1.5 to 1.8 s. A shift with a full mantissa, such as 0.7071, plans in the core as well. `summary()` names
  the planner as before. No action is needed.
- Plans whose range ends carry earlier sites, such as kink kernels at y declared with `power(2, at=y)`, the multipole
  kernel `multipole(2)` and data or result kinks near a range end, took the Python planner, and `summary()` named "a
  range end that carries". They now run in the compiled core: a later plan at n = 2000 takes 17 to 24 ms instead of
  0.56 to 0.83 s. `summary()` names the planner as before. No action is needed.
- Plans of order 0 took the Python planner, and `summary()` named "order 0". They now run in the compiled core: a
  later plan of the Abel transform at n = 2000 takes 9 ms instead of 0.38 s. Plans of `screened_multipole` compute the
  kernel in C where kappa r stays at most 40, or passes both 40 and l (l + 1), and there take about 3 times less than
  before: 75 ms at n = 2000 instead of 0.24 s at l = 1 and kappa = 1. Its other values stay in NumPy and take about as
  long as before. `summary()` names the planner as before. No action is needed.
- Plans with `parity="even"` or `parity="odd"` on Uniform grids took the Python planner, and `summary()` named
  "parity". They now run in the compiled core: a later plan at n = 2000 takes 10 to 12 ms instead of 0.24 to 0.48 s,
  and at n = 10^4 24 to 40 ms instead of 1.1 to 2.0 s. `execute` takes 5 to 7 times less. `summary()` names the
  planner as before. No action is needed.
- Plans on Log, Sinh, Atomic and `Mapped` grids took the Python planner, and `summary()` named "a mapped grid";
  plans with a point that is not affine in y, such as `power(-0.5, at=lambda y: y * y)`, named "a point that is not
  affine in y". They now run in the compiled core where every point is real and the plan holds no far point: a later
  plan at n = 2000 takes 17 to 35 ms instead of 0.29 to 0.78 s, and at n = 10^4 79 to 194 ms instead of 1.4 to 3.4 s.
  No action is needed.
- Plans on Uniform grids with a complex point beyond the range of a term, such as data `power(-1, at=1 + 0.01j)` on a
  grid that ends before r = 1, took the Python planner, and `summary()` named "a complex point". They now run in the
  compiled core: a later plan at n = 2000 takes 8 to 10 ms instead of 0.43 to 0.61 s, and at n = 10^4 26 to 43 ms
  instead of 1.6 to 2.8 s. `execute` takes 4 to 20 times less. No action is needed.
- Plans on Uniform grids with a complex point within the range of a term, such as `lorentzian(0.3)` or data
  `power(-2, at=0.3 + 0.02j)`, took the Python planner, and `summary()` named "a complex point". They now run in the
  compiled core: a later plan at n = 2000 takes 16 to 27 ms instead of 1.1 to 2.1 s, and at n = 10^4 63 to 147 ms
  instead of 3.3 to 7.4 s. `execute` takes 3 to 16 times less. No action is needed.
- Plans on Log, Sinh, Atomic and `Mapped` grids with a complex point within reach of the grid, such as data
  `power(-2, at=0.3 + 0.003j)` on `Log(r0=1e-4, h=0.006, n=2000)`, took the Python planner, and `summary()` named "a
  complex point". They now run in the compiled core: a later plan at n = 2000 takes 41 to 45 ms instead of 0.54 to 0.61
  s, and at n = 10^4 0.24 to 0.34 s instead of 2.6 to 2.8 s. `execute` takes about as long as before. No action is
  needed.
- Plans on Log and Atomic grids with a real point far from the grid, such as `abel()`, whose point r = 0 lies at
  infinite t on a Log grid and whose point r = -y an Atomic grid sends off the axis, took the Python planner, and
  `summary()` named "a far point". They now run in the compiled core: a later plan at n = 2000 takes 14 to 19 ms
  instead of 0.73 to 0.88 s, and on a Log grid at n = 10^4 44 ms instead of 1.7 s. `execute` takes 4 to 15 times less.
  No action is needed.
- Plans whose exact numbers pass int64 took the Python planner, and `summary()` named "a number past int64" or "a
  point off the lattice": kernel pairs such as `lorentzian(16 / n)` on Sinh grids from about 100 outputs, `abel()` on
  Atomic grids from about 5000 nodes, output shifts with a full mantissa such as 0.7071 from a few hundred outputs,
  points within about 2^-10 steps of node 0, and exponents such as 1e-5. They now run in the compiled core, which holds
  these numbers exactly with GMP: a later plan at n = 2000 takes 7 to 63 ms instead of 0.48 to 1.7 s, and at n = 10^4
  28 to 329 ms instead of 1.1 to 6.9 s. `execute` takes 1.3 to 4.3 times less. No action is needed. Building from the
  sdist now needs the GMP and MPFR headers; the wheels bundle the libraries.
- Plans on Log, Sinh and Atomic grids with a complex point that the grid sends far from the axis, such as
  `lorentzian(0.3)`, and plans with a complex point at order 0 took the Python planner, and `summary()` named "a far
  point". They now run in the compiled core: a later plan at n = 2000 takes 26 to 52 ms instead of 0.76 to 1.2 s, and
  at n = 10^4 81 to 204 ms instead of 1.7 to 3.5 s. `execute` takes 1.0 to 3.2 times less. No action is needed.
- Plans with a complex point within the range of a term next to an extra family of the data, such as
  `lorentzian(0.3)` with `data=Form(extra=[power(0.5, at=0.02)])` on any grid, took the Python planner, and
  `summary()` named "a complex point". Plans with a constant complex point that the grid sends to infinity, such as
  `power(-1, at=1j)` on a grid that `Mapped` builds of `np.tan`, took it too, and `summary()` named "a far point".
  They now run in the compiled core: a later plan takes 41 to 86 ms at n = 2000 instead of 2.2 to 2.3 s. A first plan
  of such data computes weights for every output and takes an hour or more at n = 2000. No action is needed.
- Plans with `parity="even"` or `parity="odd"` on Log, Atomic and `Mapped` grids took the Python planner, and
  `summary()` named "a folded kernel". They now run in the compiled core: a later plan at n = 2000 takes 21 to 30 ms
  instead of 0.64 to 0.92 s, and at n = 10^4 43 to 158 ms instead of 2.4 to 3.8 s. No action is needed.
- Plans of `Sampled` kernels took the Python planner, and `summary()` named "a sampled kernel". They now run in the
  compiled core, also where the kernel's form has extra families: a later plan at n = 2000 takes 45 to 49 ms instead
  of 0.33 to 1.3 s, and at n = 10^4 101 ms instead of 1.1 s. No action is needed.
- Plans of a `Sampled` kernel whose family the plan splits off, such as the kernels of the chain examples, took the
  Python planner, and `summary()` named "a split kernel". They now run in the compiled core: a later plan takes 92 ms
  at n = 2000 and 148 ms at n = 10^4 instead of 0.77 and 3.3 s, and a chain on 1025 nodes 127 ms instead of 0.99 s.
  No action is needed.
- Later plans on the FMM backend of kernels that are infinite at t = s or elsewhere close to it (Riesz and
  logarithmic kernels, split kernels, chains) set up faster: at n = 2000 `riesz(0.5)` plans in 12 ms instead of 18 ms
  and the split kernel above in 48 ms instead of 96 ms, and a chain on 1025 nodes in 31 ms instead of 0.13 s. No
  action is needed.
- Later plans of `Sampled` kernels and of the kernels that a plan splits off set up faster, as the core interpolates
  the samples in C: the Gaussian samples at n = 2000 plan in 29 ms instead of 63 ms, the split kernel at n = 10^4 in
  0.11 s instead of 0.20 s, and a chain on 1025 nodes in 20 ms instead of 31 ms, on a machine under load. Plans and
  results stay the same bit for bit. No action is needed.
- First plans of kernels whose moments take sums of Abel-Plana (Riesz and logarithmic kernels with an output shift,
  and other kernels with points a few steps from the outputs) took minutes: at n = 200 `riesz(0.3)` took 152 s and
  `logarithmic()` 155 s with an empty cache folder. They now take 10 and 6 s, as the core computes these sums in C on
  FLINT's Arb. The moments differ from mpmath's by up to 2 × 10^-37 relative, about as much as both differ from the
  exact values, and the shipped moments stay mpmath's. A build from the sdist needs FLINT 3.0 or later (see the
  packaging entry below).
- First plans of data with extra families and of kernels with complex points on mapped grids took up to ten minutes:
  at n = 200 with an empty cache folder, the running integral on data with the family |x - 2.5|^(1/2) took 113 s, the
  Abel transform on data with |x - 0.5 - h/4|^(-1/2) 599 s, and `lorentzian(0.3)` on a Sinh grid 16 s. They now take
  20, 231 and 6 s, as the core computes the integrals near the points of the data and of the kernel in C. No action
  is needed.
- First plans of kernels and data with points 30 steps or more from an output spent most of their time in the series
  of the moments: at n = 200 with an empty cache folder, `logarithmic()` on data with x^(1/2) at 0 took 487 s, the Abel
  transform on data with |x - 0.5 - h/4|^(-1/2) 72 s and `exponential(1.0)` on data with x^(-0.3) at 0 37 s. They now
  take 40, 18 and 11 s, as the core computes these series and the Hurwitz zeta values they take in C on Arb. No
  action is needed.
- First plans of kernels on data with a power at a grid end spent much of their time on the Hurwitz zeta values of
  the moments there. Two plans of the entry above, timed again before and after this change in one run on a busy
  machine: `logarithmic()` on data with x^(1/2) at 0 went from 50 to 18 s, and `exponential(1.0)` on data with
  x^(-0.3) at 0 from 14 to 9 s. These values now come from the core's Hurwitz zeta sets in C on Arb. No action is
  needed.
- First plans of kernels whose moments take sums of Abel-Plana, alone or on data with a power at a point, spent much
  of their time in the integrals of these sums. At n = 200 with an empty cache folder, timed before and after this
  change in one run on a busy machine, `riesz(0.3)` went from 2.8 to 1.0 s, `exponential(1.0)` on data with x^(1/2)
  at 0 from 10.6 to 4.7 s, the Abel transform on data with |x - 0.5 - h/4|^(-1/2) from 23 to 17 s and
  `logarithmic()` on data with x^(1/2) at 0 from 21 to 12 s. The core now integrates the tails of these integrals by
  Gauss-Legendre, with tanh-sinh where that does not converge. No action is needed.
- First plans of kernels on data with a power at a point or with extra families spent seconds on the sums over the
  nodes between the points. At n = 200 with an empty cache folder, timed before and after this change in one run on a
  busy machine, `exponential(1.0)` on data with x^(1/2) at 0 went from 3.6 to 2.4 s, the Abel transform on data with
  |x - 0.5 - h/4|^(-1/2) from 13.0 to 9.9 s and `logarithmic()` on data with x^(1/2) at 0 from 8.3 to 6.1 s. The core
  now computes these sums in C on Arb. No action is needed.
- First plans of kernels and data with exponents such as -1/2 or 1/3 spent most of the time of their integrals in logs
  and exps. At n = 200 with an empty cache folder, timed before and after this change in one run on a quiet machine,
  the Abel transform on data with |x - 0.5 - h/4|^(-1/2) went from 9.9 to 7.9 s and `logarithmic()` on data with
  x^(1/2) at 0 from 6.0 to 5.4 s. The core now takes these weights and powers from products and roots where each
  exponent is an integer over at most 8. No action is needed.
- First plans with extra families or weights of earlier sites spent seconds solving their linear systems in mpmath.
  At n = 200 with an empty cache folder, timed before and after this change in one run on a quiet machine, the Abel
  transform on data with |x - 0.5 - h/4|^(-1/2) went from 8.0 to 5.7 s, `logarithmic()` on data with x^(1/2) at 0
  from 5.4 to 4.8 s and `logarithmic()` with a shift of 0.3 from 0.89 to 0.57 s. The core now builds, factors and
  solves these systems in C on Arb's arf numbers, as mpmath does. A system of mixed weights with a row of zeros now
  raises the `ValueError` of a singular system instead of `ZeroDivisionError`. No action is needed.
- First plans of kernels without shipped weights spent most of their time in the sums of Abel-Plana. At n = 200 with
  an empty cache folder, timed before and after this change in one run on a quiet machine, `riesz(0.3)` with a shift
  of 0.3 went from 0.63 to 0.51 s, the Abel transform on data with |x - 0.5 - h/4|^(-1/2) from 5.7 to 4.7 s and
  `logarithmic()` on data with x^(1/2) at 0 from 4.8 to 3.8 s. The core now shares its quadrature nodes between
  precisions within 64 bits and forms the moments of the tails by a real recurrence. No action is needed.
- A first plan of a kernel whose weights the cache folder did not hold yet left the compiled core, and the Python
  planner walked every output: `riesz(0.3)` on a Uniform grid of 100,000 nodes took 19.6 s, a later plan 0.44 s. Such
  plans now stay in the core, and the first one takes 0.90 s (4.30 to 0.55 s at 20,000 nodes, 0.98 to 0.46 s at
  2000). The Python planner now solves the weights only for the outputs that need them, and the core reads them from
  the cache. Plans with a data form or extra families need new weights at every output and take as long as before.
  No action is needed.
- First plans with a data point off the lattice of the outputs solved 34 or 35 problems of rows for each of many
  outputs 32 or more steps from that point. With an empty cache folder, timed before and after this change in
  interleaved runs on a loaded machine, the Abel transform on data with |x - 0.5 - h/4|^(-1/2) now takes about 6 s
  at n = 500 instead of 27 to 33 s, and 19 to 24 s at 2000 instead of 117 to 122 s. Such outputs now take the
  weights of their own problem with one solve. Results agree with the weights of rows to 1e-13. Built-in kernels whose rows
  ship keep them. No action is needed.
- First plans with a data point spent part of their time in the moments of later problems: shifts to an origin, Beta
  integrals and the corrections of earlier sites, in mpmath at about 359 bits. With an empty cache folder at n = 500,
  timed before and after this change in interleaved runs on a quiet machine, `logarithmic()` on data with x^(1/2) at 0
  went from 7.2 to 5.5 s, `riesz(0.3)` from 3.5 to 2.2 s and `exponential(1.0)` from 2.8 to 2.1 s; the Abel transform on
  data with |x - 0.5 - h/4|^(-1/2) went from 14.2 to 12.7 s at n = 2000. The core now takes these sums in C on Arb. The
  matrices of these plans are the same bit for bit. No action is needed.
- First plans with logs at their sites or a data point spent part of their time in the integrals between sites, by
  tanh-sinh at about 650 nodes each. With an empty cache folder, timed before and after this change in interleaved runs
  on a quiet machine, `logarithmic()` on data with x^(1/2) at 0 went from 5.5 to 4.0 s at n = 500, and the Abel
  transform on data with |x - 0.5 - h/4|^(-1/2) from 12.7 to 10.8 s at n = 2000. The core now takes these integrals
  from the Taylor series of the other factors where it reaches. The matrices of these plans are the same bit for bit.
  No action is needed.
- Plans of `Sampled` kernels with a grid of their own took the Python planner. Timed in interleaved runs on a quiet
  machine, a Gaussian on a Sinh grid at n = 2000 went from 2.0 to 0.32 s with `backend="fmm"`, from 4.1 to 0.66 s
  dense, and at n = 10^4 from 10.5 to 1.5 s. They now run in the compiled core on every built-in grid, and `summary()`
  shows `planner: product route in the core`. A `Mapped` grid still plans in Python. The results agree with those of
  the Python planner to rounding in the least-squares fits near r = 0: to 1e-12 of the largest output in most plans,
  and to 3e-9 for data with a family x^(1/2) on a grid that starts at 0.3, where both are 5e-9 from the exact result.
  No action is needed.
- Cold first plans on DoubleExp grids at small n took about a second where the map sends a real point near a site
  off the axis, such as r = -y of `abel()`. Timed in interleaved runs on a quiet machine, `abel()` on DoubleExp at
  n = 91 went from 1.12 to 0.12 s. The core now takes the Taylor products and the Euler-Maclaurin tail of these sums
  in C, and points off the axis far enough behind a site take the large-gap series. The results of these plans are
  the same bit for bit. No action is needed.
- The first outputs of `stieltjes()` near the start of DoubleExp grids erred by up to 7e-8 relative at h = 1/64, and
  by 2e-12 on Log grids, where the map sends the point r = -y off the axis close to a range end. Range ends and the
  site at y now hold that point within end reach, and these errors are 4e-10 and 7e-15. Kernels with the point -y and
  no log, sign or family there, such as `abel()`, then solve more weights on DoubleExp grids, and on Log and Atomic
  grids where pi/h is under 172 steps at order 6, or at any step at order 3 or less. Cold first plans of `abel()` from
  an empty cache take 0.26 s instead of 37 ms on Log 256 at order 2, 1.6 s instead of 47 ms on Log 2000 at order 2,
  and 0.6 to 0.7 s instead of 5 to 28 ms on DoubleExp 256 and 2000 at order 6. Later plans from the cache take 6 to
  25 ms, against 5 to 14 ms before. The errors of `abel()` there change by under 5 %, up to a factor 2 on the first or
  last outputs. Cold plans of `lorentzian()` on Log at order 2 are 25 % faster, since the Taylor products of folded
  range ends now run in C. No action is needed.
- Oscillating, growing and sampled kernels, such as `cos(10 x) / (1 + x^2 / 25)` or `screened_multipole(0, 100)`,
  kept most pairs near in the FMM, whose time and memory then grow like n^2. `backend="h2"` builds the far field from
  kernel values only, with a few numbers per box for these kernels, and checks it against exact terms at every far
  pair. `"auto"` does not take it yet, and its plans run in Python.
- Plans with `backend="h2"` ran in Python, and building their far field took 132 to 193 s for
  `screened_multipole()` on an Atomic grid of 100000 nodes. Plans with no Toeplitz form now run in the compiled
  core, which builds that far field in 7.4 to 8.6 s, 17 to 21 times faster, with the same apply time and outputs
  within eps of the Python H². Plans with a Toeplitz form, such as a difference kernel on a Uniform grid or `abel()`
  on a Log grid, now also build their H² with shared bases in the core: 3 to 7 times faster than the Python H² at
  10000 and 100000 nodes (28 to 48 times for an Airy kernel), and they apply 2 to 3 times faster. No action is
  needed.
- Plans of the compiled core above 400 nodes took the FMM under `backend="auto"`, also where its far field kept many
  terms near: `screened_multipole()` on an Atomic grid of 100000 nodes executed in 20 to 103 ms. `"auto"` now builds
  the FMM and the H² there and keeps the H² where it holds at most 0.8 of the bytes of the FMM. Those plans now
  execute in 8.4 to 8.7 ms, 2.4 to 12 times faster, with 0.62 to 0.70 of the memory, and `Sampled`, Airy and Riesz
  kernels on Uniform grids up to 12 times faster. As they build both far fields, these plans take longer to build
  and hold both while they plan: $T$ takes 1.2 to 30 times as long. The H² of `abel()` on grids other than Log does
  not share its bases and is dropped as soon as a lower bound of its bytes passes its budget: a plan on a Uniform
  grid of 100000 nodes takes 3.15 s against 0.59 s and peaks at 593 MB against 317 MB. Below a few thousand nodes,
  an H² that `"auto"` keeps can apply up to 13 % slower than the FMM. Pass `backend="fmm"` for the plans of before.
  The line of $T$ in `summary()` names the far field that `"auto"` did not keep.
- Plans with `backend="h2"` on oscillating or sampled kernels at `eps=1e-12` or the default `eps`, such as a
  `Sampled` table of $\cos(10 x) / (1 + x^2 / 25)$ or an Airy kernel on a Uniform grid, summed up to 99 % of their
  terms exactly, warned, and held 8 to 35 MB at 2048 to 8192 nodes; `"auto"` kept the FMM there. The H² now takes
  the rounding that such kernel values carry from their arguments into account. On `Sampled` kernels it sums no term
  exactly, keeps ranks of 16 to 30, holds 0.26 to 0.66 MB and builds 3.2 to 19 times faster, and `"auto"` keeps it.
  On the Airy kernel 3 to 19 % of the terms stay exact and the H² builds 1.4 to 3.2 times faster. The errors per
  output stay below 5e-15 of $\sum_j \lvert K_{ij} w_j f_j \rvert$ for random data, against 1.5e-15 before, and
  at the default `eps` within 1.1e-13 of the largest such sum of the result for data at single nodes or in narrow
  blocks. Kernels of one sign, such as `screened_multipole()` or `gaussian()`, plan as before, up to 3 % slower, and
  so do kernels other than difference kernels on Uniform grids and homogeneous kernels on Log grids. At `eps=1e-10`
  the H² holds within 3 % of its bytes before, and on a `Sampled` kernel at $10^5$ nodes it builds up to 12 % slower.
  No action is needed.
- On the FMM backend, plans with left-out pairs on shared operators, such as `exponential()` or `logarithmic()` on a
  Uniform grid, rounded a small kept sum away next to a large left-out term of the same near block: the near field
  added each left-out term and subtracted it again. The near blocks that hold left-out pairs now keep values of their
  own, zero at those pairs, in Python and in the compiled core. Other outputs change by rounding, and such plans hold
  up to 160 bytes more per node, as `logarithmic()` does on a Uniform grid of 20000 nodes. No action is needed.
- On the FMM backend at small `eps`, kernels that change sign within a box, such as $\cos(100 (y - r))$, kept nearly
  every pair near and summed it term by term: a plan of 90 MB at the default `eps`, 76 MB of it near the diagonal, for
  3000 random sources on $[0, 1]$ and outputs on $[-0.2, 1.1]$. A pair whose kernel changes sign at its interpolation
  nodes is now far where its interpolation error stays within the rounding that the accuracy goal allows, at the nodes
  and between them, and that plan takes 13.5 MB. The gain shrinks as `eps` grows. Kernels of one sign plan as before.
  No action is needed.
- Kernels that are one product $u(y)\, v(r)$ on each side of $r = y$, such as `exponential()`, `multipole()` and
  `screened_multipole()`, went through the FMM or the H², although two running totals give the same sums. The new
  `backend="separable"` takes them: at 100000 nodes `execute` applies $T$ in 0.41 to 0.50 ms per column, where the
  faster of the two takes 2.3 to 27 ms, and $T$ holds 68 bytes per node. It finds the products from kernel values,
  checks them, and raises `ValueError` on other kernels.
- `backend="auto"` now takes the running sums of `backend="separable"` above 400 nodes (2000 in the Python planner)
  where the kernel passes their check. Outputs of such plans change by rounding. On other kernels the check adds 0.5 to
  2 ms to a plan of up to $10^4$ nodes. No action is needed.
- Under `backend="auto"` a kernel that no fast method compresses, such as a wave with too few nodes per wavelength, could
  take all memory: the FMM then held nearly every pair. `"auto"` now stops a far field at 20 kB per node and takes the
  other one. Where both stop, it takes the dense matrix up to 2500 nodes and raises `ValueError` above. If a plan raises
  that error now, refine the grid, pass a larger `eps`, or name the backend: `backend="fmm"`, `"h2"` and `"dense"` have
  no such limit.
- The new `backend="exp"`, experimental, sums difference kernels on Uniform grids and homogeneous kernels on Log grids by
  a fit of exponentials: at 100000 nodes and `eps=1e-12` the $T$ of `abel()` takes 2.5 MB instead of the 23 MB of the
  FMM, and `execute` 2.4 ms instead of 4.1 ms. The plan checks the fit at every distance on the grid and raises
  `ValueError` where it misses `eps`, as for the Gaussian, and where its terms span past the floats, on Log grids
  over many decades with large data or result factors. `"auto"` never takes it.
- On Log grids over many decades, `backend="fmm"` and `backend="h2"` could return `inf` or lose digits where the dense
  sum is finite: they applied the factor $y^{q+1}$ of a homogeneous kernel after their sums, so outputs near
  $10^{300}$ overflowed in between. Both now move it into the terms and scale their factors by powers of 2, as
  `backend="exp"` does. Plans keep their size, and their outputs change by rounding. No action is needed.
- `backend="h2"`, and `"auto"` where it keeps the H², could miss the accuracy goal by more than $10^{22}$ times at
  outputs far below the largest of their column, on kernels that change sign under an envelope that falls by orders
  across the grid, such as a Gaussian times a cosine. Those outputs now meet it. No action is needed. Such plans can sum
  a few more terms exactly, and plans of other kernels of both signs take up to 30 % longer to build. The checks
  of the H² held each error to the largest values of its row and column; they now hold it to the values next to it in
  the row, or to the rounding that the positions of the points allow there.
- Warnings, errors and `summary()` state the cause and the remedy without citing sections of the design spec.

### Kernels

- 20 built-in kernels, from the Gaussian to the thin disc, each with its points declared and its natural grid.
- `oc.Kernel`, `oc.Term`, `oc.power` and `oc.log` declare a kernel by its singular points: real and complex points,
  powers with logs, kinks and jumps, one-sided supports, difference and homogeneous kernels, and the whole kernel as
  `value` where the terms hold only near their points.
- `oc.kernels.Fitted` takes a smooth function of one variable times declared factors, and fits it by piecewise Chebyshev
  polynomials when the plan is made.
- `oc.kernels.Sampled` takes a kernel from its values at the offsets of one grid, with its singular form and its extra
  families.

### Grids

- Uniform, Log, Sinh, Atomic and Mapped grids, outputs a fixed fraction of a step past the nodes, and data that are even
  or odd about $r = 0$, on the full line or folded onto the grid.
- `oc.grids.DoubleExp(r0, h, n, t0)`, a grid with $r = r_0 \exp(t - e^{-t})$ for data that decay like $e^{-r}$: no end
  corrections near $r = 0$, parity as on Log grids, and the built-ins that the kernel catalogue lists for it plan on it
  without the coverage warning. Kernels 12 to 17 have a point at $r = -y$ and need steps below a bound that the error
  of the plan gives, 0.027 on the default grid, and `estimate_error` needs steps below a quarter of it. Kernels 18 and
  19 warn where $l$ times the first step in $\log r$, about $21 h$ from $t_0 = -3$, passes 0.3.
- Kernels 12 to 17 on DoubleExp grids with steps above the bound, 0.027 on the default grid, and on Log grids with
  steps above about 0.5, and data points at $r < 0$ on Log grids, raised `NotImplementedError` "the grid's map sends
  the real point ... off the axis within reach". They now plan: Stieltjes on a DoubleExp grid with $h = 1/16$ errs
  by $3 \times 10^{-6}$, against $2 \times 10^{-4}$ with the point left far, and `estimate_error` plans on these
  grids. No action is needed. Where the map also sends $-y$ to a second point within reach, near the first node of a
  DoubleExp grid from $h = 0.077$ at $t_0 = -3$, the plan leaves that point far and warns. Such a point with log
  factors, an odd sign or an extra family still raises with the bound.
- The first outputs of `stieltjes()`, `kramers_kronig()` and `abel()` near the start of DoubleExp grids lost digits, and
  from $h = 0.077$ at $t_0 = -3$ their plans warned of a second preimage: the map sends $r = -y$ to more than one point
  within reach of the nodes, and the plan held only the nearest. Where the power at $-y$ lies from $-1$ to $0$, the plan
  now holds the whole factor $\lvert r + y \rvert^{\alpha}$, every such point at once, on Log, Atomic and DoubleExp grids, and
  does not warn. With the data $e^{-r^2}$ on DoubleExp grids with $r_0 = 1/2$, the first 12 outputs of `stieltjes()` err
  by $1.9 \times 10^{-11}$ instead of $3.0 \times 10^{-6}$ at $h = 1/16$ and by $1.2 \times 10^{-15}$ instead of
  $4.2 \times 10^{-10}$ at $h = 1/64$, those of `abel()` by $1.7 \times 10^{-10}$ instead of $1.0 \times 10^{-9}$ at
  $h = 1/16$, and outputs 2 to 12 of `kramers_kronig()` by $4.7 \times 10^{-7}$ instead of $1.2 \times 10^{-5}$. Cold
  first plans of these kernels take 1.2 to 2.2 times longer on DoubleExp grids, such as 0.9 s instead of 0.4 s for
  `stieltjes()` at $n = 90$, and up to 1.2 times longer on Log grids; later plans from the cache take as long as before.
  No action is needed. A power at $-y$ above $0$, such as that of `erdelyi_kober(nu)` with $\nu > 1$, or below $-1$ is
  still held at the nearest point alone and warns.
- The first outputs of `kramers_kronig()` and `abel()` near the start of DoubleExp grids, and of kernels with a point at
  $r = y$ on Log and Atomic grids with steps from $0.037$, lost digits: the map also sends $r = y$ to points off the
  axis within reach of the nodes, and the plan held only the point on the axis. Where the power at $y$ lies from $-1$
  to $0$ without logs, the plan holds the whole factor $\lvert r - y \rvert^{\alpha}$, every such point at once: the first
  output of `kramers_kronig()` on a DoubleExp grid with $h = 1/16$ errs by $1.2 \times 10^{-11}$ instead of
  $1.7 \times 10^{-5}$. Data that decay like a power lose up to 4 times in the last third of these grids, and a declared
  data power at a point the map sends off the axis up to 21 times on Log grids with $h$ from $1/4$ to $1$. A first plan
  of such a grid takes 3 to 7 times longer; later plans keep their time. No action is needed.

### Forms and chains

- Data forms and result forms declare the singular factors and the extra families of the data and of the result, so that
  the result of one plan is the data of the next. Limit rows give the outputs where a result form is infinite, and
  `summary` lists the meeting points of the result.
- Kernels from samples on a grid of their own: `Sampled(values, grid=W, difference=True)` plans on any data grid, and
  `oc.interpolate` moves samples to other points, so that a chain of Abel transforms and a convolution runs on Sinh,
  Atomic, Log and DoubleExp grids. The compiled core makes these plans on every built-in grid: for a Gaussian on a
  Sinh grid at eps = 1e-12, a plan at n = 2000 takes 0.32 s with `backend="fmm"` and 0.66 s dense, and at n = 10^4
  1.5 s. `execute` takes 1.8 times as long as for a declared kernel at n = 2000 and 2.3 times at n = 10^4. On grids
  that start half a step past $r = 0$, the families of a form hold above the first node too: the convolution of
  example203's projections from half a step errs by 1.7e-13 on Sinh and Atomic grids with $h = 1/64$.
- Data and kernels from samples on grids that start past $r = 0$ lost accuracy below the first node as the step fell,
  and nothing warned: under parity the convolution of a Gaussian with $e^{-r^2}$ from $r_1 = 0.3$ erred by 2.6e-6 at
  $h = 1/128$, and `oc.interpolate` of $e^{-r}$ there by 5.5e-3. They now err by 9.2e-13 and 4.1e-7.
  `oc.interpolate` now warns where its error estimate below the first node passes `eps` times the largest sample, as
  it does for $e^{-r}$ there: code that turns a `UserWarning` into an error needs a grid that starts nearer $r = 0$ or a
  larger `eps` for such calls. Below the first node a kernel from samples, and each column of `oc.interpolate`, take,
  of least-squares fits on 16 or more nodes from the first ones to those up to about $3 r_1$ under parity and $9 r_1$
  without, the one with the least error estimate, so that a peak past the first nodes stays out of the fit. A kernel
  whose first 16 samples lie below `eps` times the largest is 0 below its grid, as past its last node. The data take
  the widest of these fits, since the plan is linear in them: data that vary within its nodes lose accuracy there, as
  a narrow peak at $r = 1$ from $r_1 = 0.3$ with 5.7e-3 at $h = 1/128$, and `estimate_error` adds the error of that
  fit. The plan warns where the error estimate of a kernel's fit passes `eps`.

### Examples and documentation

- 30 example scripts with their plots: one for each built-in kernel, seven how-to examples and three chain examples. The
  tests run each one against its reference, a closed form or a quadrature.
- The documentation: getting started, the kernel catalogue, grids and what each needs at its ends, declaring kernels,
  forms and chains, backends and accuracy, the math, the examples and the API reference. The tests run the code of each
  page.
- A benchmarks page: the plan and execute times and the errors of the Abel transform on each built-in grid, by
  number of nodes up to $10^4$ and by accuracy. `benchmarks/tables.py` measures them.

### Packaging and tooling

- New package `openconv` in a `src/` layout. It replaces the 2020 code.
- Python 3.14 on NumPy, SciPy, mpmath and platformdirs, with the local problems of the planner compiled with Cython,
  the exact numbers of the compiled core past int64 in GMP and MPFR, and the sums of Abel-Plana of the moments in
  FLINT's Arb. Wheels for Python 3.14 and the free-threaded 3.14t on Linux x86_64 and macOS 15 or later on arm64,
  which bundle GMP, MPFR and FLINT, and an sdist that builds with GCC or Clang and the headers of GMP, MPFR and FLINT
  3.0 or later and carries the tests, the examples and the documentation pages. The wheels
  ship the type hints of the package for type checkers (`py.typed`).
- pytest with pytest-xdist (tests marked `slow` are skipped by default; `-n 4` runs on 4 cores), ruff, ty and pre-
  commit; GitHub Actions CI on Linux and macOS, with the free-threaded build on Linux, a workflow started by hand for
  the slow tests, and workflows that tag a release, build the wheels with cibuildwheel, publish them to PyPI and deploy
  the documentation with mike.
- Documentation with mkdocs-material. The design documents in `docs/superpowers/` are not part of the site.
- The 2020 coefficient tables and the openAbel tables that the table tests use are in `tests/data/`.
