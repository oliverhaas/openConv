# Compiled core: design for M7b onward

Date: 2026-11-01. Replaces the split of M7b to M7e in Sections 5.2 and 17 of `2026-09-28-openconv-core-design.md` (the core spec). M7a stays as merged (`51ecaaa`).

## 1. Intent

M7a compiled the local problems as cdef classes with Python fields and gained 10 to 15 %. The author's model of "Cython" is different, in their words: "a C data structure underneath, possibly initialized and owned by numpy, but just a thin python layer on top of the C or Cython core, using C libraries as well", and "I usually have numpy arrays handed into let's say a function like the convolver, but then inside literally everything is Cython." openAbel 0.7.0, the author's own package, is built that way: a C plan struct, kernels as `nogil` C functions, and plan, execute and destroy functions in Cython (`src/openabel/abel/base.pyx`, `fmm.pyx`, `trap.pyx` at tag `v0.7.0` in `~/phd/openAbel`).

The target, in the author's words: "I want to stay close to openAbel for the abel transform, obviously. openConv is also allowed to cache corrections and so on, so we would like to minimize the initial plan as much as possible, but later plans with cached corrections should be almost the same (let's say within a factor of 2-3) of openAbel." The author added that the factor covers `execute` too.

## 2. Where the time goes now

Forward Abel transform (kernel 12), shift 1/2, order 6, default eps ($10\epsilon$ on both sides), master at `51ecaaa`, best of 3 in each of 3 interleaved rounds (2026-10-31, scripts `vs_openabel.py` and `stages.py` in the session scratchpad):

| | openAbel 0.7.0, method 3 (FMM) | openConv, plan in memory | openConv, empty cache |
|---|---|---|---|
| plan, $n = 2000$ | 3.0 ms | 1.10 to 1.26 s | 1.46 s |
| plan, $n = 10^4$ | 18 ms | 2.67 s | not run |
| execute, $n = 2000$ | 0.09 ms | 0.30 to 0.46 ms (dense) | |
| execute, $n = 10^4$ | 0.30 ms | 1.5 ms (FMM) | |

The warm plan by stage: at $n = 2000$, sites 0.49 s, T 0.52 s (the dense matrix), weights and C 0.07 s, checks and report 0.015 s; at $n = 10^4$, sites 2.46 s, T 0.11 s (FMM), weights and C 0.09 s, checks and report 0.007 s. The first plan in a fresh process costs about 0.24 s more at $n = 200$, most of it in mpmath LU solves of the weights of the rows in $1/n$, which only the process memory keeps. openAbel ships its end corrections as tables (219 `.npy` files, 3.4 MB), so its plan is table reads and its FMM setup.

The cache of moments is not where the time goes: the planner's own work is, in every output.

## 3. Goals

1. **Warm plans.** For the slice (Section 7), a plan with its corrections cached takes at most 3 times openAbel's plan (method 3, the same order, shift and eps), at $n = 2000$ and $10^4$, order 6, for kernel 12 (openAbel's mode $-1$) at shift 0 and 1/2 and kernel 13 (mode 2) at shift 1/2. Shift is openAbel's: the grid starts at shift times $h$ and `output_shift` is 0, as in `tests/test_openabel.py`. Kernel 13 at shift 0 is left out: openConv raises there, since the integral diverges at $y = 0$ (`tests/test_builtins_radial.py`), where openAbel's mode 2 takes a minimum-norm row. The limit holds for the first plan in a fresh process after `import openconv`, with the cache files from an earlier process, and for a later plan in the same process. Imports are not timed, on either side.
2. **Execute.** For the same plans, `execute` takes at most 3 times openAbel's `execute`.
3. **Cold plans as small as possible.** The plans of goal 1 meet goal 1 on a machine with an empty cache, from tables shipped with the package. Other cold plans are measured and reported; M7e reduces them.
4. **The same plans.** Wherever the core plans, the exact parts of the plan (problem keys, sparsity of C, left-out pairs, void and zero nodes) equal those of the Python planner, and the floating parts agree within the tolerance of the plan digests (relative $10^{-12}$).

## 4. Non-goals

- New math. The rule, reach, sites, stencils, weights and errors stay as the core spec defines them.
- Planning in parallel. The targets are for one thread, as openAbel's are (M7f can add threads).
- Features outside the slice in M7b. Those plans keep the Python planner until their milestone.
- A public API change. `Conv`, `execute`, `summary` and `estimate_error` keep their signatures.

## 5. Anti-goals

These make the work a failure even if the timings pass:

- Python objects per output, site, factor or problem in the core's loops. This was M7a's mistake.
- A plan from the core that differs in an exact part from the Python planner's plan.
- Speed that holds only inside one process, with a fresh process paying the old cost.
- A fallback to the Python planner that nobody can see. `summary()` names the planner that made the plan.
- The FFT as a fast path (Section 11 of the core spec: comparison only).
- A count or size without a `MAX_` limit and a clear error, by the author's rule of 2026-09-30.

## 6. Architecture

### 6.1 Layers

Python keeps the API and the user's code: argument checks that read Python objects, the kernel and form declarations, the grids, and user kernels as vectorized callables. Everything else is the core, in Cython on C data: the analysis of the sites, the local problems as data, the weights from the caches, the assembly of C, the backends' plan and apply, and the report that `summary` reads.

The planner hands the core numpy arrays and small descriptors, once per plan: the grid as start, step and count; the outputs; the positions of each declared point at every output, from one call of its callable on all outputs; the exponents, log powers and supports of each term. The core returns numpy arrays that it owns or that numpy owns: the CSR arrays of C, the points of T and the plan of the backend. On a mapped grid the core calls the map on whole arrays: `Map.ratio` once per `RATIOS` entries of C, and phi once per block of T (Section 8.12). A complex point is a table factor with a second row, its imaginary part, and the kernel and $u$ take its size $|d + i\,\mathrm{im}|$ as `hypot(d, im)` only where `im` is not 0, so real points round as before (Section 8.13). A held or logged factor at a complex point takes `Map.ratio` at that point and the size of the ratio, as `Sites.smooth` and `Sites.logs` do (Section 8.15).

### 6.2 Data

A plan's data is C structs in flat arrays, numpy-owned or `malloc`'d and freed with the plan: sites as records (output, kind, node, offset, stencil start, group), factors as records (position, exponent, log power, kind), problems as canonical byte strings in one arena with offsets, and groups as index arrays. Offsets replace nested tuples. Loops over outputs, sites and factors run without the GIL and touch no Python object.

### 6.3 Exact numbers

Positions, offsets and exponents are int64 ratios with 128-bit intermediates, as `q_t` in `_core/ratio.pxd`. A ratio that leaves int64 moves to an arena of GMP rationals that `analyse` opens for its thread: its `q_t` holds a handle and the denominator 0, and an operation with such an operand computes in GMP and gives a small `q_t` again where the result fits int64. The values of the prelude stay for the whole analyse, and those of an output until the next output starts, so a stale handle cannot pass for a value. An analyse or an output holds at most `MAX_CORE_RATIOS` such values of at most `MAX_RATIO_BITS` bits each, and past either cap the plan falls back with "a plan past MAX_CORE_RATIOS" or "a plan past MAX_RATIO_BITS". `q_to_double` rounds a big value once with MPFR, as `float(Fraction)` does, and the keys hold its digits as Python writes them. A flag per thread marks a handle that does not exist and a floor past int64, and `run` checks it after each output and falls back with "a number past int64", as does `problem_key` before a canon's bytes go to Python. The snapping of positions to ratios (core spec Section 10, step 6) runs in C on the float positions the planner hands in.

### 6.4 Kernels

Built-in kernels carry C implementations of their formulas (`nogil`, per element), which the core calls for the smooth part at stencil nodes and for the backend. User kernels stay Python callables, called on whole arrays: once per term for all stencil nodes of a chunk of sites, and once per batch of point pairs in the backend setup. Their results agree with the built-ins' NumPy formulas within the digest tolerance. Since M7c5c (Section 8.10) the value of kernel 19 is computed in C where the series of $i_l$ holds, $|\kappa \min(y, r)| \le 40$, or its closed sum, $\kappa \min(y, r) \ge \max(40, l(l + 1))$, and one Python call takes the other entries of a block. Since M7d1 (Section 8.12) a point callable that is not affine in $y$ is called once per block, as a table factor, and the curves that need not be affine in $s$, those of table factors and on a mapped grid all but the diagonal of a support, go through `fmm.clear`, the NumPy test of the Python FMM, once per chunk of pairs, so the core FMM takes the pairs of the Python FMM bit for bit. Since M7d2a (Section 8.13) the shared operators of a Toeplitz form with a complex offset take `shared_clear`, the NumPy test of `Shared.clear`, once per chunk of pairs.

### 6.5 Weights and caches

The core encodes each local problem canonically as bytes and hashes it to 128 bits. A lookup compares the bytes as well, so a hash collision can never give wrong weights. It looks in this order:

1. the table of the process;
2. the shipped core table `solved.bin`: the solved weights of the sites of the built-ins whose moments `shipped.npz` holds (order 6, $\theta = 0$ and 1/2 in the sense of core spec Section 9.5), and the rows in $1/n$ of their families, built by `python -m openconv.weights.solved` from the shipped moments and committed as package data;
3. the core cache file in `$OPENCONV_CACHE_DIR` (or the user cache directory), read with `pread` into the store's memory, so that a file another process truncates gives a short read, never a fault;
4. the Python path of M7a: the Problem object, its moments from memory, `shipped.npz` or the `.npy` files, and the solve. The core then writes the weights into the core cache file. The core asks for it while it plans: at a record the store lacks, the Python planner walks the outputs that need it, which puts the records the walk reads into the store, and the core reads again (M7e10, Section 8.34). The weights of the groups these walks added follow after the analysis (M7e11, Section 8.35).

The core cache stores solved weights, keyed by the problem, the order, the stencil and the offset, so a fresh process does no solves. It is one file per format version. Records carry a checksum. Parallel processes share it: writers append under a file lock, readers see only committed records, and a torn write never gives a hit. It stops growing at `MAX_CORE_CACHE` bytes, with one warning; past it the store keeps the records of the process in memory, up to the same limit, so that its later plans stay in the core. The `.npy` moment files stay for the Python path. Since M7c4b the store also keeps the mixed weights of a site, under the key "mixed" with their amplification as the last number, and the stencil checks of `weights.mixed`, under the key "singular" with a record of 1 or 0, so a later plan with extra families solves no system and checks no stencil.

### 6.6 T and the backends

The core builds T's plan in C for the slice: the points and quadrature weights, and the FMM's tree, operators and near-field lists, with kernel values from the built-ins' C functions or from batched calls of user callables. openAbel's `fmm.pyx` is the model for the style; `backends/fmm.py` is the reference for the behavior (admissibility by the declared curves, left-out pairs, support, eps).

The automatic choice compares cost with the core's backends: the dense matrix only where building and applying it is cheaper than the C FMM. The limit for core plans comes from measurement. Plans of the Python planner keep `DENSE_LIMIT = 2000` and the NumPy backends.

### 6.7 Execute

`execute` hands one array to the core, which applies C and T in C (the FMM's matrix products through `scipy.linalg.cython_blas`) and returns the result. The parity, mirror, void and zero handling of `execute` moves along with the features that need it. Under parity, `execute` of a core plan applies T to `mirror @ f` and C to `f` in two calls, as the Python plan does (M7c5d, Section 8.11).

### 6.8 Fallback

A plan goes to the core when it lies in the slice; any other plan goes whole to the Python planner. Mixing the two planners within one plan is not allowed. The walk of step 4 of Section 6.5 only fills the store: the sites and $C$ stay the core's. If the core meets something it cannot express (a ratio out of int64, a case outside the slice), it hands the whole plan to the Python planner. `OPENCONV_PURE=1` makes every plan Python, as it makes every problem Python since M7a. The Python planner stays as the reference: tests compare the core against it.

### 6.9 Errors and warnings

Where the Python planner raises or warns, the core hands the plan to the Python planner, which raises or warns with its own message. So messages stay one implementation. Warnings that every plan of the slice checks (core spec Section 13) are computed in the core only if a measurement shows that the Python check misses the budget.

### 6.10 Threads

The core's modules are free-threading compatible. Its loops release the GIL, so M7f can run outputs in parallel without a redesign. The process table of weights is safe under concurrent plans.

## 7. The slice (M7b)

A plan lies in the slice when all of these hold:

- the grid is Uniform and the output shift is a ratio the core snaps (core spec Section 10);
- every declared point is real, and its position is an affine function of $y$ with ratio coefficients in grid units, as the points $y$, $-y$ and $0$ of kernels 12 and 13;
- every factor is a power, with no kink that the plan keeps in $u$ (core spec Section 9.1), no principal value and no jump;
- the supports are half-lines or intervals with real ends, as `r > y`;
- the kernel is not a function of $y - r$, so T has no Toeplitz form and no shared operators, and its FMM pairs need no rates of their own (core spec Section 11);
- no parity, no extra families;
- the kernel is not `Fitted` or `Sampled`;
- the backend is `auto`, `dense` or `fmm`.

Kernels 12 and 13 at every order 1 to 19, on grids from 0 and from half a step, are in the slice. The builder checks which other built-ins and test plans fall in the slice (kernels 14 to 16 are candidates, kernel 17 is out for its principal value) and records the list in the plan.

Since M7c1 (Section 8.2) the core also plans the difference kernels of one term: kernels 1, 5, 6, 7 and 8, and user kernels declared `difference=True`. Their T comes from the Toeplitz form, with one call of its core per level, the FMM's shared operators and the dense matrix from a table of lags; the C FMM of the other core plans takes far pairs at rates of their own. Since M7c2 (Section 8.3) the core also plans kernels of several terms and kernels with a value: kernels 4, 14 at $m \ge 2$, 18 and 19, and user kernels of that kind. It finds the sites of every term of an output in turn and joins them at a range end as `Sites.merge` does, its FMM tests far pairs against the curves of every term, and values and callable coefficients stay Python calls. Since M7c3a (Section 8.4) the core also plans principal values and jumps: kernels 10, 11 and 17, and user kernels with odd powers of exponent $-1$ or 0. It builds the later problems of sites with earlier ones, with the stencils of the earlier sites and the outside points they hold, so kinks that the plan keeps plan in the core too, and since M7c5b (Section 8.9) also where a range end carries an earlier site. Since M7c3b (Section 8.5) the core also plans log factors: kernels 9 and 20, and user kernels with `logs`. Each tuple of log powers of a group has its own record, the rows of a far reduced problem or the weights of a near one, and the core turns them to unit 1 and sums the powers of $\log h$ as `tables.batch` and `Sites.logs` do. Since M7c4a (Section 8.6) the core also plans data factors, result forms and limit rows. Its places carry their data part, a range end cuts only the kernel part of a kink, a data point that one term keeps is kept in every term, joined sites take the data points they leave in $u$, and the limit rows of C come from `limits.rows`. Since M7c4b (Section 8.7) the core also plans the extra families of a data form. Void nodes, blocked stencils, absorbers and mixed weights plan in the core, which decodes the canon of a problem from its key and reads the mixed weights from the store; an absorber past the guard of `weights.mixed` falls back. The core also plans points off the lattice and output shifts that do not snap, wherever their ratios fit int64 (M7c5a, Section 8.8). Since M7c5c (Section 8.10) the core also plans order 0. Since M7c5d (Section 8.11) the core also plans parity on Uniform grids: it plans the full line that `parity.resolve` gives, with outputs from node `first`. `Fitted` kernels on Uniform grids plan in the core as kernels with `Piece` coefficients, which `plan._fit` makes of them before `core.reason` sees them. Since M7d1 (Section 8.12) the core also plans Log, Sinh, Atomic and `Mapped` grids where every point is real and no far point is held, and points that are not affine in $y$ on every grid. Since M7d2a (Section 8.13) the core also plans complex points beyond the range of a term on Uniform grids, which act as outside points, with the kernel at complex points in T and the complex offsets of the Toeplitz form. Since M7d2b1 (Section 8.14) the core also plans complex points within the range of a term on Uniform grids: a host place at the anchor of each such point carries it, the problem of the host and every problem that takes the host as earlier carry it as a lifted factor, and the core finds the class "folded" as `tables.folds` does. Since M7d2b2 (Section 8.15) the core also plans complex points within reach on Log, Sinh, Atomic and `Mapped` grids. Since M7d3a (Section 8.16) the core also plans far points whose point is real, which $u$ takes at every site, and joined sites and absorbers as data where they are data factors: points at infinite $t$, such as $r = 0$ on a Log grid, and real points that a map sends off the axis, such as $r = -y$ on Log and Atomic grids. Since M7d3c (Section 8.17) the core also holds exact numbers past int64 in GMP (6.3): points closer than about $2^{-10}$ steps to node 0, output shifts with a full mantissa such as 0.123456789 past output 127, and kernel points off the lattice on mapped grids, such as the pairs of `lorentzian(a)` and the point $-y$ of `abel()` on an Atomic grid. Since M7d3b (Section 8.18) the core also plans distant points, the complex far points that range ends hold within end reach, such as the pairs of `lorentzian(0.3)` that a Log, Sinh or Atomic grid sends beyond reach, and every complex point at order 0 that has a finite position. Since M7d3d (Section 8.19) the core also plans complex points within the range of a term next to the extra families of a data form, whose absorbers carry the pairs of the usual sites, such as `lorentzian(0.3)` with `data=Form(extra=[power(0.5, at=0.02)])` on every grid, and constant complex far points with no finite position, such as `power(-1, at=1j)` on a grid that `Mapped` builds of `np.tan`, which $u$ takes at their complex sigma; a called one falls back with "a far point". Since M7d4 (Section 8.20) the core also plans the parity fold on Log, Atomic and `Mapped` grids. Since M7d5a (Section 8.21) the core also plans `Sampled` kernels, and kernels whose extra families keep their absorbers at $r = y$. Since M7d5b (Section 8.22) the core also plans split kernels, whose absorbers past the reach of the split keep only the usual sites within that reach. The rows of `core.reason` that remain send to Python only `OPENCONV_PURE=1` and `backend="fft"`. A split kernel whose moved places carry pairs or range ends falls back ("a split kernel with pairs past its reach"); a plan past `MAX_CORE_RATIOS` or `MAX_RATIO_BITS`, and a floor past int64 ("a number past int64"), fall back. An absorber past the guard of `weights.mixed` stays a fallback by design (6.8).

## 8. Gates and measurement

- **Plan digests.** `tests/test_plan_digests.py` passes with the core wherever its cases lie in the slice, and the test states which cases those are.
- **Agreement.** A test runs a matrix of slice plans through both planners (kernels of the slice, orders 1 to 19, shifts 0 and 1/2, output shifts, $n$ from the smallest grid to a few thousand) and compares the exact parts for equality and the floats within relative $10^{-12}$. The plan hashes of the default suite in both modes agree in their exact parts, and the run reports how many plans the core took.
- **Fallback.** Tests cover a ratio out of int64, a plan outside the slice and a plan that raises, each planned by the Python planner with its own result or message.
- **Backends.** The C FMM agrees with the dense backend within the eps of the core spec's FMM tests, and its operators per pair stay within the memory of criterion 5 of the core spec. The openAbel cross-check (`tests/test_openabel.py`) passes unchanged.
- **Cache.** Tests cover a torn record, two processes writing at once, a checksum mismatch and the size limit.
- **Target.** A script in the repository times openAbel and openConv interleaved on a quiet machine (best of 3, three rounds, the protocol of Section 2) and prints the ratios of goals 1 to 3. M7b is done when every ratio of goals 1 and 2 is at most 3. The spec records the table, as it records M7a's times.

### 8.1 Measured at M7b4 (2026-11-02)

`benchmarks/vs_openabel.py` with its defaults: in each fresh process the first plan, the best of 3 later plans and the best of 20 executes of one column; the least of 3 interleaved rounds; cores 8 to 15 and 24 to 31 at nice 19; openAbel 0.7.0, method 3, order 6. The ratios are the first, later and cold plans to openAbel's plan, and `execute` to openAbel's `execute`. M7b3 is master at `8ff88a2`, measured at a load average of 6.5; M7b4 is the branch at `b63067c`, measured at 1.8.

| kernel, shift, $n$ | openAbel plan, execute (ms) | M7b4 first, later, cold plan, execute (ms) | ratios at M7b3 | ratios at M7b4 |
|---|---|---|---|---|
| 12, 0, 2000 | 2.84, 0.06 | 15.7, 11.4, 15.6, 0.13 | 8.16, 6.35, 8.13, 2.41 | 5.53, 4.02, 5.48, 2.42 |
| 12, 1/2, 2000 | 2.86, 0.05 | 15.8, 11.5, 15.7, 0.13 | 8.26, 6.52, 8.24, 2.44 | 5.51, 4.02, 5.50, 2.43 |
| 13, 1/2, 2000 | 2.81, 0.05 | 14.4, 10.3, 14.4, 0.13 | 7.44, 5.64, 7.42, 2.49 | 5.12, 3.67, 5.13, 2.42 |
| 12, 0, $10^4$ | 17.0, 0.30 | 65.1, 47.1, 64.4, 0.55 | 5.69, 4.55, 5.68, 1.82 | 3.83, 2.77, 3.79, 1.83 |
| 12, 1/2, $10^4$ | 17.1, 0.30 | 64.7, 47.2, 64.7, 0.55 | 5.93, 4.79, 5.92, 1.84 | 3.78, 2.76, 3.77, 1.83 |
| 13, 1/2, $10^4$ | 16.8, 0.30 | 59.3, 41.1, 59.4, 0.55 | 5.10, 3.98, 5.09, 1.82 | 3.52, 2.44, 3.53, 1.84 |

The core plans every row. Goal 2 is met: `execute` takes 1.8 to 2.4 times openAbel's. Goal 1 is met by the later plans at $n = 10^4$, 2.4 to 2.8 times openAbel's plan, and missed by the later plans at 2000, 3.7 to 4.0 times, and by every first plan, 3.5 to 5.5 times. A cold plan reads the shipped table and takes the time of a first plan, so goal 3 is met where goal 1 is. The author accepted these results on 2026-11-03, and M7b closes.

M7b5 was not taken. The profile stays as the record: a profile at `4734335`, before the fix pass, of 200 warm plans of kernel 12 at shift 1/2 and $n = 2000$, and of 40 at $10^4$ (py-spy at 1 kHz with native frames), gives these shares of a plan at the two sizes:

- $T$ by the FMM, 58 and 54 %: the kernel 25 and 22 % (on the near blocks 15 and 8 %, in the admission tests 10 and 14 %), and the traversal with its lists of pairs 32 and 32 %;
- the sites with the assembly of $C$, 30 and 40 %: the analysis 21 and 27 %, most of it per output, and the assembly 9 and 12 %;
- the report, 3 %.

The factor loop of the kernel (`multiply`) was the largest cost of its own, 15 % at both sizes. Its loops of `sqrt` and `1 / sqrt` did not vectorize there, since the least partial product took a branch. The fix pass makes it a select, so that the loops compile to `sqrtpd` and `minpd`. That takes 9 % off a later plan, and $T$ to 5.6 ms at $n = 2000$ and 23 ms at $10^4$ (the laps of `summary`).

A first plan in a fresh process costs 4.3 ms more at $n = 2000$ and 18 ms more at $10^4$ than a later one, spread over the laps of the sites, the weights and $T$. At 3 times openAbel's plan, a later plan at $n = 2000$ must lose 3 of its 11.5 ms, and a first plan 7 of its 15.8 ms at 2000 and 13 of its 65 ms at $10^4$.

### 8.2 Difference kernels at M7c1 (2026-11-03)

A scratch script of the M7c1 plan times warm plans of order 6 on `Uniform(h = 3 / (n - 0.5), n)` under `auto`, by the core and by the Python planner in the same process, and the `execute` of one column of each: interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, load average 1.0 to 2.0, on `76524a1` with the gate lifted. The script forces the Python planner through `core.reason`, so both planners read the same stored weights. Under `auto` the Python planner takes the dense backend at $n = 2000$, the core its FMM. The results of the two planners agree within $2.2 \times 10^{-15}$ of the largest output.

| kernel | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| 1, $\sigma = 0.5$ | 2000 | 304, 0.43 | 8.7, 0.21 | 35 |
| 1, $\sigma = 0.5$ | $10^4$ | 1045, 3.11 | 23.7, 0.88 | 44 |
| 5, $\tau = 0.5$ | 2000 | 309, 0.43 | 6.3, 0.10 | 49 |
| 5, $\tau = 0.5$ | $10^4$ | 1061, 1.21 | 25.7, 0.35 | 41 |
| 6 | 2000 | 280, 0.45 | 6.0, 0.10 | 47 |
| 6 | $10^4$ | 1058, 1.21 | 24.7, 0.51 | 43 |
| 7, $\alpha = 0.5$ | 2000 | 527, 0.37 | 15.4, 0.14 | 34 |
| 7, $\alpha = 0.5$ | $10^4$ | 1904, 2.55 | 49.6, 0.59 | 38 |
| 8, $\nu = 0.5$ | 2000 | 427, 0.48 | 7.4, 0.10 | 58 |
| 8, $\nu = 0.5$ | $10^4$ | 1446, 1.41 | 27.3, 0.37 | 53 |

Every core plan takes 34 to 58 times less time than the Python plan, and its `execute` 2.0 to 4.8 times less. Before the shared operators, the core planned the Riesz kernel at $n = 2000$ in 808 ms, since its FMM evaluated the kernel on every pair of boxes.

### 8.3 Kernels of several terms at M7c2 (2026-11-03)

A scratch script of the M7c2 plan times warm plans of order 6 on `Uniform(h = 3 / (n - 0.5), n, start = h / 2)` under `auto`, by the core and by the Python planner in the same process, and the `execute` of one column of each, as in Section 8.2: interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, load average 1.3 to 1.9, on `01b5561` with the gate lifted. Under `auto` the Python planner takes the dense backend at $n = 2000$, the core its FMM. The results of the two planners agree within $1.7 \times 10^{-15}$ of the largest output.

| kernel | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| 4, $\kappa = 1$ | 2000 | 787, 0.48 | 12.7, 0.20 | 62 |
| 4, $\kappa = 1$ | $10^4$ | 3481, 2.2 | 49.2, 0.53 | 71 |
| 14, $m = 2$ | 2000 | 1368, 0.46 | 26.9, 0.29 | 51 |
| 14, $m = 2$ | $10^4$ | 5236, 1.8 | 135, 0.96 | 39 |
| 14, $m = 4$ | 2000 | 1453, 0.48 | 42.4, 0.27 | 34 |
| 14, $m = 4$ | $10^4$ | 5445, 2.2 | 270, 1.3 | 20 |
| 18, $l = 0$ | 2000 | 634, 0.47 | 14.5, 0.29 | 44 |
| 18, $l = 0$ | $10^4$ | 2973, 2.7 | 67.4, 1.1 | 44 |
| 18, $l = 2$ | 2000 | 764, 0.48 | 19.6, 0.35 | 39 |
| 18, $l = 2$ | $10^4$ | 3606, 3.2 | 100, 1.6 | 36 |
| 19, $l = 1$, $\kappa = 1$ | 2000 | 1977, 0.37 | 244, 0.34 | 8.1 |
| 19, $l = 1$, $\kappa = 1$ | $10^4$ | 4627, 3.0 | 1120, 1.4 | 4.1 |

Every core plan takes less time than the Python plan: 20 to 71 times less for kernels 4, 14 and 18, and 4.1 to 8.1 times less for kernel 19. Its `execute` takes 1.1 to 4.2 times less. A profile of the core plan of kernel 19 at $n = 2000$ puts 85 % of it in the value of the kernel, a NumPy function that calls `scipy.special.hyp0f1` at about 170 ns per entry once per block of T, since values stay Python calls at M7c2. M7c5 takes into C the values of the built-ins that dominate a plan (M7c5c, Section 8.10).

### 8.4 Principal values and jumps at M7c3a (2026-11-04)

A scratch script of the M7c3a plan times warm plans of order 6 with output shift 0.5 under `auto`, by the core and by the Python planner in the same process, and the `execute` of one column of each, as in Section 8.3: interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, load average 1.2 to 1.8, on `9930ce8` with the gate lifted. Kernel 10 plans on `Uniform(h = 3 / (n - 0.5), n, start = h / 2)`, kernel 11 on `Uniform(h = 2 / (n - 1), n, start = -1)` and kernel 17 on `Uniform(h = 3 / n, n)`. The results of the two planners agree within $1.9 \times 10^{-15}$ of the largest output.

| kernel | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| 10 | 2000 | 484, 0.50 | 8.87, 0.21 | 55 |
| 10 | $10^4$ | 1820, 2.8 | 27.6, 0.64 | 66 |
| 11 | 2000 | 477, 0.49 | 8.86, 0.22 | 54 |
| 11 | $10^4$ | 1820, 2.8 | 27.8, 0.65 | 66 |
| 17 | 2000 | 1042, 0.47 | 19.8, 0.35 | 53 |

Every core plan takes less time than the Python plan: 53 to 66 times less. Its `execute` takes 1.3 to 4.4 times less. Kink kernels at $y$, such as `power(2, at=y)`, carry their kink sites at the range ends, so most of their plans stay Python's until M7c5b (Section 8.9).

### 8.5 Logs at M7c3b (2026-11-05)

A scratch script of the M7c3b plan times warm plans of order 6 with output shift 0.5 under `auto`, by the core and by the Python planner in the same process, and the `execute` of one column of each, as in Section 8.3: interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, load average 1.1 to 1.6, on `3e4b3cb`. Kernel 9 plans on `Uniform(h = 3 / n, n)` and kernel 20 on `Uniform(h = 3 / (n - 0.5), n, start = h / 2)`. The results of the two planners agree within $1.8 \times 10^{-15}$ of the largest output.

| kernel | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| 9 | 2000 | 493, 0.50 | 10.5, 0.27 | 47 |
| 9 | $10^4$ | 1811, 3.3 | 29.2, 0.78 | 62 |
| 20 | 2000 | 757, 0.40 | 20.6, 0.29 | 37 |
| 20 | $10^4$ | 3239, 3.1 | 90.7, 1.0 | 36 |

Every core plan takes less time than the Python plan: 36 to 62 times less. Its `execute` takes 1.4 to 4.2 times less. Kernel 20 has a value, which the core calls in Python, as for kernel 19 (Section 8.3).

### 8.6 Data and result forms at M7c4a (2026-11-05)

A scratch script of the M7c4a plan times warm plans of order 6 on `Uniform(h = 3 / n, n)` under `auto`, by the core and by the Python planner in the same process, and the `execute` of one column of each, as in Section 8.3: interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, load average 1.4 to 2.7, on `2d8e784`. Kernel 12 with data `power(1, at=0)` and kernel 4 with data `power(0.5, at=0)` plan at output shift 0.5, and kernel 12 with result `power(-1, at=0)` at output shift 0, with a limit row at $y = 0$. The results of the two planners agree within $1.8 \times 10^{-15}$ of the largest output.

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| 12, data $r$ | 2000 | 721, 0.48 | 12.1, 0.21 | 60 |
| 12, data $r$ | $10^4$ | 2639, 1.5 | 49.9, 0.60 | 53 |
| 4, data $\sqrt{r}$ | 2000 | 1507, 0.48 | 14.3, 0.19 | 105 |
| 4, data $\sqrt{r}$ | $10^4$ | 7287, 2.2 | 62.5, 0.53 | 117 |
| 12, result $1/y$ | 2000 | 697, 0.48 | 12.3, 0.21 | 57 |
| 12, result $1/y$ | $10^4$ | 2643, 1.5 | 51.1, 0.65 | 52 |

Every core plan takes less time than the Python plan: 52 to 117 times less. Its `execute` takes 2.3 to 4.2 times less. Kernel 4 with data at 0 reads about one weight record per output (2007 at $n = 2000$, 4007 at $n = 4000$), so its first plan at $n = 10^4$ took the Python planner about an hour; the cold path is M7e's.

### 8.7 Extra families at M7c4b (2026-11-06)

A scratch script of the M7c4b plan times warm plans on `Uniform(h = 3 / n, n)` as in Section 8.6, with data `Form(extra=[family])` at output shift 0.5, on `f0573fa`, load average 1.6 to 4.8. The running integral takes the family `power(0.5, at=a)` at a node near $r = 2.5$.

| plan | order | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|---|
| running integral, $\sqrt{r - a}$ | 6 | 2000 | 1247, 0.48 | 13.7, 0.16 | 91 |
| running integral, $\sqrt{r - a}$ | 2 | 2000 | 1027, 0.46 | 10.8, 0.13 | 95 |
| running integral, $\sqrt{r - a}$ | 2 | $10^4$ | 5259, 1.2 | 51.0, 0.32 | 103 |

Every core plan takes 91 to 103 times less than the Python plan, and its `execute` 3.0 to 3.8 times less. At order 2 the results of the two planners agree within $1.9 \times 10^{-15}$ of the largest output. At order 6 they agree within $3.1 \times 10^{-11}$: C holds mixed weights of $1.5 \times 10^5$ there, an amplification near $10^8$ that stays under the warning of $10^9$, and the two executes sum them in another order. At order 6 the running integral at $n = 10^4$ and Abel with the family `power(-0.5, at=a)` a quarter step past a node near $r = 0.5$ at $n = 2000$ warn of amplifications of $3.2 \times 10^{10}$ and $3.1 \times 10^{14}$, so the core falls back with "mixed weights past the guard" and both plans are Python's (5.7 s and 1.7 s). Each output with an absorber solves mixed weights of its own, so a first plan solves about one record per output: at order 6, 457 s for the running integral and 2401 s for Abel at $n = 2000$ and 5525 s for the running integral at $10^4$; at order 2, 547 s and 8506 s for the running integral at $n = 2000$ and $10^4$, under a load of 8 to 29 from other work. The first plan of Abel at $10^4$ ran past 1.8 h and was stopped.

### 8.8 Points off the lattice and output shifts at M7c5a (2026-11-06)

A scratch script of the M7c5a plan times warm plans of Abel at order 6 on `Uniform(h = 3 / n, n)` as in Section 8.6, on `9c995f8`, pinned to one CPU, load average 2.3 to 24.6. The first row takes data `Form(power(1, at=1.0))` at output shift 0.5: $r = 1$ lies $1/3$ of a step past a node at $n = 2000$. The second row takes output shift $1/1024$.

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| 12, data point at $r = 1$ | 2000 | 1800, 2.9 | 22.4, 0.22 | 80 |
| 12, output shift $1/1024$ | 2000 | 1511, 0.94 | 25, 0.27 | 60 |

The core plans take 60 and 80 times less than the Python plans, and their `execute` 3.5 and 13 times less. The results of the two planners agree within $1.5 \times 10^{-15}$ of the largest output. A first plan computes about one weight record per output: 2666 records and $4.9 \times 10^3$ s for the data point, 109 records and $2.6 \times 10^3$ s for the shift. The rows at $n = 10^4$ were dropped: their first plans would pass the limit of the store and the timeout of the run.

A shift with a full mantissa keeps its ratios in int64 only while $i$ plus the shift does, up to about $2^{63 - \log_2 d}$ outputs for a shift of denominator $d$. The shift 0.7071 ($d = 2^{53}$) plans in the core at $n = 300$ and falls back at $n = 2000$; 0.123456789 falls back from output 128 on; $1/3 + 10^{-9}$ plans in the core at $n = 2000$. Shifts such as $1/1024$ or 0.3 plan in the core at every $n$ tried. Each fallback costs about 1 ms before the Python planner starts.

### 8.9 Range ends that carry at M7c5b (2026-11-06)

A scratch script of the M7c5b plan times warm plans of order 6 on `Uniform(h = 3 / n, n)` as in Section 8.6, by the core and by the Python planner, interleaved, best of 3 in each of 3 rounds, on `ae498ec`, pinned to one core at nice 19 under a load of 4.0 to 6.9 from other work, with an empty cache folder of its own. The kink kernel is $\cos r \, (r - y)^2$, declared with `power(2, at=y)`, at output shifts 0 and 0.5, and kernel 18 is `multipole(2)` at output shift 0.

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| kink, output shift 0 | 2000 | 577, 1.0 | 17.5, 0.28 | 33 |
| kink, output shift 0.5 | 2000 | 562, 1.2 | 16.9, 0.27 | 33 |
| 18, $l = 2$ | 2000 | 833, 0.85 | 24.4, 0.27 | 34 |
| kink, output shift 0 | $10^4$ | 2547, 4.2 | 74.5, 1.2 | 34 |
| kink, output shift 0.5 | $10^4$ | 2526, 4.0 | 75.9, 1.2 | 33 |
| 18, $l = 2$ | $10^4$ | 3979, 2.7 | 122, 1.7 | 33 |

Every core plan takes 33 or 34 times less than the Python plan, and its `execute` 1.6 to 4.4 times less. The results of the two planners agree within $2.1 \times 10^{-15}$ of the largest output. The plans whose range ends carry their kink sites now plan in the core, with the earlier sites carried into the problems of the range ends as `Sites.carry` does. The first plans, Python's then the core's, take 24 to 54 s at $n = 2000$ in the empty cache folder, mostly to solve the records, and 2.6 to 4.1 s at $n = 10^4$, which reads most of them.

### 8.10 Order 0 and the C value of kernel 19 at M7c5c (2026-11-06)

A scratch script of the M7c5c plan times warm plans by the core and by the Python planner, interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, on `75e2a0a`, under a load average of 10.5 to 15.7 from other work: kernel 19 at order 6 on `Uniform(h = 3 / (n - 0.5), n, start = h / 2)` as in Section 8.3, and kernel 12 at order 0 on `Uniform(h = 3 / n, n)` at output shift 0.5.

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| 19, $l = 1$, $\kappa = 1$ | 2000 | 2224, 0.92 | 74.6, 0.33 | 30 |
| 19, $l = 1$, $\kappa = 1$ | $10^4$ | 5105, 3.2 | 362, 1.5 | 14 |
| 12, order 0 | 2000 | 381, 0.49 | 9.3, 0.19 | 41 |
| 12, order 0 | $10^4$ | 869, 1.4 | 37.6, 0.54 | 23 |

The core plan of kernel 19 takes 74.6 ms at $n = 2000$ instead of 244 ms at M7c2 (Section 8.3), and 362 ms instead of 1120 ms at $n = 10^4$: 3.3 and 3.1 times less. Its value costs about 26 ns per entry instead of 170 ns. Where $|\kappa \min(y, r)| \le 40$ the series of $i_l$ steps by stored reciprocals and multiplies the polynomial of $k_l$ and $e^{-\kappa \max(y, r)}$ without logs; where the closed sum of $i_l$ holds the value works in logs. Plans of order 0 take 41 and 23 times less than the Python plans. The `execute` of every core plan takes 2.1 to 2.8 times less. The results of the two planners agree within $1.8 \times 10^{-15}$ of the largest output. Under that load the absolute times are up to about 20 % high; the ratios hold, as the planners interleave.

Entries in neither region go to the NumPy value before the polynomial of $k_l$, which costs $l$ terms. On a block of $250 \times 2000$ entries, 97 % of them in neither region, the C value takes 0.97 to 1.12 times as long as the NumPy value: at $l = 300$, $\kappa = 10^4$ and at $l = 100$, $\kappa = 1000$, where the 3 % in the series region cost their polynomials in C.

### 8.11 Parity at M7c5d (2026-11-06)

A scratch script of the M7c5d plan times warm plans by the core and by the Python planner, interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, with a fresh cache folder, on `3143a11`, under a load average of 11.1 to 15.0 from other work: kernels at order 6 on `Uniform(h = 3 / n, n)`. The Hilbert kernel takes output shift 0.5, since its principal value at the last node diverges at shift 0.

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| `hilbert()`, odd, shift 0.5 | 2000 | 415, 0.93 | 11.4, 0.18 | 36 |
| `gaussian(0.5)`, even | 2000 | 236, 2.0 | 9.88, 0.29 | 24 |
| `riesz(0.7)`, even, shift 0.5 | 2000 | 475, 0.95 | 12.1, 0.18 | 39 |
| `hilbert()`, odd, shift 0.5 | $10^4$ | 2010, 4.1 | 39.6, 0.84 | 51 |
| `gaussian(0.5)`, even | $10^4$ | 1132, 3.1 | 23.9, 0.56 | 47 |
| `riesz(0.7)`, even, shift 0.5 | $10^4$ | 2045, 3.8 | 37.2, 0.80 | 55 |

The core plans the full line that `parity.resolve` gives and takes 24 to 55 times less than the Python planner. Its `execute` applies T to `mirror @ f` and C to `f` and takes 4.8 to 6.9 times less. The results of the two planners agree within $1.3 \times 10^{-15}$ of the largest output. Under that load the absolute times are up to about 20 % high; the ratios hold, as the planners interleave.

### 8.12 Mapped grids at M7d1 (2026-11-06)

A scratch script of the M7d1 plan times warm plans by the core and by the Python planner, interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, with a fresh cache folder, on `2e2e2c1`, under a load average of 3.1 to 4.0 from other work: kernels at order 6 on `Log(r0 = 1e-4, h = 12 / n, n)` and on `Sinh(r0 = 0.01, h = 8 / n, n, t0 = h / 2)`. The Sinh grids start half a step from $r = 0$, where `thin_disc()` is not finite.

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| `gaussian(0.5)`, Log | 2000 | 291, 0.51 | 34.5, 0.57 | 8.4 |
| `riesz(0.7)`, Log | 2000 | 509, 0.48 | 28.0, 0.40 | 18 |
| `abel()`, Sinh | 2000 | 704, 0.50 | 17.4, 0.20 | 40 |
| `thin_disc()`, Sinh | 2000 | 783, 0.48 | 30.4, 0.33 | 26 |
| `gaussian(0.5)`, Log | $10^4$ | 1386, 11 | 194, 9.7 | 7.1 |
| `riesz(0.7)`, Log | $10^4$ | 2027, 3.8 | 113, 1.4 | 18 |
| `abel()`, Sinh | $10^4$ | 2641, 1.5 | 78.5, 0.61 | 34 |
| `thin_disc()`, Sinh | $10^4$ | 3427, 3.4 | 141, 1.2 | 24 |

The core takes 7.1 to 40 times less than the Python planner. The calls into NumPy and the map take at most 26 % of a core plan: `Map.ratio` up to 7 %, `fmm.clear` up to 18 %, the point tables up to 2 % and phi under 1 %. On a Log grid the Gaussian has no Toeplitz form, so at $n = 10^4$ its FMM takes 8,740 far pairs at rates of their own, and T takes 188 ms of a 203 ms plan, 45 ms of them in the Python coefficient of the Gaussian. The `execute` of the core plans takes up to 2.8 times less, but at $n = 2000$ the Gaussian's FMM, which the core takes above 400 nodes, runs 12 % longer than the dense matrix of the Python plan. The results of the two planners agree within $3.0 \times 10^{-15}$ of the largest output.

### 8.13 Complex points beyond the range at M7d2a (2026-11-07)

A scratch script of the M7d2a plan times warm plans by the core and by the Python planner, interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, with a fresh cache folder, on `cc13985`, under a load average of 5.3 to 8.6 from other work: kernels at order 6 on `Uniform(h = 1 / n, n, start = h / 2)` with a data point beyond the range, `gaussian(0.5)` with data `power(-2, at = -3 h + 0.02j)` and `running_integral()` with data `power(-1, at = 1 + 0.01j)`.

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| `gaussian(0.5)`, data at $-3h + 0.02i$ | 2000 | 430, 2.8 | 8.22, 0.17 | 52 |
| `running_integral()`, data at $1 + 0.01i$ | 2000 | 611, 2.8 | 10.2, 0.14 | 60 |
| `gaussian(0.5)`, data at $-3h + 0.02i$ | $10^4$ | 1641, 1.9 | 26.3, 0.45 | 62 |
| `running_integral()`, data at $1 + 0.01i$ | $10^4$ | 2804, 1.3 | 42.6, 0.35 | 66 |

The core takes 52 to 66 times less than the Python planner, within the ratios of M7c. Its `execute` takes 3.6 to 20 times less: at $n = 2000$ the Python plans apply a dense matrix, and the core takes the FMM above 400 nodes. The plans of the kernel at complex points, `pair` ($(1 + r^2)\,|r - (y + 0.3i)|^{-1/2}$) and `lorentzian(0.3)`, whose Toeplitz form has complex offsets, still fall back as a whole (Section 7), so the script times their T alone at $n = 10^4$, the Python FMM against the core FMM on the points of an order-0 rule:

| kernel | Python FMM setup, apply (ms) | core FMM setup, apply (ms) |
|---|---|---|
| `pair` | 33.7, 1.8 | 22.2, 0.44 |
| `lorentzian(0.3)` | 6.37, 1.7 | 4.67, 0.37 |

The core FMM sets up 1.4 to 1.5 times faster and applies 4.1 to 4.6 times faster. The results of the two planners and of the two FMMs agree within $2.2 \times 10^{-15}$ of the largest output.

### 8.14 Pairs within the range at M7d2b1 (2026-11-07)

A scratch script of the M7d2b1 plan times warm plans by the core and by the Python planner, interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, with a fresh cache folder, on `f82fb95`, under a load average of 10.0 to 12.2 from other work: kernels at order 6 on `Uniform(h = 1 / n, n, start = h / 2)` with a complex point within the range, `lorentzian(0.3)` and `gaussian(0.5)` with data `power(-2, at = 0.3 + 0.02j)`.

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| `lorentzian(0.3)` | 2000 | 2050, 2.8 | 26.9, 0.20 | 76 |
| `gaussian(0.5)`, data at $0.3 + 0.02i$ | 2000 | 1062, 2.9 | 16.4, 0.18 | 65 |
| `lorentzian(0.3)` | $10^4$ | 7402, 2.8 | 147, 0.85 | 51 |
| `gaussian(0.5)`, data at $0.3 + 0.02i$ | $10^4$ | 3273, 2.9 | 63.3, 0.88 | 52 |

The core takes 51 to 76 times less than the Python planner, within the ratios of M7c. Its `execute` takes 3.4 to 16 times less: at $n = 2000$ the Python plans apply a dense matrix, and the core takes the FMM above 400 nodes. The results of the two planners agree within $2.3 \times 10^{-15}$ of the largest output.

The C `hypot` and the C convolutions can differ from `tables.folds` by rounding, so a plan falls back with "a folded series at its bound" where the distance of a lifted factor lies within $10^{-12}$ relative of `FOLD_GAP`, or the fall of a series within $10^{-9}$ digits of `FOLD_DIGITS`. `summary()` then stays the Python planner's, at the cost of a Python plan for an exact tie such as `lorentzian(sqrt(108) h)`.

### 8.15 Complex points on mapped grids at M7d2b2 (2026-11-07)

A scratch script of the M7d2b2 plan times warm plans by the core and by the Python planner, interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, with a fresh cache folder, on the source of `4ac276f`, with no suite running (load average 2.7 to 2.8): `gaussian(0.5)` at order 6 with data `power(-2, at = 0.3 (1 + 2ih))` on `Log(r0 = 1e-4, h = 12 / n, n)` and on `Sinh(r0 = 1, h = 8 / n, n, t0 = 4 / n)`.

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| Log | 2000 | 540, 0.54 | 45.2, 0.57 | 12 |
| Sinh | 2000 | 613, 0.52 | 41.1, 0.42 | 15 |
| Log | $10^4$ | 2610, 10 | 242, 9.7 | 11 |
| Sinh | $10^4$ | 2800, 9.6 | 344, 6.9 | 8.1 |

The core takes 8.1 to 15 times less than the Python planner, within the ratios of M7d1. Its `execute` takes about as long as that of the Python plan, 0.95 to 1.4 times less. The results of the two planners agree within $2.0 \times 10^{-15}$ of the largest output. An earlier profile under load put most of the Sinh plan at $10^4$ in the setup of the FMM, 0.53 of 0.77 s, and 0.19 s of it in the values of the Gaussian, which NumPy computes on mapped grids.

The real part of a point of a kernel pair, such as those of `lorentzian(a)`, lies off the lattice in $t$ at each output, so the core holds it as the Fraction of its float, as `Sites.positions` does. Their sums pass int64 much sooner than those of a shift with a full mantissa (Section 8.8): `lorentzian(2h)` on the Sinh grid above plans in the core at $n = 60$ and falls back with "a number past int64" from $n = 100$, and on `t0 = 0` plans in the core up to $n = 2000$ and falls back at 5000. On the Log grid above, and for `lorentzian(0.3)` on both grids, the pair is a far point at each size measured, 60 to 2000. A data pair has one point for every output and plans in the core at both sizes. Kernel pairs on mapped grids are a class of kernels, not a rare shift, so M7d3 takes those past int64 with the far points (Section 9).

### 8.16 Far points at M7d3a (2026-11-07)

Warm plans of `abel()` at order 6, timed as in Section 8.12 on `84a72e7` under a load average of 5.3 to 5.5: on `Log(r0 = 1e-4, h = 12 / n, n)` the point $r = 0$ lies at infinite $t$, and `Atomic(r0 = 0.01, h = 10 / n, n, t0 = h / 2)` sends $r = -y$ off the axis above $y = r_0$.

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| `abel()`, Log | 2000 | 881, 2.0 | 13.7, 0.14 | 64 |
| `abel()`, Atomic | 2000 | 727, 2.9 | 18.8, 0.20 | 39 |
| `abel()`, Log | $10^4$ | 1666, 1.5 | 44.4, 0.42 | 38 |
| `abel()`, Atomic | $10^4$ | 2831, 1.5 | falls back | 1.0 |

The results of the two planners agree within $2.3 \times 10^{-15}$ of the largest output.

On the Atomic grid the point $-y$ lies at real $t$ below $y = r_0$ and at $t$ with imaginary part $\pi$ above it, and in both cases off the lattice in $t$, as the real part of a kernel pair does (Section 8.15). The core holds it as the Fraction of its float, and its sums pass int64 between $n = 4000$, which plans in the core, and $n = 5000$, which falls back with "a number past int64". M7d3c takes these points with the kernel pairs (Section 9).

### 8.17 Exact numbers past int64 at M7d3c (2026-11-07)

Warm plans at order 6, timed as in Section 8.12 on `488108d` under a load average of 3.7 to 7.0, from a cache folder that cold plans had filled: `abel()` on `Atomic(r0 = 0.01, h = 10 / n, n, t0 = h / 2)`, `lorentzian(16 / n)` on `Sinh(r0 = 1, h = 8 / n, n, t0 = 4 / n)` and `running_integral()` on `Uniform(h = 1 / 64, n)` with `output_shift = 0.7071`. On `5dbaab8` each fell back with "a number past int64", except `abel()` on the Atomic grid at $n = 2000$ (Section 8.16).

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| `abel()`, Atomic | 2000 | 1161, 0.59 | 17.8, 0.20 | 65 |
| `lorentzian(16 / n)`, Sinh | 2000 | 1722, 0.60 | 63.1, 0.48 | 27 |
| shift 0.7071 | 2000 | 483, 0.60 | 7.3, 0.14 | 66 |
| `abel()`, Atomic | $10^4$ | 2698, 1.7 | 82.4, 0.65 | 33 |
| `lorentzian(16 / n)`, Sinh | $10^4$ | 6878, 5.1 | 329, 2.6 | 21 |
| shift 0.7071 | $10^4$ | 1141, 1.3 | 28.0, 0.38 | 41 |

The results of the two planners agree within $1.5 \times 10^{-15}$ of the largest output. Core plans whose numbers fit int64 take as long as on `5dbaab8`, within 3 %, best of 5 in each of 4 alternating rounds at $n = 2000$: `abel()` on `Uniform(h = 1 / n, n)` 15.5 against 15.1 ms, on the Log grid of Section 8.16 13.0 against 12.8 ms, and `gaussian(0.5)` with `output_shift = 1 / 1024` 14.6 against 14.8 ms.

The wide values are intermediates, the exact sums and differences of positions in steps whose Fractions have different binary exponents; the canons stay small, as the Python planner's do. A first plan of these grids at $n = 10^4$ solves the moments of many new problems in mpmath, as before: about 38 000 for the six plans above, and an hour for the Sinh plan at $10^4$, against 0.39 s for a later core plan. The cold path is M7e's (Section 9). `q_tied` gives the integer within $10^{-9}$ of a big value, as `tied` does with Fractions, and a floor or ceiling past int64 marks the flag; no plan of the tests reaches one.

### 8.18 Distant points at M7d3b (2026-11-07)

Warm plans of `lorentzian(0.3)` at order 6, timed as in Section 8.12 on `34111ad` under a load average of 1.2 to 1.3, from a cache folder that cold plans had filled: on `Log(r0 = 1e-4, h = 12 / n, n)`, `Sinh(r0 = 1, h = 8 / n, n, t0 = 4 / n)` and `Atomic(r0 = 0.01, h = 10 / n, n, t0 = h / 2)`, whose maps send the pair $y \pm 0.3i$ beyond reach. On `c1b3192` each fell back with "a far point".

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| `lorentzian(0.3)`, Log | 2000 | 762, 0.51 | 25.6, 0.31 | 30 |
| `lorentzian(0.3)`, Sinh | 2000 | 1209, 0.49 | 52.2, 0.46 | 23 |
| `lorentzian(0.3)`, Atomic | 2000 | 1003, 0.48 | 42.9, 0.47 | 23 |
| `lorentzian(0.3)`, Log | $10^4$ | 1695, 2.5 | 81.2, 0.79 | 21 |
| `lorentzian(0.3)`, Sinh | $10^4$ | 3516, 4.3 | 204, 1.5 | 17 |
| `lorentzian(0.3)`, Atomic | $10^4$ | 2307, 3.7 | 135, 1.4 | 17 |

The results of the two planners agree within $2.2 \times 10^{-15}$ of the largest output. The core plans 17 to 30 times faster than the Python planner, more than the 7 to 13 of M7d2b2 (Section 8.15), and its `execute` takes 1.0 to 3.2 times less. The cold plans that filled the cache folder took 25, 378 and 176 s at $n = 2000$ on the Log, Sinh and Atomic grids, and 2.4, 1114 and 375 s at $10^4$, against 0.04 to 0.24 s for a second plan in the same process.

A distant point is a far point with a complex sigma and a finite position (`Sites.positions`). The core groups distant points by position and lift into distant places, as `Sites.remote` does, and puts them after the range ends in its places. A site with one side holds the distant places within end reach of it or steep at it (`Sites.near`). A range end holds its places beyond, then the distant places near it, then the places that its later problem holds through an earlier site (`Sites.end_held`); another site holds its places beyond, then the distant places near it, then the distant places that earlier sites hold. The loose places are, in this order, the outer places that no site holds, the later places, the distant places that no site holds and the places left of the range. An absorber holds the outer places and the distant places that a usual site holds, and leaves the others loose; `Site.data` takes the data parts of the distant places that nothing holds.

In the 16 rows of the mapped tests that fell back with "a far point" ("lorentzian", "lorentzian-tight", "gauss+end-host", "kink+pair", "pair-log" and "cut-host" on Log and Atomic grids; "lorentzian", "kink+pair", "pair-log" and "cut-host" on Sinh grids), at orders 2 and 6 and $\theta$ 0 and 0.5, a row has 16 to 60 distant places, none with a trivial factor, and `near` holds 32 to 120 of them, never by steepness alone. "kink+pair" and "cut-host" on Log grids give 59 later problems, whose sites hold the distant places of their earlier ones. Absorbers meet distant places next to an extra family: `lorentzian(0.3)` with `data = Form(extra = [power(0.5, at = 0.02)])` has absorbers with distant places at 60 outputs on the Log and Atomic grids of the tests (order 6, $\theta = 0.5$), which the core plans.

On the Sinh grids and the `Mapped` grid of the tests, the same plan also has a pair within the range of a term next to the extra family. Its absorbers take the problems of the usual sites as earlier ones with their lifted pairs, which the core did not build, so the plan fell back with "a complex point" until M7d3d (Section 8.19). So did a complex far point with no finite position, such as `power(-1, at=1j)` on a grid mapped by `np.tan`, whose $\tau$ is infinite, with "a far point".

### 8.19 Pairs next to extra families at M7d3d (2026-11-07)

Warm plans of `lorentzian(0.3)` with `data = Form(extra = [power(0.5, at = 0.02)])` at order 6, timed as in Section 8.12 on `c54d0d1` under a load average of 6.2 to 6.5 (another user's renders ran on the machine; the two planners ran interleaved), from a cache folder that cold plans had filled: at $n = 500$ and 2000 on `Uniform(h = 8 / n, n, start = 4 / n)` and `Sinh(r0 = 1, h = 8 / n, n, t0 = 4 / n)`. On `0fd631e` each fell back with "a complex point".

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| `lorentzian(0.3)` + family, Uniform | 500 | 475, 0.052 | 13.0, 0.069 | 37 |
| `lorentzian(0.3)` + family, Sinh | 500 | 514, 0.051 | 23.5, 0.11 | 22 |
| `lorentzian(0.3)` + family, Uniform | 2000 | 2287, 0.55 | 41.4, 0.24 | 55 |
| `lorentzian(0.3)` + family, Sinh | 2000 | 2221, 0.49 | 86.2, 0.48 | 26 |

The core plans 22 to 55 times faster than the Python planner. The results of the two planners agree within $1.5 \times 10^{-15}$ of the largest output at $n = 2000$, and within $2.0 \times 10^{-12}$ at $n = 500$, where the family at 0.02 lies 0.75 steps from node 0 and its weights cancel T's sum, as below. At $n = 2000$ the core's `execute` takes 2.2 and 1.0 times less. At $n = 500$ the Python plan's T is dense and the core's is its FMM, since the core takes its dense backend up to 400 sources only (`CORE_DENSE_LIMIT`), so its `execute` takes 1.3 to 2.2 times longer there. $n = 10^4$ is left out: each output's absorber reads weight records of its own, and the cold plans that filled the cache folder took 1025 and 2072 s at $n = 500$ on the Uniform and Sinh grids, and about 4730 and 6810 s at 2000 (a first run of an hour, then a second that resumed from its records), against 0.7 to 3.8 s for a second Python plan in the same process, so a fill at $10^4$ would pass two hours (M7e).

An absorber takes the problems of the usual sites of its output as earlier sites (`Earlier.of`). Where a usual site hosts pairs, its problem holds them as lifted factors, so the absorber's earlier site carries them too, moved to the absorber. The absorber's product merges the factors of each earlier site, each followed by its lifted factors, and the outside factors (`Problem.product`); its logged factors end with the lifted factors of its earlier sites; its held list takes each usual place followed by the pairs that it hosts (`Place.flat`), and `Site.data` leaves those pairs out. `check_nodes` compares factors by point, position and lift, as `quotient` does, so a pair on a node, such as the pairs of `lorentzian(0.3)` at the output at $\theta = 0$ on Uniform grids, is not taken for a real factor there.

On `Uniform(h = 1 / 64, n = 24, start = 0.5 / 64)` both planners plan "pair+fam" with 73 to 76 groups, 23 or 24 of them absorbers whose earlier sites carry pairs (orders 2 and 6, $\theta$ 0 and 0.5); "gauss+pair+fam", whose pair `power(-2, at = 0.3 + 0.02j)` is data, and "gauss+pair-log+fam", whose data pair has a log, give 4 groups, one of them such an absorber. On the "sinh" grid of the tests, "pair+fam" at order 6 and $\theta = 0.5$ has 60 absorbers, two with an earlier site that carries pairs. On that Uniform grid, with $n = 24$ or 60, the family at 0.02 of "pair+fam" lies 0.78 steps from node 0, so its weights reach $10^4$: the two planners build bit for bit the same matrix, but `execute` of their plans differs by $1.3 \times 10^{-12}$ to $2.3 \times 10^{-12}$ of the largest output, and the tests compare the results of that case on Sinh and Atomic grids only.

A constant complex far point with no finite position, such as `power(-1, at = 1j)` on a grid that `Mapped` builds of `np.tan`, whose $\tau$ is infinite, has no place, and no point snaps to it (`Sites.positions`). $u$ takes it at its complex sigma at every site, as `Site.loose` does; joined sites and absorbers take a data one as data (`Site.data`). The planners agree on it as data of `gaussian(0.5)` and as a factor of a user kernel. A called one, whose point is a function of $y$, falls back with "a far point", as before: `far_loose` takes a called point at its real sigma.

### 8.20 The parity fold at M7d4 (2026-11-07)

Warm plans at order 6 on `Atomic(r0 = 1, h = 2 / n, n, t0 = 1 / n)`, whose node 0 lies half a step past $r = 0$, timed as in Section 8.12 on `cffbab7` under a load average of 4.0 to 4.4 from other work, from a cache folder that cold plans had filled. On `4e61aab` each fell back with "a folded kernel". The Hilbert kernel takes output shift 0.5, as in Section 8.11.

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| `hilbert()`, odd, shift 0.5 | 2000 | 925, 0.48 | 30.3, 0.37 | 31 |
| `gaussian(0.5)`, even | 2000 | 635, 0.47 | 20.6, 0.84 | 31 |
| `hilbert()`, odd, shift 0.5 | $10^4$ | 3838, 4.1 | 158, 1.9 | 24 |
| `gaussian(0.5)`, even | $10^4$ | 2447, 2.8 | 42.6, 2.2 | 57 |

The core plans 24 to 57 times faster than the Python planner, and the results of the two planners agree within $2.0 \times 10^{-15}$ of the largest output. At $n = 10^4$ its `execute` takes 2.2 and 1.2 times less. At $n = 2000$ the Python plans' T is dense and the core's is its FMM (`CORE_DENSE_LIMIT`): the core's `execute` takes 1.3 times less for `hilbert()` and 1.8 times longer for `gaussian(0.5)`. The cold plan of `hilbert()` at $n = 2000$ took 56 s.

On grids other than Uniform and Sinh, `parity.resolve` folds the kernel onto the grid: each term and its mirror image, summed from `start`, which is 0 on Log grids and where node 0 lies at $r = 0$, and $-1/2$ where node 0 lies half a step past it. A kernel on `r > y` never reaches $r < 0$ and is not folded. The core plans the folded kernel as a kernel of several terms. Three things change in the core:

- the summed range of a term starts at `start` (`P.start`), not at node 0, so a term on `r < y` sums from $-1/2$ on a half grid;
- node 0 is a range end only where `start` is 0; on a half grid T reads it as any other node, and the range end at $-1/2$ lies between nodes;
- `sorts_before` takes a guard for a range end where it lies on `start` or on node $n - 1$, as `Sites.kept` does, so guards at $-1/2$ and at node 0 sort as in Python.

The fold does not mirror the extra families of a data form, as `mirrors.full` runs only where the plan has a mirror, so a family adds no image place and no guard.

Probes on `0fd631e` and on the branch, 2026-11-07: `hilbert()`, `lorentzian(0.1)`, `causal_exponential(1.0)` and `gaussian(0.5)` at orders 2 and 6, both signs, on Log and Atomic grids from 0 and on Atomic and `Mapped(np.sinh)` grids from half a step, build C within $1.1 \times 10^{-17}$ of the largest entry, and their results agree within $6 \times 10^{-16}$. Of the built-in kernels on the "atomic_half" and "log" grids of `test_parity.py` at order 6, $\theta$ 0 and 0.5, both signs, 88 plans run in the core and agree; the Python planner rejects the other 48 with errors that name parity, where the kernel at $r < 0$ is NaN. `backend="fmm"` plans of 641 to 1153 nodes agree within $1.5 \times 10^{-15}$. Data forms, order 0 and 10, output shifts 0.123456789 and 0.5, limit rows, `abel()`, and user kernels with a principal value or a log factor at $y$ agree, and errors match word for word. `lorentzian(0.3)` with `data = Form(extra = [power(0.5, at = 0.02)])` plans in the core on Log grids and on grids from half a step; there the family lies near node 0, its weights cancel T's sum, and the results agree within $1.4 \times 10^{-12}$, as in Section 8.19.

### 8.21 Sampled kernels at M7d5a (2026-11-08)

Warm plans timed as in Section 8.12 on `aaf656c` on a quiet machine, from a cache folder that one cold plan of each case had filled. On `cfa2ac8` each fell back with "a sampled kernel". The Gaussian is `Sampled(np.exp(-2 * x**2))` on `Uniform(h = 6 / n, n)` at order 10. The family is `Sampled(kappa, form = Form(extra = [power(2, at = 0, logs = 1)]))`, $\kappa = e^{-2x^2}(1 + x^2 \log|x|)$, with `data = Form(power(0.5, at = 0))` on `Uniform(h = 3 / n, n)` at order 6 and output shift 0.5, where each output's absorber holds the range ends at distances of its own, as in Section 8.19.

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| Gaussian | 2000 | 327, 0.49 | 49.4, 0.33 | 6.6 |
| Gaussian | $10^4$ | 1125, 3.6 | 101, 0.65 | 11 |
| family | 500 | 287, 0.046 | 18.1, 0.070 | 16 |
| family | 2000 | 1250, 0.45 | 45.3, 0.29 | 28 |

The core plans 6.6 to 28 times faster than the Python planner, and the results of the two planners agree within $2.2 \times 10^{-15}$ of the largest output. The Gaussian gains least: about 60 % of its core plan is Python, as `Sampled._at` interpolates the samples at the offsets that the Toeplitz form of the core's FMM asks for (`trapezoid.difference_core`). The cold plans took 0.37 s for the Gaussian at $n = 2000$, and 320 s and 1722 s for the family at $n = 500$ and 2000, as the absorber of each output takes weights of its own.

Until M7d5a, `core.reason` sent every `Sampled` and `Bound` kernel to Python with "a sampled kernel", although the core already planned most of them. Probes on `4e61aab` with that row off found the core's C within $3 \times 10^{-19}$ of the largest entry, and results within $8.5 \times 10^{-16}$ of the largest output, for the `gaussian`, `causal_exponential`, `hilbert` and `abel` samples of `test_sampled.py` at every output shift, dense and FMM, for the half-line samples of parity and for data parity. The core's FMM missed one warning, "the FMM interpolates the Sampled kernel between its samples": `plan.py` gave it only where the backend was a `fmm.FMM`. It now gives it to a `core.CoreFMM` too, with the core's leaf size. Two kinds of plan fell back in `analyse`: kernels with extra families of their own ("the kernel's families") and split kernels ("a split kernel", M7d5b).

The extra families of a kernel (`Bound.families`, powers at $r = y$) mix as the extra families of a data form do, with one difference. The node that a kernel family leaves unread at an output is blocked at that output only (`Sites.blocked`), while a data family voids its node for every output (`Sites.void`). The core keeps the blocked nodes of an output in a short list, `P.own_nodes`, which it empties at each output, and reads them with the void nodes wherever planning reads those: in `bad_node`, in the plain-node test of `output` and where `stencil` widens a stencil on a blocked node. The void nodes alone reach `Rule.void`, which `execute` zeroes, so T reads a blocked node at every other output.

Probes on the branch, 2026-11-08, with `core.reason` unpatched: every row of the probe of `4e61aab` but the split ones plans in the core, with C within $2.9 \times 10^{-19}$ of the largest entry and results within $4.8 \times 10^{-15}$ of the largest output. The four rows whose absorbers a split cannot hold, and the $|x|^{-1/2}$ family at $\rho = 1$ on a Log grid, dense and FMM, are among them. Two kinds of row agree less closely, though their C is identical: order 15 of a kernel family ($1.6 \times 10^{-10}$) and the $\rho$ family ($2.5 \times 10^{-11}$). Their C rows hold entries up to $8 \times 10^6$, and the core's `execute` sums them in another order than scipy. Both limit rows raise Python's errors word for word.

### 8.22 Split kernels at M7d5b (2026-11-08)

Warm plans timed as in Section 8.12 on `da6e4a3` on a quiet machine, from a cache folder that one cold plan of each case had filled. On `a41a08d` each fell back with "a split kernel". The split kernel is `Sampled(with_family(lattice(grid, 0), 2), form = Form(extra = [power(2, at = 0, logs = 1)]))` on `Uniform(h = 3 / n, n)` at order 6. The chain is `chain_kernel` of the chain examples with `data = Form(extra = [log(at = 0)])` and odd parity on `Uniform(h = 4 / (n - 1), n)` at order 6, whose absorbers hold the family $\log r$ of the data at $r = 0$ past the reach of the split.

| plan | $n$ | Python plan, execute (ms) | core plan, execute (ms) | plan ratio |
|---|---|---|---|---|
| split | 2000 | 766, 0.48 | 91.7, 0.30 | 8.4 |
| split | $10^4$ | 3327, 3.1 | 148, 0.64 | 22 |
| chain | 257 | 234, 0.041 | 61.3, 0.066 | 3.8 |
| chain | 1025 | 993, 0.63 | 127, 0.12 | 7.9 |

The core plans 3.8 to 22 times faster than the Python planner, and the results of the two planners agree within $1.7 \times 10^{-15}$ of the largest output. Most of a warm core plan is Python: `fmm.diagonals` takes 64 of 81 ms of the chain at $n = 257$ and 53 of 110 ms of the split kernel at $n = 2000$ under a profiler, as it calls `np.isin` once for each entry of the near blocks of the Toeplitz form where the kernel is not finite. The cold plans took 57 s and 48 s for the chain at $n = 257$ and 1025, and 21 s for the split kernel at $n = 2000$; at $10^4$ the core planned it at first use in 0.25 s, from the weights that the plan at 2000 had stored.

The core follows `Sites.dropped` and `Sites.absorbers` (core spec Section 9.4, "Past the reach of a split"). A range end leaves a member of a split kernel that lies past the reach of the split (`P.split`, in steps) in $u$, as `left_by_end` does. Where every station of an output lies at least that reach from $y$, the absorbers keep the usual sites within reach of a station, in `P.early`, and the places that the other usual sites hold with a kernel part move into $u$ as loose places (`P.mv`, `P.moved`); a cut kink is not one of them, as Python's sites hold the place that replaced it. Where a kept site holds a factor at $y$ that is not trivial, or where one of the stencils of the absorbers comes within $k + 2$ steps of $y$, the core plans the absorbers again with every usual site. A moved place that is a host of pairs or a range end that no distant point covers falls back with "a split kernel with pairs past its reach", and a count of held places that does not match the site falls back with "a split kernel whose sites the core misreads".

Probes on the branch, 2026-11-08, with the rows of the probe of M7d5a that fell back with "a split kernel" (the wide split, the split at 61 nodes at output shifts 0 and 0.5, dense and FMM, the chain with odd parity at 65 and 129 nodes, the chain without parity at 33 nodes, a family that is infinite at node 0, and a split kernel next to meetings): every row plans in the core, with C identical to Python's and results within $5.4 \times 10^{-16}$ of the largest output. The chain without parity at 33 nodes agrees within $5.8 \times 10^{-13}$ only: its C is identical, and the core backend computes its T where Python's planner takes numpy's. The Python planner itself takes the shorter absorbers at every output of the chain with odd parity at 33 and 65 nodes (34 and 98 outputs); without parity at 33 nodes it takes them at 14 outputs and plans 20 again with every usual site, and at order 4 at all 34.

### 8.23 The near blocks of the Toeplitz form at M7d5c (2026-11-08)

Warm plans timed on `6872101` against `328599f` on a quiet machine, interleaved, the best of 4 plans in each of two runs of each, from the cache folder of Section 8.22. The kernels `riesz(0.5)`, `logarithmic()` and `gaussian(0.1)` are on `Uniform(h = 1 / n, n)` at order 6, and the split kernel and the chain are those of Section 8.22. Every plan is a core plan with the FMM backend. The time in `fmm.diagonals` is in parentheses.

| plan | $n$ | before (ms) | after (ms) | plan ratio |
|---|---|---|---|---|
| `riesz(0.5)` | 2000 | 17.5 (6.6) | 11.8 (1.2) | 1.5 |
| `riesz(0.5)` | $10^4$ | 58.4 (18.5) | 41.6 (3.1) | 1.4 |
| `logarithmic()` | 2000 | 17.8 (6.6) | 11.7 (1.2) | 1.5 |
| `logarithmic()` | $10^4$ | 59.1 (18.6) | 40.0 (3.1) | 1.5 |
| `gaussian(0.1)` | 2000 | 9.9 (2.0) | 9.7 (2.1) | 1.0 |
| `gaussian(0.1)` | $10^4$ | 22.5 (0.2) | 22.2 (0.2) | 1.0 |
| split | 2000 | 95.6 (48.4) | 47.7 (2.0) | 2.0 |
| split | $10^4$ | 157.7 (1.6) | 153.4 (1.6) | 1.0 |
| chain | 257 | 62.5 (49.8) | 13.5 (1.0) | 4.6 |
| chain | 1025 | 129.3 (99.4) | 30.6 (1.0) | 4.2 |

`fmm.diagonals` builds one block of the Toeplitz form per offset of near leaves and zeroes the entries of a block that are not finite, after it finds the first pair at such an entry that has a weight and is not left out, for `NotFiniteError`. Up to `328599f` it called `np.isin` against the codes of the left-out pairs once for each such entry. Now it takes the pairs of all such entries of a block at once, in batches of at most $2^{20}$ pairs (`BAD`) or of the pairs of one entry where a block has more target leaves than that, keeps those with a weight that are not left out by a binary search in the sorted left-out codes (`np.searchsorted`), and keeps the smallest code $i n + j$, which is the first pair in the order of targets, then sources. The blocks, the results and the pair that `NotFiniteError` names stay the same, and the new row "toeplitz far" of `test_terms_that_are_not_finite_raise_at_the_same_pair_as_dense` pins a kernel that is infinite 100 steps off the diagonal. The first version called `np.isin` once per batch, which sorts the left-out codes again each time, so that the time grew with the square of $n$: the final review measured 10.3 s against 2.4 s for the binary search at $n = 2^{22}$ with the diagonal left out (65.9 s on `328599f`, on a loaded machine), and `test_the_near_blocks_take_no_longer_in_batches_of_one_entry` pins it. With the binary search the plans of the table take the same time within 4 %, and `fmm.diagonals` of the kernels that are not finite somewhere 0.8 to 2.0 ms.

A kernel that is finite everywhere gains nothing, as its blocks hold no such entry. The split kernel at $10^4$ spends 87 of 172 ms under a profiler in `Sampled._polynomial`, as `Sampled.bind` fits the polynomials of the split, 43 ms in the analysis of the core and 23 ms in `Sampled._at`.

### 8.24 The interpolation of Sampled kernels in C at M7d5d (2026-11-08)

Warm plans timed on `827a4bb` against `c6561f6`, interleaved, the best of 4 plans in each of two runs of each, from the cache folders of Sections 8.21 and 8.22, with the cases of those sections. One other job kept the load at 6 to 9, so the times run about 25 % above those of a quiet machine (the Gaussian at $n = 2000$ took 62.6 ms on `c6561f6` here, 49.4 ms in Section 8.21); old and new ran under the same load. The time in `_held` (as `_lattice` builds the lattice) and in `Lattice._at` under a profiler is in parentheses.

| plan | $n$ | before (ms) | after (ms) | plan ratio |
|---|---|---|---|---|
| Gaussian | 2000 | 62.6 (7.4, 36.5) | 28.9 (1.7, 10.4) | 2.2 |
| Gaussian | $10^4$ | 126.5 (36.4, 70.9) | 56.5 (8.5, 16.4) | 2.2 |
| family | 500 | 16.7 (2.2, 6.5) | 11.5 (0.6, 2.7) | 1.5 |
| family | 2000 | 49.2 (7.5, 24.8) | 25.5 (1.7, 5.2) | 1.9 |
| split | 2000 | 56.4 (14.7, 22.7) | 26.7 (3.4, 5.2) | 2.1 |
| split | $10^4$ | 200.2 (135.2, 28.4) | 107.0 (16.1, 7.7) | 1.9 |
| chain | 257 | 13.7 (5.1, 4.3) | 9.8 (0.9, 1.5) | 1.4 |
| chain | 1025 | 31.2 (11.6, 4.5) | 20.0 (2.7, 1.8) | 1.6 |

`sampled._polynomial` interpolated the samples around each point with a dozen NumPy passes over arrays of `degree + 1` columns, and took 40 to 78 % of these plans under a profiler. `openconv._core.lattice.polynomial` does the same per point in one C loop without the GIL: the barycentric weights $w_k / (s - x_k)$ of the window of `degree + 1` samples around sample $c$, clamped to the samples; the value in the scale of $c$; the Lebesgue constant; and the largest $|v_k|$, NaN where any is NaN. It sums each row as NumPy does, `0.0 + pairwise(row)` with eight accumulators from 8 values on, so that every plan and result stays bit for bit. `log` and `exp` stay NumPy's, as they can differ from libm on machines with AVX-512F: `Lattice` keeps `log |samples|` as a field, `logs`, that `_lattice` computes once, at the cost of $n$ doubles per lattice (two lattices per split kernel), and `Lattice._at` still takes `np.exp` of the values in log scale. The function checks its inputs before the loop and raises `ValueError` where a sample index or the arrays would leave the samples, and where the weights number more than `MAX_WEIGHTS = 64` or more than the samples.

A probe planned the 28 `Sampled` kernels of `test_sampled.py` (gaussian, causal_exponential, hilbert and abel samples, output shifts 0 and 0.5, dense and FMM) and the eight cases of the table on both commits, and compared C, T where dense, and one result per plan: all 41 arrays are identical. The final review compared 9000 random calls (1 to 64 weights, samples from $10^{-310}$ to $10^{308}$, zeros, NaN and infinities) with the NumPy body, and 495 arrays of `scale`, `held` and `at` of 165 lattices of up to 150 001 samples on both commits, all bit for bit. The Python planner under `OPENCONV_PURE=1` calls the same C function; the NumPy body stays in the tests as the reference.

### 8.25 The cold path at M7e (2026-11-08)

Cold plans on `98d8619` at $n = 200$, an empty cache folder, under cProfile, cumulative seconds and calls:

| plan | cold plan | `abel_plana` | `euler_maclaurin` (its `head`) | `series` | solves |
|---|---|---|---|---|---|
| `riesz(0.3)`, Uniform, order 6, shift 0.3 | 157.8 | 151.0 (61) | | 5.6 (72) | 0.5 |
| `logarithmic()`, Uniform, order 8, shift 0.3 | 144.0 | 141.7 (61) | | 0.4 (4) | 1.3 |
| `lorentzian(0.3)`, Sinh, order 6 | 14.2 | | 12.2 (22), 9.8 | | 0.3 |
| `gaussian(0.5)`, Uniform, order 12, shift 0.25 | 0.1 | | | | |
| `abel()`, Log, order 8, shift 0.5 | 0.7 | | | | 0.5 |

Every second of `abel_plana` goes to `routes.quad`, mpmath's tanh-sinh rule on 20 moments at 40 digits: three quadratures per call (the head by $x = v^q$ or the finite part at $\alpha = -1$, the tail on the octaves of $t$ from 0 to 64, and the tail past 64 in $u = 64 / t$). Each node takes the complex powers and logs of the far factors in mpmath, and 20 complex products and sums in Python.

Double-double keeps 32 digits, short of the 40 that the moments keep (`DPS`) and of the more that `extra_digits` adds for later problems, so no series in double-double replaces the quadrature. MPFR, which the core links already (Section 8.17), has no complex type and is slower than Arb in C on the functions of the tail, the best of $2 \cdot 10^5$ calls at 156 bits (400 bits): log 1.98 against 0.27 µs (4.8 against 0.56), exp 1.06 against 0.21, expm1 1.32 against 0.26, sin and cos 1.14 against 0.34, atan2 5.42 against 0.36 (11.2 against 0.69). Arb is part of FLINT from 3.0, and its `acb` type has the complex log and exp. A prototype of the tail in Cython on Arb agrees with `routes.quad` within $8.1 \times 10^{-41}$ relative on four cases (one far factor; two far factors with logs; $\alpha = -1$ with $s = -1$; no far factor) and takes 0.03 to 0.05 s against 0.78 to 0.98 s, 17 to 29 times less. A node costs about 3 µs, most of it in the 20 complex products of the monomials and their sums.

Arb carries a radius on every number. At $t = 64 / u$ for $u$ near 0 ($t$ up to about $2^{210}$), $2 \pi t$ has a radius above 1, so $e^{2 \pi t}$ loses its midpoint: at $t = 6.4 \times 10^{45}$ Arb gives $[0 \pm 2^{9 \times 10^{46}}]$, and the quotient $[\pm \infty]$ makes every moment of the far tail 0. The tail takes the midpoint of $2 \pi t$ and evaluates

$$\frac{\exp\left(\alpha \log x + \sum_j e_j \log(x + d_j) - 2 \pi t\right) \prod (\log)}{-\operatorname{expm1}(-2 \pi t)}, \quad x = a + i t,$$

one complex log per factor and one complex exp, finite for every $t$. The product of principal powers equals the exp of the sum of their principal logs, so this is the integrand of `routes.abel_plana`. mpmath carries no radius either.

M7e1, the quadratures of Abel-Plana in C:

- A Cython module `openconv._core.moments` that links FLINT. `abel_plana(parts, a, alpha, logs, origin, s, sgn, prec, degrees)` returns the 20 values of `routes.abel_plana(far_product(far, sgn), a, alpha, logs, origin, s)` as (mantissa, exponent) pairs, rounded to `prec` bits; `parts` holds $(d, e, \text{logs}, \text{unit})$ of each far factor, as `far_product` takes them. It runs mpmath's rule: the nodes of `TanhSinh.calc_nodes` at `prec + 40` bits, rounded to `prec + 20`; the degrees 1 to `degrees` (`guess_degree(prec) + 2`); the stop rule of `routes.converged`; sums at `prec + 20` bits; the head, the near tail on `TAIL` and the far tail. It releases the GIL around the quadratures. Its node sets are kept per degree count and precision, at most `MAX_NODE_SETS = 16`. It raises `ValueError` for `prec` outside 2 to `MAX_PREC = 2048` bits (616 digits; `routes.plana` takes mpmath's rule past it), degrees outside 1 to `MAX_DEGREES = 16`, more than `MAX_PARTS = 256` far factors, a power of a log outside 0 to `MAX_LOGS = 64`, $\alpha < -1$, $a \le 0$, $d \le 0$ or a unit $\le 0$, and `ArithmeticError` where a sum is not finite.
- It rounds to nearest at `prec` bits wherever mpmath rounds: the lead $G(0)$ of $\alpha = -1$, the endpoint of the head, the total of each quadrature, the end term and the result (Arb's own rounding truncates). At $\alpha = -1$ with a log, the finite part integrates the rounding of the lead times $\log(x) / x$ down to the smallest node, about 5000 times that rounding: against a 300-bit value, C with the lead at `prec + 20` bits missed by $4.4 \times 10^{-40}$ and mpmath by $2.85 \times 10^{-38}$. With the lead rounded as mpmath rounds it, C misses by mpmath's error.
- `routes.side()` calls it for both of its Abel-Plana sums, unless `OPENCONV_PURE=1`. On far factors at $d \ge 15$ the values differ from mpmath's by up to $1.95 \times 10^{-37}$ relative, as both miss the exact values by about that much (`riesz(0.3)` at $d = 28.3$: C $1.36 \times 10^{-37}$, mpmath $4.09 \times 10^{-38}$ against `prec + 64` bits); `test_routes.py` holds C within 4 times mpmath's error, or $2^{10 - \text{prec}}$. The shipped archive of moments stays mpmath's: its strings have 50 digits, which keep all 136 bits, and `shipped.check` and `test_the_shipped_moments_are_those_computed_afresh` compare them exactly. `shipped.afresh` and that test compute through `cache.reference`, `work` under `routes.reference()`, which turns the C path off while it holds `routes.LOCK`.
- FLINT 3.0 or later becomes a build dependency of the package, linked by this module only: `libflint-dev` on Debian 13 and Ubuntu 24.04, `flint-devel` on Fedora, `brew install flint` on macOS. The Linux wheels build GMP 6.3.0, MPFR 4.2.2 and FLINT 3.6.0 from source, pinned by SHA-256, since manylinux_2_28 has GMP 6.1.2 and MPFR 3.1.6 and FLINT 3 needs newer ones. The script builds for the generic host `x86_64-pc-linux-gnu` with a fat GMP and fails on `-march`, ADX or `fft_small` code.

M7e1 against `98d8619`, interleaved at a load of 10 to 13 on 32 threads:

| plan | cold plan before (s) | after (s) | `abel_plana` before (s, calls) | `plana` after (s, calls) | ratio of the sums |
|---|---|---|---|---|---|
| `riesz(0.3)`, Uniform, order 6, shift 0.3 | 151.7 | 21.5 | 144.9 (61) | 14.2 (61) | 10.2 |
| `logarithmic()`, Uniform, order 8, shift 0.3 | 154.5 | 12.4 | 151.7 (61) | 9.9 (61) | 15.3 |
| `lorentzian(0.3)`, Sinh, order 6 | 14.9 | 16.1 | | | |
| `abel()`, Log, order 8, shift 0.5 | 0.7 | 0.8 | | | |

Every call of the two Uniform plans has one far factor, $a = 1$, $\alpha = 0$, 136 bits and 10 degrees. A call in C takes 88 to 326 ms, 190 ms on average, against about 2.4 s in mpmath. After the sums, `riesz` spends 5.8 s in `series`. `test_routes.py` passes on FLINT 3.0.1, the package of Ubuntu 24.04, and on GMP 6.3.0, MPFR 4.2.2 and FLINT 3.6.0 as `ci/build-flint.sh` builds them for the Linux wheels.

After M7e1, plans by measurement: `routes.head` with its lifted factors for `euler_maclaurin` and `kinds.integral`, the series and their products, and the solves.

### 8.26 The head integrals at M7e2 (2026-11-08)

After M7e1, `routes.head` takes most of a cold plan whose data carry an extra family, and of a plan with lifted factors on a mapped grid. Cold plans on `241bf81` at $n = 200$ under cProfile, at a load of 20 to 28: `running_integral()` on data with the family $|x - 2.5|^{1/2}$, Uniform, order 6, output shift 0.5, 108.7 s, of which `head` 91.1 s in 334 calls through `kinds.integral`; `lorentzian(0.3)`, Sinh, order 6, 17.7 s, of which `head` 12.1 s in 22 calls through `euler_maclaurin`. The first plans of such data take 457 s (running integral) and 2401 s (`abel()` with the family $|x - 0.5 - h/4|^{-1/2}$) at $n = 2000$ (Section 8.19).

At $n = 60$, 136 bits, every call has one to four factors besides the end's own: the running integral one real factor, the end's own factor trivial, 80 ms a call; the Abel kernel two to four real factors, its own $x^{-1/2}$ or trivial, 100 to 123 ms; `lorentzian` one lifted factor, own trivial, 153 ms, and 8 ms where the closed form of `lifted_integral` serves. The real factors lie behind 0 or past the end, never inside $[0, \text{end}]$.

M7e2, the head integrals in C:

- `openconv._core.moments.head(own, rest, points, sgn, prec, degrees)` returns the 20 values of `routes.head` past its closed form, as (mantissa, exponent) pairs rounded to `prec` bits. `own` is None for a trivial factor, else $(\alpha, \text{logs}, \text{unit})$; `rest` holds $(\text{at}, \alpha, \text{logs}, \text{unit}, \text{lift}, \text{odd})$ of each factor; `points` are the cuts of `routes.head` as exact Fractions, from 0 to the end. It runs the rule and the stop of M7e1 on the integrals of `routes.head`: over all points for a trivial own factor; else from the first cut to the end with $x^\alpha (\log x - \log \text{unit})^\text{logs}$, and before the first cut by $x = v^q$, $q = 1 / (1 + \min(\alpha, 0))$, or at $\alpha = -1$ by the finite part about $G(0)$, rounded to `prec` bits as mpmath rounds it. The factors are those of `routes.value`: lifted ones $(d^2 + \lambda^2)^{\alpha / 2} (\log(d^2 + \lambda^2) / 2 - \log \text{unit})^\text{logs}$, real ones $|d|^\alpha \operatorname{sign}(d)^\text{odd} (\log |d| - \log \text{unit})^\text{logs}$, in one exp of the sum of the logs. A node on the point of a real factor makes the weight 0 for $\alpha > 0$, leaves the factor out for $\alpha = 0$ without a jump or a log, and raises `ValueError` as `value` does where the factor is singular. It raises `ValueError` for the limits of M7e1, more than `MAX_POINTS = 4096` points, points that do not rise from 0, $\alpha < -1$ of the own factor, a unit $\le 0$, a lift below 0 or on an odd factor, and `ArithmeticError` where a sum is not finite.
- `routes.head` calls it with the cuts it computes now, converted exactly, unless `COMPILED` is off, `CTX.prec` exceeds `MAX_PREC`, or the factors or points exceed `MAX_PARTS` or `MAX_POINTS`; there mpmath's path stays as it is. The closed form of one lifted factor stays in Python. `test_routes.py` holds C within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$, as for Abel-Plana.

Cold plans at $n = 200$ under cProfile with an empty cache folder, `241bf81` and M7e2 interleaved, at a load of 19 to 29 from other jobs:

| Plan | `241bf81` | `head` | M7e2 | `head` |
|---|---|---|---|---|
| `running_integral()`, family $\lvert x - 2.5 \rvert^{1/2}$, as above | 112.5 s | 94.4 s in 334 calls | 19.7 s | 1.9 s |
| `abel()`, family $\lvert x - 0.5 - h/4 \rvert^{-1/2}$, Uniform, order 6, output shift 0.5 | 599.2 s | 355.9 s in 928 calls | 230.9 s | 5.6 s |
| `lorentzian(0.3)`, Sinh, as above | 16.4 s | 11.2 s in 22 calls | 6.4 s | 0.2 s |
| `riesz(0.3)`, Uniform, order 6, output shift 0.3 | 21.1 s | | 10.2 s | |
| `logarithmic()`, Uniform, order 8, output shift 0.3 | 13.7 s | | 5.9 s | |

The stop of `quad`, which `head` and `abel_plana` share, takes log10 of the midpoints, as mpmath's numbers are, and stops at mpmath's degree. The log of the ball is NaN once the change of a degree sinks into its radius, and with it every interval ran to the last degree: `head` of the running integral took 17.8 s, and the first plans of `riesz(0.3)` and `logarithmic()` took the times of `241bf81`.

After M7e2 the series of `routes.series` lead: 185.6 of 230.9 s in the Abel plan, of which Hurwitz zeta 137.4 s in 37825 calls and the cut sums 154.7 s, and 6.5 of 10.2 s for `riesz(0.3)`. The running integral spends 10.3 of 19.7 s in `segment`, 4.1 s of it in `integral`; `lorentzian` spends 2.2 of 6.4 s in `expansion`.

### 8.27 The series at M7e3 (2026-11-09)

After M7e2, `routes.series` takes most of a cold plan whose far points lie 30 steps or more from a site. Cold plans on `3269112` at $n = 200$ with an empty cache folder, the calls of `series` timed by a wrapper, at nice 19 on 16 threads:

| plan | cold plan (s) | `series` (s, calls) | bits |
|---|---|---|---|
| `riesz(0.3)`, Uniform, order 6, output shift 0.3 | 4.9 | 2.0 (72) | 136 |
| `logarithmic()`, Uniform, order 8, output shift 0.3 | 3.2 | 0.1 (4) | 136 |
| `exponential(1.0)`, data $x^{1/2}$ at 0, Uniform, order 6, output shift 0.5 | 22.2 | 7.8 (203) | 136 to 352 |
| `exponential(1.0)`, data $x^{-0.3}$ at 0, Uniform, order 6, output shift 0.25 | 45.4 | 31.5 (203) | 136 to 352 |
| `abel()`, family $\lvert x - 0.5 - h/4 \rvert^{-1/2}$, Uniform, order 6, output shift 0.5 | 91.3 | 68.1 (338) | 213 to 349 |
| `logarithmic()`, data $x^{1/2}$ at 0, Uniform, order 6, output shift 0.25 | 618.5 | 568.0 (340) | 136 to 352 |

Every call has one or two far factors at $d \ge 30.1$, an own factor $x^\alpha (\log x)^\text{logs}$ with $\alpha \in \{-1/2, 0, 1\}$ and logs 0 or 1, and $a \in \{1/2, 3/4, 1\}$. A call takes the 219 values $\text{hurwitz}(-\alpha - m, a, \text{logs})$, $m < 219$, in mpmath, kept for that call only, and 20 cut sums of up to 200 terms in Python. 3 to 6 % of the sums find none, and `side` takes Abel-Plana for those.

Arb's Hurwitz zeta loses digits at negative arguments: at $s' = 0.7 - m$, $a = 1/4$, it keeps 91 of 156 bits at $m = 10$, none at $m = 50$ below 412 bits and none at $m = 100$ below 668 bits. Hurwitz's formula, for $0 < a \le 1$ and $s > 1$,

$$\zeta(1 - s, a) = \frac{2 \Gamma(s)}{(2 \pi)^s} \sum_{n \ge 1} \frac{\cos(\pi s / 2 - 2 \pi n a)}{n^s},$$

has terms that fall as $n^{-s}$: from $s - 1 = P / 8$ on, about $2^8$ terms or fewer reach $P$ bits. The logs come from the same formula at $s + x$ as a series in $x$, $\text{hurwitz}(1 - s, a, \text{logs}) = \text{logs}! \, [x^\text{logs}] \, \zeta(1 - s - x, a)$, with $n^{-x} e^{i \pi x / 2} = e^{x (i \pi / 2 - \log n)}$. From $s$ to $s + 1$ the terms take a factor $i / n$, and $2 \Gamma(s + x) (2 \pi)^{-s - x}$ a factor $(s + x) / (2 \pi)$.

A prototype in python-flint takes Arb's zeta below $s - 1 = P / 8$, with extra bits until the radius is small, Hurwitz's formula above, and the cut sums on the midpoints. Against mpmath at `prec + 64` bits, on 25 calls of each plan above and 8 calls with own logs up to 3, $a$ from 1/10 to 1 and the Stieltjes constants, it misses by at most $4.8 \times 10^{-42}$ where mpmath misses by $1.7 \times 10^{-39}$, and by $1.3 \times 10^{-94}$ against $3.6 \times 10^{-93}$ at 299 to 400 bits. Both find no sum in the same calls. The values $s$ and $a$ enter Arb exactly at each precision: rounded once to the working precision, they cap the bits a value reaches, whatever the extra bits.

M7e3, the series in C:

- `openconv._core.moments.series(parts, a, alpha, logs, sgn, prec)` returns the 20 values of `routes.series(own, far, a, sgn)` for the own factor $x^\alpha (\log x)^\text{logs}$, as (mantissa, exponent) pairs rounded to `prec` bits, or None where the cut sum finds none; `parts` holds $(d, e, \text{logs}, \text{unit})$ of each far factor, as for `abel_plana`. The Taylor coefficients of the far factors come at `prec + 20` bits: the binomials of $e$, times the series of $\log(d / \text{unit}) + \log(1 + x / d)$ to the power logs, over $d^r$, multiplied to 200 terms. They start at $x^\text{lead}$, lead the sum of the logs of the far factors whose $d$ equals their unit. The scale is $\prod d^e$.
- The zeta values $\text{hurwitz}(-\alpha - m, a, \text{logs})$, $m < 219$, at $P$ = `prec + 20` rounded up to a multiple of 64 bits, with $s = 1 + \alpha + m$: the Stieltjes constant $\gamma_\text{logs}(a)$ at $s = 0$; for $s - 1 < \max(P / 8, \text{logs})$, or where Hurwitz's formula needs more than 4096 terms, Arb's Hurwitz zeta and its series in $s'$, with extra bits from 32 or from those of the value before, doubling to 4096, until the radius is at most $2^{10 - P}$ times the larger of the value and $2 \Gamma(s) (2 \pi)^{-s}$ (1 for $s \le 1$); above, Hurwitz's formula at $P + 32$ bits on the terms $n \le N$, $N$ the least for which the bound $2 N^{-\sigma} (\log N + 2)^j / (j! \, \sigma)$ of the tail of the coefficient of $x^j$, $\sigma = s - 1$, is at most $2^{-P - 32}$ for every $j \le \text{logs}$, with the bound in the radius, under the same test. A set of 219 values is kept per $(\alpha, a, \text{logs}, P)$, at most `MAX_ZETA_SETS = 64` sets; `moments.hurwitz(alpha, a, logs, prec)` returns them rounded to `prec` bits.
- The cut sums of `routes.cut_sum` on the midpoints of Arb's terms: $\epsilon = 2^{1 - \text{prec}}$, `MIN_TERMS` 4, `CANCEL` 4, the sums at `prec + 20` bits. It releases the GIL around the zeta values and the sums. It raises `ValueError` for `prec` outside 2 to `MAX_PREC`, more than `MAX_PARTS` far factors, a power of a log outside 0 to `MAX_LOGS`, $a$ outside $(0, 1]$, $d \le 0$ or a unit $\le 0$ and sgn not 1 or -1, and `ArithmeticError` where a zeta value misses its test at 4096 extra bits or a value is not finite.
- `routes.series` calls it unless `COMPILED` is off, `CTX.prec` exceeds `MAX_PREC` or the far factors exceed `MAX_PARTS`, and takes mpmath's path on `ArithmeticError`; `side` fills a None from `plana` as now. `test_routes.py` holds C within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$, with None in the same places.
- `routes.fraction` keeps the sign of a negative number. It dropped it, which the cuts of `head`, from 0 up, never showed.

The plans of the table above at M7e3 (`3a0c950`), interleaved with `3269112`:

| plan | cold plan (s), `3269112` | cold plan (s), M7e3 | `series` (s), `3269112` | `series` (s), M7e3 |
|---|---|---|---|---|
| `riesz(0.3)` | 3.9 | 2.2 | 1.65 | 0.016 |
| `logarithmic()` | 2.4 | 2.3 | 0.099 | 0.002 |
| `exponential(1.0)`, data $x^{1/2}$ | 15.7 | 10.3 | 5.47 | 0.076 |
| `exponential(1.0)`, data $x^{-0.3}$ | 36.6 | 10.9 | 25.3 | 0.082 |
| `abel()`, family | 72.4 | 18.4 | 54.4 | 0.18 |
| `logarithmic()`, data $x^{1/2}$ | 486.6 | 39.5 | 447.9 | 0.20 |

`series` is 42 to 2300 times faster. None falls in the same places, and the values agree within $2^{9 - \text{prec}}$ in magnitude.

Under cProfile at M7e3, `side` with no far factor takes three quarters of `logarithmic()` on data $x^{1/2}$. It takes 20 values of mpmath's `zeta` per call, which `moments.hurwitz` holds in C. Abel-Plana, where the cut sum finds none, takes 8 % of that plan and 21 % of the family plan.

### 8.28 The sides with no far factor at M7e4 (2026-11-09)

`side` with no far factor computes $\text{hurwitz}(-\alpha - i, a, \text{logs})$, $i < 20$, with mpmath's `zeta` on every call. At $n = 200$ with an empty cache folder, `logarithmic()` on data $x^{1/2}$ makes 801 such calls on 5 keys $(\alpha, a, \text{logs})$, and `exponential(1.0)` on data $x^{-0.3}$ makes 200 on 1 key. A probe on `3aaf75d` that takes the values from `moments.hurwitz` plans them in 14.5 and 8.5 s instead of 39.1 and 11.0 s.

M7e4:

- `routes.zeta_values(alpha, a, logs)` returns $\text{hurwitz}(-\alpha - i, a, \text{logs})$, $i < 20$, from `moments.hurwitz(alpha, a, logs, CTX.prec)`. It takes mpmath's `hurwitz` where `COMPILED` is off, `CTX.prec` exceeds `MAX_PREC`, $\alpha < -1$, $a$ lies outside $(0, 1]$, or C raises `ArithmeticError`. `side` with no far factor calls it.
- `tables.bases` keeps mpmath's values, once per grid end.
- `test_routes.py` holds the moments of such sides within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$, at 136 and 299 bits. It also checks that the zeta sets give the same bits from threads on an empty cache, whichever precision builds a set.
- `moments.store` keeps a value whose ball holds 0 as exactly 0. Arb's ball of $\zeta(-2k, 1/2) = 0$ has a midpoint near $10^{-69}$ at 224 bits, and mpmath gives 0. Such a ball passes `small_radius` only against the size of its set, so the change stays within $2^{10 - P}$ of that size. The series of Section 8.27 take the same sets.

Cold plans at $n = 200$, empty cache folder, interleaved, on cores 35 % busy (`3aaf75d` 25 % above Section 8.27):

| plan | `3aaf75d` | M7e4 | `side` with no far factor |
|---|---|---|---|
| `logarithmic()`, data $x^{1/2}$ | 49.6 s | 18.0 s | 801 calls, 31.1 to 0.3 s |
| `exponential(1.0)`, data $x^{-0.3}$ | 13.8 s | 8.9 s | 200 calls, 5.0 to 0.1 s |
| `exponential(1.0)`, data $x^{1/2}$ | 13.1 s | 8.3 s | 200 calls, 4.8 to 0.1 s |
| `riesz(0.3)` | 2.8 s | 2.7 s | 2 calls, 0.1 to 0.0 s |

Next leads, from cProfile of the first row (32 s): `routes.plana` 11.3 s, `kinds.powers` on mpmath 5.0 s, solves 3.2 s.

### 8.29 The tails of Abel-Plana at M7e5 (2026-11-09)

`routes.plana` takes 1.8 of 2.2 s of a cold plan of `riesz(0.3)` at $n = 200$, 1.7 of 2.2 s of `logarithmic()`, 4.4 of 7.1 s of `exponential(1.0)` on data $x^{-0.3}$, 7.4 of 18.7 s of `abel()` with an extra family and 8.5 of 14.6 s of `logarithmic()` on data $x^{1/2}$. 36 of 60 gdb samples of a call fall in the complex logs and exps of the tail. Evaluations per call:

| rule | head | tail | far tail |
|---|---|---|---|
| tanh-sinh, 136 bits | 267 | 2939 | 535 |
| tanh-sinh, 309 bits | 633 | 6331 | 1267 |
| Gauss-Legendre prototype, 136 bits | | 669 to 861 | 21 |
| Gauss-Legendre prototype, 309 bits | | 1509 to 1893 | 21 |

The tail's integrand has its singularities on the imaginary axis of $t$, at $\pm i a$, $\pm i (a + d_j)$ and the poles $\pm i k$, so Gauss-Legendre converges geometrically on it. The prototype's errors against `prec + 64` bits lie within a factor of 2 of tanh-sinh's on the rows of `PLANA`. Up to about 500 bits the far tail lies below the mass of the tail by more than the precision. For $a < 1/8$ the singularity at $i a$ nears $[0, 1/4]$: at $a = 1/1000$ and 136 bits Gauss-Legendre does not converge there by 384 nodes, tanh-sinh takes 11 217 evaluations on the tail, and graded points take 1608.

M7e5:

- `moments.abel_plana(..., degrees, legendre)` integrates the tail and the far tail with Gauss-Legendre: the degrees 1 to `legendre` of mpmath's `GaussLegendre`, nodes from Arb's `arb_hypgeom_legendre_p_ui_root` at the set's precision $P$ (below) plus 40 bits, rounded to $P + 20$. An interval stops at the first degree past 2 where `routes.converged` holds for every moment against the mass of the earlier intervals of both tails plus its own. An interval where no degree converges takes tanh-sinh as before; `legendre = 0` gives tanh-sinh on every interval. It raises `ValueError` for `legendre` outside 0 to `MAX_LEGENDRE = 9` (768 nodes; Arb builds degrees 1 to 9 in 0.1 s at 349 bits). The head keeps tanh-sinh, since its integrand has a branch point at an end.
- `routes.plana` passes `legendre = min(GAUSS_LEGENDRE.guess_degree(prec) - 2, MAX_LEGENDRE)`: 6 at 136 bits, 7 at 309, 8 at 700. That is mpmath's expected degree without its margin of 2, which the fallback covers; on the 52 calls of a cold plan of `exponential(1.0)` on data $x^{1/2}$ the degrees of `guess_degree` take 1.97 s, 2 fewer 1.60 s, 3 fewer 1.83 s.
- The tail runs on 0, $2^{-m}, \dots, 2^{-3}$ and the octaves of `TAIL`, with $m$ the least integer $\ge 2$ with $2^{-m} \le 2a$, at most `MAX_GRADES = 64`. For smaller $a$ the points stay those of $m = 64$, and the first interval falls back to tanh-sinh where Gauss-Legendre does not converge.
- Node sets are kept per rule, degree count and precision, at most `MAX_NODE_SETS = 16` in all. Gauss-Legendre sets are built at the precision rounded up to `ROOT_BITS = 64`: a plan on data calls Abel-Plana at about 15 precisions from 213 to 320 bits, and a set costs 70 to 130 ms at 9 degrees there, 24 to 41 ms at 8.
- `routes.abel_plana`, the Python reference, keeps tanh-sinh on the octaves; the shipped archive stays mpmath's.
- `test_routes.py` holds the values within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$, on the rows of `PLANA` and on first node 1/10, within $2^{10 - \text{prec}}$ of its own values at twice the precision on first node 1/1000, on one row at 480 bits (degree 8) within $2^{10 - \text{prec}}$ of `prec + 64` bits alone, and with `legendre = 3`, where every interval that counts falls back. It builds both rules' node sets from threads. It times the tails against `legendre = 0`, calls at six fresh precisions against `legendre = 0`, and the first node 1/1000 against 1.

Cold plans at $n = 200$ with an empty cache, `eb18ed0` and M7e5 interleaved in one run while two renders took 14 cores; seconds, with the share of `routes.plana` in brackets:

| plan | `eb18ed0` | M7e5 |
|---|---|---|
| `riesz(0.3)` | 2.75 (2.31) | 1.01 (0.60) |
| `logarithmic()` | 3.04 (2.37) | 1.86 (0.91) |
| `exponential(1.0)`, data $x^{1/2}$ | 10.55 (6.77) | 4.73 (1.69) |
| `exponential(1.0)`, data $x^{-0.3}$ | 8.91 (5.48) | 5.05 (1.64) |
| `abel()`, an extra family | 23.11 (9.07) | 16.82 (2.71) |
| `logarithmic()`, data $x^{1/2}$ | 20.77 (11.08) | 12.05 (3.74) |

`routes.plana` takes 2.6 to 4 times less. What leads after it: the rest of `abel()` with an extra family (14 s), `kinds.powers` on mpmath in `logarithmic()` on data (about 5 s), and the solves.

### 8.30 The node sums of later problems at M7e6 (2026-11-09)

After M7e5, cold plans at $n = 200$ with an empty cache spend these times in `kinds.segment`, the sums over the nodes between two sites of a later problem less the integral between them:

| plan | total | `kinds.segment` | its integral | its node sums |
|---|---|---|---|---|
| `abel()`, an extra family | 13.0 s | 7.5 s | 4.3 s | 3.2 s |
| `logarithmic()`, data $x^{1/2}$ | 8.3 s | 4.2 s | 1.9 s | 2.3 s |
| `exponential(1.0)`, data $x^{1/2}$ | 3.5 s | 1.4 s | 0.25 s | 1.15 s |

The node sums take 39 402 of the 69 248 calls of `routes.value` in the first plan, each with the 20 products of `kinds.powers` on mpmath; `kinds.correction` takes 4 776 and the solves' `scaled_rows` 23 471.

M7e6:

- `moments.node_sums(rest, theta, j0, j1, prec)` gives $\sum_{j_0 \le j < j_1} W(x) x^m$, $m < 20$, $x = j + \theta$, with $W$ the product of `routes.value` over `rest`, the tuples (at, alpha, logs, unit, lift, odd) of `moments.head`, as (mantissa, exponent) pairs rounded to `prec` bits. Each gap $x - \text{at}$ comes from integers, $j$ times the denominator of $\theta - \text{at}$ plus its numerator, and is rounded once; the terms run at `prec + 20` bits and each sum is rounded once at the end. A node on a point with no finite value raises `ValueError` ("where the weight is infinite"), and a node on the point of a positive exponent gives 0, as `routes.value` does. The node loop runs without the GIL.
- It raises `ValueError` for `prec` outside 2 to `MAX_PREC`, more than `MAX_PARTS` factors, or $j_1 - j_0$ outside 0 to `MAX_NODES` $= 2^{20}$.
- `routes.node_sums(factors, theta, j0, j1)` takes these sums unless `COMPILED` is off or a limit is passed, else the loop of `routes.value` and `routes.powers`, which moves there from `kinds`. `kinds.segment` calls it; `kinds.correction` keeps its loop.
- `test_routes.py` holds the sums within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$, on rows of powers, logs with units, odd factors, lifted factors with logs, a node on a positive exponent, a point between nodes and nodes far from 0; checks the `ValueError` on a singular node on both paths, the rejections and the same bits from threads; and times the C sums against the loop.

Cold plans at $n = 200$ with an empty cache, master (`c9f9db1`) and the branch interleaved in one run on a machine under load:

| plan | master | M7e6 | `kinds.segment`, master | M7e6 |
|---|---|---|---|---|
| `riesz(0.3)`, shift 0.3 | 0.78 s | 0.78 s | none | none |
| `logarithmic()`, shift 0.3 | 0.95 s | 0.95 s | none | none |
| `exponential(1.0)`, data $x^{1/2}$ | 3.55 s | 2.43 s | 1.42 s | 0.32 s |
| `abel()`, an extra family | 13.0 s | 9.9 s | 7.5 s | 4.4 s |
| `logarithmic()`, data $x^{1/2}$ | 8.3 s | 6.1 s | 4.2 s | 2.0 s |

On 200 nodes with three factors and logs, the C sums take 0.6 ms against 21 ms for the loop. What `kinds.segment` keeps is its integral, `routes.head` in C. The leads after M7e6 are that integral (about 4 s of the plan of `abel()` with a family), the weights of earlier sites (2.6 s), `side` (2.3 s) and the solves.

### 8.31 The integrands of Abel-Plana and head at M7e7 (2026-11-09)

The cold plan of `abel()` with an extra family at $n = 200$ spends 3.8 s of 9.9 s in `moments.head`, about 6 µs per node: a log per factor and an exp for the weight, a log and an exp per power $x^\alpha$ or $v^q$, and 20 products for the weight of the rule. At 369 bits Arb takes 382 ns for a log, 496 ns for an exp, 34 ns for a product and 135 ns for a square root; three factors at exponent $-1/2$ cost 2.0 µs by logs and 0.52 µs by products and a root.

M7e7:

- Where every exponent of the factors of a sum, $e_j$ of the far factors of `abel_plana` or of the factors of `head` and `node_sums` ($e_j / 2$ for a lifted factor), is $k_j / D$ with one integer $D \le 8$ and $\sum_j |k_j| \le 64$, the weight is $(\prod_{k_j > 0} b_j^{k_j} / \prod_{k_j < 0} b_j^{-k_j})^{1/D}$, $b_j > 0$ the base of factor $j$; the root is a square root for $D = 2$, two for $D = 4$, three for $D = 8$, and `arb_root_ui` otherwise. A factor with a power of a log still takes its log. Other exponents keep one exp of the sum of the logs.
- The powers $v^q$ of the change of variables of `abel_plana` and `head`, $x^\alpha$ of head's own factor and $v^{q(1 + \alpha) - 1}$ of its part near 0 come from `arb_pow_ui`, `arb_inv` and the same roots where the exponent is an integer over at most 8 with a numerator of at most 64 in absolute value; otherwise from a log and an exp.
- The integrands take the weight of their node as an argument and apply it once, before the 20 powers; the quadratures add what they return.
- Tests: the bound of Section 8.25 on rows with denominators 3, 4, 7 and 8, past the bounds, and $q = 2/3$ and $3/2$; `moments.node_sums` on eight factors at $-1/2$ takes 1.5 times less than at $-1/2 + 10^{-9}$.

Cold plans at $n = 200$, empty cache, master (`9b60ccd`) against M7e7 on a quiet machine (a second run within 0.07 s):

| plan | master | M7e7 | `kinds.segment`, master | M7e7 |
|---|---|---|---|---|
| `riesz(0.3)`, shift 0.3 | 0.79 s | 0.73 s | none | none |
| `logarithmic()`, shift 0.3 | 0.94 s | 0.90 s | none | none |
| `exponential(1.0)`, data $x^{1/2}$ | 2.42 s | 2.30 s | 0.31 s | 0.30 s |
| `abel()`, an extra family | 9.86 s | 7.92 s | 4.40 s | 2.67 s |
| `logarithmic()`, data $x^{1/2}$ | 6.04 s | 5.36 s | 1.97 s | 1.54 s |
| `exponential(1.0)`, data $x^{-0.3}$ | 2.62 s | 2.54 s | 0.48 s | 0.49 s |

The data $x^{-0.3}$ has denominator 10 and keeps its logs. In `routes.head`, three factors at $-1/2$ take 0.79 ms against 1.32 ms on master. Under cProfile the plan of `abel()` with a family takes 16.5 s: the solves 6.0 s (mpmath's LU and `scaled_rows`), `kinds.correction` 4.3 s, and the C integrals of `head` and `plana` 2.1 and 1.9 s. The leads after M7e7 are the solves and the loop of `kinds.correction`.

### 8.32 The solves at M7e8 (2026-11-09)

After M7e7 the cold plan of `abel()` with an extra family at $n = 200$ spends 2.3 s of 7.9 s in the solves of `weights.solve`, timed by wall clock: 1.96 s in 199 calls of `mixed`, whose 84 new systems take `scaled_rows` (0.72 s, most of the 28 446 calls of `routes.value`) and mpmath's `LU_decomp` (0.87 s), and 0.34 s in 398 calls of `solve`. The plan of `logarithmic()` with data $x^{1/2}$ spends about 0.6 s of 5.4 s in 876 calls of `lu_solve`.

M7e8:

- `moments.system(rows, nodes, prec, check, moved)` builds and factors in C the system of the rows on the nodes. A row is (part, m), with part a tuple (at, alpha, logs, unit, lift, odd) of `moments.head` or None. Its entry at a node $x$, a Fraction, is $x^m$ times `routes.value` of the part at $x$, from the exact gap $x - \text{at}$ at `prec + 20` bits, rounded once to nearest at `prec` bits. Rows of None take $x^m$ correctly rounded. A node on a point with no finite value raises `ValueError` ("where the weight is infinite"), as `routes.value` does.
- With `check` above 0 (`solve.CHECK`, 133 bits, for mixed weights), each row is divided by its largest absolute entry, as `solve.scaled_rows`. A square system with such rows is singular where the absolute determinant from an LU of its entries at `prec` bits differs from that of its entries and LU at `prec + check` bits by more than `moved` (`solve.MOVED`) times the latter, as `solve.solver` (spec 9.4). With `check` 0 the rows stay unscaled and there is no test, as `solve.solve`.
- The arithmetic follows mpmath, in FLINT's arf numbers rounded to nearest with ties to even, as mpmath rounds. A square system takes `LU_decomp` at `prec + 10` bits, with its pivots (the largest entry over the sum of the absolute remaining entries of its row) and its tolerance (the 1-norm times eps). Other systems take that LU of the Gram matrix $A A^T$, formed at `prec` bits. Sums of products are exact and rounded once, as mpmath's `fsum` and `fdot`; mpmath drops a term more than `2 prec` bits below the sum, so the two can differ by an ulp.
- It returns None for a singular system, a failed LU or a row of zeros.
- `System.solve(z)` takes one (mantissa, exponent) pair per row and returns the weights as pairs, as `Solver` and `lu_solve` give them. $b_i = -z_i / s_i$ at `prec + 10` bits, with $s_i$ the scale of row $i$ ($b_i = -z_i$ for unscaled rows). A square system gives $y = U^{-1} L^{-1} P b$ at `prec + 10` bits. Other systems give $A^T y$ at `prec` bits. `System.scales` gives the $s_i$ as pairs.
- `moments.system` raises `ValueError` for `prec` outside 2 to `MAX_PREC`, more rows than nodes, rows or nodes past `MAX_SYSTEM` $= 2048$, and m outside 0 to `MAX_SYSTEM`. `System.solve` raises `ValueError` for a count of pairs other than the rows.
- `solve.solve` and `solve.solver` take these systems unless `routes.COMPILED` is off or a limit is passed. mpmath stays as the reference, which `routes.reference()` selects and from which the shipped tables come. Both paths keep at most `MAX_SOLVERS` factored systems each, and `solve` keeps its systems too. On the C path a moment that is not finite raises `ArithmeticError`. On both paths a row of zeros gives None, where mpmath raised `ZeroDivisionError` from `scaled_rows`.
- Tests: the weights of plain systems (square and minimum norm) and of mixed rows, with logs and units, odd and lifted factors and a positive exponent on a node, within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$. Also: the singular cases of `test_mixed.py` on both paths, the `ValueError` of a singular node, a row of zeros, the rejections, the same bits from threads, and a mixed system built and solved at least 10 times faster in C.

Cold plans at $n = 200$, empty cache, master (`0259255`) against M7e8 on a quiet machine (a second run within 0.03 s):

| plan | master | M7e8 |
|---|---|---|
| `riesz(0.3)`, shift 0.3 | 0.74 s | 0.62 s |
| `logarithmic()`, shift 0.3 | 0.89 s | 0.57 s |
| `exponential(1.0)`, data $x^{1/2}$ | 2.32 s | 1.97 s |
| `abel()`, an extra family | 7.96 s | 5.68 s |
| `logarithmic()`, data $x^{1/2}$ | 5.43 s | 4.76 s |
| `exponential(1.0)`, data $x^{-0.3}$ | 2.56 s | 2.22 s |

By wall clock the solves of `abel()` with a family take 0.11 s on M7e8 (2.3 s on master), 0.07 s of it in 239 calls of `moments.system`; those of `logarithmic()` with data $x^{1/2}$ take 0.01 s.

### 8.33 The sums of Abel-Plana at M7e9 (2026-11-09)

`moments.abel_plana` takes the largest share of the cold plans of Section 8.32, from 0.41 of 0.62 s for `riesz(0.3)` to 2.04 of 4.77 s for `logarithmic()` with data $x^{1/2}$. Its tanh-sinh node sets are kept per precision, and later problems add `extra_digits`, so a plan on data builds up to 24 of them, 0.34 to 0.37 s. A node of the tails takes 7.4 µs at 156 bits.

M7e9:

- The tanh-sinh node sets of `abel_plana` and `head` are built at the precision rounded up to a multiple of `ROOT_BITS` $= 64$, as the Gauss-Legendre sets already are. The degrees, the stop rule and the sums at `prec + 20` bits stay.
- The tail takes the log of $x$ only where $\alpha \ne 0$ or the own factor has a log. One real factor, the weight of the node over $\operatorname{expm1}(-2 \pi t)$ with the sign, scales the complex value. With $u = \text{origin} + s a$, the moments $y_l = \operatorname{Im}(L (u + i s t)^l)$ of the value $L$ follow $y_{l+1} = 2 u\, y_l - (u^2 + t^2)\, y_{l-1}$ from $y_0 = \operatorname{Im} L$ and $y_1 = s t \operatorname{Re} L + u \operatorname{Im} L$: two real products per moment in place of a complex one.
- The quadratures keep the mass of their error estimate as upper bounds (`mag_t`), not as balls.
- Tests: the bound of Section 8.25 on the rows of `PLANA`, the small first nodes and the threads, as at M7e5; calls of `abel_plana` and of `head` at eight precisions from 193 to 256 bits leave one tanh-sinh node set.

Cold plans at $n = 200$, empty cache, master (`90a5953`) against M7e9 on a quiet machine:

| plan | master | M7e9 |
|---|---|---|
| `riesz(0.3)`, shift 0.3 | 0.63 s | 0.51 s |
| `logarithmic()`, shift 0.3 | 0.57 s | 0.45 s |
| `exponential(1.0)`, data $x^{1/2}$ | 1.97 s | 1.54 s |
| `abel()`, an extra family | 5.66 s | 4.65 s |
| `logarithmic()`, data $x^{1/2}$ | 4.75 s | 3.78 s |
| `exponential(1.0)`, data $x^{-0.3}$ | 2.22 s | 1.80 s |

At $n = 10^5$ on a Uniform grid, a first plan of `riesz(0.3)` takes 19.7 s and a later one 0.43 s. The store lacks its records, so the core hands the whole plan to the Python planner, whose walk over the outputs takes 46 of its 47 s under cProfile.

### 8.34 First plans in the core at M7e10 (2026-11-09)

A plan of the slice whose records the store lacks goes whole to the Python planner, whose walk takes about 0.2 ms per output. At $n = 10^5$ on a Uniform grid, a first plan of `riesz(0.3)` takes 19.7 s and a later one 0.43 s; the walk takes 46 of 47 s under cProfile, the records it solves 0.7 s. For a kernel alone, few outputs need a new record; with a data form or extra families, each output has a problem of its own, and every output needs one.

M7e10 (step 4 of Section 6.5):

- `CoreSites.prime(outputs, void)` walks the given outputs one at a time with a `Primer`, a `Sites` of the same arguments whose `analyse` walks none, its void nodes those of the core so far. After each output it solves the weights of the groups that output added with `Sites.weights`. Each record the walk and the weights read goes into the store.
- At a spacing record or a stencil check that the store lacks, `sites.fetch` primes the output in planning and reads again.
- After the analysis, `assemble.wanting` lists the first output of each group with a record that the store lacks, and `CoreSites.analyse` primes them before `assemble`. A group's records follow from its first site (`list_records`).
- A record that the store still lacks after the walk (a store at its limit, or a key that the core writes otherwise) hands the plan to the Python planner with the reason "a record the store lacks", as before. The walk only fills the store: the sites and $C$ stay the core's (Section 6.8). Once the store refused a record (`Store.full`), the core raises Fallback before a walk, and at an error of the walk it raises Fallback too: the Python planner then takes the plan and raises its own first error (Section 6.9).

Gate: a first plan of `riesz(0.3)` at $n = 10^5$ on a Uniform grid stays in the core and takes less than 3 times a later plan.

Plans of `riesz(0.3)` on a Uniform grid with no output shift, from an empty cache folder, master (`8a57b6a`) against M7e10, two interleaved rounds on a quiet machine (the second round within 0.03 s, 0.3 s at $10^5$ on master):

| $n$ | first plan, master | first plan, M7e10 | later plan |
|---|---|---|---|
| 2000 | 0.98 s | 0.46 s | 0.01 s |
| 20000 | 4.30 s | 0.55 s | 0.10 s |
| $10^5$ | 19.6 s | 0.90 s | 0.44 s |

The gate holds: 0.90 s against 0.44 s at $10^5$. A first plan walks 66 outputs, at 2000 nodes as at $10^5$. Plans with a data form or extra families walk every output and take as long as on master: 87.7 s against 86.6 s for the Abel transform on data with $|x - 0.5 - h/4|^{-1/2}$ at $n = 2000$.

### 8.35 Families of one site at M7e11 (2026-11-13)

A family with rows takes 35 rows of moments and solves (34 where a far log makes row 0 zero), whatever its number of sites. At a data point off the lattice of the outputs, as for the Abel transform on data with $|x - 0.5 - h/4|^{-1/2}$, the ratio of the far points' distances changes from output to output, so each output there has a family of its own and solves 34 or 35 problems for one site. A cold first plan of that transform takes 20.9 s at $n = 500$, about 70 % of it in these rows, and `row_weights` takes `scale` of a row problem again for each of its moments.

M7e11:

- `row_weights` takes `scale` once per row problem.
- After the walk, a group of a family with one site whose rows records do not all ship takes the weights of its own problem, solved from its moments as a problem without rows, with the logs in unit 1: one solve per tuple of log powers. Its record is `encode(("direct", RULE, FORMAT, canon, stencil, k))` (`tables.direct_key`), and its class is "per site". A family whose rows ship keeps them, so the shipped table serves the built-ins as before, and `solved.records` still lists the rows of a family of one site.
- `Sites.lone` makes the choice in the Python planner and `lone` after `run` in the core. The pure planner reads what ships from a store of the shipped table alone (`stored.ships`).
- The `Primer` walks without solving. After the analysis `CoreSites.prime` solves the weights of the groups walked during the analysis, then walks each output that `assemble.wanting` lists and solves the groups that walk added, so a full store stops it at the next output. Each group is solved once, directly for the records that `Analysis.direct()` lists.

Gate: a cold first plan of the Abel transform on data with $|x - 0.5 - h/4|^{-1/2}$ on a Uniform grid takes at most a third of master's at $n = 500$ and $2000$.

Cold first plans from an empty cache folder on a Uniform grid, master (`16fd8b6`) against M7e11, two interleaved rounds on a busy machine (load about 25), all in the core:

| case | $n$ | master | M7e11 |
|---|---|---|---|
| Abel, data $\lvert x - 0.5 - h/4\rvert^{-1/2}$ | 500 | 27.0 s, 33.1 s | 6.4 s, 6.0 s |
| Abel, data $\lvert x - 0.5 - h/4\rvert^{-1/2}$ | 2000 | 122.0 s, 116.9 s | 18.5 s, 23.6 s |
| `logarithmic()`, data $x^{1/2}$ at 0 | 500 | 9.3 s, 10.9 s | 9.3 s, 9.3 s |
| `riesz(0.3)`, data $x^{1/2}$ at 0 | 500 | 4.6 s, 4.5 s | 4.6 s, 4.5 s |

The gate holds: 4.2 to 5.5 times less at 500, 5.0 to 6.6 times less at 2000. Data at 0 is on the lattice and has no family of one site.

### 8.36 The sums of later problems at M7e12 (2026-11-13)

A later problem (spec 9.1) runs at `extra_digits` of its largest gap, about 359 bits at a gap of 250 steps, and takes three sums in mpmath. Measured at 359 bits on `7b22674`:

- `routes.shifted` moves 20 moments to an origin: 210 terms, each with its own power of the origin, 0.77 ms per call. `side` calls it for each side of a site, and `kinds.integral` for each end of a segment.
- The plain path of `kinds.integral` takes 20 values of `CTX.beta`, 0.38 ms, then the same sum as `shifted`.
- `kinds.correction` takes the weights of an earlier site times `routes.value` of the other factors at its stencil nodes, 0.38 ms for 6 nodes.

`routes.expansion` also takes `CTX.binomial` afresh for each far factor of `tables.taylor` and of the series, 0.23 ms for 8 terms. On the logarithmic kernel with data $x^{1/2}$ at 0, at $n = 500$, these sums take about 4.5 of 9.3 s of a cold first plan, and about 4.9 of 19 s on the Abel transform with data $|x - 0.5 - h/4|^{-1/2}$ at $n = 2000$.

M7e12:

- `moments.shifted(values, origin, prec)` takes the 20 (mantissa, exponent) pairs and the origin as a Fraction, sums at prec + 20 bits with the powers of the origin taken once, and rounds each moment to nearest at prec.
- `moments.beta(a0, a1, length, prec)` gives $t_i = L^{a_0 + a_1 + 1 + i} B(a_0 + 1 + i, a_1 + 1)$, $i < 20$: $B_0$ from Arb's gamma and reciprocal gamma, then $B_i = B_{i-1} (a_0 + i) / (a_0 + a_1 + 1 + i)$. The plain path of `kinds.integral` is then `shifted` of $\pm t_i$ about $b_0$.
- `moments.weighted_sums(rest, xs, weights, prec)` gives $\sum_k w_k W(x_k) x_k^m$ for the factors of `node_sums` at exact nodes $x_k$, with the same error where a node lies on a singular point. `kinds.correction` takes it.
- `routes.expansion` keeps the values of `CTX.binomial` per exponent and precision.

The three sums run in C where `COMPILED` is on and within the limits of `moments`, else, or where C gives `ArithmeticError`, in mpmath as before, so pure mode and the shipped archive do not change.

Gate: a cold first plan of the logarithmic kernel with data $x^{1/2}$ at 0 at $n = 500$ takes at most 0.65 of master's, and of the Abel transform with data $|x - 0.5 - h/4|^{-1/2}$ at $n = 2000$ at most 0.85.

Cold first plans from an empty cache folder on a Uniform grid, master (`7b22674`) against M7e12, two interleaved rounds on a quiet machine (load 1.5 to 4.3), all in the core:

| case | $n$ | master | M7e12 | ratio |
|---|---|---|---|---|
| `logarithmic()`, data $x^{1/2}$ at 0 | 500 | 7.16 s, 7.14 s | 5.48 s, 5.49 s | 0.77 |
| `riesz(0.3)`, data $x^{1/2}$ at 0 | 500 | 3.53 s, 3.53 s | 2.20 s, 2.19 s | 0.62 |
| `exponential(1.0)`, data $x^{1/2}$ at 0 | 500 | 2.80 s, 2.79 s | 2.10 s, 2.09 s | 0.75 |
| Abel, data $\lvert x - 0.5 - h/4\rvert^{-1/2}$ | 500 | 4.57 s, 4.57 s | 4.22 s, 4.22 s | 0.92 |
| Abel, data $\lvert x - 0.5 - h/4\rvert^{-1/2}$ | 2000 | 14.15 s, 14.15 s | 12.73 s, 12.76 s | 0.90 |

The gate misses at 0.77 and 0.90. The matrices of the four plans at $n = 500$ equal master's bit for bit.

### 8.37 Head integrals by series at M7e13 (2026-11-13)

`kinds.integral` takes `routes.head` from each end of a segment to its middle where the ends hold logs or a principal value or other factors lie off the segment, by tanh-sinh in C (Section 8.26): about 650 nodes, 2.0 ms at 359 bits. On `f8f9ef9` these heads take 2.0 of 5.5 s of a cold first plan of `logarithmic()` with data $x^{1/2}$ at 0 at $n = 500$, and 1.0 of 4.2 s of the Abel transform with data $|x - 0.5 - h/4|^{-1/2}$ at $n = 500$. In all heads of the first and 374 of the 498 of the second, the nearest singular point of the other factors is the other end, at twice the length $h$ of the head. There tanh-sinh misses by up to 37 units in the last place.

M7e13:

- `moments.head_series(own, rest, end, sgn, prec)` gives the integral of `head` from the Taylor series of the other factors at 0, as (mantissa, exponent) pairs rounded to nearest at prec, or None where the series does not serve.
- A factor $|x - c|^{\alpha} (\log(|x - c| / u))^l$, odd or not, is $|c|^{\alpha} (\pm 1) (1 - a t)^{\alpha} (\log(|c| / u) + \log(1 - a t))^l$ on $[0, h]$, with $t = x/h$ and $a = h/c$. A factor with an integer $\alpha \ge 0$ and no logs is a polynomial. Each power's coefficients follow $b_n = -b_{n-1} (\alpha - n + 1) a / n$, and the polynomials, the powers with an integer $\alpha \ge 0$ and the logs multiply by Arb's series products (`_arb_poly_mullow`).
- $K \ge 2$ other powers take the recurrence of order $K$ of $D P' = E P$, $D = \prod_j (1 - a_j t)$, $E = D \sum_j -\alpha_j a_j / (1 - a_j t)$: $m P_m = \sum_{i \le K} (e_{i-1} - (m - i) d_i) P_{m-i}$, in midpoint arithmetic. Arb's radii grow through it like the recurrence in absolute values, $2^n$ past the values for points at $2h$ and $3h$, but its midpoints keep their digits: the other solutions of the recurrence are $P \int Q / (D P)$ with a polynomial $Q$, no more singular than $P$ at any $1/a_j$ where no $\alpha_j$ is an integer $\ge 0$. It runs at $w = p + 16$ bits and at $w/2$, at least 64, and each coefficient takes the radius $2^{8 - w/2} (|P_m - P_m^{(w/2)}| + 2^{-w/2} |P_m|)$. An Abel head, with three powers near $2h$, takes 0.8 ms with it and 1.9 ms with two products.
- Each term integrates in closed form: $I_n = \int_0^1 t^{\alpha + n} (\lambda + \log t)^l\,dt = \sum_{i \le l} \binom{l}{i} \lambda^{l - i} (-1)^i i! / \beta^{i + 1}$ with $\beta = \alpha + n + 1$ and $\lambda = \log(h/u)$ for the own factor; at $\alpha = -1$, $I_0 = \lambda^{l + 1} / (l + 1)$, the finite part of `head`. Then $T_m = \text{scale} \cdot h^{\alpha + 1 + m} \sum_{k < N} g_k I_{k + m}$ by `arb_dot`, with $g_k$ the coefficients in $t$.
- With $R$ the distance of the nearest point of a factor that is not a polynomial, $N_0 = (\text{prec} + 32) / \log_2(R/h)$ and $g = \sum_j (\max(0, -\alpha_j - 1) + l_j)$ over these factors, it takes $N = \lceil (\text{prec} + 32 + g \log_2 N_0) / \log_2(R/h) \rceil + 16$ terms, at prec $+ 20 + \lceil \log_2 (N + 19) \rceil$ bits, plus the degrees of the polynomials.
- It returns None where a factor has a lift, where a polynomial's point lies within $h$ of 0 or $R \le h$, where $N$ passes `MAX_HEAD_TERMS` = 1024, where the products of full-length series, less the first, which is a copy, times $N^2$ pass `MAX_HEAD_WORK` $(\text{prec} + 32)^2$ with `MAX_HEAD_WORK` = 4, where one of the last four terms of a moment passes $2^{-\text{prec} - 20}$ of its value, or where the radius of a moment passes $2^{-\text{prec} - 4}$ of its value.
- `routes.head` takes it in C before tanh-sinh where no factor has a lift. Pure mode, `routes.reference()` and the shipped archive keep the mpmath code.

Gate: a cold first plan of the logarithmic kernel with data $x^{1/2}$ at 0 at $n = 500$ takes at most 0.75 of master's, and of the Abel transform with data $|x - 0.5 - h/4|^{-1/2}$ at $n = 2000$ at most 0.9.

Cold first plans from an empty cache folder on a Uniform grid, master (`f8f9ef9`) against M7e13, two interleaved rounds on a quiet machine (load 1.2 to 2.2), all in the core:

| case | $n$ | master | M7e13 | ratio |
|---|---|---|---|---|
| `logarithmic()`, data $x^{1/2}$ at 0 | 500 | 5.46 s, 5.46 s | 3.98 s, 3.97 s | 0.73 |
| `riesz(0.3)`, data $x^{1/2}$ at 0 | 500 | 2.19 s, 2.18 s | 2.20 s, 2.21 s | 1.01 |
| `exponential(1.0)`, data $x^{1/2}$ at 0 | 500 | 2.10 s, 2.10 s | 2.09 s, 2.10 s | 1.00 |
| Abel, data $\lvert x - 0.5 - h/4\rvert^{-1/2}$ | 500 | 4.20 s, 4.21 s | 3.76 s, 3.76 s | 0.89 |
| Abel, data $\lvert x - 0.5 - h/4\rvert^{-1/2}$ | 2000 | 12.64 s, 12.72 s | 10.80 s, 10.82 s | 0.85 |

The gate holds at 0.73 and 0.85. With the products alone the Abel transform at $n = 2000$ took 12.66 s; the recurrence for $K \ge 2$ powers brought it to 10.81 s. The series takes all 998 heads of the first plan, and 415 of the 498 heads of the Abel transform at $n = 500$ and 1665 of 1998 at 2000; in the others a point of the other factors lies nearer to 0 than the length of the head. The `riesz(0.3)` and `exponential(1.0)` plans hold no heads. The matrices of the four plans at $n = 500$ equal master's bit for bit.

### 8.38 Far factors off the axis at M9d1 (2026-11-17)

A real point that a map sends off the axis, such as $r = -y$ of `abel()` on DoubleExp and Atomic grids, is a far factor with a lift $\lambda > 0$ at the sites near it. `routes.side` summed the sides with such factors by `euler_maclaurin` in mpmath. On master (`731e80c`), 15 of these calls take 3.19 of 3.24 s of a cold first plan of `abel()` on DoubleExp at $n = 91$ under cProfile, their Taylor products 1.8 s. M9d2 holds more of these points, at more sites (Section 8 of the chains spec).

M9d1:

- `moments.series` takes far factors $(d, e, \text{logs}, \text{unit}, \lambda)$. Off the axis the Taylor coefficients of $|1 + x/(d + i\lambda)|^e$ are $C_r^{(-e/2)}(\cos\varphi) / \rho^r$, Gegenbauer polynomials by their three-term recurrence, with $\rho = |d + i\lambda|$ and $\varphi = \arg(d + i\lambda)$; those of the log are $\log(\rho / u)$ and $(-1)^{r+1} \cos(r\varphi) / (r \rho^r)$. The log series starts at $x^1$ where $\rho$ equals the unit exactly. It raises `ValueError` for a lift below 0, and for $d \le 0$ only on the axis.
- `routes.serves(d, f)`: the series serves a far factor on the axis at $d \ge 30$ (`SERIES_GAP`), and off it only behind the site ($d > 0$) at $\rho \ge 30$. There it agrees with Euler-Maclaurin to 1e-40; at $\rho = 12$ it gives None. A point off the axis ahead of the site or level with it is not seen at any lift: the series misses a term of about $e^{-2\pi\lambda} \lambda^m$ that no cut sum shows. At $\lambda = 30$ a pole 400 steps ahead errs by 1e-34 at 40 digits, and one level with the site by 6e-57 at 100 digits, where the series gives 0 for the even moments. `side` takes the series where every far factor serves, and fills its Nones from Euler-Maclaurin where a far factor is lifted, else from Abel-Plana as before.
- `moments.em_tail(parts, terms, sgn, prec)` gives the tail of `euler_maclaurin` about its first point $x_0$ past the nodes: $\operatorname{sgn} S\,((c_0 / 2 \text{ if } i = 0) - \sum_k B_{2k} / (2k)\, c_{2k-1-i})$, $i < 20$, as (mantissa, exponent) pairs rounded to `prec`. Here $c$ is the Taylor series at $x_0$ of the local factors $(x_0 - \text{at}, e, \text{logs}, \text{unit}, \lambda)$ over $S = \prod |x_0 - \text{at} + i\lambda|^e$, to $2 \cdot \text{terms}$ coefficients, multiplied by Arb's series products (`_arb_poly_mullow`). Each sum stops as the Python loop does, after two terms below $2^{1 - \text{prec}} |c_0|$. It releases the GIL; FLINT's cache of Bernoulli numbers is thread-local. It raises `ValueError` for `prec` outside 2 to `MAX_PREC`, terms outside 1 to `MAX_EM_TERMS = 4096` (616 digits take about 720), `sgn` other than $\pm 1$, more than `MAX_PARTS` factors, a power of a log outside 0 to `MAX_LOGS`, a lift below 0, a unit $\le 0$ or $x_0 - \text{at} \le 0$ on the axis, and `ArithmeticError` where a value is not finite.
- `euler_maclaurin` takes the tail from C, moves it to 0 by `moments.shifted`, adds the sums over the nodes from `node_sums` and subtracts `head`, within these limits. Past them, where a value is not finite, in pure mode and under `routes.reference()` it keeps the mpmath code. On four cases at the 292 bits it works at, the C route errs by 0.05 to 1.6 times mpmath's error, about 1e-60; both lose about 27 digits to the subtraction of the head. One call takes 6 to 10 ms against 40 to 520 ms in mpmath.

Gate: a cold first plan of `abel()` on DoubleExp at $n = 91$ takes at most 0.3 of master's, and no case of the table is slower than master by more than 5 %.

Cold first plans of `oc.Conv(oc.kernels.abel(), grid)` from an empty cache folder, `grid_of` of `benchmarks/tables.py`, master (`731e80c`) against M9d1, best of two interleaved rounds on a quiet machine (load 1.7 to 2.5); the last column is the branch with the rule of M9d2's prototype, which holds the far preimage of $-y$ at range ends and one-sided sites:

| grid | $n$ | master | M9d1 | ratio | M9d2 prototype | error |
|---|---|---|---|---|---|---|
| DoubleExp | 91 | 1119 ms | 118 ms | 0.11 | | 2.4e-7 |
| DoubleExp | 256 | 5.1 ms | 5.1 ms | 1.00 | 698 ms | 3.0e-10 |
| Atomic | 91 | 234 ms | 234 ms | 1.00 | | 1.7e-7 |
| Atomic | 256 | 254 ms | 254 ms | 1.00 | 541 ms | 2.2e-10 |
| Log | 256 | 4.4 ms | 4.5 ms | 1.02 | | 5.8e-8 |

The gate holds at 0.11. The results of `execute` at DoubleExp 64 and 91 and Atomic 91 equal master's bit for bit. The cold cost of Atomic plans lies in Abel-Plana and the series on the axis, which M9d1 leaves. Under the prototype rule, 81 Euler-Maclaurin calls take 0.44 of 1.05 s of the DoubleExp 256 plan under cProfile, 0.31 s of it in `head` over lifted factors, by tanh-sinh in C: `moments.head_series` does not take lifted factors.

### 8.39 The far preimage of $-y$ at M9d2 (2026-11-18)

Until M9d2, range ends and one-sided sites left a real point that a map sends off the axis in $u$ (core spec Section 4.2); since M8e the other sites within reach hold it. On DoubleExp grids the preimage of $-y$ lies 4.7 to 12 steps off the axis near the first node, and the first outputs of `stieltjes()` stalled near $5 \times 10^{-8}$ (chains spec, M8e and M9b).

M9d2:

- `Sites.pairable(power)`: not a log, not odd, and not a power that an extra family mixes. `positions` puts a far point with a position into `distant`, which range ends hold within end reach, where the point is complex or its power is pairable. The core sets `pdist` where `pfar` and the lift are nonzero and the point is complex or `plan_t.pairable` (one flag per located power) is set. Logs, odd signs and families stay in $u$: $\log\lvert\varphi - \sigma\rvert = 2\log\lvert t - \tau\rvert$ plus a smooth part that $W$ cannot hold, a lifted factor has no odd form, and an absorber mixes its family with the factor as it stands. `located` raises its `NotImplementedError` for near points with the same test.
- `moments.taylor(parts, count, prec)`: the first `count` Taylor coefficients of the product of the far factors $(d, e, \text{logs}, \text{unit}, \lambda)$ and the product of their sizes, by Arb's series products, as (mantissa, exponent) pairs. `routes.taylor` takes it for `tables.fold` within `MAX_TAYLOR_TERMS`, `MAX_PARTS` and `MAX_PREC`, and mpmath past them, in pure mode and where a value is not finite. Under the prototype rule, `fold` took 13.3 of 15.6 s of a cold plan of `abel()` on Log 2000 at order 2 under cProfile, its Taylor products in mpmath 12.2 s.

Accuracy, against master (`b91450c`), with the data $e^{-r^2}$:

| case | master | M9d2 |
|---|---|---|
| `stieltjes()` on DoubleExp($r_0 = 1/2$, $h = 1/64$, $n = 360$), first 12 and 12 spread outputs, relative | 7.3e-8 | 4.2e-10 |
| `stieltjes()` on Log($r_0 = 10^{-4}$, $h = 1/16$, $n = 208$), the same outputs | 2.2e-12 | 6.6e-15 |
| `abel()` on Log($r_0 = 0.01$, 8 in $t$), $k = 2$, $h = 1/32$: first eighth / the rest | 7.0e-7 / 1.8e-5 | 7.3e-7 / 1.8e-5 |
| the same, $k = 2$, $h = 1/64$ | 1.2e-7 / 3.2e-6 | 1.3e-7 / 3.1e-6 |
| the same, $k = 6$, $h = 1/16$ | 1.1e-11 / 5.9e-8 | 2.2e-11 / 5.8e-8 |
| the same, $k = 6$, $h = 1/32$ | 1.1e-13 / 6.7e-10 | 2.2e-13 / 6.5e-10 |

Two findings bound what holding one pair can give:

- **One pair of a chain.** On Log grids the preimages of $-y$ form a chain $t_y + \mathrm{i}\pi(2m + 1)$. The derivatives of the whole factor $\lvert\varphi(t) + y\rvert^{\alpha} = y^{\alpha}\lvert e^{t - s} + 1\rvert^{\alpha}$ stay small away from $t = s$, where the chain's terms cancel. Holding the nearest pair moves $(x^2 + \pi^2)^{-\alpha}$, $x = t - s$, into $u$. Where the data vary as fast as the factor, the error of a site then changes by a constant factor of 0.4 to 1.5, either way and the same at every $h$: `abel()` loses a factor 2 on its first outputs at $k = 6$, `kramers_kronig()` 1.2 to 1.5 at the start and middle at $k = 6$ and 1.4 at the end at $k = 2$, and gains 2 to 2.5 at the end at $k = 6$. Where the factor is the kernel and the data are smooth, as for `stieltjes()`, the gain is 170 to 330 times. Holding the whole factor by its Taylor series in $t$ holds every preimage at once and leaves $u$ the data: on Log grids the factor is a function of $t - s$, so its weights do not depend on the output. That is M9d3.
- **End reach next to the point $y$.** A far sent pair at a range end next to the site $y$ costs about $100\,\rho^{-6}$ of the result, against the model's $10\,\rho^{-7}$ (Section 9.1 of the core spec), so the error jumps where $\pi/h$ crosses the end reach: an observed order of 4.99 for `kramers_kronig()` on Log at $k = 6$ between $h = 1/32$ and $1/64$, of which only the first holds the pair. The test now takes $h = 1/26$ and $1/52$, both within reach (order 5.75, master 5.9). M9d2 keeps the model.

Gate: the cases the rule changes take at most 0.4 of the prototype's time; Log 2000 and 10000 at order 6 and Atomic 2000 stay within 5 % of master; `lorentzian()` on Log 2000 at order 2 is faster than master.

Cold first plans from an empty cache folder, `grid_of` of `benchmarks/tables.py`, master (`b91450c`) against the prototype rule and M9d2, best of two interleaved rounds on a quiet machine (load 1.6); the errors are those of `abel()` with $e^{-r^2}$, the largest and, in parentheses, that of the first and last 12 outputs:

| case | master | prototype | M9d2 | of prototype | of master | error, master | error, M9d2 |
|---|---|---|---|---|---|---|---|
| `abel()`, Log 256, $k = 2$ | 37 ms | 741 ms | 263 ms | 0.36 | 7.1 | 1.0e-4 (1.2e-8) | 1.0e-4 (1.2e-8) |
| `abel()`, Log 2000, $k = 2$ | 47 ms | 5.41 s | 1.63 s | 0.30 | 35 | 5.9e-7 (9.4e-13) | 5.8e-7 (9.8e-13) |
| `abel()`, Log 2000, $k = 6$ | 16 ms | 17 ms | 17 ms | 1.00 | 1.02 | 9.3e-14 | 9.3e-14 |
| `abel()`, Log 10000, $k = 6$ | 53 ms | 56 ms | 55 ms | 0.98 | 1.04 | 2.9e-15 | 2.9e-15 |
| `abel()`, DoubleExp 256, $k = 6$ | 5.1 ms | 696 ms | 694 ms | 1.00 | 137 | 3.0e-10 (2.4e-14) | 2.9e-10 (6.4e-14) |
| `abel()`, DoubleExp 2000, $k = 6$ | 28 ms | 614 ms | 614 ms | 1.00 | 22 | 3.1e-15 | 3.1e-15 |
| `abel()`, Atomic 2000, $k = 6$ | 561 ms | 559 ms | 559 ms | 1.00 | 1.00 | 5.3e-15 | 5.3e-15 |
| `lorentzian(1e-3)`, Log 2000, $k = 2$ | 13.98 s | 13.98 s | 10.49 s | 0.75 | 0.75 | | |

The gate holds on Log at $k = 2$ (0.30 and 0.36), for the cases the rule leaves (1.00 to 1.04 of master) and for the Lorentzian (0.75), whose folds now take their Taylor products from C. It misses on DoubleExp, at 1.00 of the prototype: there the cost is not the fold but one Euler-Maclaurin problem per output at the site $y$, which holds the lifted pair, 255 problems at $n = 256$. `lifted_sums` takes 0.45 of 1.07 s of that plan under cProfile, mostly the head over lifted factors by tanh-sinh, since `moments.head_series` does not take lifted factors (Section 8.38). A later plan from the cache folder takes 6.4 ms on DoubleExp 256 (master 5.0) and 25 ms on Log 2000 at $k = 2$ (master 14). On DoubleExp 2000 and on Log at $k = 2$ the rule changes the errors of `abel()` by under 5 %, and on DoubleExp 256 the ends lose a factor 2.7 at the level of $10^{-14}$.

### 8.40 Whole-factor shapes at M9d3 (2026-11-20)

Until M9d3, $W$ held a real point $\sigma$ that a map sends off the axis as the pair $\lvert t - \tau\rvert^{2\alpha}$ of its nearest preimage $\tau$ (Section 8.39), and the other preimages stayed in $u$: on DoubleExp grids the other branches of the Lambert W near the first node, 6.8 to 12 steps off the axis at $h = 1/16$, and on Log grids the chain $\tau + 2\pi\mathrm{i}m$. Near the DoubleExp start a second preimage within reach warned (chains spec, M8e).

M9d3:

- `Factor.shape`: `("exp", h)` on Log and Atomic grids, with $g = h\,d$, and `("de", h, t_at, c)` on DoubleExp grids, with $g = t - e^{-t} - c$ at $t = t_{at} + h\,d$ and $c = \log(\lvert\sigma\rvert / r_0)$, where $d$ is the distance in steps from the factor's point; all entries are exact Fractions. The held weight is $(1 + e^{-g})^{\alpha/2}$, with `Factor.alpha` twice the power, as for every sent factor. A shape needs a lifted factor with $-2 \le \alpha < 0$ and no logs. It enters the hash, equality and `canon`, so no problem cached before M9d3 serves a shaped one, and `reflected()` flips the sign of $h$. `trapezoid.shape_of` gives the shape to a sent place where `whole()` holds (powers from $-1$ to $0$, so $-2 \le \alpha < 0$, no logs, not odd, on Log, Atomic and DoubleExp grids; below $-1$, $u\,\varphi' \propto \varphi^{\alpha/2 + 1}(\log\varphi)'$ grows towards the start and order 6 loses digits there), and `trapezoid.sent_column` gives $u$ its factor, $\lvert\varphi(t) - \sigma\rvert^{\alpha/2}$ over the shape.
- Weights. `routes.shape_size` and `routes.shape_expansion` give the shape's value and its Taylor coefficients in steps. The C moments `head`, `node_sums`, `weighted_sums`, `system`, `series`, `taylor` and `em_tail` take a shape as the factor's last entry, with the flag `SHAPED`, and raise `ValueError` outside the rule. A side where the shape decays, $h < 0$ after reflection, sums its nodes directly (`routes.decaying_sums`) where the shape is "de" or $\lvert\alpha h\rvert \ge 2$ in `Factor.alpha`, since the terms of Euler-Maclaurin's Bernoulli series fall only for decay rates below $2\pi$; otherwise it takes Euler-Maclaurin. A "de" shape takes neither the large-gap series nor a folded range end: near the first node the other branches of the Lambert W lie nearer the axis than its lift, so its Taylor radius is not $\lvert d + \mathrm{i}\,\mathrm{lift}\rvert$. An "exp" shape keeps both, as its singular points $d = \mathrm{i}\,\mathrm{lift}\,(2k + 1)$ give that radius exactly.
- Core. `fshape_t` (kind, $h$, $t_{at}$, $c$) sits in `fac_t` and `place_t`. `grouped()` gives sent places their shape, `moved()` keeps it on the data part unless that part is trivial or odd, and `merge()` joins shapes as `joined_shape` does; where two differ it hands the plan to Python, whose `joined_shape` raises. `write_factor` writes the shape into the key, with `buf_dyadic` now taking negative values. `tau_lift` marks a shaped column with 3, and `assemble` raises the base of `sent_column` to $\alpha$.

Gate: cold first plans of `stieltjes()`, `kramers_kronig()` and `abel()` on DoubleExp($r_0 = 1/2$, $h = 1/16$, $n = 90$) and of `stieltjes()` on Log($r_0 = 10^{-3}$, $h = 1/16$, $n = 224$) take at most 1.5 times master's.

Cold first plans from an empty cache folder, master (`540b5c8`) against M9d3, interleaved on a quiet machine (load 1.0 to 2.9), best of 5 rounds for the first four rows and of 2 for the rest, which take `grid_of` of `benchmarks/tables.py` and order 6 unless the row says otherwise:

| case | master | M9d3 | ratio |
|---|---|---|---|
| `stieltjes()`, DoubleExp 90 | 0.399 s | 1.237 s | 3.10 |
| `kramers_kronig()`, DoubleExp 90, `output_shift=0.5` | 1.083 s | 2.274 s | 2.10 |
| `abel()`, DoubleExp 90 | 0.386 s | 0.783 s | 2.03 |
| `stieltjes()`, Log 224 | 0.253 s | 0.286 s | 1.13 |
| `abel()`, Log 256, $k = 2$ | 0.261 s | 0.319 s | 1.22 |
| `abel()`, Log 2000, $k = 2$ | 1.650 s | 1.922 s | 1.16 |
| `abel()`, DoubleExp 256 | 0.689 s | 1.997 s | 2.90 |
| `abel()`, DoubleExp 2000 | 0.611 s | 3.291 s | 5.39 |
| `abel()`, Atomic 2000 | 0.558 s | 0.559 s | 1.00 |

The gate misses on DoubleExp grids, and M9d3 merged with the miss (the builder's ruling). Later plans from the cache folder take 0.84 to 1.03 of master's time in the first four rows. For `stieltjes()` at $n = 90$, M9d3 solves 193 problems against master's 26, since range ends with a "de" shape do not fold: 178 boundary problems against 11. For `abel()` at $n = 2000$, both solve the same 476 problems under cProfile: master by the large-gap series in 0.17 s, M9d3 by Euler-Maclaurin in 3.1 s, 1.3 s of it in heads by tanh-sinh, since `moments.head_series` takes no lifted or shaped factors. The next stage gives a "de" shape the large-gap series and the fold with its true radius, the nearest root of $t - e^{-t} = c + \mathrm{i}\pi(2k + 1)$, and `head_series` lifted and shaped factors.

### 8.41 The roots of a "de" shape at M9d4 (2026-11-20)

The weight $(1 + e^{-g})^{\alpha/2}$ of a "de" shape (Section 8.40) is singular where $1 + e^{-g} = 0$, that is where $t - e^{-t} = c + \mathrm{i}\pi(2j + 1)$ for an integer $j$. With $t = c + \mathrm{i}\pi(2j + 1) + w$, these roots are $w\,e^{w} = -e^{-c}$: every branch $W_k(-e^{-c})$ of the Lambert W gives a ladder of roots at $\operatorname{Re} t = c + \operatorname{Re} W_k$, and the root of the ladder nearest the axis lies as far from it as $\operatorname{Im} W_k$ lies from the nearest odd multiple of $\pi$. In steps from a site $d$ steps from the factor's point, $x = (t - t_s)/h$ with $t_s = t_{at} + h\,d$. From $\operatorname{Re} W_k = -c - \log\lvert W_k\rvert$ and $\lvert\operatorname{Im} W_k\rvert \ge (2\lvert k\rvert - 2)\pi$, $\operatorname{Re} t \le -\log((2\lvert k\rvert - 2)\pi)$ for $\lvert k\rvert \ge 2$: every root within $R$ steps of the site, and for $h > 0$ every root ahead of it, lies on a branch with $\lvert k\rvert \le 1 + e^{R h - t_s}/(2\pi)$. For $h < 0$ the ladders run off ahead of the site without end, so such a side decays and sums its nodes directly (Section 8.40).

The series by the roots cut the cold first plan of `abel()` on DoubleExp 2000 from 3.29 to 1.34 s in a prototype on `5c3185e`; their Taylor products take 0.80 s, 2.47 ms per "de" part at 256 terms against 0.31 ms at 64. With the fold too, `stieltjes()` and `kramers_kronig()` on DoubleExp 90 take 0.88 and 1.96 s against 1.24 and 2.27 s.

M9d4:

- `routes.shape_roots(f, d, reach)`: the root nearest the axis of each ladder, as $x$ with $\operatorname{Im} x \ge 0$, from `scipy.special.lambertw` over the branches $\lvert k\rvert \le 2 + \lfloor e^{\mathrm{reach}\,h - t_s}/(2\pi)\rfloor$; `None` for $h \le 0$, for more than `MAX_BRANCHES` = 4096 branches, and for $\lvert c\rvert >$ `LOG_HUGE`, where $e^{-c}$ leaves the floats.
- The large-gap series. `routes.serves` takes a "de" shape where `shape_roots(f, d, SERIES_GAP)` gives roots, each behind the site, $\operatorname{Re} x < 0$, and each at least `SERIES_GAP` steps away. Abel-Plana needs the weight analytic for $\operatorname{Re} x \ge a$, the first node, so a root ahead of the site at any distance spoils the series.
- The fold. `tables.folds_at(product, s)` decides `tables.folds` from the factors of a grid end and its summed side. A "de" shape folds where $h > 0$ on the summed side, every root lies behind the end and at least `FOLD_GAP` steps away, and the folded series falls by `FOLD_DIGITS`, measured on its own coefficients: term $r$ is $\lvert c_r\rvert\,r!/(2\pi)^r$ for the Taylor coefficients $c_r$ of `routes.taylor` to `FOLD_TERMS` + 1 terms at 128 bits, and the largest of the last five sets the fall. `tables.fall`'s majorant takes each radius from a point and a lift, which a "de" shape lacks; the other factors keep it. The core's label of a range end, weight class 5, takes the same decision for a product with a "de" shape by a call into Python with the GIL; before M9d4 it took the lift alone and called 67 of the 94 sites of `stieltjes()` on DoubleExp 40 "folded" where Python solves them.
- `moments.series` sums a first pass of `FIRST_TERMS` = 64 Taylor terms where a part has a shape, and the full `TERMS` only where a moment's cut sum finds no sum there. The cut sum decides at term $r$ from the terms up to $r$, so a sum found within 64 terms is the one 200 give, up to the rounding of the coefficients.
- `moments.head_series` keeps refusing lifted and shaped factors. In `stieltjes()` on DoubleExp 90, 118 of the 136 heads with a shaped factor have a root within their interval, where no Taylor series at an end serves, and the other 18 take 0.04 of 1.05 s: series for them would save about 11 ms.

Gate: cold first plans of the five DoubleExp rows of Section 8.40 take at most 0.9 of M9d3's time, `abel()` on DoubleExp 2000 at most 1.0 s, and the results of `execute` in those rows differ from M9d3's by at most $10^{-13}$ of their largest.

Cold first plans from an empty cache folder, master (`5c3185e`, M9d3) against M9d4, interleaved on a quiet machine (load 1.6 to 2.8), best of 5 rounds for the first four rows and of 2 for the rest, the cases of Section 8.40:

| case | master | M9d4 | ratio | before M9d3 (Section 8.40) |
|---|---|---|---|---|
| `stieltjes()`, DoubleExp 90 | 1.234 s | 0.885 s | 0.72 | 0.399 s |
| `kramers_kronig()`, DoubleExp 90, `output_shift=0.5` | 2.269 s | 1.936 s | 0.85 | 1.083 s |
| `abel()`, DoubleExp 90 | 0.783 s | 0.586 s | 0.75 | 0.386 s |
| `stieltjes()`, Log 224 | 0.285 s | 0.289 s | 1.02 | 0.253 s |
| `abel()`, Log 256, $k = 2$ | 0.320 s | 0.321 s | 1.00 | 0.261 s |
| `abel()`, Log 2000, $k = 2$ | 1.938 s | 1.968 s | 1.02 | 1.650 s |
| `abel()`, DoubleExp 256 | 2.004 s | 1.022 s | 0.51 | 0.689 s |
| `abel()`, DoubleExp 2000 | 3.284 s | 0.709 s | 0.22 | 0.611 s |
| `abel()`, Atomic 2000 | 0.559 s | 0.562 s | 1.01 | 0.558 s |

`execute` gives M9d3's results bit for bit in all nine rows, since each route computes the moments to more digits than a float holds.

### 8.42 Axis shapes at M9e (2026-11-20)

A kernel point $y$ stays at $t_y$ on the axis, but $\varphi(t) = y$ has further roots off it: $t_y + 2\pi\mathrm{i}m$ on Log and Atomic grids, and on DoubleExp grids the ladders $c' + W_k(e^{-c'}) + 2\pi\mathrm{i}j$, $c' = t_y - e^{-t_y}$, a few steps off the axis near the first node. A plain place leaves them in $u$, where within end reach they spoil the rule; the first output of `kramers_kronig()` on DoubleExp grids kept this error at M9d3.

An axis shape holds the whole factor. With $\varphi(t) - y = c\,\mathrm{expm1}(g)$, $g$ real on the axis and $d$ the steps from the place:

- `("expm1", h)` on Log and Atomic grids, $g = h d$; `("dem1", h, t_at)` on DoubleExp grids, $g = h d - E\,\mathrm{expm1}(-h d)$, $E = e^{-t_{at}}$. `("qexpm1", h)` and `("qdem1", h, t_at)` are $W/\lvert d\rvert^{\alpha}$, for `routes.head`.
- $W = e^{g} J\,\lvert\mathrm{expm1}(g)/g'_s\rvert^{\alpha}$, $g'_s = h$ or $h(1 + E)$, $J = (1 + E e^{-h d})/(1 + E)$ on `dem1` and 1 on `expm1`: $W \propto \lvert\varphi - y\rvert^{\alpha}\varphi'(t)/\varphi'(t_{at})$, and $u$ is the data times the rest of the kernel, as on the product route.
- $W$ holds $\varphi'$ once, so an axis factor with $\alpha = 0$ is not trivial: `checked_shape` takes $-1 \le \alpha < 0$, and `problem.quotient` divides an axis factor only by itself.

The gate, `trapezoid.axis_limit`: a place takes the shape where its nearest other root lies within `end_reach` steps. On Log and Atomic grids that is $2\pi/h$, so every place or none, from $h \approx 0.037$ at order 6 and the default `eps`; such problems depend on $h$, and `shipped.shipping` skips them. On DoubleExp grids the distance grows with $t_{at}$ from 0 to $2\pi/h$ (`routes.axis_roots`, over the branches of Section 8.41), and the places below a $T$ that bisection finds once per grid take it. Only a real place of a kernel point without a data factor or an extra family there takes a shape, with $-1 \le \alpha < 0$ and no logs, odd or even: a family merges with the factor of its point, and factors of two shapes do not merge.

A growing side sums by Euler-Maclaurin, the regularized sum where $W$ grows like $e^{(1 + \alpha) g}$; a decaying side, `dem1` with $h < 0$ or `expm1` with $h \le -1$, sums its nodes directly. Axis shapes take no large-gap series, no fold and no head series. `routes.head` halves its tanh-sinh panels until each lies at least its length from every root. The C moments take the four kinds with Arb power series, and the core has the place kind `AXIS` = 4 and reads `axis_limit` from Python once per plan.

Relative errors at order 6 from `Conv`, master (`aaf86dc`) against M9e:

| case | master | M9e |
|---|---|---|
| `kramers_kronig()` on DoubleExp($r_0 = 1/2$, $h = 1/16$, $n = 90$), `output_shift=0.5`, $(1 + r^2)^{-2}$: first output / outputs 2 to 12 / middle third / last third | 1.7e-5 / 5.0e-7 / 7.1e-10 / 2.7e-8 | 1.2e-11 / 2.2e-11 / 1.4e-9 / 8.6e-8 |
| the same, $e^{-r^2}$ | 1.7e-5 / 5.0e-7 / 1.7e-11 / 2.1e-9 | 3.2e-13 / 5.8e-13 / 1.9e-11 / 2.5e-9 |
| `kramers_kronig()` on Log($r_0 = 10^{-3}$, $h = 1/4$, $n = 80$), $(1 + r^2)^{-2}$: first / 2 to 12 / middle third | 8.1e-9 / 3.0e-9 / 1.2e-12 | 1.6e-10 / 4.6e-11 / 1.4e-15 |
| `abel()` on DoubleExp($r_0 = 1/2$, $h = 1/16$, $n = 208$), $(1 + r^2)^{-2}$: first 5 / 6 to 12 / last third | 4.3e-11 / 2.2e-10 / 2.5e-8 | 8.4e-15 / 9.8e-13 / 1.1e-7 |
| the same, $e^{-r^2}$: first 5 / 6 to 12 | 3.8e-11 / 2.0e-10 | 7.3e-15 / 8.7e-13 |

Ruling (the tilt): the right parts of DoubleExp grids lose 2 to 4 times against power-law data. Keeping $u$ as on master wins there by 2 to 3 times at $h = 1/16$ and up to 7 at $h = 1/8$ in the prototype, but loses 10 to 40 times at Log starts. A data power at a point the map sends off the axis, on Log grids at axis places, errs by 4.3e-4 / 2.0e-6 / 1.7e-8 against master's 2.0e-5 / 3.8e-7 / 3.2e-9 at $h = 1, 1/2, 1/4$. A tilt $e^{\beta g}$ per site from the data's factors is a lead.

Plan times in seconds at $h = 1/16$:

| case | cold, master / M9e | later, master / M9e |
|---|---|---|
| `kramers_kronig()`, DoubleExp, $n = 90$ | 1.94 / 7.63 | 0.0059 / 0.0042 |
| `abel()`, DoubleExp, $n = 90$ / 256 / 2000 | 0.59 / 2.78, 0.83 / 5.71, 11.25 / 30.10 | 0.0031 / 0.0035, 0.0051 / 0.0057, 0.033 / 0.032 |
| `abel()`, Log, $n = 256$ / 2000 | 0.27 / 1.43, 0.29 / 1.45 | 0.0042 / 0.0043, 0.018 / 0.019 |
| `abel()`, Atomic, $n = 2000$ | 9.70 / 30.13 | 0.024 / 0.028 |
| `stieltjes()`, DoubleExp 90 and Log 224 | 0.89 / 0.89, 0.29 / 0.29 | 0.0039 / 0.0039, 0.0028 / 0.0028 |

Ruling (cold plans): cold plans with axis shapes take 2.7 to 6.9 times master's, past the gate of 1.5. Log and Atomic grids compute per-$h$ problems that master shipped, DoubleExp grids a problem per $t_{at}$, and each costs twice master's: Arb power series in `em_tail` and a tanh-sinh head in place of the head series.

## 9. Stages

- **M7b, the slice.** The core's modules and data, exact numbers, the caches and the shipped core table, the analysis of the sites, the assembly of C, the C FMM and dense backends, the built-ins' C kernels and `execute`, with the gates of Section 8. M7b can take several plans. M7b1 to M7b4 leave goal 1 open at $n = 2000$ and for first plans, and M7b closed with M7b4 (Section 8.1).
- **M7c, the rest of the real line on Uniform grids**, in ten plans: M7c1, difference kernels, with the FMM's shared operators and rates of their own (Section 8.2); M7c2, kernels of several terms and kernels with a value (4, 14 at $m \ge 2$, 18 and 19; Section 8.3); M7c3a, principal values, jumps and later problems (10, 11 and 17; Section 8.4); M7c3b, logs (9 and 20; Section 8.5); M7c4a, data factors, result forms and limit rows (Section 8.6); M7c4b, extra families, absorbers, mixed weights and void nodes (Section 8.7); M7c5a, points off the lattice and output shifts that do not snap, wherever their ratios fit int64 (Section 8.8); M7c5b, range ends that carry (Section 8.9); M7c5c, order 0 and the C value of kernel 19, the one built-in whose value dominated a plan (Sections 8.3 and 8.10); M7c5d, parity on Uniform grids (Section 8.11). M7c closes with M7c5d.
- **M7d, everything else**, in thirteen plans: M7d1, mapped grids with real points, and points that are not affine in $y$ (Section 8.12); M7d2 in two plans, M7d2a, complex points beyond the range, the kernel at complex points and the complex offsets of the Toeplitz form (Section 8.13), and M7d2b in two plans, M7d2b1, pairs within the range and the folded class (Section 8.14), and M7d2b2, complex points on mapped grids (Section 8.15); M7d3 in four plans, M7d3a, far points whose point is real (Section 8.16), M7d3b, distant points, the complex far points that range ends hold within end reach (Section 8.18), M7d3c, every "a number past int64" fallback, with the exact numbers past int64 in GMP (Section 8.17), and M7d3d, complex points within the range of a term next to extra families, whose absorbers carry the lifted pairs of the usual sites, and complex far points with no finite position (Section 8.19); M7d4, the parity fold (Section 8.20); M7d5 in four plans, M7d5a, `Sampled` and `Bound` kernels, the extra families of a kernel and the FMM's warning on its interpolation of `Sampled` kernels (Section 8.21), M7d5b, split kernels (Section 8.22), M7d5c, the near blocks of the Toeplitz form in one pass (Section 8.23), and M7d5d, the interpolation of `Sampled` kernels in C (Section 8.24); `Fitted` kernels reach the core as kernels with `Piece` coefficients (Section 7). After M7d the core plans every plan, and the Python planner runs only under `OPENCONV_PURE=1` and in the tests.
- **M7e, the cold path.** Moments and solves in C, with a C library such as FLINT/Arb if a measurement favors it over series in double-double, so that a first plan of a new kernel or order costs little. mpmath stays for the Python reference and for building the shipped tables. M7e1, the quadratures of Abel-Plana in C with Arb (Section 8.25); M7e2, the integrals of `routes.head` in C (Section 8.26); M7e3, the series of `routes.series` in C (Section 8.27); M7e4, the zeta values of `side` with no far factor in C (Section 8.28); M7e5, the tails of Abel-Plana by Gauss-Legendre (Section 8.29); M7e6, the node sums of later problems in C (Section 8.30); M7e7, the weights and powers of the integrands by products and roots (Section 8.31); M7e8, the solves in C (Section 8.32); M7e9, the node sets and the tail integrand of Abel-Plana (Section 8.33); M7e10, first plans in the core (Section 8.34); M7e11, families of one site (Section 8.35); M7e12, the sums of later problems in C (Section 8.36); M7e13, head integrals by series (Section 8.37).
- **M9d1, far factors off the axis.** The large-gap series off the axis and the Taylor products and Bernoulli tail of Euler-Maclaurin in C (Section 8.38), for M9d of the chains spec.
- **M9d2, the far preimage of $-y$.** Range ends and one-sided sites hold it within end reach where $W$ can pair it, and folded range ends take their Taylor products from C (Section 8.39).
- **M9d3, whole-factor shapes.** $W$ holds the whole factor of a sent point, every preimage at once (Section 8.40).
- **M9d4, the roots of a "de" shape.** Series and folds by the roots of $1 + e^{-g}$ (Section 8.41).
- **M9e, axis shapes.** $W$ holds the whole factor of a kernel point on the axis, every root of $\varphi(t) = y$ at once, where one lies within end reach (Section 8.42).
- **M7f, threads.** Outputs in parallel under free-threaded Python, if a measurement after M7e shows a need.

## 10. Who decided what

The author decided:

- Python only for the API; everything behind it Cython on C data, C libraries allowed (2026-10-28).
- The target: later plans with cached corrections within 2 to 3 times openAbel's; the first plan as small as possible (2026-10-28).
- `execute` within the same factor (2026-11-01).
- A vertical slice first, with a plan outside the slice going whole to the Python planner (2026-11-01).
- The Python planner stays as the reference (2026-10-28).
- M7b closes with the results of M7b4, and every kernel goes to the core (2026-11-03).

Calls in this document that the author has not seen yet:

- The limit of goals 1 and 2 is 3, the top of the author's "2-3", at order 6 and $n = 2000$ and $10^4$, for the first plan of a fresh process and for later plans.
- The timed plans are kernel 12 at shift 0 and 1/2 and kernel 13 at shift 1/2; kernel 13 at shift 0 raises in openConv by the core spec.
- The slice leaves out difference kernels, principal values and jumps, so the C FMM of M7b needs neither shared operators nor rates of their own. Kernels 7 and 8, power laws too, wait for M7c.
- The core cache stores solved weights in one file read with `pread`, in addition to the moments of the Python path.
- The slice's built-ins ship their solved weights at order 6.
- Built-in kernels get C implementations of their formulas.
- No FLINT or other new C library in M7b; the cold path in C is M7e.
- The dense limit is separate for core plans and comes from measurement.
- Errors and warnings stay with the Python planner, which takes over the plan.
- `summary()` names the planner.
- One thread in M7b, with loops that release the GIL.
- FLINT 3.0 or later is a build dependency from M7e1, and the Linux wheels build it with GMP and MPFR from source.
- The moments of the compiled path are not mpmath's bit for bit but as accurate, within 4 times mpmath's error on the tested rows; the shipped archive stays mpmath's.
- The zeta values of the series come from Hurwitz's formula where Arb's Hurwitz zeta loses digits; a set is kept per $(\alpha, a, \text{logs}, P)$, and a value Arb cannot reach sends the series to mpmath.
- A family of one site whose rows do not ship takes the weights of its own problem in place of 35 rows (M7e11).

## 11. Left to the builder

- The struct layouts, the module names and split (for example under `src/openconv/_core/`), and which parts are `.pyx` and which plain C.
- The hash function and the layout of the cache file and the shipped core table.
- The FMM algorithm details in C, within the behavior of `backends/fmm.py`, and the dense limit for core plans.
- How to split M7b into plans.
- The changes to the core spec: Sections 5.1, 5.2, 9.5, 10 ("The planner runs in Python"), 11, 16 and 17, made in the first plan that needs each one.
