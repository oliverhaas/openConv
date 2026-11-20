# Benchmarks

These tables give the time to plan and to execute, and the error, of one transform on each built-in grid: by the
number of nodes, and by the accuracy you need.

## The problem

The Abel transform, `oc.kernels.abel()`, of $f(r) = e^{-r^2}$, whose exact result is $g(y) = \sqrt\pi\, e^{-y^2}$. The
error is the largest $\lvert g - g_\text{exact} \rvert$ over all outputs, divided by $\sqrt\pi$, the largest output.
Each grid has the `r0` and `t0` of its class and the $h$ that puts its last node at $r = 8$. `Uniform` starts at
$r = 0$. The plans use order 6, the default `eps` and `backend="auto"`. `abel()` warns on the Sinh and DoubleExp
grids, as its accuracy tests do not cover them. The tables give their measured errors.

- **cold plan**: the first plan of a new process with a new, empty cache folder. The weights come from the shipped
  tables or are computed.
- **warm plan**: the first plan of a new process whose cache holds only the weights of this plan, from an earlier
  run.
- **execute**: one column of data, the least time of 20 calls.

Each time is the least of 3 rounds, and the rounds interleave the cells. The times do not include `import openconv`.
The machine: AMD Ryzen 9 5950X, cores 8 to 15 and 24 to 31 (8 cores with 2 threads each), `nice` 19, Python 3.14.8,
openConv 0.1.0.dev0 at commit `7ebfee9`. The load average was 0.47 and 1.91 before the two runs and 3.05 and 2.61
after them.

## By number of nodes

| grid | n | backend | cold plan (ms) | warm plan (ms) | execute (ms) | error |
|---|---|---|---|---|---|---|
| Uniform | 500 | FMM | 7.43 | 7.36 | 0.0569 | 4.6e-13 |
| Log | 500 | FMM | 256 | 10.9 | 0.047 | 7.2e-10 |
| Sinh | 500 | FMM | 9.36 | 9.36 | 0.0563 | 5.2e-12 |
| Atomic | 500 | FMM | 295 | 9.22 | 0.056 | 2.8e-12 |
| DoubleExp | 500 | FMM | 1109 | 13.3 | 0.0566 | 3.8e-12 |
| Uniform | 1000 | FMM | 11.3 | 11.2 | 0.0836 | 5.4e-15 |
| Log | 1000 | FMM | 11.5 | 11.4 | 0.0633 | 8.4e-12 |
| Sinh | 1000 | FMM | 14.3 | 14.4 | 0.0854 | 5.7e-14 |
| Atomic | 1000 | FMM | 384 | 14.4 | 0.0837 | 3.1e-14 |
| DoubleExp | 1000 | FMM | 723 | 20.3 | 0.0846 | 4.2e-14 |
| Uniform | 2000 | FMM | 19.2 | 19.3 | 0.136 | 8.8e-16 |
| Log | 2000 | FMM | 16.6 | 16.7 | 0.0938 | 9.3e-14 |
| Sinh | 2000 | FMM | 24.8 | 24.6 | 0.137 | 5.0e-15 |
| Atomic | 2000 | FMM | 561 | 25.3 | 0.137 | 5.3e-15 |
| DoubleExp | 2000 | FMM | 703 | 33.5 | 0.142 | 3.1e-15 |
| Uniform | 5000 | FMM | 44.7 | 44.2 | 0.308 | 1.3e-15 |
| Log | 5000 | FMM | 32.3 | 32 | 0.202 | 3.5e-15 |
| Sinh | 5000 | FMM | 61.6 | 60.8 | 0.307 | 7.6e-15 |
| Atomic | 5000 | FMM | 1092 | 61.4 | 0.307 | 9.4e-15 |
| DoubleExp | 5000 | FMM | 362 | 86.3 | 0.314 | 6.6e-15 |
| Uniform | 10000 | FMM | 82 | 82 | 0.555 | 2.3e-15 |
| Log | 10000 | FMM | 55.3 | 55.2 | 0.37 | 2.9e-15 |
| Sinh | 10000 | FMM | 111 | 111 | 0.558 | 1.3e-14 |
| Atomic | 10000 | FMM | 1964 | 111 | 0.555 | 1.1e-14 |
| DoubleExp | 10000 | FMM | 150 | 150 | 0.583 | 1.1e-14 |

- Every grid scales almost linearly in $n$. From 500 to 10000 nodes, 20 times more, the warm plans take 5 to 12 times
  longer and `execute` 8 to 10 times longer.
- `backend="auto"` takes the FMM above 400 nodes, so every row here uses it.
- On Atomic grids the outputs below $y = r_0 = 0.01$, about a tenth of them, have the kernel point $r = -y$ within
  reach below the first node. Their weights are per site, and computing them adds 0.3 s at 500 nodes to 1.9 s at
  10000 to a cold plan. The cache keeps them, so a second plan of the same grid takes the warm time.
- On Log and DoubleExp grids the map sends $r = -y$ off the axis, $\pi/h$ steps on Log grids and closer near the
  start of DoubleExp grids (see [grids](grids.md)). Where it lies within end reach, 172 steps at order 6 and the
  default `eps`, the plan holds it there and a cold plan computes per-site weights: on Log grids up to 512 nodes,
  which adds about 0.25 s, and on DoubleExp grids up to 5000 nodes, which adds 1.1 s at 500 nodes, 0.7 s at 1000 and
  2000 and 0.3 s at 5000. Uniform and Sinh grids find all weights in the shipped tables.
- The error falls like $h^{6.5}$, the rate of order 6 at the point $r = y$ of the kernel, until it reaches the
  rounding, $10^{-15}$ to $10^{-14}$. Log grids start at $r_0 = 10^{-6}$ and put most of their nodes where
  $e^{-r^2}$ is flat, so they need more nodes than the other grids.

## By accuracy

The $n$ of a row is the least $n$ of the scan, 64 to 16384 nodes about $\sqrt 2$ apart, from which every larger $n$ of
the scan meets the target. The error is the error at that $n$.

| grid | target | n | backend | cold plan (ms) | warm plan (ms) | execute (ms) | error |
|---|---|---|---|---|---|---|---|
| Uniform | 1e-06 | 64 | dense | 3.02 | 3.04 | 0.0173 | 4.2e-07 |
| Uniform | 1e-09 | 181 | dense | 3.69 | 3.66 | 0.0284 | 4.9e-10 |
| Uniform | 1e-12 | 512 | FMM | 7.49 | 7.5 | 0.0561 | 4.0e-13 |
| Log | 1e-06 | 181 | dense | 276 | 5.4 | 0.0282 | 4.9e-07 |
| Log | 1e-09 | 512 | FMM | 252 | 11 | 0.0471 | 6.2e-10 |
| Log | 1e-12 | 1448 | FMM | 14.1 | 14.2 | 0.0827 | 7.6e-13 |
| Sinh | 1e-06 | 91 | dense | 3.35 | 3.37 | 0.0195 | 3.2e-07 |
| Sinh | 1e-09 | 256 | dense | 4.86 | 4.87 | 0.0374 | 4.0e-10 |
| Sinh | 1e-12 | 724 | FMM | 11.8 | 11.9 | 0.0722 | 4.6e-13 |
| Atomic | 1e-06 | 91 | dense | 324 | 3.74 | 0.0194 | 1.7e-07 |
| Atomic | 1e-09 | 256 | dense | 556 | 6.1 | 0.0377 | 2.0e-10 |
| Atomic | 1e-12 | 724 | FMM | 337 | 12 | 0.0716 | 2.5e-13 |
| DoubleExp | 1e-06 | 91 | dense | 603 | 4.53 | 0.0201 | 2.3e-07 |
| DoubleExp | 1e-09 | 256 | dense | 1020 | 7.23 | 0.0376 | 2.8e-10 |
| DoubleExp | 1e-12 | 724 | FMM | 998 | 17.6 | 0.0724 | 3.4e-13 |

- Every target up to $10^{-12}$ takes at most 1448 nodes, a warm plan of at most 18 ms and an `execute` below 0.1 ms.
- Each factor of 1000 in the target costs about 3 times the nodes, as $h^{6.5}$ gives. A higher `order` gives fewer
  nodes at a target, see [order and eps](backends-and-accuracy.md#order-and-eps).
- On DoubleExp grids a cold plan computes the weights of 90 sites that hold $r = -y$ at 91 nodes, 255 at 256 and 374
  at 724, in 0.6 to 1.0 s. A second plan of the same grid takes the warm time.

## Run them

```bash
python benchmarks/tables.py size
python benchmarks/tables.py accuracy
```

`--grids` takes a subset of the grids, `size --sizes` other sizes, `accuracy --targets` and `--scan` other targets and
sizes, `--rounds` and `--executes` the number of rounds and of calls to `execute`. The script prints the load average
before and after its run. It keeps its caches, one per cell for the warm plans, in a temporary folder that it deletes
at the end. Time on a quiet machine: other work in the same cores makes the times longer.
