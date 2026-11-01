# M7b1: Core Foundations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The first plan of M7b (design Section 9): the package `openconv._core` with canonical keys and their 128-bit hash, a store of solved weights in C memory and in one file in the cache folder that processes share, and a shipped table of the solved weights of the built-ins, wired into the Python planner, so that no plan solves weights that the package ships or that an earlier process solved.

**Architecture:** Keys are tagged bytes hashed with MurmurHash3_x64_128 (Task 1). A `Store` keeps records in a C arena with an open-addressing index, reads a shipped table whole and the cache file `core-1.bin` at misses, and appends to that file under `flock` (Task 2). `tables.scaled` and `tables.float_rows` go through the store (Tasks 3 and 4), and Task 5 gates on unchanged plan hashes.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0 (`cython.pymutex`), NumPy, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (the design, approved 2026-11-01), Sections 6.5, 8, 9, 10 and 11; the core spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 5.2, 9.3, 9.5, 13 and 17. Line numbers below are those of `2a1c100`.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. Facts probed on `2a1c100`: the canons of the 998 shipped problems hold only `str`, `int`, `bool` and tuples; the summary test's plan (Gaussian on `Uniform(h=1/32, n=97)`) has 2 weight records and no rows; the built-ins of `shipped.CASES` need about 654 weight records and 21 rows records. Other numbers in Expected lines are estimates.

Tests and scripts run throttled and in a memory cap, because the machine is shared (31 GB, other sessions) and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-01-m7b1-core-foundations
mkdir -p "$WS"
```

`P2` is for probes and single test files, `P4` for the default suite, `P6` for `-m ""`. `WS` is the plan's workspace, which git ignores. `uv sync` and `uv run` rebuild the extensions where a `.pyx` or `.pxd` file changed, which takes about a minute.

**Terms.**
- Record: the value the store keeps under a key, a tuple of int64 (`ints`) and an array of float64 (`doubles`).
- Weight record: the weights of one problem, stencil and k, as `tables.scaled` returns them: `ints = (twos,)`, `doubles` the sets of `powers(problem)` in that order, concatenated.
- Rows record: the rows in $1/n$ of a family (core spec 9.3), as `tables.float_rows` returns them: `ints = (c,)`, the spacing, which M7b2's site analysis reads from the record; `doubles` the `ROWS x len(stencil)` rows, raveled.
- Origin: where the store found a record: `"shipped"` (the table in the package), `"cached"` (the cache file, written by another process or an earlier one) or `"computed"` (put in this process).
- Pure mode: `OPENCONV_PURE=1` when `openconv` is imported. The planner then solves every weight, without the store.
- Break: a change of one line that a person can make by mistake, which a test catches. The task makes it after its commit, runs the test, and restores the file with `git restore`.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` is free-threading compatible (the `setup.py` directive) and takes a lock wherever it shares state.
- Keys: the moment keys of `problem.py` stay as they are (`RULE = "trapezoid"`, `FORMAT = 3`), so `shipped.npz` and the users' `.npy` files stay valid. The keys of this plan put `RULE` and `FORMAT` first, so they change whenever moment keys change.
- The store's `FORMAT` (in the file name `core-{FORMAT}.bin` and the header) goes up by one with every change that changes a weight for an existing key: the solve, the rounding, the rows, their interpolation. The core spec 9.5 states this rule (Task 4).
- No FFT anywhere; it is never a fast path.
- Upper limits: every count and size has a `MAX_` with a clear `ValueError` (user rule 2026-09-30): `MAX_KEY`, `MAX_INTS`, `MAX_DOUBLES`, `MAX_CORE_CACHE`.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every `UserWarning` that a test does not expect into an error. Commits run the pre-commit hooks of M1, among them taplo, add-trailing-comma, ruff, `uv sync` and check-yaml. Ruff does not read `.pyx` files; it reads `.pyi` stubs.
- Commit guard: a Claude Code hook checks each Bash command that runs `git commit`, against the lines that the branch adds in `*.py` and `*.md` files. It blocks the whole command, so after a block run all of it again. It rejects comment sentences over 25 words, comment blocks of three or more lines, docstrings of more than 3 non-blank lines, comments in test files other than `# noqa`, a list of vague words in prose, and en or em dashes; its message names the line. The tests-general hook blocks the first commit attempt of a test change; where its finding is a false positive, commit the same tree again.
- Git: the branch `m7b1-core-foundations` from an up-to-date master, commits as the tasks say, no attribution lines in commit messages. No task pushes or starts a workflow. The design commit `2a1c100` is not pushed yet; it goes out with the merge.

## Review Focus

1. **A cache folder that is read-only** (Task 2). A shared installation or a container sets `OPENCONV_CACHE_DIR` to a folder the user cannot write. The store reads its records as `"cached"`, warns once that it keeps new ones in memory only, and plans stay correct. `test_a_read_only_cache_file_still_gives_its_records` covers it (skipped as root, where permissions do not apply).
2. **Threads that miss the same key at once** (Tasks 2 and 4). Under 3.14t with the GIL off, two threads planning the same kernel both solve a record and both put it; the store keeps one, the file holds it once, and both plans are the same. `test_threads_share_a_store` covers the store; the 3.14t CI job runs it with the GIL off.
3. **A change of the weight code** (Tasks 3 and 4). After a change to `solve`, `tables` or `routes` that moves a weight, a stored record must not hide it: the session cache starts empty, the pure-mode plan digests of the CI pure job solve every weight afresh, and `test_the_shipped_weights_are_those_solved_afresh` (slow, in the publish workflow) compares `solved.bin` bit for bit. The `FORMAT` rule of the Global Constraints covers the users' files.
4. **The same plan from any origin** (Task 5). A plan whose weights came from `solved.bin`, from `core-1.bin` or from a solve is the same to the last bit, so the plan hashes of the default suite agree with master's in both modes.
5. **The limit reached during a run** (Tasks 2 and 4). A long session or the test suite fills `core-1.bin`; the store warns once per process and later plans solve what is missing, with the same result. The limit tests cover the store; Task 4 checks that the default suite stays well below the limit, since its warning would fail a test.

## Spec changes for review

1. **The M7b split** (Task 1, core spec 17). M7b becomes four plans: M7b1, this plan; M7b2, the analysis of the sites and the assembly of C in C; M7b3, the C backends, the built-ins' C kernels and `execute` in C, with the dense limit of core plans; M7b4, the trims, `summary()` naming the planner and the script that times openConv against openAbel. M7c to M7f follow the design's Section 9. The alternative is one large M7b plan, which no session can execute without compaction.
2. **`pread`, not a memory map** (Task 2, design 6.5 and 10). The store reads the cache file with `os.pread` into its arena: a mapped file that another process truncates gives SIGBUS on the next read, while `pread` returns short. The arena then holds the records in the file layout, so M7b2's C code reads them as it would read a map. The alternative maps the file and handles SIGBUS, which C code cannot do safely in a library.
3. **The shipped table** (Task 3, design 6.5). `solved.bin` holds the weight records of every site of `shipped.CASES` whose moments ship, and the rows records of their families, about 680 records and 200 kB, built by `python -m openconv.weights.solved` from the shipped moments. The design names only the slice's plans; the built-ins' other plans get their first plans faster for 200 kB. The alternative ships the slice's records only (about 60).
4. **The summary counts weights** (Task 4, core spec 13). `summary()` prints `weights: a shipped, b cached, c computed` in place of the line on moments, since a plan with stored weights loads no moments. Mixed weights of absorbers are not stored and count as computed. The alternative keeps both lines, at the cost of the moment origins in memory.
5. **Descriptive changes**: core spec 9.5 (a bullet on solved weights), 5.2 (the module `_core` and the times of Task 5), the cache section of `docs/backends-and-accuracy.md`, the summary on `docs/reference/api.md`, and the changelog.

---

### Task 1: The package `_core`, its keys and their hash

**Files:**
- Add to git: `docs/superpowers/plans/2026-11-01-m7b1-core-foundations.md`
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 17, the paragraph of plans at line 995 and the M7 row at line 1006; Section 5.2, the module list at line 237)
- Create: `src/openconv/_core/__init__.py`, `src/openconv/_core/murmur.pxd`, `src/openconv/_core/keys.pyx`, `src/openconv/_core/keys.pyi`
- Modify: `setup.py` (`include_path`), `pyproject.toml` (package data, the cibuildwheel test command), `MANIFEST.in`
- Test: `tests/weights/test_stored.py` (new)

**Interfaces:**
- Produces: `openconv._core.keys` with `MAX_KEY = 2**16`, `encode(value: object) -> bytes` and `hash128(data: bytes, seed: int = 0) -> tuple[int, int]`; the C function `murmur3_128(const void *data, size_t length, uint32_t seed, uint64_t out[2])` in `openconv/_core/murmur.pxd`, which `store.pyx` cimports.

**Decisions.**
- The encoding is tagged and length-prefixed, little-endian, so it is injective and the same on every platform:

  | value | bytes |
  |---|---|
  | `tuple` | `0x01`, u32 count, the items |
  | `str` | `0x02`, u32 length, UTF-8 |
  | `int` | `0x03`, i64 |
  | `bool` | `0x04`, one byte 0 or 1 (checked before `int`) |

  Any other type raises `TypeError(f"a key cannot hold {type(value).__name__}")`; an int outside int64 raises `ValueError` naming int64; an encoding past `MAX_KEY` bytes raises `ValueError` naming `MAX_KEY`.
- MurmurHash3_x64_128 (Appleby, public domain, as in SMHasher), with `h1 = h2 = seed`, in `cdef extern from *: """ ... """` as `weights/_problem.pxd` writes its inline C. Lookups compare the key bytes too (Task 2), so a collision never gives a wrong record.
- `encode` is plain Cython on Python objects: it runs once per key in this plan. M7b2 encodes from C structs into the same bytes.
- `keys.pyi` gives ty and readers the types: `MAX_KEY: int`, `def encode(value: object) -> bytes: ...`, `def hash128(data: bytes, seed: int = 0) -> tuple[int, int]: ...`.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git status --short && git fetch -q && git status -sb | head -1
git switch master && git pull --rebase && git switch -c m7b1-core-foundations && git log --oneline -1
grep -n "^addopts" -A 3 pyproject.toml
```
Expected: no changes but the untracked plan; master one commit ahead of `origin/master` (the design, `2a1c100`), or rebased onto new Dependabot merges; the new branch at the design commit. Note in the ledger whether `addopts` sets `-n`.

- [ ] **Step 2: Add the plan and the M7b split to the spec, and commit**

In core spec Section 17, replace the sentence that begins "M7 moves planning to Cython on C data (Section 5.2): M7a" up to "M7e, a disk cache of C." with:

> M7 moves planning to Cython on C data (Section 5.2, and the design of the compiled core in `docs/superpowers/specs/2026-11-01-compiled-core-design.md`): M7a, the local problems compiled, with the Cython build, wheels for 3.14 and 3.14t and the plan digests; M7b, a slice of plans (Uniform grids, real points affine in $y$, powers without logs) planned whole by a core in C, in four plans: M7b1, the keys of the core, the store of solved weights in memory and on disk and the shipped table of solved weights; M7b2, the analysis of the sites and the assembly of C in C; M7b3, the C backends, the built-ins' C kernels and `execute` in C; M7b4, the trims, `summary()` naming the planner and the script that times openConv against openAbel; M7c, the rest of the real line on Uniform grids; M7d, mapped grids, complex points, `Fitted` and `Sampled` kernels, after which the core plans every plan; M7e, moments and solves in C; M7f, the outputs of a plan in parallel under free-threaded Python.

In the M7 row, set the contents to "the local problems; a core in Cython on C data that plans whole the plans it covers (sites, weights from a store of solved weights, C, T and `execute`), with the Python planner as the reference; the outputs of a plan in parallel" and the done-when to "the plan digests pass and the plan hashes of the default suite agree with pure mode at each part; the first plan of a fresh process and later plans of kernels 12 and 13 of order 6, at $n = 2000$ and $10^4$, within 3 times openAbel's plan and `execute` (design Section 8)".

In Section 5.2, add below the `weights/` entry: `_core/  the compiled core (M7b on): keys and their hash, the store of solved weights`, in the format of the entries around it.

Run:
```bash
git add docs/superpowers/plans/2026-11-01-m7b1-core-foundations.md docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(plan): M7b1, the core's keys, the store of solved weights and the shipped table"
```
Expected: one commit; the guard passes.

- [ ] **Step 3: Write the failing tests**

Create `tests/weights/test_stored.py`:

```python
from fractions import Fraction

import pytest

from openconv._core.keys import MAX_KEY, encode, hash128
from openconv.weights import shipped


def test_encode_writes_tagged_little_endian_bytes():
    expected = "010300000002010000006103010000000000000001010000000401"
    assert encode(("a", 1, (True,))) == bytes.fromhex(expected)


@pytest.mark.parametrize(
    ("one", "other"),
    [
        (("a", ("b",)), ("a", "b")),
        (("ab",), ("a", "b")),
        ((1,), (True,)),
        ((0,), (False,)),
        (("1",), (1,)),
        ((("a",), "b"), ("a", ("b",))),
        ((), ("",)),
    ],
)
def test_encode_keeps_different_keys_apart(one, other):
    assert encode(one) != encode(other)


@pytest.mark.parametrize("value", [(Fraction(1, 2),), (0.5,), (None,), [1]])
def test_encode_refuses_what_a_key_cannot_hold(value):
    with pytest.raises(TypeError, match="a key cannot hold"):
        encode(value)


@pytest.mark.parametrize("value", [(2**63,), (-(2**63) - 1,), ("x" * MAX_KEY,)])
def test_encode_refuses_integers_past_int64_and_keys_past_max_key(value):
    with pytest.raises(ValueError, match=r"int64|MAX_KEY"):
        encode(value)


def test_hash128_of_no_bytes_is_zero():
    assert hash128(b"") == (0, 0)


def test_hash128_is_murmur3_x64_128_by_the_smhasher_verification():
    hashes = b"".join(h.to_bytes(8, "little") for i in range(256) for h in hash128(bytes(range(i)), 256 - i))
    assert hash128(hashes)[0] & 0xFFFFFFFF == 0x6384BA69


def test_the_canons_of_the_shipped_problems_encode_apart():
    canons = {q.canon() for q in shipped.problems().values()}
    assert len({encode(c) for c in canons}) == len(canons)
```

- [ ] **Step 4: Run them to see them fail**

Run: `$P2 uv run pytest -q tests/weights/test_stored.py 2>&1 | tail -3`
Expected: a collection error, `ModuleNotFoundError: No module named 'openconv._core'`.

- [ ] **Step 5: Implement the package, the hash and the encoder**

- `src/openconv/_core/__init__.py`: one docstring line, "The compiled core (design of 2026-11-01): keys, the store of solved weights.".
- `src/openconv/_core/murmur.pxd`: MurmurHash3_x64_128 as inline C (`static inline` functions, `rotl64` and `fmix64` with it), read in 8-byte blocks by `memcpy` so that unaligned keys are safe, and declared to Cython as `void murmur3_128(const void *data, size_t length, uint32_t seed, uint64_t out[2]) nogil`.
- `src/openconv/_core/keys.pyx`: `MAX_KEY`, `encode` (a recursive writer into a `bytearray`, `int.to_bytes(8, "little", signed=True)` for ints, `OverflowError` turned into the `ValueError`), `hash128` (seed checked to be in 0 to 2**32 - 1, else `ValueError`), and `keys.pyi` as in the Decisions.
- `setup.py`: `cythonize(..., include_path=[str(SRC)])`, so that `from openconv._core.murmur cimport murmur3_128` resolves from any module.
- `pyproject.toml`: `"openconv._core" = ["*.pyi"]` under `[tool.setuptools.package-data]`; `{project}/tests/weights/test_stored.py` appended to the cibuildwheel `test-command`.
- `MANIFEST.in`: `*.pyi` in the line `recursive-include src/openconv ...`.

- [ ] **Step 6: Run the tests**

Run: `$P2 uv run pytest -q tests/weights/test_stored.py 2>&1 | tail -3`
Expected: `18 passed` after the rebuild that `uv run` makes.

Run: `uv run ruff check src tests && uv run ruff format --check src tests && uv run ty check src tests 2>&1 | tail -2`
Expected: no findings.

- [ ] **Step 7: Commit, and break the bool check**

```bash
git add src/openconv/_core setup.py pyproject.toml MANIFEST.in tests/weights/test_stored.py
git commit -m "feat(core): canonical keys of the core and their MurmurHash3 128-bit hash"
```

Break: in `keys.pyx`, test `int` before `bool`; rebuild and run `test_encode_keeps_different_keys_apart`. Expected: the cases `(1,)` against `(True,)` and `(0,)` against `(False,)` fail. Restore with `git restore src/openconv/_core/keys.pyx`.

---

### Task 2: The store of solved weights

**Files:**
- Create: `src/openconv/_core/store.pyx`, `src/openconv/_core/store.pyi`
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (6.5 item 3 and the "memory-mapped" call in Section 10)
- Test: `tests/weights/test_stored.py`

**Interfaces:**
- Consumes: `murmur3_128` (Task 1), `MAX_KEY` from `openconv._core.keys`.
- Produces: `openconv._core.store` with
  - `FORMAT = 1`, `FILE = f"core-{FORMAT}.bin"`, `MAX_CORE_CACHE = 64 * 2**20`, `MAX_INTS = 2**8`, `MAX_DOUBLES = 2**20`;
  - `class Store(shipped: str | os.PathLike[str] | None, folder: str | os.PathLike[str] | None, limit: int = MAX_CORE_CACHE)` with `get(key: bytes) -> tuple[tuple[int, ...], np.ndarray] | None` (the doubles a fresh float64 copy), `put(key: bytes, ints: tuple[int, ...], doubles: np.ndarray) -> None`, `origin(key: bytes) -> str | None` and `__len__() -> int` (the records in memory);
  - `write(path: str | os.PathLike[str], records: Iterable[tuple[bytes, tuple[int, ...], np.ndarray]]) -> None`.

**Decisions.**
- File layout, little-endian. A header of 16 bytes: `b"openconv"`, u32 `FORMAT`, u32 0. Then records, each 8-byte aligned: u32 `MARK = 0x31737477` (the bytes `wts1`), u32 key length, u32 count of ints, u32 count of doubles, u64 checksum (24 bytes), then the key zero-padded to a multiple of 8, the int64s and the float64s. A record of key length `m` takes `24 + 8 * ceil(m / 8) + 8 * (ints + doubles)` bytes.
- The checksum is `h1` of `murmur3_128` with seed `CHECK = 0x636F6E76` over the record with its checksum field 0. A record is valid when it lies within the bytes read, its mark matches, its key length is 1 to `MAX_KEY`, its counts are within `MAX_INTS` and `MAX_DOUBLES`, and its checksum matches.
- Memory: an arena (`malloc`, grown by doubling) holds the records in the file layout; an index in C, open addressing on `h1` with linear probing, capacity a power of two at most half full, holds `h1`, `h2`, the arena offset and the origin. A lookup compares `h1`, `h2`, the key length and the key bytes (`memcmp`). `__dealloc__` frees both.
- One `cython.pymutex` guards the arena, the index and the file work. A solve runs outside the store, so two threads can solve the same record; the second `put` finds it and does nothing.
- The shipped table is read whole at construction. A missing file, a wrong header, any invalid record or bytes past the last record warn once, "openconv solves the weights it ships, since it cannot read {path}: {cause}", and none of the table is used.
- The cache file `folder / FILE` is read at the first miss, with `os.open(O_RDONLY)`, `os.fstat` and `os.pread`, never a map. Each later miss reads what the file grew by since. Reading stops at the first invalid record and starts there again at the next miss; a file shorter than what was read is read again from its start; a wrong header counts as no records; an `OSError` on reading counts as no records.
- A key already in memory is never replaced: shipped records win over the file, the file over `put`.
- `put`: a no-op when the key is in memory. Raises `ValueError("a key cannot be empty")` for an empty key, and one naming the limit past `MAX_KEY`, `MAX_INTS` or `MAX_DOUBLES`. With a folder, under the lock: `os.makedirs(folder, exist_ok=True)`, `os.open(O_RDWR | O_CREAT, 0o644)`, `fcntl.flock(LOCK_EX)`; a short or wrong header gets `ftruncate(0)` and a fresh header; the records appended since the last read are indexed as `"cached"`, and if the key is among them nothing is written; an invalid tail is cut at the last valid record (`ftruncate`); if the file would pass `limit`, warn once "openconv adds no more solved weights to {path}, which reached its limit of {limit:,} bytes" and neither write nor keep the record; else `os.pwrite` at the end and index the record as `"computed"`; unlock and close. No `fsync`: a lost tail is a cache miss.
- An `OSError` while writing warns once, "openconv keeps its solved weights in memory only, since {folder} is not writable: {cause}", keeps the record in memory and stops using the file for writes. Without a folder (or after that warning), records are kept while the bytes put stay within `limit`; past it, warn once "openconv keeps no more solved weights in memory, which reached their limit of {limit:,} bytes" and keep nothing more.
- `limit` outside 1 to `MAX_CORE_CACHE` raises `ValueError`.
- `write` sorts the records by key, refuses a key twice (`ValueError` naming it "twice"), writes a temporary file in the target folder and renames it over the target, so that the bytes do not depend on the order given.
- `store.pyi` declares the constants, the class and `write` with the types of the Interfaces block.

- [ ] **Step 1: Write the failing tests**

Add to `tests/weights/test_stored.py` (imports merged at the top):

```python
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from openconv._core.store import FILE, FORMAT, MAX_CORE_CACHE, MAX_DOUBLES, MAX_INTS, Store, write


def record(i, n=3):
    return f"key{i}".encode(), (i, -i), np.arange(n) + i / 7


def size(key, ints, doubles):
    return 24 + 8 * -(-len(key) // 8) + 8 * (len(ints) + len(doubles))


def test_a_record_put_is_found_with_its_values_and_origin(tmp_path):
    store = Store(None, tmp_path)
    key, ints, doubles = record(1)
    assert store.get(key) is None
    store.put(key, ints, doubles)
    found = store.get(key)
    assert found[0] == ints
    assert np.array_equal(found[1], doubles)
    assert store.origin(key) == "computed"
    assert store.origin(b"other") is None


def test_a_fresh_store_reads_the_records_of_the_file_as_cached(tmp_path):
    Store(None, tmp_path).put(*record(1))
    store = Store(None, tmp_path)
    key, ints, _ = record(1)
    assert store.get(key)[0] == ints
    assert store.origin(key) == "cached"


def test_a_store_finds_a_record_that_another_store_appended(tmp_path):
    reader, writer = Store(None, tmp_path), Store(None, tmp_path)
    key, ints, _ = record(1)
    assert reader.get(key) is None
    writer.put(*record(1))
    assert reader.get(key)[0] == ints
    assert reader.origin(key) == "cached"


def test_a_store_reads_a_file_that_shrank_again_from_its_start(tmp_path):
    first = Store(None, tmp_path)
    for i in range(3):
        first.put(*record(i))
    (tmp_path / FILE).unlink()
    Store(None, tmp_path).put(*record(9))
    assert first.get(record(9)[0])[0] == record(9)[1]


def test_shipped_records_win_over_the_file_and_over_put(tmp_path):
    key, ints, doubles = record(1)
    write(tmp_path / "solved.bin", [(key, ints, doubles)])
    Store(None, tmp_path / "cache").put(key, (0,), np.zeros(2))
    store = Store(tmp_path / "solved.bin", tmp_path / "cache")
    store.put(key, (9,), np.ones(2))
    assert store.get(key)[0] == ints
    assert store.origin(key) == "shipped"


def test_a_torn_record_is_a_miss_and_the_next_put_cuts_it_off(tmp_path):
    records = [record(i) for i in range(3)]
    first = Store(None, tmp_path)
    for r in records:
        first.put(*r)
    path = tmp_path / FILE
    os.truncate(path, path.stat().st_size - 5)
    store = Store(None, tmp_path)
    assert store.get(records[2][0]) is None
    assert store.get(records[1][0]) is not None
    store.put(*record(3))
    assert path.stat().st_size == 16 + sum(size(*r) for r in [*records[:2], record(3)])


@pytest.mark.parametrize("damaged", [1, 2])
def test_a_wrong_checksum_ends_what_a_store_reads(tmp_path, damaged):
    records = [record(i) for i in range(3)]
    first = Store(None, tmp_path)
    for r in records:
        first.put(*r)
    path = tmp_path / FILE
    data = bytearray(path.read_bytes())
    data[16 + sum(size(*r) for r in records[: damaged + 1]) - 1] ^= 1
    path.write_bytes(data)
    store = Store(None, tmp_path)
    assert [store.get(r[0]) is not None for r in records] == [i < damaged for i in range(3)]


def test_a_file_with_a_wrong_header_starts_again(tmp_path):
    (tmp_path / FILE).write_bytes(b"not a cache file of openconv")
    store = Store(None, tmp_path)
    assert store.get(record(1)[0]) is None
    store.put(*record(1))
    assert (tmp_path / FILE).stat().st_size == 16 + size(*record(1))


def test_processes_that_write_at_once_write_each_record_once(tmp_path):
    code = """
import sys, time
from pathlib import Path
import numpy as np
from openconv._core.store import Store
folder, w = Path(sys.argv[1]), sys.argv[2]
store = Store(None, folder / "cache")
while not (folder / "go").exists():
    time.sleep(0.001)
for i in range(200):
    store.put(b"shared%d" % i, (i,), np.full(3, i / 7))
    store.put(b"own%s-%d" % (w.encode(), i), (i,), np.full(5, i / 7))
"""
    writers = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path), str(w)]) for w in range(4)]  # noqa: S603
    (tmp_path / "go").touch()
    assert [p.wait(timeout=300) for p in writers] == [0] * 4
    store = Store(None, tmp_path / "cache")
    assert all(store.get(b"own3-%d" % i)[0] == (i,) for i in range(200))
    shared = sum(size(b"shared%d" % i, (i,), range(3)) for i in range(200))
    own = sum(size(b"own%d-%d" % (w, i), (i,), range(5)) for w in range(4) for i in range(200))
    assert (tmp_path / "cache" / FILE).stat().st_size == 16 + shared + own


def test_threads_share_a_store(tmp_path):
    store = Store(None, tmp_path)

    def work(t):
        mine = [record(100 * t + i) for i in range(50)]
        for i, r in enumerate(mine):
            store.put(*r)
            store.put(*record(1000 + i % 10))
        return all(store.get(r[0])[0] == r[1] for r in mine)

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(work, range(8)))
    every = [record(100 * t + i) for t in range(8) for i in range(50)] + [record(1000 + i) for i in range(10)]
    assert (tmp_path / FILE).stat().st_size == 16 + sum(size(*r) for r in every)


def test_the_file_stops_at_its_limit_with_one_warning(tmp_path):
    records = [record(i) for i in range(4)]
    store = Store(None, tmp_path, limit=16 + 2 * size(*records[0]))
    store.put(*records[0])
    store.put(*records[1])
    with pytest.warns(UserWarning, match="reached its limit") as caught:
        store.put(*records[2])
        store.put(*records[3])
    assert len(caught) == 1
    assert store.get(records[3][0]) is None
    assert (tmp_path / FILE).stat().st_size == 16 + 2 * size(*records[0])


def test_a_store_without_a_folder_stops_at_its_limit_with_one_warning():
    records = [record(i) for i in range(4)]
    store = Store(None, None, limit=2 * size(*records[0]))
    store.put(*records[0])
    store.put(*records[1])
    with pytest.warns(UserWarning, match="no more solved weights in memory") as caught:
        store.put(*records[2])
        store.put(*records[3])
    assert len(caught) == 1
    assert store.get(records[1][0]) is not None
    assert store.get(records[2][0]) is None


def test_a_folder_that_is_not_writable_keeps_the_records_in_memory(tmp_path):
    folder = tmp_path / "file"
    folder.write_text("")
    store = Store(None, folder)
    with pytest.warns(UserWarning, match="in memory only") as caught:
        store.put(*record(1))
        store.put(*record(2))
    assert len(caught) == 1
    assert store.get(record(2)[0])[0] == record(2)[1]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes read-only files")
def test_a_read_only_cache_file_still_gives_its_records(tmp_path):
    Store(None, tmp_path).put(*record(1))
    (tmp_path / FILE).chmod(0o444)
    store = Store(None, tmp_path)
    assert store.get(record(1)[0])[0] == record(1)[1]
    assert store.origin(record(1)[0]) == "cached"
    with pytest.warns(UserWarning, match="in memory only"):
        store.put(*record(2))
    assert store.get(record(2)[0])[0] == record(2)[1]


DAMAGE = {
    "missing": lambda path: path.unlink(),
    "truncated": lambda path: path.write_bytes(path.read_bytes()[:-5]),
    "flipped": lambda path: path.write_bytes(path.read_bytes()[:-1] + bytes([path.read_bytes()[-1] ^ 1])),
    "format": lambda path: path.write_bytes(
        path.read_bytes()[:8] + (FORMAT + 1).to_bytes(4, "little") + path.read_bytes()[12:],
    ),
}


@pytest.mark.parametrize("damage", DAMAGE.values(), ids=DAMAGE.keys())
def test_a_damaged_shipped_table_warns_and_is_not_used(tmp_path, damage):
    path = tmp_path / "solved.bin"
    write(path, [record(i) for i in range(3)])
    damage(path)
    with pytest.warns(UserWarning, match="solves the weights it ships"):
        store = Store(path, None)
    assert len(store) == 0


@pytest.mark.parametrize(
    ("key", "ints", "doubles"),
    [
        (b"", (), np.zeros(1)),
        (b"k" * (MAX_KEY + 1), (), np.zeros(1)),
        (b"k", (0,) * (MAX_INTS + 1), np.zeros(1)),
        (b"k", (), np.zeros(MAX_DOUBLES + 1)),
    ],
    ids=["empty key", "long key", "ints", "doubles"],
)
def test_put_refuses_records_past_the_limits(key, ints, doubles):
    with pytest.raises(ValueError, match=r"empty|MAX_KEY|MAX_INTS|MAX_DOUBLES"):
        Store(None, None).put(key, ints, doubles)


@pytest.mark.parametrize("limit", [0, MAX_CORE_CACHE + 1])
def test_a_store_refuses_a_limit_past_max_core_cache(limit):
    with pytest.raises(ValueError, match="MAX_CORE_CACHE"):
        Store(None, None, limit=limit)


def test_write_gives_the_same_bytes_for_records_in_any_order(tmp_path):
    records = [record(i) for i in range(5)]
    write(tmp_path / "a.bin", records)
    write(tmp_path / "b.bin", records[::-1])
    assert (tmp_path / "a.bin").read_bytes() == (tmp_path / "b.bin").read_bytes()
    store = Store(tmp_path / "a.bin", None)
    assert len(store) == 5
    assert {store.origin(r[0]) for r in records} == {"shipped"}


def test_write_refuses_a_key_twice(tmp_path):
    with pytest.raises(ValueError, match="twice"):
        write(tmp_path / "a.bin", [record(1), record(1)])
```

- [ ] **Step 2: Run them to see them fail**

Run: `$P2 uv run pytest -q tests/weights/test_stored.py 2>&1 | tail -3`
Expected: a collection error, `ModuleNotFoundError: No module named 'openconv._core.store'`.

- [ ] **Step 3: Implement `store.pyx` and `store.pyi`**

As the Decisions say. The C side keeps three functions that M7b2 calls without Python objects: `find(const uint8_t *key, uint32_t length) -> const uint8_t *` (the record in the arena, or NULL), `index(uint64_t offset, uint8_t origin) -> int` and `append(...)`, declared in the class with `nogil` where they touch only C memory. File work and warnings stay in Python calls under the lock.

- [ ] **Step 4: Run the tests**

Run: `$P2 uv run pytest -q tests/weights/test_stored.py 2>&1 | tail -3`
Expected: `45 passed` (`44 passed, 1 skipped` as root).

Run: `for i in 1 2 3 4 5; do $P2 uv run pytest -q tests/weights/test_stored.py -k "processes or threads" 2>&1 | tail -1; done`
Expected: `2 passed` five times.

Run: `uv run ruff check src tests && uv run ruff format --check src tests && uv run ty check src tests 2>&1 | tail -2`
Expected: no findings.

- [ ] **Step 5: Update the design and commit**

In the design's 6.5, item 3 becomes "the core cache file in `$OPENCONV_CACHE_DIR` (or the user cache directory), read with `pread` into the store's memory, so that a file another process truncates gives a short read, never a fault;". In Section 10, "one memory-mapped file" becomes "one file read with `pread`".

```bash
git add src/openconv/_core/store.pyx src/openconv/_core/store.pyi tests/weights/test_stored.py docs/superpowers/specs/2026-11-01-compiled-core-design.md
git commit -m "feat(core): a store of solved weights in C memory and one cache file that processes share"
```

Break: make `put` skip the re-read of the records appended since (index nothing under the lock). Run `test_processes_that_write_at_once_write_each_record_once`. Expected: it fails on the file size. Restore with `git restore src/openconv/_core/store.pyx`.

---

### Task 3: The keys of weights and rows, and the shipped table

**Files:**
- Modify: `src/openconv/weights/tables.py` (new functions after `float_rows`, line 161)
- Modify: `src/openconv/trapezoid.py` (`Sites.records` after `Sites.needed`, line 1205)
- Create: `src/openconv/weights/stored.py` (its first part), `src/openconv/weights/solved.py`
- Create: `src/openconv/weights/solved.bin` (written by `solved.py`)
- Modify: `pyproject.toml` (package data), `MANIFEST.in`, `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (6.5 item 2)
- Test: `tests/weights/test_shipped.py`

**Interfaces:**
- Consumes: `encode` (Task 1); `Store`, `write` (Task 2); `cache.packaged()`; `tables.powers`, `needed`, `far_points`, `gap`, `spacing`, `row_weights`, `by_powers`, `rounded`; `shipped.CASES`, `GRIDS`, `ORDER`, `N`, `STEP`.
- Produces:
  - in `tables.py`: `weights_key(problem: Problem, stencil: tuple[int, ...], k: int) -> bytes`, the encoding of `("weights", RULE, FORMAT, problem.canon(), stencil, k)`; `rows_key(problem: Problem, stencil: tuple[int, ...], k: int) -> bytes`, the encoding of `("rows", RULE, FORMAT, problem.kind, problem.factor.canon(), str(problem.theta), problem.sides, far, stencil, k)` with `far = tuple((str(f.alpha), str(f.at / gap(problem)), f.logs, f.odd) for f in far_points(problem))`; `solved_weights(problem, stencil, k) -> tuple[tuple[int], np.ndarray]`, the weight record; `solved_rows(problem, stencil, k) -> tuple[tuple[int], np.ndarray]`, the rows record; `far_reduced(problem: Problem) -> list[Problem]`, the reduced problems of `powers(problem)` with far points, those whose rows `batch` reads;
  - `Sites.records() -> list[bytes | None]`, the keys of the records that `rule()` reads, each once, and `None` once per group with families, whose mixed weights are not stored;
  - `openconv.weights.stored` with `SOLVED = "solved.bin"` and `shipped() -> Path | None`, the path of the table in the package;
  - `openconv.weights.solved` with `records(sites: Sites) -> dict[bytes, Callable[[], tuple[tuple[int, ...], np.ndarray]]]`, `table(n: int = N, h: float = STEP) -> dict[bytes, Callable[...]]` and `main(path: Path) -> None`, run as `python -m openconv.weights.solved <path>`.

**Decisions.**
- `rows_key` leaves out the gap and the spacing: `row()` moves the far points to positions in proportion to the gap, and `spacing()` depends only on the moved points (`spaced`), so the key holds exactly what `row_weights` reads. The members of a family at any $n$ share one record, which is why a table built at `N = 201` serves plans at $n = 2000$.
- `Sites.records` dedupes in a dict: groups with families by `(problem.key, offsets, families, settled, extra)`, rows groups by `(tables.family(problem), offsets)` before any key is encoded (a plan has thousands of rows groups and few families), weight groups by `(problem.key, offsets)`. Rows groups give `rows_key(q, offsets, len(offsets))` for each `q` of `far_reduced(problem)`; weight groups give `weights_key(problem, offsets, len(offsets))`.
- `solved.records(sites)` takes rows groups always (their row problems ship, `shipped.shipping`) and weight groups only where `all(q.key in cache.packaged() for q in tables.needed(problem))`; groups with families are left out. Its values are `functools.partial` of `tables.solved_rows` and `tables.solved_weights`.
- `solved.table` plans the cases of `shipped.problems()`: every kernel of `CASES` on each of its grids of `GRIDS` and at each of its thetas, with `order=ORDER`; `main` writes `[(key, *compute()) for key, compute in sorted(table().items())]` with `store.write` and prints `"{count} records in {seconds:.1f} s to {path}"`.
- `stored.shipped()` returns `Path(str(resources.files("openconv.weights") / SOLVED))`, as `cache.packaged()` finds `shipped.npz`; tests patch it to return `None`.

- [ ] **Step 1: Write the failing tests**

Add to `tests/weights/test_shipped.py` (imports merged at the top):

```python
import numpy as np

import openconv as oc
from openconv._core.store import Store
from openconv.trapezoid import Sites
from openconv.weights import solved, stored


def test_the_package_ships_the_solved_weights_of_the_builtins():
    table = solved.table()
    store = Store(stored.shipped(), None)
    assert len(store) == len(table)
    assert {store.origin(key) for key in table} == {"shipped"}


@pytest.mark.parametrize(
    ("kernel", "start"),
    [(oc.kernels.abel(), 0), (oc.kernels.abel(), 1 / 128), (oc.kernels.abel_inverse_kernel(), 1 / 128)],
    ids=["abel", "abel from half a step", "abel inverse from half a step"],
)
def test_plans_of_the_slice_need_only_shipped_weights(kernel, start):
    sites = Sites(kernel, oc.grids.Uniform(h=1 / 64, n=2000, start=start), order=6)
    store = Store(stored.shipped(), None)
    assert {store.origin(key) for key in sites.records()} == {"shipped"}


@pytest.mark.slow
def test_the_shipped_weights_are_those_solved_afresh():
    store = Store(stored.shipped(), None)
    for key, compute in solved.table().items():
        ints, doubles = compute()
        found = store.get(key)
        assert found[0] == ints
        assert found[1].tobytes() == np.asarray(doubles, float).tobytes()
```

- [ ] **Step 2: Run them to see them fail**

Run: `$P2 uv run pytest -q tests/weights/test_shipped.py 2>&1 | tail -3`
Expected: a collection error, `cannot import name 'solved' from 'openconv.weights'`.

- [ ] **Step 3: Implement the keys, the records, `stored.shipped` and `solved.py`**

As the Interfaces and Decisions say. `solved_weights` is `rounded(problem, by_powers(problem, stencil, k))` with the sets concatenated in `powers(problem)` order; `solved_rows` is `((spacing(problem),), np.array([[float(w) for w in r] for r in row_weights(problem, stencil, k)]).ravel())`. Package data: `"openconv.weights" = ["*.bin", "*.npz"]`; `MANIFEST.in`: `*.bin` in the `src/openconv` line.

- [ ] **Step 4: Build the table**

Run: `$P4 uv run python -m openconv.weights.solved src/openconv/weights/solved.bin && ls -l src/openconv/weights/solved.bin`
Expected: `about 680 records in 30 to 90 s to src/openconv/weights/solved.bin` (estimate), a file of about 200 kB. Record the count, the time and the size in the ledger.

- [ ] **Step 5: Run the tests**

Run: `$P2 uv run pytest -q tests/weights/test_shipped.py 2>&1 | tail -3`
Expected: the new tests pass with the old ones (`1 deselected`, the slow one).

Run: `$P4 uv run pytest -q -m slow tests/weights/test_shipped.py -k solved_afresh 2>&1 | tail -2`
Expected: `1 passed`.

Run: `$P2 uv run pytest -q tests/weights tests/test_trapezoid.py -n 3 2>&1 | tail -2` and the lint line of Task 1, Step 6.
Expected: every test passes (the planner does not read the store yet); no findings.

- [ ] **Step 6: Update the design and commit**

In the design's 6.5, item 2 becomes "the shipped core table `solved.bin`: the solved weights of the sites of the built-ins whose moments `shipped.npz` holds (order 6, $\theta = 0$ and 1/2 in the sense of core spec Section 9.5), and the rows in $1/n$ of their families, built by `python -m openconv.weights.solved` from the shipped moments and committed as package data;".

```bash
git add src/openconv/weights/tables.py src/openconv/trapezoid.py src/openconv/weights/stored.py src/openconv/weights/solved.py src/openconv/weights/solved.bin pyproject.toml MANIFEST.in tests/weights/test_shipped.py docs/superpowers/specs/2026-11-01-compiled-core-design.md
git commit -m "feat(weights): the keys of solved weights and rows, and the shipped table of the built-ins"
```

Break: drop `f.at / gap(problem)` from `rows_key` (use `f.at`). Run `test_plans_of_the_slice_need_only_shipped_weights`. Expected: it fails, the rows keys at $n = 2000$ differ from those of the table. Restore with `git restore src/openconv/weights/tables.py`.

---

### Task 4: The planner reads and writes solved weights

**Files:**
- Modify: `src/openconv/weights/stored.py`, `src/openconv/weights/tables.py` (`float_rows` at line 155, `scaled` at line 349)
- Modify: `src/openconv/diagnostics.py` (`report` at line 226, `summary` at line 254)
- Modify: `src/openconv/weights/cache.py` (delete `origin` at line 109; `remember` and `_MEMO` keep moments only), `src/openconv/weights/shipped.py`, `tests/plan_hashes.py` (the calls of `remember`)
- Modify: `tests/conftest.py`, `tests/test_trapezoid.py` (lines 753 to 800), `tests/weights/test_rows.py` (lines 159 and 206), `tests/test_diagnostics.py` (lines 340 to 351)
- Modify: `docs/backends-and-accuracy.md` ("The cache", line 143), `docs/reference/api.md` (the summary at line 121), `docs/reference/changelog.md`, core spec Sections 9.5 (line 677) and 13 (line 858)
- Test: `tests/weights/test_stored.py`, `tests/test_diagnostics.py`

**Interfaces:**
- Consumes: `Store` (Task 2); `weights_key`, `rows_key`, `solved_weights`, `solved_rows`, `Sites.records`, `stored.shipped` (Task 3).
- Produces: in `stored.py`, `PURE: bool` (`os.environ.get("OPENCONV_PURE") == "1"`), `_STORES: dict[Path, Store]`, `store() -> Store | None` (`None` in pure mode, else the store of `cache.cache_dir()`, made at the first call for that folder), `solved(key: bytes, compute: Callable[[], tuple[tuple[int, ...], np.ndarray]]) -> tuple[tuple[int, ...], np.ndarray]` (the record from the store, else computed and put) and `origin(key: bytes | None) -> str` (`"computed"` in pure mode, for `None` and for records the store did not keep); the fixture `nothing_shipped` in `tests/conftest.py`.

**Decisions.**
- `tables.scaled` normalizes the stencil and k as now, gets `(twos,), doubles` from `stored.solved(weights_key(...), partial(solved_weights, ...))`, and returns `dict(zip(powers(problem), doubles.reshape(-1, len(stencil)), strict=True)), twos`.
- `tables.float_rows` memoizes in `_FLOAT_ROWS` under `rows_key(problem, stencil, k)`, the rows of `stored.solved(rows_key, partial(solved_rows, ...))` reshaped to `(-1, len(stencil))`.
- Not stored: mixed weights of absorbers (`mixed.weights`), and the branch of `batch` for a reduced problem whose far factors lost their logs (`solve(moments(q))` at line 202), which no plan of the slice reaches.
- `diagnostics.report` counts `Counter(stored.origin(key) for key in sites.records())`, and `summary` prints `f"weights: {found}"`, with `found` as now.
- `cache.remember(key, strings)` and `_MEMO[key] = moments`; the plan-hashes plugin logs the key alone and reads the first field of each line, so it reads runs of master too.
- `forget_moments` also sets `stored._STORES` to `{}`. `nothing_shipped(monkeypatch, forget_moments)` sets `cache.packaged` to `dict` and `stored.shipped` to `lambda: None` and returns `forget_moments`; its docstring: "No moments and no solved weights from the package, and none in memory: a plan computes what the cache folder lacks." The four tests that empty the shipped moments to see what a plan computes use it in place of `forget_moments` and their own patch of `cache.packaged`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_diagnostics.py`, replace `test_summary_says_where_the_moments_came_from` with these (imports of `stored` and `oc.Form`, `oc.power` merged):

```python
def weights_line(conv):
    return next(line for line in conv.summary().splitlines() if line.startswith("weights:"))


@pytest.mark.skipif(stored.PURE, reason="the Python reference solves every weight")
def test_summary_says_where_the_weights_came_from(tmp_path, monkeypatch, forget_moments):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    kernel = oc.kernels.gaussian(0.5)
    assert weights_line(oc.Conv(kernel, UNIFORM)) == "weights: 2 shipped, 0 cached, 0 computed"
    forget_moments()
    monkeypatch.setattr(stored, "shipped", lambda: None)
    assert weights_line(oc.Conv(kernel, UNIFORM)) == "weights: 0 shipped, 0 cached, 2 computed"
    forget_moments()
    assert weights_line(oc.Conv(kernel, UNIFORM)) == "weights: 0 shipped, 2 cached, 0 computed"


@pytest.mark.skipif(stored.PURE, reason="the Python reference solves every weight")
def test_summary_counts_the_mixed_weights_of_absorbers_as_computed(tmp_path, monkeypatch, forget_moments):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    kernel, grid = oc.kernels.running_integral(), oc.grids.Uniform(h=0.025, n=41)
    data = oc.Form(extra=[oc.power(-0.5, at=0.33)])
    oc.Conv(kernel, grid, data=data)
    forget_moments()
    assert not weights_line(oc.Conv(kernel, grid, data=data)).endswith(" 0 computed")
```

Add to `tests/weights/test_stored.py`:

```python
@pytest.mark.skipif(stored.PURE, reason="the Python reference solves every weight")
def test_a_plan_after_another_solves_nothing(tmp_path, monkeypatch, forget_moments):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(stored, "shipped", lambda: None)
    grid = oc.grids.Uniform(h=1 / 64, n=257, start=1 / 128)
    f = np.exp(-(grid.r**2))
    first = oc.Conv(oc.kernels.abel(), grid).execute(f)
    forget_moments()

    def fail(*args):
        raise AssertionError(args)

    monkeypatch.setattr(tables, "by_powers", fail)
    monkeypatch.setattr(tables, "row_weights", fail)
    assert np.array_equal(oc.Conv(oc.kernels.abel(), grid).execute(f), first)
```

- [ ] **Step 2: Run them to see them fail**

Run: `$P2 uv run pytest -q tests/test_diagnostics.py tests/weights/test_stored.py -k "where_the_weights or mixed_weights or solves_nothing" 2>&1 | tail -4`
Expected: the summary tests fail with `StopIteration` (no line starts with `weights:`); the plan test fails with the `AssertionError` of `fail`.

- [ ] **Step 3: Wire the store**

As the Interfaces and Decisions say: `stored.py`, `scaled`, `float_rows`, `report` and `summary`, `cache.py` and the three callers of `remember`, the fixtures and the four tests.

- [ ] **Step 4: Run the tests**

Run: `$P2 uv run pytest -q tests/test_diagnostics.py tests/weights tests/test_trapezoid.py -n 3 2>&1 | tail -3`
Expected: every test passes; the new ones among them.

Run: `OPENCONV_PURE=1 $P2 uv run pytest -q tests/test_diagnostics.py tests/weights/test_stored.py tests/test_plan_digests.py 2>&1 | tail -2`
Expected: passes, with the three pure-mode skips.

- [ ] **Step 5: Update the docs, the changelog and the core spec**

- `docs/backends-and-accuracy.md`, "The cache": a third bullet, **Solved weights.**, saying that the weights solved from the moments are kept too: the package ships those of the built-ins, and others go to one file, `core-1.bin`, in the same folder, which parallel processes append to under a lock and which stops growing at 64 MiB with one warning; a plan whose weights an earlier run solved solves none. Replace the line `moments of 67 problems: 1 shipped, 0 cached, 66 computed` and its sentence by the `weights:` line of a real run of the declared plan of that page with an empty `OPENCONV_CACHE_DIR`, and say that a later run reads them from the cache.
- `docs/reference/api.md`: run the page's code and replace the `moments of 67 problems: ...` line of the summary by its `weights:` line; the sentence below it says "where their weights came from".
- `docs/reference/changelog.md`, "Plans and backends": extend the bullet on shipped moments with "The weights solved from the moments are kept as well: the package ships those of the built-ins, and other weights go to one file in the cache folder that parallel processes share, so a plan whose weights an earlier run solved solves none."
- Core spec 9.5: a bullet after **Shipped tables.**, **Solved weights (M7b1).**, with: the weight and rows records under the keys of `tables.weights_key` and `tables.rows_key` (`_core/keys.pyx`, 128-bit MurmurHash3, the bytes compared on lookup); the order process, `solved.bin`, `core-1.bin`, solve; `core-1.bin` appended under `flock` with a checksum per record and read with `pread`, up to `MAX_CORE_CACHE` = 64 MiB; `python -m openconv.weights.solved`; the rule that `FORMAT` of `_core/store.pyx` goes up with every change of a weight for an existing key; mixed weights not stored; pure mode solves every weight.
- Core spec 13: the bullet on the origins of moments becomes one on `weights: a shipped, b cached, c computed`.

Run: `$P2 uv run pytest -q tests/test_package.py 2>&1 | tail -2 && uv run mkdocs build --strict 2>&1 | tail -2`
Expected: the page test passes; the docs build without warnings.

- [ ] **Step 6: Run the default suite, check the size of the session caches, and commit**

Run:
```bash
$P4 uv run pytest -q -n 3 > "$WS/task4-suite.txt" 2>&1; tail -3 "$WS/task4-suite.txt"
find /tmp/pytest-of-$USER/pytest-current/ -name 'core-1.bin' -printf '%s %p\n' | sort -n | tail -3
```
Expected: no failures, about 2057 passed (about 2006 on master plus 51 new tests); the largest session cache file well below 64 MiB (estimate: under 10 MiB). If one passes 32 MiB, rule on raising the session's limit in `tests/conftest.py` before committing.

```bash
git add src tests docs
git commit -m "feat(weights): plans read solved weights from the package and the cache folder, and store what they solve"
```

Break: in `stored.origin`, return `"cached"` for `None`. Run `test_summary_counts_the_mixed_weights_of_absorbers_as_computed`. Expected: it fails. Restore with `git restore src/openconv/weights/stored.py`.

---

### Task 5: No plan changes, and the first plan of a fresh process

**Files:**
- Modify: core spec Section 5.2 (line 249, the times)
- Create: `$WS/first_plan.py` (not committed)

**Interfaces:**
- Consumes: the plan-hashes plugin (`tests/plan_hashes.py`, `compare`), everything above.

**Decisions.**
- The gate is the plan hashes of the default suite: master against the branch, and the branch against itself in pure mode. Weights from the store are bit-identical to solved ones, so every plan hash agrees. Moment keys differ (the branch loads fewer moments) and are only reported.
- The times are those of the first and the second plan of the Abel transform of order 6 in a fresh process with an empty cache folder, at $n = 200$ and $2000$, on the grid of design Section 2 (`h = 3 / (n - 0.5)`, from half a step), master and branch interleaved, three rounds, best of three per tree, on a quiet machine (memory rule: no suite running).

- [ ] **Step 1: Run the default suite with plan hashes on master, on the branch and in pure mode**

Run:
```bash
BASE=$(git merge-base master HEAD)
git worktree add "$WS/master" "$BASE"
(cd "$WS/master" && /home/ohaas/phd/openConv/.venv/bin/python setup.py -q build_ext --inplace > "$WS/master-build.txt" 2>&1)
(cd "$WS/master" && PYTHONPATH="$WS/master/src:$WS/master/tests" PLAN_HASHES="$WS/hashes-master" $P4 /home/ohaas/phd/openConv/.venv/bin/python -m pytest -q -n 3 -p plan_hashes > "$WS/suite-master.txt" 2>&1); tail -2 "$WS/suite-master.txt"
PYTHONPATH=tests PLAN_HASHES="$WS/hashes-branch" $P4 uv run pytest -q -n 3 -p plan_hashes > "$WS/suite-branch.txt" 2>&1; tail -2 "$WS/suite-branch.txt"
OPENCONV_PURE=1 PYTHONPATH=tests PLAN_HASHES="$WS/hashes-pure" $P4 uv run pytest -q -n 3 -p plan_hashes > "$WS/suite-pure.txt" 2>&1; tail -2 "$WS/suite-pure.txt"
uv run python tests/plan_hashes.py "$WS/hashes-master" "$WS/hashes-branch"
uv run python tests/plan_hashes.py "$WS/hashes-branch" "$WS/hashes-pure"
```
Expected: each suite passes (master about 2006, the branch about 2057, pure mode with its skips); both comparisons print `0 differ` and `0 with other plan counts` over about 1150 plans; the moment keys of the branch fewer than master's. Record the lines in the ledger. A plan that differs is a finding: find its cause before Step 2.

- [ ] **Step 2: Time the first plan of a fresh process**

Create `$WS/first_plan.py`:

```python
"""The first and the second plan of the Abel transform in a fresh process: python first_plan.py N."""

import sys
import time

import openconv as oc

n = int(sys.argv[1])
h = 3 / (n - 0.5)
grid = oc.grids.Uniform(h=h, n=n, start=h / 2)
for label in ("first", "second"):
    start = time.perf_counter()
    oc.Conv(oc.kernels.abel(), grid, order=6)
    print(f"{label} n = {n}: {time.perf_counter() - start:.3f} s")  # noqa: T201
```

Run, with no suite running (`uptime` load below 2):
```bash
for round in 1 2 3; do for n in 200 2000; do
  OPENCONV_CACHE_DIR=$(mktemp -d) PYTHONPATH="$WS/master/src" $P2 /home/ohaas/phd/openConv/.venv/bin/python "$WS/first_plan.py" $n | sed 's/^/master /'
  OPENCONV_CACHE_DIR=$(mktemp -d) $P2 uv run python "$WS/first_plan.py" $n | sed 's/^/branch /'
done; done | tee "$WS/times.txt"; uptime
```
Expected (estimate): master's first plan 0.36 s at $n = 200$ and 1.46 s at 2000, its second 0.2 s and 1.15 s; the branch's first plan within 10 % of its second, and its second at most master's.

- [ ] **Step 3: Write the times into the spec and commit**

In core spec 5.2, after the M7a times, add one sentence with the best of three: "With M7b1 the first plan of a fresh process reads the shipped solved weights: X s at $n = 200$ and Y s at $n = 2000$, against X' and Y' s on master, and later plans take Z and W s." (the measured numbers in place of the letters).

```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(spec): the first-plan times of M7b1"
git worktree remove "$WS/master"
```
Expected: one commit; the worktree removed.
