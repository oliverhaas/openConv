"""The moments that ship with the package (spec Section 9.5): what they hold, how they load, and their values."""

import warnings
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

import openconv as oc
from openconv._core.store import Store
from openconv.trapezoid import Sites
from openconv.weights import Factor, Problem, cache, compute, moments, prefetch, shipped, solved, stored, tables

ABEL = Problem(Factor(Fraction(-1, 2)), Fraction(1, 2), (1,))  # the point of Abel's kernel at y


def fail(problem):
    raise AssertionError(f"computed the moments of {problem}")


def test_the_package_ships_the_problems_of_the_built_ins():
    """A change to the keys or to the problems needs a new archive: python -m openconv.weights.shipped."""
    assert set(cache.packaged()) == set(shipped.problems())


@pytest.mark.parametrize(("n", "h"), [(65, 1 / 4), (97, 1 / 16), (161, 1 / 128), (641, 1 / 32)])
def test_grids_of_other_sizes_and_steps_need_no_other_problems(n, h):
    assert set(shipped.problems(n, h)) <= set(cache.packaged())


def test_shipped_moments_load_without_computing_or_files(tmp_path, monkeypatch):
    want = compute(ABEL)
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "work", fail)
    prefetch([ABEL])  # its processes would compute, and store a file
    assert list(moments(ABEL)) == want
    assert not any(tmp_path.iterdir())


def truncated(path):
    np.savez_compressed(path, keys=np.array([ABEL.key], dtype="S"), moments=np.array([["1"] * 20], dtype="S"))
    path.write_bytes(path.read_bytes()[:-50])


def corrupt(path):
    np.savez_compressed(path, keys=np.array([ABEL.key], dtype="S"), moments=np.array([["1"] * 20], dtype="S"))
    data = path.read_bytes()
    path.write_bytes(data[:40] + bytes(50) + data[90:])


def uncompressed(path):
    """The archive as np.savez writes it, without compression, with a keys.npy longer than the 4 kB that zipfile
    reads ahead."""
    np.savez(path, keys=np.array([ABEL.key] * 100, dtype="S"), moments=np.array([["1"] * 20] * 100, dtype="S"))
    return path


def entry(path, field, value):
    """A byte of the first entry of the central directory set: 8 holds its flags, whose bit 0 marks it encrypted,
    and 10 its compression method."""
    data = bytearray(path.read_bytes())
    data[data.index(b"PK\x01\x02") + field] = value
    path.write_bytes(data)


DAMAGE = [
    pytest.param(lambda _: None, id="missing"),
    pytest.param(lambda path: path.write_bytes(b""), id="empty"),
    pytest.param(truncated, id="truncated"),
    pytest.param(corrupt, id="corrupt"),
    pytest.param(lambda path: np.savez_compressed(path, moments=np.zeros(3)), id="without keys"),
    pytest.param(
        lambda path: uncompressed(path).write_bytes(path.read_bytes().replace(b"}", b" ", 1)),
        id="header without its brace",
    ),
    pytest.param(lambda path: entry(uncompressed(path), 8, 1), id="marked encrypted"),
    pytest.param(lambda path: entry(uncompressed(path), 10, 99), id="unknown compression"),
]


@pytest.mark.parametrize("damage", DAMAGE)
def test_a_package_without_its_moments_computes_them(tmp_path, monkeypatch, damage):
    """It warns once (spec 13): the process reads the archive once, at the first moments it needs."""
    want = compute(ABEL)
    damage(tmp_path / cache.SHIPPED)
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "resources", SimpleNamespace(files=lambda _: tmp_path))
    cache.packaged.cache_clear()
    try:
        with pytest.warns(UserWarning, match="could not read"):
            assert list(moments(ABEL)) == want
        monkeypatch.setattr(cache, "_MEMO", {})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert list(moments(ABEL)) == want
    finally:
        cache.packaged.cache_clear()


def test_the_shipped_moments_are_finite():
    """The slow and publish workflows compute them afresh: here every value of the archive is a finite number."""
    values = [float(s) for found in cache.packaged().values() for s in found]
    assert np.all(np.isfinite(values))


@pytest.mark.slow
def test_the_shipped_moments_are_those_computed_afresh():
    """About a thousand problems: 95 s on 16 processes."""
    found = shipped.problems()
    with ProcessPoolExecutor(mp_context=cache.START) as pool:
        strings = dict(zip(found, pool.map(cache.reference, found.values()), strict=True))
    archive = cache.packaged()
    assert all([s.decode() for s in archive[key]] == strings[key] for key in found)


def test_the_package_ships_the_solved_weights_of_the_builtins():
    table = solved.table()
    store = Store(stored.shipped(), None)
    assert len(store) == len(table)
    assert {store.origin(key) for key in table} == {"shipped"}


@pytest.mark.parametrize(
    ("kernel", "start"),
    [
        (oc.kernels.abel(), 0),
        (oc.kernels.abel(), 1 / 128),
        (oc.kernels.abel_inverse_kernel(), 1 / 128),
        (oc.kernels.logarithmic(), 0),
        (oc.kernels.logarithmic(), 1 / 128),
    ],
    ids=[
        "abel",
        "abel from half a step",
        "abel inverse from half a step",
        "logarithmic",
        "logarithmic from half a step",
    ],
)
def test_plans_of_the_slice_need_only_shipped_weights(kernel, start):
    sites = Sites(kernel, oc.grids.Uniform(h=1 / 64, n=2000, start=start), order=6)
    store = Store(stored.shipped(), None)
    assert {key and store.origin(key) for key in sites.records()} == {"shipped"}


def test_the_shipped_weights_are_those_solved_afresh():
    store = Store(stored.shipped(), None)
    for key, work in solved.table().items():
        ints, doubles = work()
        found = store.get(key)
        assert found is not None
        assert found[0] == ints
        assert found[1].tobytes() == np.asarray(doubles, float).tobytes()


def test_the_table_lists_the_rows_of_a_family_of_one_site():
    """A family of one site takes the weights of its own problem, but the table ships its rows, which serve every
    grid (spec 9.3)."""
    h = 1 / 100
    sites = Sites(oc.kernels.abel(), oc.grids.Uniform(h=h, n=101), data=oc.Form(oc.power(-0.5, at=0.5 + h / 4)))
    found = solved.records(sites)
    lone = [g for g in sites.groups.values() if g.direct]
    assert lone
    for g in lone:
        assert all(tables.rows_key(q, g.offsets, len(g.offsets)) in found for q in tables.far_reduced(g.problem))
        assert tables.direct_key(g.problem, g.offsets, len(g.offsets)) not in found
