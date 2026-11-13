import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest

import openconv as oc
from openconv._core.keys import MAX_KEY, decode, encode, hash128
from openconv._core.store import FILE, FORMAT, MAX_CORE_CACHE, MAX_DOUBLES, MAX_INTS, Store, write
from openconv.trapezoid import Sites
from openconv.weights import shipped, stored, tables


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


def test_decode_reads_back_what_encode_writes():
    value = ("later", ("-1/2", "0", 1, False), ((("3", (1, -1), (-1, 0, 2), 3, ("problem", "ab")),),), (), True)
    assert repr(decode(encode(value))) == repr(value)


@pytest.mark.parametrize("data", [b"\x09", b"\x01\x02\x00\x00\x00\x03", encode(("a",)) + b"\x04"])
def test_decode_refuses_bytes_that_encode_cannot_write(data):
    with pytest.raises(ValueError, match="not the bytes of a key"):
        decode(data)


def test_hash128_of_no_bytes_is_zero():
    assert hash128(b"") == (0, 0)


def test_hash128_is_murmur3_x64_128_by_the_smhasher_verification():
    hashes = b"".join(h.to_bytes(8, "little") for i in range(256) for h in hash128(bytes(range(i)), 256 - i))
    assert hash128(hashes)[0] & 0xFFFFFFFF == 0x6384BA69


def test_the_canons_of_the_shipped_problems_encode_apart():
    canons = {q.canon() for q in shipped.problems().values()}
    assert len({encode(c) for c in canons}) == len(canons)


def record(i, n=3):
    return f"key{i}".encode(), (i, -i), np.arange(n) + i / 7


def size(key, ints, doubles):
    return 24 + 8 * -(-len(key) // 8) + 8 * (len(ints) + len(doubles))


def found(store, key):
    values = store.get(key)
    assert values is not None
    return values


def put(store, records):
    for r in records:
        store.put(*r)


def test_a_record_put_is_found_with_its_values_and_origin(tmp_path):
    store = Store(None, tmp_path)
    key, ints, doubles = record(1)
    assert store.get(key) is None
    store.put(key, ints, doubles)
    values = found(store, key)
    assert values[0] == ints
    assert np.array_equal(values[1], doubles)
    assert store.origin(key) == "computed"
    assert store.origin(b"other") is None


def test_a_fresh_store_reads_the_records_of_the_file_as_cached(tmp_path):
    Store(None, tmp_path).put(*record(1))
    store = Store(None, tmp_path)
    key, ints, _ = record(1)
    assert found(store, key)[0] == ints
    assert store.origin(key) == "cached"


def test_a_store_finds_a_record_that_another_store_appended(tmp_path):
    reader, writer = Store(None, tmp_path), Store(None, tmp_path)
    key, ints, _ = record(1)
    assert reader.get(key) is None
    writer.put(*record(1))
    assert found(reader, key)[0] == ints
    assert reader.origin(key) == "cached"


def test_a_store_reads_a_file_that_shrank_again_from_its_start(tmp_path):
    first = Store(None, tmp_path)
    put(first, [record(i) for i in range(3)])
    (tmp_path / FILE).unlink()
    Store(None, tmp_path).put(*record(9))
    assert found(first, record(9)[0])[0] == record(9)[1]


def test_a_file_written_again_under_the_same_inode_keeps_the_records_of_others(tmp_path):
    first = Store(None, tmp_path)
    put(first, [record(i) for i in range(3)])
    (tmp_path / FILE).write_bytes(b"")
    put(Store(None, tmp_path), [record(i, 9) for i in range(10, 20)])
    first.put(*record(30))
    store = Store(None, tmp_path)
    assert all(store.get(record(i)[0]) is not None for i in [*range(10, 20), 30])


def test_what_ships_is_read_in_pure_mode_too(monkeypatch):
    sites = Sites(oc.kernels.abel(), shipped.GRIDS["uniform"](shipped.N, shipped.STEP), order=shipped.ORDER)
    g = next(g for g in sites.groups.values() if g.rows)
    key = tables.rows_key(tables.far_reduced(g.problem)[0], g.offsets, len(g.offsets))
    monkeypatch.setattr(stored, "PURE", True)
    assert stored.store() is None
    assert stored.ships(key)
    assert not stored.ships(b"no such key")


def test_shipped_records_win_over_the_file_and_over_put(tmp_path):
    key, ints, doubles = record(1)
    write(tmp_path / "solved.bin", [(key, ints, doubles)])
    Store(None, tmp_path / "cache").put(key, (0,), np.zeros(2))
    store = Store(tmp_path / "solved.bin", tmp_path / "cache")
    store.put(key, (9,), np.ones(2))
    assert found(store, key)[0] == ints
    assert store.origin(key) == "shipped"


def test_a_torn_record_is_a_miss_and_the_next_put_cuts_it_off(tmp_path):
    records = [record(i) for i in range(3)]
    put(Store(None, tmp_path), records)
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
    put(Store(None, tmp_path), records)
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
    assert all(found(store, b"own3-%d" % i)[0] == (i,) for i in range(200))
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
        return all(found(store, r[0])[0] == r[1] for r in mine)

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(work, range(8)))
    every = [record(100 * t + i) for t in range(8) for i in range(50)] + [record(1000 + i) for i in range(10)]
    assert (tmp_path / FILE).stat().st_size == 16 + sum(size(*r) for r in every)


def test_the_file_stops_at_its_limit_with_one_warning_and_the_store_keeps_the_rest_in_memory(tmp_path):
    records = [record(i) for i in range(4)]
    store = Store(None, tmp_path, limit=16 + 2 * size(*records[0]))
    put(store, records[:2])
    with pytest.warns(UserWarning, match="reached its limit") as caught:
        put(store, records[2:])
    assert len(caught) == 1
    assert found(store, records[3][0])[0] == records[3][1]
    assert store.origin(records[3][0]) == "computed"
    assert (tmp_path / FILE).stat().st_size == 16 + 2 * size(*records[0])
    assert Store(None, tmp_path).get(records[3][0]) is None


@pytest.mark.skipif(stored.PURE, reason="the Python reference solves every weight")
@pytest.mark.usefixtures("forget_moments")
def test_a_plan_after_the_file_filled_plans_in_the_core(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    with pytest.warns(UserWarning, match="reached its limit"):
        put(Store(None, tmp_path, limit=2**20), [record(i, n=1000) for i in range(140)])
    full = Store(None, tmp_path, limit=2**20)
    monkeypatch.setattr(stored, "store", lambda: full)
    grid = oc.grids.Uniform(h=1 / 64, n=257, start=1 / 128)
    with pytest.warns(UserWarning, match="reached its limit"):
        oc.Conv(oc.kernels.abel(), grid)
    assert "planner: core" in oc.Conv(oc.kernels.abel(), grid).summary()


def test_a_store_without_a_folder_stops_at_its_limit_with_one_warning():
    records = [record(i) for i in range(4)]
    store = Store(None, None, limit=2 * size(*records[0]))
    put(store, records[:2])
    with pytest.warns(UserWarning, match="no more solved weights in memory") as caught:
        put(store, records[2:])
    assert len(caught) == 1
    assert store.get(records[1][0]) is not None
    assert store.get(records[2][0]) is None


def test_a_folder_that_is_not_writable_keeps_the_records_in_memory(tmp_path):
    folder = tmp_path / "file"
    folder.write_text("")
    store = Store(None, folder)
    with pytest.warns(UserWarning, match="in memory only") as caught:
        put(store, [record(1), record(2)])
    assert len(caught) == 1
    assert found(store, record(2)[0])[0] == record(2)[1]


def test_a_cache_file_that_is_a_link_is_not_written_through(tmp_path):
    target = tmp_path / "target"
    target.write_bytes(b"precious")
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / FILE).symlink_to(target)
    store = Store(None, tmp_path / "cache")
    with pytest.warns(UserWarning, match="in memory only"):
        store.put(*record(1))
    assert target.read_bytes() == b"precious"
    assert found(store, record(1)[0])[0] == record(1)[1]


def test_the_cache_file_follows_the_umask(tmp_path):
    old = os.umask(0o002)
    try:
        Store(None, tmp_path).put(*record(1))
    finally:
        os.umask(old)
    assert (tmp_path / FILE).stat().st_mode & 0o777 == 0o664


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes read-only files")
def test_a_read_only_cache_file_still_gives_its_records(tmp_path):
    Store(None, tmp_path).put(*record(1))
    (tmp_path / FILE).chmod(0o444)
    store = Store(None, tmp_path)
    assert found(store, record(1)[0])[0] == record(1)[1]
    assert store.origin(record(1)[0]) == "cached"
    with pytest.warns(UserWarning, match="in memory only"):
        store.put(*record(2))
    assert found(store, record(2)[0])[0] == record(2)[1]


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
    second = oc.Conv(oc.kernels.abel(), grid).execute(f)  # the core's plan, equal to the Python one up to rounding
    np.testing.assert_allclose(second, first, rtol=0, atol=1e-12 * np.abs(first).max())


@pytest.mark.skipif(stored.PURE, reason="the Python reference solves every weight")
def test_a_python_plan_puts_its_records_into_the_store_of_each_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(stored, "shipped", lambda: None)
    grid = oc.grids.Uniform(h=1 / 64, n=60, start=0.5 / 64)
    for folder in ("first", "second"):
        monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path / folder))
        sites = Sites(oc.kernels.abel(), grid, order=6)
        sites.rule()
    rows = [g for g in sites.groups.values() if g.rows]
    spacings = {tables.spacing_key(g.problem) for g in rows}
    keys = spacings | {
        tables.rows_key(q, g.offsets, len(g.offsets)) for g in rows for q in tables.far_reduced(g.problem)
    }
    into = stored.store()
    assert rows
    assert into is not None
    assert {into.origin(key) for key in keys} == {"computed"}
    assert all(found is not None and found[1].size == 0 for found in map(into.get, spacings))


@pytest.mark.skipif(stored.PURE, reason="the Python reference solves every weight")
def test_a_family_stores_the_weights_of_its_near_reduced_problems(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(stored, "shipped", lambda: None)
    sites = Sites(oc.kernels.logarithmic(), oc.grids.Uniform(h=1 / 64, n=300), order=6)
    sites.rule()
    near = [(q, g.offsets) for g in sites.groups.values() if g.rows for q in tables.near_reduced(g.problem)]
    keys = {tables.weights_key(q, offsets, len(offsets)) for q, offsets in near}
    into = stored.store()
    assert any(q.kind == "boundary" and not q.product for q, _ in near)
    assert into is not None
    assert keys <= set(sites.records())
    assert {into.origin(key) for key in keys} == {"computed"}


def test_a_python_plan_reads_each_spacing_record_once(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    keys, solved = [], stored.solved

    def counted(key, compute):
        keys.append(key)
        return solved(key, compute)

    monkeypatch.setattr(stored, "solved", counted)
    oc.Conv(oc.kernels.cormack(2), oc.grids.Uniform(h=1 / 200, n=200), order=6)
    spacings = [key for key in keys if b"spacing" in key]
    assert spacings
    assert len(spacings) == len(set(spacings))


def test_the_shipped_table_holds_the_spacings_of_the_builtins():
    sites = Sites(oc.kernels.abel(), oc.grids.Uniform(h=1 / 64, n=60, start=0.5 / 64), order=6)
    table = Store(stored.shipped(), None)
    keys = {tables.spacing_key(g.problem) for g in sites.groups.values() if tables.far_points(g.problem)}
    assert keys
    assert all(table.get(key) is not None for key in keys)
