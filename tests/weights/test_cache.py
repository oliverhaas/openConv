"""The moment cache (spec Section 9.5): files named by the problem's key, memory, atomic writes, parallel prefetch."""

import contextlib
import os
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import platformdirs
import pytest

from openconv.weights import Earlier, Factor, Problem, cache, compute, moments, prefetch, routes
from openconv.weights.routes import COUNT

PROBLEM = Problem(Factor(Fraction(-1, 2)), Fraction(1, 2))
NOT_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root reads and enters anything")


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """An empty cache directory, an empty memory and no shipped moments."""
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "packaged", dict)
    return tmp_path


def filled(folder, problem):
    """Moments filled in a worker process, whose environment is the one it started with."""
    os.environ["OPENCONV_CACHE_DIR"] = folder
    return [str(z) for z in moments(problem)]


def test_moments_go_to_a_file_named_by_the_key(fresh):
    assert list(moments(PROBLEM)) == compute(PROBLEM)
    assert [p.name for p in fresh.iterdir()] == [f"{PROBLEM.key}.npy"]


@pytest.mark.usefixtures("fresh")
def test_moments_reload_from_the_file_bit_for_bit(monkeypatch):
    first = moments(PROBLEM)
    monkeypatch.setattr(cache, "_MEMO", {})
    assert moments(PROBLEM) == first


def test_memory_answers_before_the_files(fresh):
    first = moments(PROBLEM)
    (fresh / f"{PROBLEM.key}.npy").unlink()
    assert moments(PROBLEM) is first


@pytest.mark.usefixtures("fresh")
def test_changing_the_moments_one_got_leaves_those_in_memory():
    got: Any = moments(PROBLEM)  # as an untyped caller holds them
    with contextlib.suppress(TypeError):
        got[0] = 12345
    assert list(moments(PROBLEM)) == compute(PROBLEM)


def test_prefetch_fills_the_cache(fresh):
    problems = [Problem(Factor(Fraction(-1, 2)), Fraction(i, 4)) for i in range(4)]
    prefetch(problems, workers=2)
    assert {p.name for p in fresh.iterdir()} == {f"{p.key}.npy" for p in problems}
    assert all(list(moments(p)) == compute(p) for p in problems)


def test_processes_that_fill_the_same_key_at_once_leave_one_good_file(fresh):
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(filled, [str(fresh)] * 8, [PROBLEM] * 8))
    assert all(r == results[0] for r in results)
    assert [p.name for p in fresh.iterdir()] == [f"{PROBLEM.key}.npy"]
    assert [str(z) for z in moments(PROBLEM)] == results[0]  # from the file, since a damaged file warns


@pytest.mark.parametrize(
    "locked",
    [False, pytest.param(True, marks=NOT_ROOT)],
    ids=["under a file", "in a locked folder"],
)
def test_an_unwritable_cache_keeps_the_moments_in_memory(tmp_path, monkeypatch, locked):
    parent = tmp_path / "parent"
    if locked:
        parent.mkdir(mode=0)
    else:
        parent.write_text("")
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(parent / "cache"))
    monkeypatch.setattr(cache, "_MEMO", {})
    try:
        with pytest.warns(UserWarning, match="in memory only"):
            assert list(moments(PROBLEM)) == compute(PROBLEM)
    finally:
        parent.chmod(0o700)


@NOT_ROOT
def test_a_cache_folder_that_refuses_files_warns_in_the_same_words_for_every_problem(tmp_path, monkeypatch):
    """The text names the folder and the cause, not the random file, so the default filter warns once."""
    folder = tmp_path / "cache"
    folder.mkdir(mode=0o555)
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(folder))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "packaged", dict)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for problem in (PROBLEM, Problem(Factor(Fraction(-1, 3)), Fraction(1, 3))):
                moments(problem)
    finally:
        folder.chmod(0o700)
    assert [str(w.message) for w in caught] == [
        f"openconv keeps its moments in memory only, since {folder} is not writable: Permission denied",
    ] * 2


def zeroed(path):
    """The header kept and zeros for the data: a file whose data never reached the disk."""
    n = np.load(path).nbytes
    path.write_bytes(path.read_bytes()[:-n] + bytes(n))


DAMAGE = [
    pytest.param(lambda path: path.write_bytes(b""), id="empty"),
    pytest.param(lambda path: path.write_bytes(path.read_bytes()[:-100]), id="truncated"),
    pytest.param(zeroed, id="zeroed"),
    pytest.param(
        lambda path: path.write_bytes(path.read_bytes().replace(b"}", b" ", 1)),
        id="header without its brace",
    ),
    pytest.param(lambda path: path.chmod(0), id="unreadable", marks=NOT_ROOT),
    pytest.param(lambda path: np.save(path, np.load(path)[:3]), id="too few moments"),
    pytest.param(lambda path: np.save(path, np.zeros(COUNT)), id="numbers, not strings"),
    pytest.param(lambda path: np.save(path, np.full(COUNT, "nan")), id="not finite"),
]


@pytest.mark.parametrize("damage", DAMAGE)
def test_a_damaged_cache_file_is_computed_again(fresh, monkeypatch, damage):
    first = moments(PROBLEM)
    path = fresh / f"{PROBLEM.key}.npy"
    damage(path)
    monkeypatch.setattr(cache, "_MEMO", {})
    with pytest.warns(UserWarning, match="could not read"):
        assert moments(PROBLEM) == first
    assert np.load(path).shape == (COUNT,)


def test_cache_files_follow_the_umask(fresh):
    old = os.umask(0o022)
    try:
        moments(PROBLEM)
    finally:
        os.umask(old)
    assert (fresh / f"{PROBLEM.key}.npy").stat().st_mode & 0o777 == 0o644


def test_prefetch_keeps_what_it_found_before_a_failure(fresh):
    good = Problem(Factor(Fraction(-1, 3)), Fraction(1, 3))
    wide = Earlier(Factor(Fraction(-1, 2), -30), (1, -1), range(-10, 11))  # 21 nodes, but COUNT moments
    bad = Problem(Factor(Fraction(-1, 2)), earlier=(wide,))
    with pytest.raises(ValueError, match=r"k must lie in 1\.\.20"):
        prefetch([good, bad], workers=1)
    assert (fresh / f"{good.key}.npy").exists()


def test_the_cache_defaults_to_the_user_cache_directory(monkeypatch):
    monkeypatch.delenv("OPENCONV_CACHE_DIR")
    assert cache.cache_dir() == Path(platformdirs.user_cache_dir("openconv"))


def run_script(folder, text):
    """Runs the text as a script in a fresh interpreter, with its cache in the folder."""
    script = folder / "script.py"
    script.write_text(text)
    env = {**os.environ, "OPENCONV_CACHE_DIR": str(folder / "cache")}
    return subprocess.run(  # noqa: S603
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )


def test_prefetch_from_a_script_without_a_main_guard_names_the_fix(tmp_path):
    run = run_script(
        tmp_path,
        "from openconv.weights import Factor, Problem, prefetch\nprefetch([Problem(Factor(-0.5), 0.25)], workers=1)\n",
    )
    assert run.returncode != 0
    assert 'if __name__ == "__main__":' in run.stderr.splitlines()[-1]


@pytest.mark.usefixtures("fresh")
def test_prefetch_names_a_worker_that_died_as_a_cause_too(monkeypatch):
    """A worker killed for lack of memory breaks the pool as a script without a main guard does."""

    class Broken(ProcessPoolExecutor):
        def submit(self, *_args, **_kwargs):
            raise BrokenProcessPool("A child process terminated abruptly")

    monkeypatch.setattr(cache, "ProcessPoolExecutor", Broken)
    with pytest.raises(RuntimeError, match="a worker died, for example killed for lack of memory"):
        prefetch([PROBLEM], workers=1)


def test_prefetch_runs_while_another_thread_holds_the_lock(tmp_path):
    """prefetch does not fork, even with fork as the start method: a forked worker would start with the lock held
    by a thread it does not have, and wait for it forever."""
    run = run_script(
        tmp_path,
        "import multiprocessing\n"
        "import threading\n"
        "import time\n"
        "from openconv.weights import Factor, Problem, prefetch\n"
        "from openconv.weights.routes import LOCK\n"
        "\n"
        "def hold(held):\n"
        "    with LOCK:\n"
        "        held.set()\n"
        "        time.sleep(3)\n"
        "\n"
        'if __name__ == "__main__":\n'
        '    multiprocessing.set_start_method("fork", force=True)\n'
        "    held = threading.Event()\n"
        "    threading.Thread(target=hold, args=(held,)).start()\n"
        "    held.wait()\n"
        "    prefetch([Problem(Factor(-0.5), 0.25)], workers=1)\n",
    )
    assert run.returncode == 0, run.stderr


def test_reference_computes_the_moments_in_mpmath(monkeypatch):
    problem = Problem(
        Factor(Fraction(-1, 2), logs=1),
        Fraction(1, 2),
        (1,),
        outside=(Factor(Fraction(-1, 2), -5, logs=2),),
    )
    before = routes.COMPILED
    monkeypatch.setattr(routes, "COMPILED", False)
    want = cache.work(problem)
    monkeypatch.undo()
    assert cache.reference(problem) == want
    assert before == routes.COMPILED
