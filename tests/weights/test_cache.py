"""The moment cache (spec Section 9.5): files named by the problem's key, memory, atomic writes, parallel prefetch."""

import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import platformdirs
import pytest

from openconv.weights import Factor, Problem, cache, compute, moments, prefetch

PROBLEM = Problem(Factor(Fraction(-1, 2)), Fraction(1, 2))


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """An empty cache directory and an empty memory."""
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    return tmp_path


def filled(folder, problem):
    """Moments filled in a worker process, whose environment is the one it started with."""
    os.environ["OPENCONV_CACHE_DIR"] = folder
    return [str(z) for z in moments(problem)]


def test_moments_go_to_a_file_named_by_the_key(fresh):
    assert moments(PROBLEM) == compute(PROBLEM)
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


def test_prefetch_fills_the_cache(fresh):
    problems = [Problem(Factor(Fraction(-1, 2)), Fraction(i, 4)) for i in range(4)]
    prefetch(problems, workers=2)
    assert {p.name for p in fresh.iterdir()} == {f"{p.key}.npy" for p in problems}
    assert all(moments(p) == compute(p) for p in problems)


def test_processes_that_fill_the_same_key_at_once_leave_one_good_file(fresh):
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(filled, [str(fresh)] * 8, [PROBLEM] * 8))
    assert all(r == results[0] for r in results)
    assert [p.name for p in fresh.iterdir()] == [f"{PROBLEM.key}.npy"]


def test_an_unwritable_cache_keeps_the_moments_in_memory(tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path / "file" / "cache"))
    monkeypatch.setattr(cache, "_MEMO", {})
    with pytest.warns(UserWarning, match="in memory only"):
        assert moments(PROBLEM) == compute(PROBLEM)


def test_the_cache_defaults_to_the_user_cache_directory(monkeypatch):
    monkeypatch.delenv("OPENCONV_CACHE_DIR")
    assert cache.cache_dir() == Path(platformdirs.user_cache_dir("openconv"))


def test_prefetch_from_a_script_without_a_main_guard_names_the_fix(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(
        "import multiprocessing\n"
        "from openconv.weights import Factor, Problem, prefetch\n"
        'multiprocessing.set_start_method("spawn", force=True)\n'
        "prefetch([Problem(Factor(-0.5), 0.25)], workers=1)\n",
    )
    env = {**os.environ, "OPENCONV_CACHE_DIR": str(tmp_path / "cache")}
    run = subprocess.run(  # noqa: S603
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )
    assert run.returncode != 0
    assert 'if __name__ == "__main__":' in run.stderr.splitlines()[-1]
