"""Plan hashes: PYTHONPATH=tests PLAN_HASHES=<dir> uv run pytest -p plan_hashes writes the sha256 of each plan, by test,
and each moment key the cache resolves; uv run python tests/plan_hashes.py <dir> <dir> compares two runs."""

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openconv import trapezoid
from openconv.weights import cache

state = SimpleNamespace(id="collect", n=0)
patch = pytest.MonkeyPatch()


def digest(rule, *, exact: bool = False):
    """The sha256 of a plan's parts, or with exact of the parts free of rounding: the pattern of C, the void and zero
    nodes and the left-out pairs."""
    h = hashlib.sha256()
    c, p = rule.corrections, rule.points
    pattern = [c.indices, c.indptr, np.array(c.shape), np.array(rule.void, int), np.array(rule.zeros, int)]
    floats = [p.targets, p.sources, p.weights]
    scale = np.zeros(0) if p.scale is None else p.scale
    parts = [*pattern, *p.left_out] if exact else [c.data, *pattern, *floats, *p.left_out, scale]
    for a in parts:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def pytest_configure():
    folder = Path(os.environ["PLAN_HASHES"])
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / os.environ.get("PYTEST_XDIST_WORKER", "main")
    rule, remember = trapezoid.Sites.rule, cache.remember

    def hashed(self):
        out = rule(self)
        with base.with_suffix(".jsonl").open("a") as f:
            line = {"id": state.id, "n": state.n, "h": digest(out), "x": digest(out, exact=True)}
            line["core"] = getattr(self, "planner", "Python") == "core"
            f.write(json.dumps(line) + "\n")
        state.n += 1
        return out

    def logged(key, strings):
        with base.with_suffix(".keys").open("a") as f:
            f.write(f"{key}\n")
        remember(key, strings)

    patch.setattr(trapezoid.Sites, "rule", hashed)
    patch.setattr(cache, "remember", logged)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    state.id, state.n = item.nodeid, 0


def pytest_unconfigure():
    patch.undo()


def plans(folder):
    out = {}
    for path in Path(folder).glob("*.jsonl"):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            out[r["id"], r["n"]] = r
    return out


def keys(folder):
    return {line.split()[0] for path in Path(folder).glob("*.keys") for line in path.read_text().splitlines()}


def compare(first, second):
    """The lines that compare two runs: plans by test and number, tests with other plan counts, and moment keys."""
    a, b = plans(first), plans(second)
    common = a.keys() & b.keys()
    differ = sorted(k for k in common if a[k]["h"] != b[k]["h"])
    lines = [f"plans: {len(a)} and {len(b)}, {len(common)} compared, {len(differ)} differ"]
    lines += [f"  differ: {test} plan {n}" for test, n in differ[:20]]
    exact = sorted(k for k in common if a[k].get("x") != b[k].get("x"))
    lines.append(f"plans differ in exact parts: {len(exact)}")
    lines += [f"  exact parts differ: {test} plan {n}" for test, n in exact[:20]]
    core_a, core_b = (sum(r.get("core", False) for r in x.values()) for x in (a, b))
    lines.append(f"core plans: {core_a} and {core_b}")
    count_a, count_b = ({t for t, _ in x} for x in (a, b))
    uneven = sorted(t for t in count_a & count_b if sum(k[0] == t for k in a) != sum(k[0] == t for k in b))
    lines.append(f"tests: {len(count_a)} and {len(count_b)}, {len(uneven)} with other plan counts")
    lines += [f"  count: {t}" for t in uneven[:10]]
    ka, kb = keys(first), keys(second)
    first_only, second_only = len(ka - kb), len(kb - ka)
    lines.append(f"moment keys: {len(ka)} and {len(kb)}, only first {first_only}, only second {second_only}")
    return lines


if __name__ == "__main__":
    sys.stdout.write("\n".join(compare(*sys.argv[1:3])) + "\n")
