"""The problem keys and the corrections of eight plans against the digests stored from the Python planner of M6."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

import openconv as oc
from openconv import core
from openconv.trapezoid import Sites
from openconv.weights import stored

K, U, F, P = oc.kernels, oc.grids.Uniform, oc.Form, oc.power
LINE = U(h=0.05, n=21)
CASES = {
    "abel": lambda: Sites(K.abel(), U(h=1 / 48, n=48, start=0.5 / 48), order=6),
    "abel-10-theta": lambda: Sites(K.abel(), U(h=1 / 40, n=40), order=10, theta=0.5),
    "riemann-liouville": lambda: Sites(K.riemann_liouville(0.5), U(h=0.05, n=40), order=6),
    "hilbert": lambda: Sites(K.hilbert(), U(h=0.05, n=41, start=-1), order=6, theta=0.5),
    "lorentzian": lambda: Sites(K.lorentzian(0.1), U(h=0.05, n=41, start=-1), order=6),
    "logarithmic": lambda: Sites(K.logarithmic(), U(h=0.05, n=41, start=-1), order=6),
    "abel-data": lambda: Sites(K.abel(), U(h=1 / 16, n=16, start=0.5 / 16), order=4, data=F(P(1, at=0))),
    "running-family": lambda: Sites(K.running_integral(), LINE, order=6, data=F(extra=[P(-0.5, at=float(LINE.r[7]))])),
}
CORE = {
    "abel": lambda: core.CoreSites(K.abel(), U(h=1 / 48, n=48, start=0.5 / 48), order=6),
    "abel-10-theta": lambda: core.CoreSites(K.abel(), U(h=1 / 40, n=40), order=10, theta=0.5),
    "riemann-liouville": lambda: core.CoreSites(K.riemann_liouville(0.5), U(h=0.05, n=40), order=6),
    "abel-data": lambda: core.CoreSites(K.abel(), U(h=1 / 16, n=16, start=0.5 / 16), order=4, data=F(P(1, at=0))),
}
SLOW = {"riemann-liouville", "abel-data"}
EXACT = {"indices", "indptr", "shape", "void", "zeros", "rows", "cols"}
STORE = Path(__file__).parent / "data" / "plan_digests.npz"


def keys(found):
    return hashlib.sha256("\n".join(p.key for p in found.problems()).encode()).hexdigest()


def parts(rule):
    c, p = rule.corrections, rule.points
    rows, cols = p.left_out
    return {
        "data": c.data,
        "indices": c.indices,
        "indptr": c.indptr,
        "shape": np.array(c.shape),
        "void": np.array(rule.void, int),
        "zeros": np.array(rule.zeros, int),
        "rows": rows,
        "cols": cols,
        "targets": p.targets,
        "sources": p.sources,
        "weights": p.weights,
        "scale": np.zeros(0) if p.scale is None else p.scale,
    }


@pytest.mark.parametrize("name", CASES)
def test_problem_keys_match_the_stored_digest(name):
    with np.load(STORE) as digests:
        assert keys(CASES[name]()) == str(digests[f"{name}/keys"])


def match_the_stored(name, found):
    with np.load(STORE) as digests:
        held = {k.removeprefix(f"{name}/") for k in digests if k.startswith(f"{name}/")}
        assert held == {*found, "keys"}
        for part, value in found.items():
            want = digests[f"{name}/{part}"]
            if part in EXACT:
                np.testing.assert_array_equal(value, want, err_msg=part)
            else:
                atol = 1e-12 * np.abs(want).max(initial=0)
                np.testing.assert_allclose(value, want, rtol=1e-12, atol=atol, err_msg=part)


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.slow) if n in SLOW else n for n in CASES])
def test_corrections_and_points_match_the_stored_ones(name):
    match_the_stored(name, parts(CASES[name]().rule()))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.slow) if n in SLOW else n for n in CORE])
def test_core_plans_match_the_stored_digests_of_the_python_planner(name):
    CASES[name]().rule()
    match_the_stored(name, parts(CORE[name]().rule()))


def write():
    """Store the digests of every case, from the planner of this tree."""
    out: dict[str, np.ndarray] = {}
    for name, case in CASES.items():
        found = case()
        out[f"{name}/keys"] = np.array(keys(found))
        out |= {f"{name}/{part}": value for part, value in parts(found.rule()).items()}
    np.savez_compressed(STORE, allow_pickle=False, **out)


if __name__ == "__main__":
    write()
