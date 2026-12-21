import copy
import dataclasses
import itertools
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import test_sampled as ts
from scipy import sparse
from scipy.special import airy
from test_fmm import FIRST, MACHINE, TINY, Reference, data, kept
from test_fmm import LOG as FMM_LOG
from test_fmm import RESULT as RESULT_FORM
from test_fmm import SAMPLED as FMM_SAMPLED
from test_fmm import UNIFORM as FMM_UNIFORM
from test_fmm import N as FMM_N
from test_fmm import offsets as fmm_offsets
from test_h2 import SPREAD, goal, leaf_cover, matches

import openconv as oc
from openconv import core, memory, parity
from openconv._core import Fallback, OverBudgetError
from openconv._core import assemble as assembly
from openconv._core import h2 as core_h2
from openconv._core import sites as core_sites
from openconv._core.kernel import describe
from openconv._core.keys import encode
from openconv._core.sites import analyse
from openconv._core.store import Store
from openconv.backends import fmm, skeleton
from openconv.backends import h2 as python_h2
from openconv.backends.dense import Dense
from openconv.backends.h2 import H2
from openconv.forms import Form
from openconv.kernels import builtin
from openconv.kernels.terms import inside
from openconv.trapezoid import AXIS, SENT, SHAPED, Sites
from openconv.trapezoid import EPS as PLAN_EPS
from openconv.weights import mixed, stored, tables

if TYPE_CHECKING:
    from collections.abc import Callable

K, U = oc.kernels, oc.grids.Uniform
GRID = U(h=1 / 64, n=60, start=0.5 / 64)
EPS = 10 * np.finfo(float).eps
FMM_EPS = 1e-6
OWN_GRID = U(h=1 / 512, n=4000, start=0.5 / 512)


def planner(conv):
    return next(line for line in conv.summary().splitlines() if line.startswith("planner: "))


def logged():
    return oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y, logs=1)), support="r > y")


def principal():
    return oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: y, odd=True)))


def jump():
    return oc.Kernel(oc.Term(1.0, oc.power(0, at=lambda y: y, odd=True)))


def OWN():  # noqa: N802
    return oc.Kernel(
        oc.Term(lambda y, r: np.exp(-(((r - y) / 0.3) ** 2)), oc.power(-0.5, at=lambda y: y)),
        support="r > y",
    )


@pytest.mark.skipif(stored.PURE, reason="pure mode names itself as the reason")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(
    ("kernel", "grid", "options", "expected"),
    [
        (lambda: K.gaussian(0.5), GRID, {"backend": "fft"}, "planner: Python (backend fft)"),
    ],
)
def test_summary_says_why_the_python_planner_took_a_plan(kernel, grid, options, expected):
    assert planner(oc.Conv(kernel(), grid, **options)) == expected


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_fitted_kernel_plans_in_the_core():
    conv = oc.Conv(K.Fitted(lambda x: np.exp(-((x / 0.5) ** 2)), difference=True), GRID, order=6)
    assert planner(conv) == "planner: core"


SAMPLED_GRID = U(h=0.05, n=61)
SAMPLED_LOG = oc.grids.Log(r0=ts.TOP * np.exp(-4), h=1 / 16, n=65)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize(
    ("make", "grid", "theta"),
    [
        (ts.gaussian, SAMPLED_GRID, 0.0),
        (ts.causal_exponential, SAMPLED_GRID, 0.5),
        (ts.hilbert, SAMPLED_GRID, 0.5),
        (ts.abel, SAMPLED_LOG, 0.0),
    ],
    ids=["gaussian", "causal", "hilbert", "abel"],
)
def test_a_sampled_kernel_plans_in_the_core(monkeypatch, make, grid, theta, backend):
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(make(grid, theta), grid, order=6, output_shift=theta, backend=backend)
    conv = oc.Conv(make(grid, theta), grid, order=6, output_shift=theta, backend=backend)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-grid.r) * np.cos(grid.r)
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("make", [ts.coarse, ts.rounded], ids=["coarse", "float32"])
def test_the_core_fmm_warns_where_it_cannot_interpolate_a_sampled_kernel(monkeypatch, make):
    with monkeypatch.context() as m, warnings.catch_warnings():
        m.setattr(core, "reason", lambda *_, **__: "forced")
        warnings.simplefilter("ignore")
        oc.Conv(make(ts.UNIFORM, 0.0), ts.UNIFORM, order=ts.ORDER, backend="fmm")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        conv = oc.Conv(make(ts.UNIFORM, 0.0), ts.UNIFORM, order=ts.ORDER, backend="fmm")
    assert planner(conv) == "planner: core"
    assert isinstance(conv._backend, core.CoreFMM)  # noqa: SLF001
    assert any("polynomials of degree 16" in str(w.message) for w in caught)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_plan_of_order_0_plans_in_the_core():
    conv = oc.Conv(K.abel(), GRID, order=0, output_shift=0.5)
    rule = Sites(K.abel(), GRID, order=0, theta=0.5).rule()
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, rule.corrections)  # noqa: SLF001


def test_summary_names_pure_mode_as_the_reason(monkeypatch):
    monkeypatch.setattr(stored, "PURE", True)
    assert planner(oc.Conv(K.abel(), GRID)) == "planner: Python (OPENCONV_PURE=1)"


KERNELS = {
    "12": K.abel,
    "13": K.abel_inverse_kernel,
    "14-0": lambda: K.cormack(0),
    "14-1": lambda: K.cormack(1),
    "14-3": lambda: K.cormack(3),
    "15-0.3": lambda: K.erdelyi_kober(0.3),
    "15-1.5": lambda: K.erdelyi_kober(1.5),
    "16": K.stieltjes,
}
DIFFERENCE = {
    "1": lambda: K.gaussian(0.5),
    "5": lambda: K.causal_exponential(0.5),
    "6": K.running_integral,
    "7-0.2": lambda: K.riesz(0.2),
    "7-0.7": lambda: K.riesz(0.7),
    "8-0.5": lambda: K.riemann_liouville(0.5),
    "8-1.5": lambda: K.riemann_liouville(1.5),
}
PLANS = {**KERNELS, **DIFFERENCE}
MULTI = {
    "4": lambda: K.exponential(1.0),
    "14-2": lambda: K.cormack(2),
    "14-4": lambda: K.cormack(4),
    "18-0": lambda: K.multipole(0),
    "18-1": lambda: K.multipole(1),
    "18-2": lambda: K.multipole(2),
    "19-1": lambda: K.screened_multipole(1, 1.0),
    "value": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y)),
        support="r > y",
        value=lambda y, r: 1 / np.sqrt(r - y),
    ),
    "three": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y)),
        oc.Term(lambda _y, r: np.cos(r), oc.power(1, at=lambda y: y)),
        oc.Term(0.5, support="r > y"),
    ),
    "mixed": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y), support="r > y"),
        oc.Term(lambda _y, r: np.cos(r), support="r < y"),
        oc.Term(2.0, oc.power(0.5, at=0)),
    ),
}
LATER = {
    "17": K.kramers_kronig,
    "pv+jump": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-1, at=lambda y: y, odd=True), oc.power(0, at=1 / 32, odd=True)),
    ),
    "kink": lambda: oc.Kernel(oc.Term(lambda _y, r: np.cos(r), oc.power(2, at=lambda y: y))),
    "jump+pole": lambda: oc.Kernel(
        oc.Term(
            1.0,
            oc.power(0, at=lambda y: y, odd=True),
            oc.power(0, at=1 / 32, odd=True),
            oc.power(-0.5, at=5 / 64),
        ),
    ),
    "kink+jump": lambda: oc.Kernel(
        oc.Term(lambda _y, r: np.cos(r), oc.power(2, at=lambda y: y), oc.power(0, at=1 / 32, odd=True)),
    ),
}
SINGULAR = {
    "10": K.hilbert,
    "11": K.finite_hilbert,
    "pv": principal,
    "pv-coef": lambda: oc.Kernel(oc.Term(lambda y, r: np.cos(r + y), oc.power(-1, at=lambda y: y, odd=True))),
    "pv-2y": lambda: oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: 2 * y, odd=True))),
    "jump": jump,
    "jump-0": lambda: oc.Kernel(oc.Term(1.0, oc.power(0, at=0.25, odd=True))),
    "jump-pow": lambda: oc.Kernel(oc.Term(1.0, oc.power(0.5, at=lambda y: y, odd=True))),
    "pv+smooth": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-1, at=lambda y: y, odd=True)),
        oc.Term(lambda _y, r: np.cos(r)),
    ),
}


def below(d):
    return lambda y: y - d


LOGS = {
    "9": K.logarithmic,
    "20": K.thin_disc,
    "logged": logged,
    "log2": lambda: oc.Kernel(oc.Term(1.0, oc.power(0.5, at=lambda y: y, logs=2))),
    "log-pv": lambda: oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: y, odd=True, logs=1))),
    "log-out": lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y), oc.log(at=1 / 32))),
    "two-far": lambda: oc.Kernel(oc.Term(1.0, oc.log(at=lambda y: y), oc.log(at=1 / 32))),
    "pole-log-out": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=1 / 32, logs=1)),
    ),
    "log-below": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y), oc.log(at=below(80 / 64))),
        support="r > y",
    ),
    "two-below": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y), oc.log(at=below(80 / 64)), oc.power(-0.5, at=below(96 / 64))),
        support="r > y",
    ),
    "own-log-below": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y, logs=1), oc.log(at=below(80 / 64))),
        support="r > y",
    ),
}
THETA = {**dict.fromkeys((*SINGULAR, *LATER, *LOGS), 0.5), "pole-log-out": 0.0}
FORMS = {
    "r": oc.Form(oc.power(1, at=0)),
    "sqrt": oc.Form(oc.power(0.5, at=1 / 32)),
    "inner": oc.Form(oc.power(-0.3, at=40 / 64)),
}
DATA = {
    "12+r": (K.abel, {"data": FORMS["r"]}),
    "12+off": (K.abel, {"data": oc.Form(oc.power(1, at=0.3))}),
    "12+sqrt": (K.abel, {"data": oc.Form(oc.power(0.5, at=0))}),
    "6+r": (K.running_integral, {"data": FORMS["r"]}),
    "13+inner": (K.abel_inverse_kernel, {"data": oc.Form(oc.power(-0.25, at=17 / 64))}),
    "1+two": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(0.5, at=0), oc.power(-0.3, at=40 / 64))}),
    "9+log": (K.logarithmic, {"data": oc.Form(oc.log(at=20 / 64))}),
    "12+meet": (K.abel, {"data": oc.Form(oc.power(-0.3, at=30 / 64))}),
    "12+jump": (K.abel, {"data": oc.Form(oc.power(0, at=40 / 64, odd=True))}),
    "kink+data": (
        lambda: oc.Kernel(oc.Term(lambda _y, r: np.cos(r), oc.power(1, at=20 / 64))),
        {"data": oc.Form(oc.power(0.5, at=20 / 64))},
    ),
}
OUTER_PAIRS = {
    "1+below": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-2, at=-3 / 64 + 0.02j))}),
    "1+below-far": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-2, at=-0.5 + 0.02j))}),
    "1+below-tiny": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-2, at=-3 / 64 + 1e-9j))}),
    "1+below-high": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-1, at=-3 / 64 + 1.0j))}),
    "1+above-log": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-1, at=0.97 + 0.03j, logs=1))}),
    "6+beyond": (K.running_integral, {"data": oc.Form(oc.power(-1, at=1.0 + 0.01j))}),
    "12+beyond": (K.abel, {"data": oc.Form(oc.power(-1, at=1.05 + 0.05j))}),
    "12+pair": (K.abel, {"data": oc.Form(oc.power(-2, at=0.4 + 0.01j))}),
    "user-beyond": (
        lambda: oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: y + 1.5 + 0.05j)), support="r > y"),
        {},
    ),
}
INNER_PAIRS = {
    "lorentzian": (lambda: K.lorentzian(0.3), {}),
    "lorentzian-tight": (lambda: K.lorentzian(0.01), {}),
    "ri+pair": (K.running_integral, {"data": oc.Form(oc.power(-1, at=0.5 + 0.01j))}),
    "gauss+pair": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-2, at=0.3 + 0.02j))}),
    "gauss+pair-log": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-1, at=0.6 + 0.03j, logs=1))}),
    "gauss+end-host": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-1, at=0.7 / 64 + 0.01j))}),
    "two-pairs": (
        lambda: K.gaussian(0.5),
        {"data": oc.Form(oc.power(-2, at=0.3 + 0.02j), oc.power(-1, at=0.3 + 0.05j))},
    ),
    "kink+pair": (
        lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y), oc.power(-1, at=lambda y: y + 0.2j))),
        {},
    ),
    "pair-log": (lambda: oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: y + 0.2j, logs=1))), {}),
    "cut-host": (
        lambda: oc.Kernel(oc.Term(1.0, oc.power(1, at=lambda y: y), oc.power(-1, at=lambda y: y + 0.2j))),
        {},
    ),
    "4+inpair": (lambda: K.exponential(1.0), {"data": oc.Form(oc.power(-2, at=0.3 + 0.02j))}),
}
MAPPED_PAIRS = {
    "gauss+pair-conj": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-2, at=0.3 - 0.02j))}),
    "pair+fam": (lambda: K.lorentzian(0.3), {"data": oc.Form(extra=[oc.power(0.5, at=0.02)])}),
    "pair+3data": (
        lambda: K.lorentzian(0.3),
        {"data": oc.Form(oc.power(0.5, at=0.5), oc.power(0.5, at=0.01), oc.power(0.5, at=0.02))},
    ),
}
PAIR_FAMILIES = {
    "gauss+pair+fam": (
        lambda: K.gaussian(0.5),
        {"data": oc.Form(oc.power(-2, at=0.3 + 0.02j), extra=[oc.power(0.5, at=10 / 64)])},
    ),
    "gauss+pair-log+fam": (
        lambda: K.gaussian(0.5),
        {"data": oc.Form(oc.power(-1, at=0.2 + 0.03j, logs=1), extra=[oc.power(0.5, at=10.5 / 64)])},
    ),
}
MULTI_KERNELS = {
    **{name: MULTI[name] for name in ("4", "14-2", "18-1", "19-1", "value", "three", "mixed")},
    "pinned": lambda: oc.Kernel(oc.Term(1.0, oc.power(1, at=294 / 64)), oc.Term(lambda _y, r: np.cos(r))),
}
MULTI_DATA = {
    f"{name}+{form}": (MULTI_KERNELS[name], {"data": FORMS[form]}) for name in MULTI_KERNELS for form in FORMS
}
C = 30 / 64
RESULT = {
    "mode-2": (
        lambda: oc.Kernel(
            oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
            support="r > y",
        ),
        {"data": oc.Form(oc.power(-2, at=0)), "result": oc.Form(oc.power(-2, at=0))},
    ),
    "12/r": (K.abel, {"result": oc.Form(oc.power(-1, at=0))}),
    "meet/c": (
        lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.75, at=lambda y: y))),
        {"data": oc.Form(oc.power(-0.75, at=C)), "result": oc.Form(oc.power(-0.5, at=C))},
    ),
    "8-0.3/r": (
        lambda: K.riemann_liouville(0.3),
        {"data": oc.Form(oc.power(-0.5, at=0)), "result": oc.Form(oc.power(-0.2, at=0))},
    ),
    "7-0.7/c": (
        lambda: K.riesz(0.7),
        {"data": oc.Form(oc.power(-0.7, at=C)), "result": oc.Form(oc.power(-0.4, at=C))},
    ),
    "6/r": (K.running_integral, {"result": oc.Form(oc.power(1, at=0))}),
}
FAMILIES = {
    "6+fam": (K.running_integral, {"data": oc.Form(extra=[oc.power(0.5, at=20 / 64)])}),
    "6+void": (K.running_integral, {"data": oc.Form(extra=[oc.power(-0.5, at=20 / 64)])}),
    "6+inf": (K.running_integral, {"data": oc.Form(extra=[oc.power(-0.5, at=4.5 / 64)])}),
    "6+r+fam": (K.running_integral, {"data": oc.Form(oc.power(1, at=0), extra=[oc.power(0.5, at=20 / 64)])}),
    "6+log": (K.running_integral, {"data": oc.Form(extra=[oc.power(0.5, at=20 / 64, logs=1)])}),
    "9+fam": (K.logarithmic, {"data": oc.Form(extra=[oc.power(0.5, at=20.25 / 64)])}),
    "12+fam": (K.abel, {"data": oc.Form(extra=[oc.power(-0.5, at=20.25 / 64)])}),
}
MULTI_FAMILIES = {
    "6+two": (
        K.running_integral,
        {"data": oc.Form(extra=[oc.power(0.5, at=10 / 64), oc.power(-0.5, at=33.5 / 64)])},
    ),
    "4+fam": (MULTI["4"], {"data": oc.Form(extra=[oc.power(0.5, at=20.25 / 64)])}),
    "cos+sin+fam": (
        lambda: oc.Kernel(oc.Term(lambda _y, r: np.cos(r)), oc.Term(lambda _y, r: np.sin(r))),
        {"data": oc.Form(extra=[oc.power(0.5, at=10 / 64)])},
    ),
    "cos+sin+data+fam": (
        lambda: oc.Kernel(oc.Term(lambda _y, r: np.cos(r)), oc.Term(lambda _y, r: np.sin(r))),
        {"data": oc.Form(oc.power(0.5, at=4 / 64), extra=[oc.power(0.5, at=10.5 / 64)])},
    ),
}
LOG_POINTS = ("9", "20", "logged", "two-below", "log-out")


def thin(rows):
    """Keeps every seventh row in the default run and marks the others slow. Seven is coprime to the loops of the
    lists, so the rows kept still see every order, start, theta and size."""
    return [
        row if i % 7 == 0 else pytest.param(*row.values, id=row.id, marks=[*row.marks, pytest.mark.slow])
        for i, row in enumerate(rows)
    ]


FAST_DIFFERENCE = {
    "1": (1, 6, 19),
    "5": (1, 6, 19),
    "6": (1, 6, 19),
    "7-0.7": (6,),
    "8-0.5": (1, 6, 19),
    "8-1.5": (1, 6, 19),
}
FAST = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name, orders in [*((name, (1, 2, 6, 10, 19)) for name in KERNELS), *FAST_DIFFERENCE.items()]
    for order in orders
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for n in (order + 2, 60)
]
FAST_MULTI = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name in MULTI
    for order in (1, 6, 19)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for n in (order + 2, 60)
]
FAST_LATER = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name in LATER
    for order in (1, 2, 6, 10, 19)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for n in (order + 2, 60)
]
FAST_SINGULAR = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name in SINGULAR
    for order in (1, 6, 19)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for n in (order + 2, 60)
]
FAST_LOGS = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name in LOGS
    for order in (1, 6, 19)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for n in (order + 2, 60)
]

FAST_DATA = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name in DATA
    for order in (1, 6, 19)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for n in (order + 2, 60)
]
FAST_MULTI_DATA = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name in MULTI_DATA
    for order in (1, 6, 19)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for n in (order + 2, 60)
]
FAST_RESULT = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name in RESULT
    for order in (1, 6, 19)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for n in (order + 2, 60)
]

FAST_FAMILIES = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name in (*FAMILIES, *MULTI_FAMILIES)
    for order in (1, 2, 6)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for n in (order + 2, 60)
]


def case(name):
    with_forms = {
        **DATA,
        **MULTI_DATA,
        **RESULT,
        **FAMILIES,
        **MULTI_FAMILIES,
        **OUTER_PAIRS,
        **INNER_PAIRS,
        **MAPPED_PAIRS,
        **PAIR_FAMILIES,
    }
    if name in with_forms:
        kernel, options = with_forms[name]
        return kernel(), options
    return {**PLANS, **MULTI, **LATER, **SINGULAR, **LOGS}[name](), {}


def python_sites(name, order, start, theta, n):
    try:
        kernel, options = case(name)
        return Sites(kernel, U(h=1 / 64, n=n, start=start / 64), order=order, theta=theta, **options)
    except ValueError:
        return None


def groups_of(sites):
    return [
        (g.term, encode(g.problem.canon()), g.offsets, g.rows, np.frombuffer(g.values).reshape(-1, g.width)[:, :4])
        for g in sites.groups.values()
    ]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(
    ("name", "order", "start", "theta", "n"),
    thin(FAST + FAST_MULTI + FAST_LATER + FAST_SINGULAR + FAST_LOGS + FAST_DATA + FAST_MULTI_DATA + FAST_RESULT)
    + thin(FAST_FAMILIES),
)
def test_the_core_finds_the_sites_of_the_python_planner(name, order, start, theta, n):
    sites = python_sites(name, order, start, theta, n)
    if sites is None:
        pytest.skip("the Python planner rejects this plan")
    same_sites(sites)


def records_of(group, order):
    if group.families:
        return [mixed.key(group.problem, group.families, group.offsets, order, group.settled, extra=group.extra)]
    s = (group.offsets, len(group.offsets))
    if group.direct:
        return [tables.direct_key(group.problem, *s)]
    if not group.rows:
        return [tables.weights_key(group.problem, *s)]
    return [
        tables.rows_key(q, *s) if tables.far_points(q) else tables.weights_key(q, *s)
        for q in map(group.problem.reduced, tables.powers(group.problem))
    ]


def same_sites(sites):
    found = analyse(sites)
    assert len(found) == len(sites.groups)
    for g, (term, canon, offsets, rows, members) in enumerate(groups_of(sites)):
        assert (found.term(g), found.canon(g), found.offsets(g), found.rows(g)) == (term, canon, offsets, rows)
        np.testing.assert_array_equal(np.column_stack(found.members(g)), members)
    for g, group in enumerate(sites.groups.values()):
        assert found.records(g) == records_of(group, sites.order)
    pairs = [(i, j) for i, left in enumerate(sites.left) for j in sorted(left)]
    assert list(zip(*found.left(), strict=True)) == pairs
    np.testing.assert_array_equal(found.plain(), np.array(sites.nodes, float).reshape(-1, 4))
    np.testing.assert_array_equal(np.flatnonzero(found.void()), sorted(sites.void))
    assert found.count == sites.count


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_joins_the_sites_of_kernel_4_at_the_range_ends():
    sites = python_sites("4", 6, 0.5, 0.0, 60)
    sites.rule()
    found = analyse(sites)
    joined = [g for g in range(len(found)) if found.term(g) is None]
    assert sum(len(found.members(g)[0]) for g in joined) == sum(len(g) for g in sites.groups.values() if g.term is None)
    assert joined


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["cos+sin+fam", "cos+sin+data+fam"])
def test_the_core_joins_the_absorbers_of_the_terms_of_a_kernel(name):
    sites = python_sites(name, 6, 0, 0.5, 24)
    assert any(g.term is None and g.families for g in sites.groups.values())
    same_sites(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_writes_the_outside_points_of_an_earlier_site():
    sites = python_sites("17", 6, 0, 0.5, 60)
    assert any(e.outside for g in sites.groups.values() for e in g.problem.earlier)
    same_sites(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_writes_later_problems_of_two_earlier_sites():
    sites = python_sites("jump+pole", 6, 0.5, 0.5, 60)
    assert any(len(g.problem.earlier) == 2 for g in sites.groups.values() if g.problem.kind == "later")
    same_sites(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_a_range_end_holds_an_outside_point_of_two_earlier_sites_once(theta):
    kernel = oc.Kernel(
        oc.Term(
            1.0,
            oc.power(1, at=1 / 128),
            oc.power(-0.5, at=9 / 128),
            oc.power(-0.5, at=13 / 128),
            oc.power(-0.5, at=0.5),
        ),
        support="r > y",
    )
    same_sites(Sites(kernel, U(h=1 / 64, n=20), order=6, theta=theta))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_a_range_end_cuts_the_kernel_part_of_a_kink_with_data(theta):
    sites = python_sites("kink+data", 6, 0, theta, 60)
    assert any(alpha == 0.5 for g in sites.groups.values() for alpha, _ in g.held)
    same_sites(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_a_range_end_that_carries_plans_in_the_core(theta):
    kernel, grid = case("kink")[0], U(h=1 / 64, n=60)
    rule = Sites(kernel, grid, order=6, theta=theta).rule()
    conv = oc.Conv(kernel, grid, order=6, output_shift=theta)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, rule.corrections)  # noqa: SLF001


CARRIES = {
    "gone": (K.running_integral, oc.Form(oc.power(2, at=4 / 128), oc.power(2, at=2 / 128)), 13, 10, 0.5),
    "outside": (K.abel, oc.Form(oc.power(2, at=3 / 128), oc.power(2, at=8 / 128)), 7, 4, 0.0),
    "cancels": (
        lambda: oc.Kernel(
            oc.Term(lambda _y, r: np.cos(r), oc.power(1.5, at=lambda y: y), oc.power(3, at=lambda y: y - 5 / 128)),
        ),
        None,
        4,
        2,
        0.0,
    ),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", list(CARRIES))
def test_a_range_end_carries_as_the_python_planner_decides(name):
    make, data, n, order, theta = CARRIES[name]
    sites = Sites(make(), U(h=1 / 64, n=n), order=order, theta=theta, data=data)
    assert any(e.carried for g in sites.groups.values() for e in g.problem.earlier)
    same_sites(sites)


class Pinning(Sites):
    def split(self):
        found = super().split()
        self.pinning = getattr(self, "pinning", False) or bool(found - {p for s in self.spoiled.values() for p in s})
        return found


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_data_point_that_one_term_keeps_is_kept_in_every_term():
    kernel, options = case("4+inner")
    sites = Pinning(kernel, U(h=1 / 64, n=300), order=6, **options)
    assert sites.pinning
    same_sites(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["4+r", "pinned+r"])
def test_a_joined_site_takes_the_data_points_it_leaves_in_u(name):
    kernel, options = case(name)
    args = (kernel, U(h=1 / 64, n=8, start=0.5 / 64))
    python = Sites(*args, order=6, theta=0.5, **options)
    assert any(g.term is None and g.loose for g in python.groups.values())
    rule = python.rule()
    agree(core.CoreSites(*args, order=6, theta=0.5, **options).rule(), rule)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    ("name", "start", "theta"),
    [
        ("mode-2", 0, 0.0),
        pytest.param("meet/c", 0.5, 0.5, marks=pytest.mark.slow),
        pytest.param("7-0.7/c", 0, 0.0, marks=pytest.mark.slow),
    ],
)
def test_a_limit_row_plans_in_the_core(name, start, theta):
    kernel, options = case(name)
    args = (kernel, U(h=1 / 64, n=60, start=start / 64))
    python = Sites(*args, order=6, theta=theta, **options)
    assert python.limits
    assert len(python.limited[0])
    rule = python.rule()
    agree(core.CoreSites(*args, order=6, theta=theta, **options).rule(), rule)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(
    ("name", "theta", "n", "h"),
    [
        *[(name, theta, n, 1 / 64) for name, theta in (("12+r", 0.5), ("mode-2", 0.0)) for n in (60, 500)],
        ("4+r", 0.5, 60, 1 / 64),
        ("4+r", 0.5, 500, 1 / 512),
        pytest.param("12+off", 0.5, 60, 1 / 64, marks=pytest.mark.slow),
    ],
)
def test_a_data_or_result_form_plans_in_the_core(name, theta, n, h):
    kernel, options = case(name)
    grid = U(h=h, n=n, start=theta * h)
    rule = Sites(kernel, grid, order=6, theta=theta, **options).rule()
    conv = oc.Conv(kernel, grid, order=6, output_shift=theta, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, rule.corrections)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_data_form_with_extra_families_plans_in_the_core():
    kernel, options = case("6+r+fam")
    oc.Conv(kernel, U(h=1 / 64, n=24), order=2, **options)
    assert planner(oc.Conv(kernel, U(h=1 / 64, n=24), order=2, **options)) == "planner: core"


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_loud_absorber_falls_back_to_the_python_planner(monkeypatch):
    kernel, options = case("6+fam")
    oc.Conv(kernel, U(h=1 / 64, n=24), order=2, **options)
    monkeypatch.setattr(mixed, "GUARD", 0.0)
    with pytest.warns(UserWarning, match="amplify the rounding of the samples"):
        conv = oc.Conv(kernel, U(h=1 / 64, n=24), order=2, **options)
    assert planner(conv) == "planner: Python (mixed weights past the guard)"


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_result_form_with_extra_families_plans_in_the_core():
    result = oc.Form(oc.power(-0.5, at=0), extra=[oc.power(0.5, at=0.33)])
    assert planner(oc.Conv(K.abel(), GRID, order=6, output_shift=0.5, result=result)) == "planner: core"


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
def test_a_first_plan_of_a_later_problem_stays_in_the_core(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(stored, "shipped", lambda: None)
    grid = U(h=1 / 64, n=3)
    kernel = lambda: oc.Kernel(  # noqa: E731
        oc.Term(lambda _y, r: np.cos(r), oc.power(2, at=lambda y: y), oc.power(-0.5, at=1 / 32)),
    )
    assert any(g.problem.kind == "later" for g in Sites(kernel(), grid, order=1, theta=0.5).groups.values())
    first = oc.Conv(kernel(), grid, order=1, output_shift=0.5)
    second = oc.Conv(kernel(), grid, order=1, output_shift=0.5)
    assert (planner(first), planner(second)) == ("planner: core", "planner: core")
    same_matrix(second._corrections, first._corrections)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_family_whose_nearest_point_is_a_pure_log_reads_wider_rows():
    sites = python_sites("two-below", 6, 0.5, 0.5, 60)
    reduced = [(q, g) for g in sites.groups.values() if g.rows for q in tables.far_reduced(g.problem)]
    assert any(tables.gap(q) != tables.gap(g.problem) for q, g in reduced)
    same_sites(sites)


LOG_BOUNDS = [
    ((oc.power(0.5, at=lambda y: y, logs=6), oc.power(0.5, at=lambda y: y, logs=5)), "MAX_LOGS", "add up to 11"),
    (
        (
            oc.power(0.5, at=lambda y: y, logs=10),
            oc.power(0.5, at=lambda y: y - 80 / 64, logs=10),
            oc.log(at=lambda y: y - 96 / 64),
        ),
        "MAX_LOG_SETS",
        "take 242 sets",
    ),
]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("factors", "why"), [bound[:2] for bound in LOG_BOUNDS])
def test_the_log_bounds_leave_the_core(factors, why):
    with pytest.raises(Fallback, match=why):
        core.CoreSites(oc.Kernel(oc.Term(1.0, *factors), support="r > y"), GRID, order=6)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("factors", "error"), [(factors, error) for factors, _, error in LOG_BOUNDS])
def test_the_log_bounds_raise_the_python_errors(factors, error):
    with pytest.raises(ValueError, match=error):
        oc.Conv(oc.Kernel(oc.Term(1.0, *factors), support="r > y"), GRID, order=6)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(("name", "n"), [(name, n) for name in ("9", "20", "two-below") for n in (60, 500)])
def test_a_log_kernel_plans_in_the_core(name, n):
    grid = U(h=1 / 64, n=n, start=0.5 / 64)
    rule = Sites(LOGS[name](), grid, order=6, theta=0.5).rule()
    conv = oc.Conv(LOGS[name](), grid, order=6, output_shift=0.5)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, rule.corrections)  # noqa: SLF001
    f = data(n)
    Reference(rule.points, f).check(conv._backend.apply(f), EPS)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
def test_a_first_plan_of_a_log_kernel_stays_in_the_core(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(stored, "shipped", lambda: None)
    grid = U(h=1 / 64, n=3)
    first = oc.Conv(LOGS["log-out"](), grid, order=1, output_shift=0.5)
    second = oc.Conv(LOGS["log-out"](), grid, order=1, output_shift=0.5)
    assert (planner(first), planner(second)) == ("planner: core", "planner: core")
    same_matrix(second._corrections, first._corrections)  # noqa: SLF001


BIG_PLANS = {
    "atomic-abel": lambda: (K.abel(), oc.grids.Atomic(r0=0.01, h=10 / 200, n=200, t0=0.1 * 10 / 200)),
    "sinh-lorentzian": lambda: (K.lorentzian(0.01), oc.grids.Sinh(r0=1, h=8 / 100, n=100, t0=4 / 100)),
    "pair-at-0": lambda: (
        oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y), oc.power(1e-5, at=0)), support="r > y"),
        GRID,
    ),
    "off-lattice": lambda: (K.abel(), U(h=1 / 64, n=60, start=1e-4 / 64)),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("name", BIG_PLANS)
def test_plans_with_ratios_past_int64_plan_in_the_core(name):
    kernel, grid = BIG_PLANS[name]()
    same_sites(Sites(kernel, grid, order=6))
    first = oc.Conv(kernel, grid, order=6)
    second = oc.Conv(kernel, grid, order=6)
    assert planner(second) == "planner: core"
    same_matrix(second._corrections, first._corrections)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    ("data", "order", "theta"),
    [
        (oc.Form(oc.power(0.5, at=0.0123 / 64)), 2, 0.5),
        (oc.Form(extra=[oc.power(0.5, at=0.001 / 64)]), 6, 0.5),
        (
            oc.Form(
                oc.power(0.5, at=0.6350872803330351),
                oc.power(1.0, at=0.00018703124804739013),
                extra=[oc.power(1.5, at=0.0005556462751553073)],
            ),
            6,
            0.0,
        ),
        (
            oc.Form(
                oc.power(0.5, at=0.00013381801491716008),
                oc.power(-0.25, at=0.9074816698385599),
                extra=[oc.power(-0.3, at=0.08854166666666666)],
            ),
            2,
            0.5,
        ),
    ],
)
def test_a_ratio_past_int64_within_an_output_plans_in_the_core(data, order, theta):
    same_sites(Sites(K.running_integral(), U(h=1 / 64, n=60), order=order, theta=theta, data=data))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_plans_in_threads_keep_their_own_arena():
    data = oc.Form(extra=[oc.power(0.5, at=0.001 / 64)])
    plans = [
        lambda: Sites(K.running_integral(), U(h=1 / 64, n=60), order=6, theta=0.5, data=data),
        lambda: Sites(K.abel(), GRID, order=6),
    ]
    with ThreadPoolExecutor(2) as pool:
        for _ in range(2):
            list(pool.map(lambda make: same_sites(make()), plans))
    for make in plans:
        same_sites(make())


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    "name",
    ["6", pytest.param("9", marks=pytest.mark.slow), pytest.param("12", marks=pytest.mark.slow)],
)
@pytest.mark.parametrize("theta", [1 / 1024, 1 / 3 + 1e-9])
def test_an_output_shift_that_does_not_snap_plans_in_the_core(name, theta):
    kernel, grid = case(name)[0], U(h=1 / 64, n=60)
    rule = Sites(kernel, grid, order=6, theta=theta).rule()
    conv = oc.Conv(kernel, grid, order=6, output_shift=theta)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, rule.corrections)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_an_output_shift_past_int64_plans_in_the_core():
    kernel, grid = K.running_integral(), U(h=1 / 64, n=200)
    rule = Sites(kernel, grid, order=2, theta=0.123456789).rule()
    conv = oc.Conv(kernel, grid, order=2, output_shift=0.123456789)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, rule.corrections)  # noqa: SLF001


SLOW = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}", marks=pytest.mark.slow)
    for name in PLANS
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for order, n in [*((k, m) for k in range(1, 20) for m in (k + 2, k + 9, 300)), (1, 3000), (6, 3000), (19, 3000)]
]
SLOW_MULTI = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}", marks=pytest.mark.slow)
    for name in MULTI
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for order, n in [*((k, m) for k in (1, 2, 6, 10, 19) for m in (k + 2, k + 9, 300)), (6, 3000)]
]
LATER_PLANS = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name, order, start, theta, n in [("17", 6, 0, 0.5, 80), *((name, 1, 0, 0.5, 3) for name in LATER)]
]
SLOW_LATER = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}", marks=pytest.mark.slow)
    for name, order, start, theta, n in [
        *(
            (name, k, start, theta, k + 2)
            for name in LATER
            for k in (1, 2, 6, 10, 19)
            for start in (0, 0.5)
            for theta in (0.0, 0.5)
        ),
        ("17", 6, 0, 0.5, 201),
        ("17", 6, 0, 0.5, 300),
    ]
]
SLOW_SINGULAR = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}", marks=pytest.mark.slow)
    for name in SINGULAR
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for order, n in [*((k, m) for k in (1, 2, 6, 10, 19) for m in (k + 2, k + 9, 300)), (6, 3000)]
]
LOG_PLANS = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name, order, start, theta, n in [
        *(
            (name, k, start, theta, n)
            for name in ("9", "20")
            for k in (1, 6)
            for n in (k + 2, 60)
            for start in (0, 0.5)
            for theta in (0.0, 0.5)
        ),
        *((name, 6, start, theta, 300) for name in ("9", "20") for start, theta in ((0, 0.0), (0.5, 0.5))),
        *(
            (name, 1, start, theta, 3)
            for name in LOGS
            if name not in {"9", "20"}
            for start, theta in ((0, 0.0), (0.5, 0.5))
        ),
        ("two-below", 6, 0.5, 0.5, 60),
    ]
]
SLOW_LOGS = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}", marks=pytest.mark.slow)
    for name, order, start, theta, n in [
        *(
            (name, k, start, theta, n)
            for name in ("9", "20")
            for k, n in [*((k, m) for k in (1, 2, 6, 10, 19) for m in (k + 2, k + 9, 300)), (6, 3000)]
            for start in (0, 0.5)
            for theta in (0.0, 0.5)
        ),
        *(
            (name, k, start, theta, n)
            for name in LOGS
            if name not in {"9", "20"}
            for k, n in ((2, 60), (6, 60), (6, 300))
            for start, theta in ((0, 0.0), (0.5, 0.5))
        ),
    ]
]
LONG_SOLVES = ("9+log", "12+meet", "12+jump", "13+inner", "12+off")
DATA_PLANS = [
    pytest.param(
        name,
        order,
        start,
        theta,
        n,
        id=f"{name}-k{order}-s{start}-t{theta}-n{n}",
        marks=pytest.mark.slow if n == 60 and name in LONG_SOLVES else (),
    )
    for name in DATA
    for order in (1, 6)
    for n in (order + 2, 60)
    for start, theta in ((0, 0.0), (0.5, 0.5))
]
SLOW_DATA = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}", marks=pytest.mark.slow)
    for name in DATA
    for order in (1, 2, 6, 10, 19)
    for n in (order + 2, order + 9, 300)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
]
MULTI_DATA_PLANS = [
    pytest.param(
        name,
        order,
        start,
        theta,
        n,
        id=f"{name}-k{order}-s{start}-t{theta}-n{n}",
        marks=pytest.mark.slow if n == 60 and not name.endswith("+r") else (),
    )
    for name in MULTI_DATA
    for order, n in ((1, 3), (6, 60))
    for start, theta in ((0, 0.0), (0.5, 0.5))
]
SLOW_MULTI_DATA = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}", marks=pytest.mark.slow)
    for name in MULTI_DATA
    for order, n in ((2, 4), (2, 60), (6, 300), (10, 12), (10, 60), (19, 21), (19, 60))
    for start, theta in ((0, 0.0), (0.5, 0.5))
]
LONG_RESULTS = ("meet/c", "8-0.3/r", "7-0.7/c")
RESULT_PLANS = [
    pytest.param(
        name,
        order,
        start,
        theta,
        n,
        id=f"{name}-k{order}-s{start}-t{theta}-n{n}",
        marks=pytest.mark.slow if n == 60 and name in LONG_RESULTS else (),
    )
    for name in RESULT
    for order in (1, 6)
    for n in (order + 2, 60)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
]
SLOW_RESULT = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}", marks=pytest.mark.slow)
    for name in RESULT
    for order, n in (*((k, n) for k in (2, 10, 19) for n in (k + 2, 60)), (6, 300))
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
]
FAMILY_PLANS = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name in ("6+fam", "6+void", "6+inf", "6+r+fam", "6+log", "6+two", "4+fam", "cos+sin+fam", "cos+sin+data+fam")
    for order, n in ((1, 24), (2, 24), (6, 24), (2, 4), (6, 8))
    for start, theta in ((0, 0.0), (0.5, 0.5))
]
ORDER_ZERO = [
    pytest.param(name, 0, start, theta, n, id=f"{name}-k0-s{start}-t{theta}-n{n}")
    for name in (*PLANS, *MULTI, *LATER, *SINGULAR, *LOGS, *DATA, *RESULT, *FAMILIES, *MULTI_FAMILIES)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for n in (3, 60)
]
SLOW_FAMILIES = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}", marks=pytest.mark.slow)
    for name in (*FAMILIES, *MULTI_FAMILIES)
    for order, n in ((1, 60), (6, 60), (10, 24))
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
]
OUTER_PLANS = [
    (name, order, 0.5, theta, n)
    for name in ("1+below", "1+below-far", "1+below-tiny", "1+below-high", "1+above-log", "user-beyond")
    for order, theta in ((2, 0.0), (6, 0.5))
    for n in (24, 60)
]
OUTER_PLANS += [("6+beyond", 6, 0.5, 0.0, 24)]
SLOW_OUTER = [
    pytest.param(name, 6, 0.5, theta, 24, marks=pytest.mark.slow)
    for name in ("6+beyond", "12+beyond", "12+pair")
    for theta in (0.0, 0.5)
    if (name, theta) != ("6+beyond", 0.0)
]
INNER_PLANS = [
    (name, order, 0.5, theta, 24)
    for name in ("lorentzian", "gauss+pair", "gauss+pair-log", "gauss+end-host", "two-pairs", "cut-host", "4+inpair")
    for order, theta in ((2, 0.0), (6, 0.5))
]
SLOW_INNER = [
    pytest.param(name, order, 0.5, theta, n, marks=pytest.mark.slow)
    for name in INNER_PAIRS
    for order, theta in ((2, 0.0), (6, 0.5))
    for n in (24, 60)
    if (name, order, 0.5, theta, n) not in INNER_PLANS
] + [pytest.param("12+pair", 6, 0.5, theta, 60, marks=pytest.mark.slow) for theta in (0.0, 0.5)]
SIGNS = ((0, 0.0, "even"), (0, 0.5, "odd"), (0.5, 0.0, "odd"), (0.5, 0.5, "even"))


MAPPED_GRIDS = {
    "log": oc.grids.Log(r0=1e-3, h=1 / 16, n=60),
    "sinh": oc.grids.Sinh(r0=0.05, h=1 / 16, n=60, t0=1 / 32),
    "sinh0": oc.grids.Sinh(r0=1.0, h=1 / 16, n=61, t0=-30 / 16),
    "atomic": oc.grids.Atomic(r0=0.01, h=1 / 16, n=60, t0=1 / 32),
    "mapped": oc.grids.Mapped(np.sinh, np.cosh, np.arcsinh, h=1 / 16, n=60, t0=1 / 32),
}
LIN = {"lin": lambda: oc.Kernel(oc.Term(1.0, oc.power(1, at=lambda y: y)))}
MAPPED_NAMES = (*PLANS, *MULTI, *LATER, *SINGULAR, *LOGS, *LIN, *DATA, *MULTI_DATA, *RESULT, *FAMILIES)
MAPPED_NAMES += tuple(MULTI_FAMILIES)
MAPPED_NAMES += (*INNER_PAIRS, "12+pair", *MAPPED_PAIRS)


def mapped_case(name):
    return (LIN[name](), {}) if name in LIN else case(name)


def mapped_sites(grid, name, order, theta):
    kernel, options = mapped_case(name)
    try:
        return Sites(kernel, MAPPED_GRIDS[grid], order=order, theta=theta, **options)
    except ValueError:
        return None


def same_taus(sites):
    found = analyse(sites)
    for g, group in enumerate(sites.groups.values()):
        taus = np.frombuffer(group.values).reshape(-1, group.width)[:, 4:].view(complex)
        np.testing.assert_array_equal(found.taus(g), taus[:, : len(group.held) + len(group.logged)])


MAPPED_SITES = [
    pytest.param(*params, marks=[pytest.mark.slow] * (params[2] == 2))
    for params in itertools.product(MAPPED_GRIDS, MAPPED_NAMES, (2, 6), (0.0, 0.5))
]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("grid", "name", "order", "theta"), thin(MAPPED_SITES))
def test_the_core_finds_the_sites_on_mapped_grids(grid, name, order, theta):
    sites = mapped_sites(grid, name, order, theta)
    if sites is None:
        pytest.skip("the Python planner rejects this plan")
    same_sites(sites)
    same_taus(sites)


FAR_SITES = [
    *(("log", name) for name in ("12", "two-below", "value+r", "4+r", "6+r+fam", "12+fam", "mode-2")),
    *(("atomic", name) for name in ("12", "12+r", "14-2+inner")),
]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("grid", "name"), FAR_SITES)
def test_the_core_finds_the_sites_of_far_points(grid, name):
    sites = mapped_sites(grid, name, 6, 0.5)
    assert any(np.any(far) for *_, far, _ in sites.located.values())
    same_sites(sites)
    same_taus(sites)


DISTANT_SITES = [
    *((grid, name) for grid in ("log", "atomic") for name in ("lorentzian", "gauss+end-host", "kink+pair", "pair+fam")),
    *(("sinh", name) for name in ("lorentzian", "kink+pair", "pair-log", "cut-host")),
    ("atomic", "lorentzian-tight"),
    *(("log", "pair+3data", order, theta) for order in (2, 6) for theta in (0.0, 0.5)),
]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("grid", "name", "order", "theta"), [(*row, 6, 0.5)[:4] for row in DISTANT_SITES])
def test_the_core_finds_the_sites_of_distant_points(grid, name, order, theta):
    sites = mapped_sites(grid, name, order, theta)
    assert sites is not None
    assert any(np.any(far & (np.imag(sigma) != 0)) for sigma, _, far, _ in sites.located.values())
    same_sites(sites)
    same_taus(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of", r"ignore:\S+ needs steps")
@pytest.mark.parametrize(
    "kernel",
    [lambda: K.gaussian(0.5), lambda: oc.Kernel(oc.Term(lambda _y, r: np.exp(-(r**2)), oc.power(-1, at=1j)))],
)
@pytest.mark.parametrize("data", [{"data": oc.Form(oc.power(-1, at=1j))}, {}])
def test_a_complex_far_point_with_no_position_plans_in_the_core(monkeypatch, kernel, data):
    grid = oc.grids.Mapped(np.tan, lambda t: 1 / np.cos(t) ** 2, np.arctan, h=1 / 16, n=24, t0=1 / 32)
    sites = Sites(kernel(), grid, order=6, theta=0.5, **data)
    same_sites(sites)
    same_taus(sites)
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel(), grid, order=6, **data)
    conv = oc.Conv(kernel(), grid, order=6, **data)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(grid.r**2))[:, None] * np.array([1, 1j, 2])
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of", r"ignore:\S+ needs steps")
def test_a_called_complex_far_point_with_no_position_takes_the_python_planner(monkeypatch):
    kernel = oc.Kernel(oc.Term(lambda _y, r: np.exp(-(r**2)), oc.power(-1, at=lambda y: 1j + 0 * y)))
    grid = oc.grids.Mapped(np.tan, lambda t: 1 / np.cos(t) ** 2, np.arctan, h=1 / 16, n=24, t0=1 / 32)
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, grid, order=6)
    conv = oc.Conv(kernel, grid, order=6)
    f = np.exp(-(grid.r**2))
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())
    assert planner(conv) == "planner: Python (a far point)"


FAST_MAPPED = (
    ("sinh", "12", 0.5),
    ("sinh", "9", 0.5),
    ("sinh", "value", 0.0),
    ("sinh", "12/r", 0.5),
    ("sinh0", "1", 0.0),
    ("sinh0", "10", 0.5),
    ("sinh0", "6/r", 0.5),
    ("log", "1", 0.0),
    ("log", "9", 0.5),
    ("log", "20", 0.5),
    ("log", "6/r", 0.0),
    ("atomic", "6", 0.0),
    ("atomic", "20", 0.5),
    ("mapped", "12", 0.5),
    ("mapped", "9", 0.5),
    ("mapped", "20", 0.5),
    ("sinh0", "lorentzian", 0.5),
    ("mapped", "gauss+pair-log", 0.0),
    ("log", "gauss+pair", 0.5),
    ("atomic", "two-pairs", 0.0),
    ("sinh", "gauss+pair-conj", 0.5),
    ("log", "value+r", 0.5),
    ("log", "6+r+fam", 0.5),
    ("log", "mode-2", 0.5),
    ("atomic", "12", 0.5),
)
MAPPED_PLANS = [
    pytest.param(*params, marks=[pytest.mark.slow] * (params not in FAST_MAPPED))
    for params in itertools.product(MAPPED_GRIDS, MAPPED_NAMES, (0.0, 0.5))
]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(("grid", "name", "theta"), MAPPED_PLANS)
def test_the_core_plans_agree_with_the_python_plans_on_mapped_grids(grid, name, theta):
    kernel, forms = mapped_case(name)
    args = (kernel, MAPPED_GRIDS[grid])
    options: dict[str, Any] = {"order": 6, "theta": theta, **forms}
    python = python_rule(*args, **options)
    if isinstance(python, ValueError):
        with pytest.raises((Fallback, ValueError)) as caught:
            core.CoreSites(*args, **options).rule()
        assert isinstance(caught.value, Fallback) or str(caught.value) == str(python)
        return
    try:
        found = core.CoreSites(*args, **options)
    except Fallback as err:
        handed_over(err, *args, **options)
        return
    agree(found.rule(), python)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("grid", "name"), [("mapped", "9"), ("sinh0", "gauss+pair-log"), ("sinh0", "kink+pair")])
def test_the_ratios_of_a_mapped_grid_come_in_chunks(monkeypatch, grid, name):
    kernel, forms = mapped_case(name)
    args = (kernel, MAPPED_GRIDS[grid])
    options: dict[str, Any] = {"order": 6, "theta": 0.5, **forms}
    python = Sites(*args, **options).rule()
    monkeypatch.setattr(assembly, "RATIOS", 7)
    agree(core.CoreSites(*args, **options).rule(), python)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize(
    ("grid", "name"),
    [
        ("sinh0", "lorentzian"),
        ("log", "gauss+pair-log"),
        ("log", "12"),
        ("atomic", "12+r"),
        ("log", "lorentzian"),
        ("atomic", "pair+fam"),
        ("sinh", "pair+fam"),
    ],
)
def test_a_plan_with_a_complex_or_far_point_on_a_mapped_grid_plans_in_the_core(monkeypatch, grid, name, backend):
    kernel, forms = mapped_case(name)
    options: dict[str, Any] = {"order": 6, "backend": backend, **forms}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, MAPPED_GRIDS[grid], **options)
    conv = oc.Conv(kernel, MAPPED_GRIDS[grid], **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(MAPPED_GRIDS[grid].r ** 2))[:, None] * np.array([1, 1j, 2])
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())


SENT_CASES: dict[str, tuple[oc.Kernel, oc.grids.Grid, dict[str, Any]]] = {
    "stieltjes-de": (oc.kernels.stieltjes(), oc.grids.DoubleExp(r0=0.5, h=1 / 16, n=90), {}),
    "abel-de": (oc.kernels.abel(), oc.grids.DoubleExp(r0=0.5, h=1 / 16, n=90), {}),
    "stieltjes-log": (oc.kernels.stieltjes(), oc.grids.Log(r0=1e-3, h=0.75, n=16), {}),
    "data-log": (
        oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y))),
        oc.grids.Log(r0=0.1, h=1.0, n=9),
        {"data": oc.Form(oc.power(-0.5, at=-0.05))},
    ),
    "abel-log-ends": (oc.kernels.abel(), oc.grids.Log(r0=0.01, h=1 / 32, n=129), {}),
    "stieltjes-de-ends": (oc.kernels.stieltjes(), oc.grids.DoubleExp(r0=0.5, h=1 / 64, n=200), {}),
    "kk-de": (oc.kernels.kramers_kronig(), oc.grids.DoubleExp(r0=0.5, h=1 / 16, n=90), {"output_shift": 0.5}),
    "stieltjes-atomic": (oc.kernels.stieltjes(), oc.grids.Atomic(r0=1e-2, h=1 / 8, n=96, t0=1 / 16), {}),
    "data-de": (
        oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y))),
        oc.grids.DoubleExp(r0=0.5, h=1 / 8, n=45),
        {"data": oc.Form(oc.power(-0.5, at=-0.05))},
    ),
}


def sent_sites(name: str, theta: float) -> Sites:
    kernel, grid, options = SENT_CASES[name]
    return Sites(kernel, grid, order=6, theta=options.get("output_shift", theta), data=options.get("data"))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("theta", [0.0, 0.5])
@pytest.mark.parametrize("name", SENT_CASES)
def test_the_core_finds_the_sites_of_a_real_point_sent_off_the_axis(name, theta):
    sites = sent_sites(name, theta)
    assert any(kind in (SENT, SHAPED) for g in sites.groups.values() for _, kind in g.held)
    same_sites(sites)
    same_taus(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("name", ["stieltjes-de", "stieltjes-log", "kk-de", "data-de"])
def test_sent_points_on_log_and_doubleexp_grids_hold_shapes(name):
    sites = sent_sites(name, 0.0)
    assert any(kind == SHAPED for g in sites.groups.values() for _, kind in g.held)
    same_sites(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(("name", "label"), [("stieltjes-de", "folded"), ("kk-de", "per site, Euler-Maclaurin")])
def test_the_core_labels_doubleexp_range_ends_as_python(name, label):
    kernel, grid, options = SENT_CASES[name]
    python = sent_sites(name, 0.0)
    sites = core.CoreSites(
        kernel,
        grid,
        order=6,
        theta=options.get("output_shift", 0.0),
        data=options.get("data"),
    )
    sites.rule()
    assert python.classes().get(label, 0) > 0
    assert sites.classes() == python.classes()


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize("name", SENT_CASES)
def test_a_plan_with_a_real_point_sent_off_the_axis_plans_in_the_core(monkeypatch, name, backend):
    kernel, grid, form = SENT_CASES[name]
    options: dict[str, Any] = {"order": 6, "backend": backend, **form}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, grid, **options)
    conv = oc.Conv(kernel, grid, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(grid.r**2))[:, None] * np.array([1, 1j, 2])
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())


FAMILY = oc.grids.Log(r0=1e-3, h=1 / 16, n=60)
AXIS_CASES: dict[str, tuple[oc.Kernel, oc.grids.Grid, dict[str, Any]]] = {
    "kk-de": SENT_CASES["kk-de"],
    "abel-de-208": (oc.kernels.abel(), oc.grids.DoubleExp(r0=0.5, h=1 / 16, n=208), {}),
    "kk-log": (oc.kernels.kramers_kronig(), oc.grids.Log(r0=1e-3, h=1 / 4, n=80), {"output_shift": 0.5}),
    "abel-atomic": (oc.kernels.abel(), oc.grids.Atomic(r0=1e-2, h=1 / 8, n=96, t0=1 / 16), {}),
    "kk-de-loose": (*SENT_CASES["kk-de"][:2], {"output_shift": 0.5, "eps": 1e-8}),
    "abel-log-family": (
        oc.kernels.abel(),
        FAMILY,
        {"output_shift": 0.0, "data": oc.Form(extra=[oc.power(0.5, at=float(FAMILY.r[5]))])},
    ),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("theta", [0.0, 0.5])
@pytest.mark.parametrize("name", AXIS_CASES)
def test_the_core_holds_axis_shapes(monkeypatch, name, theta):
    kernel, grid, options = AXIS_CASES[name]
    shift, eps = options.get("output_shift", theta), options.get("eps", PLAN_EPS)
    sites = Sites(kernel, grid, order=6, theta=shift, eps=eps, data=options.get("data"))
    assert any(kind == AXIS for g in sites.groups.values() for _, kind in g.held)
    same_sites(sites)
    same_taus(sites)
    arguments: dict[str, Any] = {"order": 6, "backend": "dense", "output_shift": shift, "eps": eps}
    arguments["data"] = options.get("data")
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, grid, **arguments)
    conv = oc.Conv(kernel, grid, **arguments)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    ("flag", "order"),
    [({"logs": 1}, 6), ({"odd": True}, 6), ({}, 0)],
    ids=["logs", "odd", "order-0"],
)
def test_the_core_finds_the_sites_where_range_ends_leave_a_sent_point_in_u(flag, order):
    kernel = oc.Kernel(oc.Term(1.0, oc.power(1, at=0), oc.power(-0.5, at=lambda y: -y, **flag)), support="r > y")
    sites = Sites(kernel, oc.grids.Log(r0=0.01, h=1 / 32, n=129), order=order)
    same_sites(sites)


def full_line(name, n, start, sign):
    kernel, forms = case(name)
    try:
        line = parity.resolve(kernel, U(h=1 / 64, n=n, start=start / 64), sign, forms.get("data"))
    except ValueError:
        return None
    return line if line.mirror is not None else None


LONG_PARITY = (
    *("pv+jump", "9+fam", "jump+pole", "6+r+fam", "two-far", "three+r", "log-out", "pole-log-out", "4+fam"),
    *("kink+jump", "6+two", "4+r", "8-0.3/r", "6+log", "log2", "mixed+r", "18-2", "jump-pow", "18-1+r", "6+r", "18-1"),
)
PARITY_PLANS = [
    pytest.param(name, order, start, theta, sign, n, id=f"{name}-k{order}-s{start}-t{theta}-{sign}-n{n}")
    for name in (*PLANS, *MULTI, *LATER, *SINGULAR, *LOGS, *DATA, *MULTI_DATA, *RESULT, *FAMILIES, *MULTI_FAMILIES)
    if name not in LONG_PARITY
    for start, theta, sign in SIGNS
    for order, n in ((6, 24),)
    if full_line(name, n, start, sign)
]
SLOW_PARITY = [
    pytest.param(
        name,
        order,
        start,
        theta,
        sign,
        n,
        id=f"{name}-k{order}-s{start}-t{theta}-{sign}-n{n}",
        marks=pytest.mark.slow,
    )
    for name in (*PLANS, *MULTI, *LATER, *SINGULAR, *LOGS, *DATA, *MULTI_DATA, *RESULT, *FAMILIES, *MULTI_FAMILIES)
    for start, theta, sign in SIGNS
    for order, n in ((1, 3), (1, 24), (6, 8), (6, 24), (10, 24))
    if ((order, n) != (6, 24) or name in LONG_PARITY) and full_line(name, n, start, sign)
]


def handed_over(err, *args, **options):
    """The core hands a plan over only where the Python planner, too, finds mixed weights past the guard and warns."""
    assert str(err) == "mixed weights past the guard"
    sites = Sites(*args, **options)
    sites.rule()
    assert sites.loud


def python_rule(*args, **options):
    try:
        return Sites(*args, **options).rule()
    except ValueError as err:
        return err


def same_matrix(a, b):
    assert a.shape == b.shape
    np.testing.assert_array_equal(a.indptr, b.indptr)
    np.testing.assert_array_equal(a.indices, b.indices)
    largest = np.repeat(
        [np.abs(b.data[s:e]).max(initial=0) for s, e in itertools.pairwise(b.indptr)],
        np.diff(b.indptr),
    )
    assert np.all(np.abs(a.data - b.data) <= 1e-12 * largest)


def agree(core_rule, python):
    same_matrix(core_rule.corrections, python.corrections)
    for x, y in zip(core_rule.points.left_out, python.points.left_out, strict=True):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_allclose(core_rule.points.weights, python.points.weights, rtol=1e-12, atol=0)
    assert (core_rule.void, core_rule.zeros) == (python.void, python.zeros)
    got, want = core_rule.points.toeplitz, python.points.toeplitz
    assert (got is None) == (want is None)
    if want is not None:
        np.testing.assert_allclose(got.left, want.left, rtol=1e-12, atol=0)
        np.testing.assert_allclose(got.right, want.right, rtol=1e-12, atol=0)
        assert (got.offsets, got.power) == (want.offsets, want.power)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(
    ("name", "order", "start", "theta", "n"),
    thin(FAST + FAST_MULTI)
    + LATER_PLANS
    + thin(FAST_SINGULAR)
    + LOG_PLANS
    + SLOW
    + SLOW_MULTI
    + SLOW_LATER
    + SLOW_SINGULAR
    + SLOW_LOGS
    + DATA_PLANS
    + SLOW_DATA
    + MULTI_DATA_PLANS
    + SLOW_MULTI_DATA
    + RESULT_PLANS
    + SLOW_RESULT
    + FAMILY_PLANS
    + SLOW_FAMILIES
    + thin(ORDER_ZERO)
    + OUTER_PLANS
    + SLOW_OUTER
    + INNER_PLANS
    + SLOW_INNER,
)
def test_the_core_plans_agree_with_the_python_plans(name, order, start, theta, n):
    kernel, forms = case(name)
    args = (kernel, U(h=1 / 64, n=n, start=start / 64))
    options = {"order": order, "theta": theta, **forms}
    python = python_rule(*args, **options)
    if isinstance(python, ValueError):
        with pytest.raises((Fallback, ValueError)) as caught:
            core.CoreSites(*args, **options).rule()
        assert isinstance(caught.value, Fallback) or str(caught.value) == str(python)
        return
    try:
        found = core.CoreSites(*args, **options)
    except Fallback as err:
        handed_over(err, *args, **options)
        return
    agree(found.rule(), python)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(("name", "order", "start", "theta", "sign", "n"), PARITY_PLANS + SLOW_PARITY)
def test_the_core_plans_parity_as_the_python_planner(name, order, start, theta, sign, n):  # noqa: PLR0913, PLR0917
    kernel, forms = case(name)
    line = full_line(name, n, start, sign)
    options: dict[str, Any] = {"order": order, "theta": theta, **forms, "data": parity.full(forms.get("data"))}
    args, options = (kernel, line.grid), {**options, "first": line.first, "sampled": line.sampled}
    python = python_rule(*args, **options)
    if isinstance(python, ValueError):
        with pytest.raises((Fallback, ValueError)) as caught:
            core.CoreSites(*args, **options).rule()
        assert isinstance(caught.value, Fallback) or str(caught.value) == str(python)
        return
    try:
        found = core.CoreSites(*args, **options)
    except Fallback as err:
        handed_over(err, *args, **options)
        return
    agree(found.rule(), python)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize("start", [0, 0.5])
@pytest.mark.parametrize("sign", ["even", "odd"])
@pytest.mark.parametrize("mapped", [False, True])
def test_a_plan_with_parity_plans_in_the_core(monkeypatch, backend, start, sign, mapped):
    grid = oc.grids.Sinh(r0=0.05, h=1 / 16, n=60, t0=start / 16) if mapped else U(h=1 / 64, n=60, start=start / 64)
    f = np.exp(-(grid.r**2))[:, None] * np.array([1, 1j, 2]) * (grid.r[:, None] if sign == "odd" else 1)
    options: dict[str, Any] = {"order": 6, "output_shift": 0.5, "parity": sign, "backend": backend}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(K.hilbert(), grid, **options)
    conv = oc.Conv(K.hilbert(), grid, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())
    np.testing.assert_allclose(conv.execute(f[:, 0].real), want[:, 0].real, rtol=0, atol=1e-13 * np.abs(want).max())
    with pytest.raises(ValueError, match="f must have shape"):
        conv.execute(f[:-1])


def BELOW():  # noqa: N802
    return oc.Kernel(oc.Term(lambda y, r: np.exp(r - y)), support="r < y")


def ABOVE():  # noqa: N802
    return oc.Kernel(oc.Term(lambda y, r: np.exp(y - r)), support="r > y")


def TWO_SIDED():  # noqa: N802
    return oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)), support="r < y")


FOLD_GRIDS = {
    "atomic": oc.grids.Atomic(r0=1.0, h=1 / 16, n=33),
    "atomic_half": oc.grids.Atomic(r0=1.0, h=1 / 16, n=33, t0=1 / 32),
    "mapped_half": oc.grids.Mapped(np.sinh, np.cosh, np.arcsinh, h=1 / 16, n=41, t0=1 / 32),
    "log": oc.grids.Log(r0=1e-3, h=1 / 8, n=73),
}
FOLD_CASES: dict[str, tuple[Any, float, dict[str, Any]]] = {
    "hilbert": (K.hilbert, 0.5, {}),
    "lorentzian": (lambda: K.lorentzian(0.1), 0.0, {}),
    "causal": (lambda: K.causal_exponential(1.0), 0.0, {}),
    "gaussian": (lambda: K.gaussian(0.5), 0.0, {}),
    "riemann_liouville": (lambda: K.riemann_liouville(0.5), 0.5, {}),
    "gauss+r": (lambda: K.gaussian(0.5), 0.0, {"data": oc.Form(oc.power(1, at=0))}),
    "below+fam": (BELOW, 0.0, {"data": oc.Form(extra=[oc.power(0.5, at=0.2)])}),
    "above+fam": (ABOVE, 0.5, {"data": oc.Form(extra=[oc.power(-0.5, at=1.3)])}),
    "two_sided+r": (TWO_SIDED, 0.0, {"data": oc.Form(oc.power(0.5, at=0.2))}),
    "below+r": (BELOW, 0.0, {"data": oc.Form(oc.power(1, at=-0.05), oc.power(0.5, at=0.2))}),
}
FOLD_SITES = [pytest.param(*params) for params in itertools.product(FOLD_GRIDS, FOLD_CASES, (1, -1), (2, 6))]


def folded_sites(grid, name, sign, order):
    make, theta, options = FOLD_CASES[name]
    kernel, at = make(), FOLD_GRIDS[grid]
    try:
        return Sites(
            parity.folded(kernel, sign),
            at,
            order=order,
            theta=theta,
            start=parity.start(at),
            images=len(kernel.terms),
            **options,
        )
    except ValueError:
        return None


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(("grid", "name", "sign", "order"), thin(FOLD_SITES))
def test_the_core_finds_the_sites_of_a_folded_kernel(grid, name, sign, order):
    sites = folded_sites(grid, name, sign, order)
    if sites is None:
        pytest.skip("the Python planner rejects this plan")
    same_sites(sites)
    same_taus(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of", r"ignore:\S+ needs steps")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize(
    ("grid", "name", "sign"),
    [
        ("atomic_half", "hilbert", "odd"),
        ("atomic_half", "causal", "even"),
        ("mapped_half", "lorentzian", "even"),
        ("log", "gaussian", "odd"),
        ("atomic", "gauss+r", "odd"),
        ("atomic_half", "two_sided+r", "even"),
        ("atomic_half", "below+r", "odd"),
    ],
)
def test_a_folded_plan_plans_in_the_core(monkeypatch, backend, grid, name, sign):
    make, theta, forms = FOLD_CASES[name]
    at = FOLD_GRIDS[grid]
    options: dict[str, Any] = {"order": 6, "output_shift": theta, "parity": sign, "backend": backend, **forms}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(make(), at, **options)
    conv = oc.Conv(make(), at, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(at.r**2)) * (at.r if sign == "odd" else 1)
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of", r"ignore:\S+ needs steps")
@pytest.mark.parametrize(
    ("grid", "kernel", "sign"),
    [
        ("atomic_half", K.thin_disc, "even"),
        ("log", lambda: K.exponential(1.5), "odd"),
        ("atomic_half", lambda: K.multipole(0), "odd"),
    ],
)
def test_a_folded_plan_the_python_planner_rejects_raises_its_error(monkeypatch, grid, kernel, sign):
    options: dict[str, Any] = {"order": 6, "parity": sign}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        with pytest.raises(ValueError) as python:
            oc.Conv(kernel(), FOLD_GRIDS[grid], **options)
    with pytest.raises(ValueError) as found:
        oc.Conv(kernel(), FOLD_GRIDS[grid], **options)
    assert str(found.value) == str(python.value)


def infinite(point, placeholder=0.0, **kwargs):
    """e^(-x^2 / 8) (1 + |x|^(-1/2)) at x = 0, or in rho = e^x at rho = 1, as test_sampled has it."""

    def make(grid, theta):
        z = ts.lattice(grid, -theta if point else theta)
        with np.errstate(divide="ignore"):
            values = np.exp(-(z**2) / 8) * (1 + np.abs(np.expm1(z) if point else z) ** -0.5)
        values[~np.isfinite(values)] = placeholder
        return ts.Sampled(values, form=oc.Form(extra=[oc.power(-0.5, at=point)]), **kwargs)

    return make


def log_family(grid, theta):
    return ts.Sampled(ts.with_family(ts.lattice(grid, theta), 2), form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))


OWN_LOGGED = U(h=0.05, n=21)
OWN_CASES: dict[str, tuple[Any, Any, Any]] = {
    "ones": (
        lambda g, _: ts.Sampled(np.ones(2 * g.n - 1), form=oc.Form(extra=[oc.power(0.5, at=0)])),
        U(h=0.1, n=11),
        None,
    ),
    "x log": (log_family, OWN_LOGGED, oc.Form(oc.power(0.5, at=0))),
    "x log+fam": (log_family, OWN_LOGGED, oc.Form(extra=[oc.power(0.5, at=0.33)])),
    "x log+void": (log_family, OWN_LOGGED, oc.Form(extra=[oc.power(-0.5, at=float(OWN_LOGGED.r[7]))])),
    "x inf": (infinite(0), ts.WIDE, None),
    "rho inf": (infinite(1, homogeneous=0), SAMPLED_LOG, None),
}
OWN_SITES = [pytest.param(*params) for params in itertools.product(OWN_CASES, (4, 6), (0.0, 0.5))]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("name", "order", "theta"), OWN_SITES)
def test_the_core_finds_the_sites_of_a_kernel_with_families(name, order, theta):
    make, grid, data = OWN_CASES[name]
    try:
        kernel = make(grid, theta).bind(grid, theta, order=order, eps=PLAN_EPS, split=False)
        sites = Sites(kernel, grid, order=order, theta=theta, data=data)
    except ValueError:
        pytest.skip("the Python planner rejects this plan")
    assert sites.own
    same_sites(sites)
    same_taus(sites)


def cannot_split(n, scale, families):
    grid = U(h=0.05, n=n)
    form = oc.Form(extra=[oc.power(a, at=0, logs=1) for a in families])
    return ts.Sampled(ts.with_family(ts.lattice(grid, 0.5), scale), form=form), grid


def limit_row():
    kernel = ts.Sampled(np.ones(21), form=oc.Form(oc.power(-0.75, at=0), extra=[oc.power(0.5, at=0)]))
    data, result = oc.Form(oc.power(-0.75, at=1.0)), oc.Form(oc.power(-0.5, at=1.0))
    return kernel, U(h=0.2, n=11), {"order": 4, "data": data, "result": result}


def own_plan(n, order, scale, families, power):
    kernel, grid = cannot_split(n, scale, families)
    data = oc.Form(oc.power(power, at=0)) if power else None
    return kernel, grid, {"order": order, "output_shift": 0.5, "data": data}


def infinite_plan(backend):
    return infinite(1, 1e300, homogeneous=0)(ts.LOG, 0.0), ts.LOG, {"order": 6, "backend": backend}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    ("make", "error"),
    [
        pytest.param(lambda: own_plan(61, 6, 2, [2], 0.5), None, id="data point"),
        pytest.param(lambda: own_plan(61, 15, 0.5, [2], 0.0), None, id="order 15", marks=pytest.mark.slow),
        pytest.param(lambda: own_plan(61, 6, 2, [2, 4, 6], 0.0), None, id="three members", marks=pytest.mark.slow),
        pytest.param(lambda: own_plan(7, 4, 2, [2], 0.0), None, id="seven nodes"),
        pytest.param(lambda: infinite_plan("dense"), None, id="rho inf-dense"),
        pytest.param(lambda: infinite_plan("fmm"), None, id="rho inf-fmm"),
        pytest.param(limit_row, NotImplementedError, id="limit row"),
    ],
)
def test_a_sampled_kernel_with_families_plans_in_the_core_or_raises(monkeypatch, make, error):
    kernel, grid, options = make()
    if error is not None:
        with monkeypatch.context() as m:
            m.setattr(core, "reason", lambda *_, **__: "forced")
            with pytest.raises(error) as python:
                oc.Conv(kernel, grid, **options)
        with pytest.raises(error) as found:
            oc.Conv(kernel, grid, **options)
        assert str(found.value) == str(python.value)
        return
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, grid, **options)
    conv = oc.Conv(kernel, grid, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = ts.smooth(grid.r)
    want = python.execute(f)
    scale = np.abs(want).max() + abs(python._corrections) @ np.abs(f)  # noqa: SLF001
    assert np.all(np.abs(conv.execute(f) - want) <= 1e-13 * scale)


def wide_family(grid, theta):
    return ts.Sampled(ts.with_family(ts.lattice(grid, theta), 1 / 8), form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))


SPLIT_CASES: dict[str, tuple[Any, Any, Any]] = {
    "x log": (log_family, SAMPLED_GRID, None),
    "wide": (wide_family, ts.WIDE, None),
    "x inf": (infinite(0), ts.WIDE, None),
    "ones": OWN_CASES["ones"],
}
SPLIT_SITES = [pytest.param(*params) for params in itertools.product(SPLIT_CASES, (4, 6), (0.0, 0.5))]
CHAIN_DATA = oc.Form(extra=[oc.log(at=0)])
SPLIT_CASES |= {
    "chain 17": (lambda g, _: ts.chain_kernel(g, g.n), U(h=1 / 4, n=17), CHAIN_DATA),
    "chain 33": (lambda g, _: ts.chain_kernel(g, g.n), U(h=1 / 8, n=33), CHAIN_DATA),
    "x inf data": (infinite(0), ts.WIDE, CHAIN_DATA),
}
SPLIT_SITES += [pytest.param(name, order, 0.0) for name in ("chain 17", "chain 33", "x inf data") for order in (4, 6)]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("name", "order", "theta"), thin(SPLIT_SITES[:16]) + SPLIT_SITES[16:])
def test_the_core_finds_the_sites_of_a_split_kernel(name, order, theta):
    make, grid, data = SPLIT_CASES[name]
    try:
        kernel = make(grid, theta).bind(grid, theta, order=order, eps=PLAN_EPS)
        sites = Sites(kernel, grid, order=order, theta=theta, data=data)
    except ValueError:
        pytest.skip("the Python planner rejects this plan")
    assert sites.split_reach is not None
    same_sites(sites)
    same_taus(sites)


def split_plan(name, theta, backend):
    make, grid, data = SPLIT_CASES[name]
    kernel = infinite(0, 1e300)(grid, theta) if name == "x inf" else make(grid, theta)
    return kernel, grid, {"order": 6, "output_shift": theta, "data": data, "backend": backend}, ts.smooth


def chain_plan(n, h, *, odd):
    grid = U(h=h, n=n)
    options = {"order": 6, "data": CHAIN_DATA, "parity": "odd" if odd else None}
    return ts.chain_kernel(grid, 2 * n - 1 if odd else n), grid, options, ts.chain_data


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: split_plan("x log", 0.0, "dense"), id="x log-0-dense"),
        pytest.param(lambda: split_plan("x log", 0.5, "fmm"), id="x log-0.5-fmm"),
        pytest.param(lambda: split_plan("x inf", 0.0, "fmm"), id="x inf-fmm"),
        pytest.param(lambda: chain_plan(65, 1 / 16, odd=True), id="chain odd"),
        pytest.param(lambda: chain_plan(33, 1 / 8, odd=False), id="chain 33", marks=pytest.mark.slow),
    ],
)
def test_a_split_kernel_plans_in_the_core(monkeypatch, make):
    kernel, grid, options, data = make()
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, grid, **options)
    conv = oc.Conv(kernel, grid, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = data(grid.r)
    want = python.execute(f)
    scale = np.abs(want).max() + abs(python._corrections) @ np.abs(f)  # noqa: SLF001
    assert np.all(np.abs(conv.execute(f) - want) <= 1e-13 * scale)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(("grid", "name"), [("atomic_half", "hilbert"), ("log", "lorentzian")])
def test_the_core_fmm_takes_the_pairs_of_the_python_fmm_under_the_fold(grid, name):
    sites = folded_sites(grid, name, 1, 6)
    rule = sites.rule()
    python, far, near = python_fmm_pairs(rule.points, FMM_EPS)
    backend = core.CoreFMM(describe(sites), rule.points, FMM_EPS)
    assert (backend.p, backend.tree.depth) == (python.p, python.tree.depth)
    np.testing.assert_allclose(backend.rates, python.rates, rtol=1e-12, atol=1e-12 / python.tree.width)
    assert core_fmm_pairs(backend) == (far, near)


WRONG = {
    "mismatch": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y)),
        support="r > y",
        value=lambda y, r: 2 / np.sqrt(r - y),
    ),
    "growth": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y)),
        oc.Term(-1.0, oc.power(-0.5, at=lambda y: y)),
        support="r > y",
        value=lambda y, r: np.zeros(np.broadcast_shapes(np.shape(y), np.shape(r))),
    ),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", WRONG)
def test_the_core_checks_that_the_terms_add_up_to_the_value(name):
    with pytest.raises(ValueError) as python:
        Sites(WRONG[name](), GRID, order=6).rule()
    found = core.CoreSites(WRONG[name](), GRID, order=6)
    with pytest.raises(ValueError) as caught:
        found.rule()
    assert str(caught.value) == str(python.value)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_complex_coefficient_leaves_the_core():
    kernel = oc.Kernel(oc.Term(lambda y, r: 1j * np.cos(r - y), oc.power(-0.5, at=lambda y: y)), support="r > y")
    with pytest.raises(Fallback, match="coefficient"):
        core.CoreSites(kernel, GRID, order=6)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["1", "7-0.7", "8-0.5"])
@pytest.mark.parametrize(("start", "theta"), [(0, 0.0), (0.5, 0.0), (0, 0.5)])
def test_the_core_finds_the_kept_pair_of_the_python_planner(name, start, theta):
    grid = U(h=1 / 64, n=60, start=start / 64)
    python = Sites(DIFFERENCE[name](), grid, order=6, theta=theta)
    python.rule()
    found = core.CoreSites(DIFFERENCE[name](), grid, order=6, theta=theta)
    weights, pairs = python.left_out()
    lags = np.arange(-59, len(python.y))
    for some in (lags, lags[::7], lags[lags <= 0], lags[lags >= 0], np.unique(pairs[:, 0] - pairs[:, 1])):
        assert found.kept_pair(some, weights) == python.kept_pair(some, weights)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_summary_names_the_core_for_a_plan_of_the_slice():
    assert planner(oc.Conv(K.abel(), GRID, order=6, output_shift=0.5)) == "planner: core"


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_first_plan_whose_weights_the_store_lacks_stays_in_the_core(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(stored, "shipped", lambda: None)
    first = oc.Conv(K.abel(), GRID, order=7)
    second = oc.Conv(K.abel(), GRID, order=7)
    assert (planner(first), planner(second)) == ("planner: core", "planner: core")
    same_matrix(second._corrections, first._corrections)  # noqa: SLF001


LONE_H = 1 / 100
LONE = (K.abel(), U(h=LONE_H, n=101))
LONE_DATA = oc.Form(oc.power(-0.5, at=0.5 + LONE_H / 4))  # 18 families of one site whose rows do not ship


def lone_keys(sites):
    """The direct records of the families of one site, and the rows records they no longer read."""
    lone = [g for g in sites.groups.values() if g.direct]
    direct = {tables.direct_key(g.problem, g.offsets, len(g.offsets)) for g in lone}
    rows = {tables.rows_key(q, g.offsets, len(g.offsets)) for g in lone for q in tables.far_reduced(g.problem)}
    return direct, rows


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_takes_a_family_of_one_site_from_its_own_problem():
    sites = Sites(*LONE, data=LONE_DATA)
    same_sites(sites)
    direct, _ = lone_keys(sites)
    assert len(direct) == 18
    assert analyse(sites).direct() == direct


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_first_plan_with_families_of_one_site_stays_in_the_core(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    first = oc.Conv(*LONE, data=LONE_DATA)
    assert planner(first) == "planner: core"
    python = Sites(*LONE, data=LONE_DATA)
    direct, rows = lone_keys(python)
    into = stored.store()
    assert into is not None
    assert all(into.origin(key) == "computed" for key in direct)
    assert not any(into.origin(key) for key in rows)  # no rows solved
    same_matrix(first._corrections, python.rule().corrections)  # noqa: SLF001
    sites = core.CoreSites(*LONE, data=LONE_DATA)
    sites.rule()
    assert sites.classes() == python.classes()


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:openconv .* no more solved weights")
def test_a_store_that_keeps_no_records_hands_the_plan_to_python(tmp_path, monkeypatch):
    full = Store(None, tmp_path, limit=1)
    monkeypatch.setattr(stored, "store", lambda: full)
    conv = oc.Conv(K.abel(), GRID, order=7)
    assert planner(conv) == "planner: Python (a record the store lacks)"


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:openconv .* no more solved weights")
def test_a_full_store_walks_each_output_once(tmp_path, monkeypatch):
    full = Store(stored.shipped(), tmp_path, limit=1)
    monkeypatch.setattr(stored, "store", lambda: full)
    walked = []
    output = Sites.output
    monkeypatch.setattr(Sites, "output", lambda self, i: walked.append(i) or output(self, i))
    conv = oc.Conv(K.logarithmic(), U(h=1 / 199, n=200), data=oc.Form(oc.power(0.5, at=0.0)))
    assert planner(conv) == "planner: Python (a record the store lacks)"
    assert len(walked) <= 200 + 1


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_first_plan_with_two_errors_raises_the_first_of_the_python_planner(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    h = 2.5 / 80
    data = oc.Form(oc.power(-0.6, at=60 * h), extra=[oc.power(0.5, at=0.0, logs=1)])
    for _ in range(2):  # a first plan, then one with the records of the first
        with pytest.raises(ValueError, match=r"the integral diverges at y = 1\.875"):
            oc.Conv(K.riesz(0.6), U(h=h, n=81), order=18, data=data)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_first_plan_steps_through_each_group_once(tmp_path, monkeypatch):
    class Steps(dict):
        count = 0

        def __iter__(self):
            for key in super().__iter__():
                Steps.count += 1
                yield key

        def __reversed__(self):
            for key in super().__reversed__():
                Steps.count += 1
                yield key

        def items(self):
            for item in super().items():
                Steps.count += 1
                yield item

        def values(self):
            for value in super().values():
                Steps.count += 1
                yield value

    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    primers = []
    analyse = core.Primer.analyse

    def counted(self):
        analyse(self)
        self.groups = Steps()
        primers.append(self)

    monkeypatch.setattr(core.Primer, "analyse", counted)
    h = 1 / 199
    conv = oc.Conv(K.abel(), U(h=h, n=200), data=oc.Form(oc.power(-0.5, at=0.5 + h / 4)))
    assert planner(conv) == "planner: core"
    assert Steps.count <= 2 * len(primers[0].groups)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_first_plan_whose_stencil_checks_the_store_lacks_stays_in_the_core(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(stored, "shipped", lambda: None)
    kernel, options = case("6+fam")
    first = oc.Conv(kernel, U(h=1 / 64, n=24), order=2, **options)
    second = oc.Conv(kernel, U(h=1 / 64, n=24), order=2, **options)
    assert (planner(first), planner(second)) == ("planner: core", "planner: core")
    same_matrix(second._corrections, first._corrections)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_first_plan_walks_few_outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(stored, "shipped", lambda: None)
    walked = []
    output = Sites.output
    monkeypatch.setattr(Sites, "output", lambda self, i: walked.append(i) or output(self, i))
    conv = oc.Conv(K.riesz(0.3), U(h=1 / 1999, n=2000))
    assert planner(conv) == "planner: core"
    assert len(walked) <= 100


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_first_plan_with_parity_stays_in_the_core(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(stored, "shipped", lambda: None)
    options: dict[str, Any] = {"order": 7, "output_shift": 0.5, "parity": "odd"}
    conv = oc.Conv(K.hilbert(), GRID, **options)
    assert planner(conv) == "planner: core"
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(K.hilbert(), GRID, **options)
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_first_plans_from_threads_stay_in_the_core(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(stored, "shipped", lambda: None)
    with ThreadPoolExecutor(4) as pool:
        convs = list(pool.map(lambda _: oc.Conv(K.abel(), GRID, order=7), range(4)))
    assert {planner(conv) for conv in convs} == {"planner: core"}
    for conv in convs[1:]:
        same_matrix(conv._corrections, convs[0]._corrections)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_threads_plan_in_the_core_alike():
    def plan(name):
        return core.CoreSites(KERNELS[name](), GRID, order=6, theta=0.5).rule()

    with ThreadPoolExecutor(4) as pool:
        rules = list(pool.map(plan, ["12", "13", "12", "13"] * 4))
    for rule, alone in zip(rules, map(plan, ["12", "13"] * 8), strict=True):
        agree(rule, alone)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_user_kernel_in_the_slice_plans_in_the_core():
    kernel = oc.Kernel(oc.Term(lambda _y, r: 1 + r * r, oc.power(-0.5, at=lambda y: y)), support="r > y")
    oc.Conv(kernel, GRID, order=6)
    assert planner(oc.Conv(kernel, GRID, order=6)) == "planner: core"
    agree(core.CoreSites(kernel, GRID, order=6).rule(), Sites(kernel, GRID, order=6).rule())


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(
    ("cap", "value"),
    [("MAX_CORE_RATIOS", 0), ("MAX_RATIO_BITS", 32)],
)
def test_the_python_planner_takes_what_the_core_cannot_hold(monkeypatch, cap, value):
    monkeypatch.setattr(core_sites, cap, value)
    kernel, grid = BIG_PLANS["pair-at-0"]()
    assert planner(oc.Conv(kernel, grid, order=6)) == f"planner: Python (a plan past {cap})"


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_divergent_plan_raises_the_python_planners_error():
    with pytest.raises(ValueError, match="diverges"):
        oc.Conv(K.abel_inverse_kernel(), U(h=1 / 64, n=60), order=6)


USER = {
    "user": lambda: oc.Kernel(
        oc.Term(lambda _y, r: 1 + r * r, oc.power(-0.5, at=lambda y: y + 1 / 128)),
        support="r > y",
    ),
    "tiny": lambda: oc.Kernel(
        oc.Term(1e-305, oc.power(-0.5, at=lambda y: y), oc.power(3, at=0)),
        support="r > y",
    ),
    "small": lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.001, at=lambda y: y)), support="r > y"),
}
NOT_AFFINE = {
    "square": lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y * y))),
    "root": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(0.5, at=lambda y: np.sqrt(np.where(y >= 0, y, np.nan)))),
        support="r > y",
    ),
}
COMPLEX_KERNELS = {
    "pair": lambda: oc.Kernel(oc.Term(lambda _y, r: 1 + r * r, oc.power(-0.5, at=lambda y: y + 0.3j))),
    "pair-log": lambda: oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: y + 0.2j, logs=1))),
    "pair-curved": lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y * y + 0.1j))),
    "emath": lambda: oc.Kernel(oc.Term(1.0, oc.power(0.5, at=np.emath.sqrt)), support="r > y"),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_the_core_finds_the_sites_of_a_kernel_of_19_digit_ratios(theta):
    sites = Sites(USER["small"](), GRID, order=6, theta=theta)
    assert any(b"/1152921504606846976" in encode(g.problem.canon()) for g in sites.groups.values())
    same_sites(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_the_core_plans_a_kernel_of_19_digit_ratios_as_the_python_planner(theta):
    python = Sites(USER["small"](), GRID, order=6, theta=theta).rule()
    agree(core.CoreSites(USER["small"](), GRID, order=6, theta=theta).rule(), python)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", [*KERNELS, *USER, *NOT_AFFINE, *COMPLEX_KERNELS])
def test_the_core_kernel_agrees_with_numpy(name):
    kernel = {**KERNELS, **USER, **NOT_AFFINE, **COMPLEX_KERNELS}[name]()
    sites = Sites(kernel, GRID, order=0 if name in COMPLEX_KERNELS else 6)
    rng = np.random.default_rng(1)
    s = np.concatenate([rng.uniform(-0.5, 1.5, (40, 7)), np.tile(GRID.t[:7], (5, 1))])
    t = np.concatenate([rng.uniform(-0.5, 1.5, (40, 9)), np.tile(np.r_[GRID.t[:7], 0.0, -GRID.t[3]], (5, 1))])
    got = describe(sites).outer(s, t)
    with np.errstate(all="ignore"):
        want = sites.kernel_in_t(s[:, :, None], t[:, None, :])
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_array_equal(np.isinf(got), np.isinf(want))
    ok = np.isfinite(want)
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-12, atol=0)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("l", [0, 1, 3, 8, 30, 1000])
@pytest.mark.parametrize("kappa", [1.0, 37.0, 2000.0])
def test_the_core_value_of_kernel_19_agrees_with_numpy(l, kappa):  # noqa: E741
    sites = Sites(K.screened_multipole(l, kappa), GRID, order=6)
    rng = np.random.default_rng(1)
    s = np.concatenate([rng.uniform(-0.5, 1.5, (40, 7)), np.tile(np.r_[GRID.t[:5], 0.0, np.inf], (5, 1))])
    t = np.concatenate([rng.uniform(-0.5, 1.5, (40, 9)), np.tile(np.r_[GRID.t[:7], 0.0, -GRID.t[3]], (5, 1))])
    got = describe(sites).outer(s, t)
    with np.errstate(all="ignore"):
        want = sites.kernel_in_t(s[:, :, None], t[:, None, :])
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_array_equal(np.isinf(got), np.isinf(want))
    ok = np.isfinite(want)
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-11, atol=np.finfo(float).tiny)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_takes_the_value_of_kernel_19_in_c(monkeypatch):
    sites = Sites(K.screened_multipole(1, 1.0), GRID, order=6)
    rng = np.random.default_rng(2)
    s, t = rng.uniform(0.01, 1.5, (40, 7)), rng.uniform(0.01, 1.5, (40, 9))
    want = sites.kernel_in_t(s[:, :, None], t[:, None, :])
    kern = describe(sites)
    monkeypatch.setattr(builtin.Screened, "__call__", lambda *_: pytest.fail("the Python value"))
    np.testing.assert_allclose(kern.outer(s, t), want, rtol=1e-13, atol=0)


EDGES = {
    "12": (K.abel, -1e-9, 2.0),
    "user": (USER["user"], -1e-9, 2.0),
    "below": (lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y)), support="r < y"), 1e-9, -1.0),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", EDGES)
def test_the_core_kernel_keeps_a_tile_at_the_edge_of_the_support(name):
    kernel, step, outside = EDGES[name]
    sites = Sites(kernel(), GRID, order=6)
    t = np.tile(np.linspace(0.0, 1.0, 512), (3, 1))
    s = np.array([[t[0, 255] + step], [t[0, 256] + step], [outside]])
    got = describe(sites).outer(s, t)
    with np.errstate(all="ignore"):
        want = sites.kernel_in_t(s[:, :, None], t[:, None, :])
    np.testing.assert_array_equal(got == 0, want == 0)
    ok = np.isfinite(want) & (want != 0)
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-12, atol=0)


CURVED_GRID = U(h=1 / 512, n=300, start=0.5 / 512)


def curved_points(name):
    sites = Sites({**NOT_AFFINE, **COMPLEX_KERNELS}[name](), CURVED_GRID, order=0)
    return sites, sites.rule()


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["pair", "pair-log", "pair-curved"])
def test_a_complex_point_takes_a_table_and_a_general_curve(name):
    kern = describe(Sites(COMPLEX_KERNELS[name](), CURVED_GRID, order=0))
    assert len(kern.general) == 1
    assert kern.curves() == []


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize("grid", ["sinh", "uniform"])
def test_a_point_complex_off_the_outputs_plans_in_the_core(monkeypatch, grid, backend):
    at = {**MAPPED_GRIDS, "uniform": CURVED_GRID}[grid]
    kernel = COMPLEX_KERNELS["emath"]()
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, at, order=0, backend=backend)
    conv = oc.Conv(kernel, at, order=0, backend=backend)
    assert planner(conv) == "planner: core"
    f = np.exp(-(at.r**2))
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())


OUTER_SITES = [
    (name, order, theta, n) for name in OUTER_PAIRS for order, theta in ((2, 0.0), (6, 0.0), (6, 0.5)) for n in (24, 60)
]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("name", "order", "theta", "n"), OUTER_SITES)
def test_the_core_finds_the_sites_of_pairs_beyond_the_range(name, order, theta, n):
    same_sites(python_sites(name, order, 0.5, theta, n))


INNER_SITES = [
    (name, order, theta, n) for name in INNER_PAIRS for order, theta in ((2, 0.0), (6, 0.0), (6, 0.5)) for n in (24, 60)
] + [("12+pair", order, theta, 60) for order, theta in ((2, 0.0), (6, 0.0), (6, 0.5))]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("name", "order", "theta", "n"), INNER_SITES)
def test_the_core_finds_the_sites_of_pairs_within_the_range(name, order, theta, n):
    same_sites(python_sites(name, order, 0.5, theta, n))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["pair+fam", *PAIR_FAMILIES])
@pytest.mark.parametrize(("order", "theta"), [(2, 0.0), (6, 0.0), (6, 0.5)])
def test_the_core_finds_the_sites_of_pairs_next_to_extra_families(name, order, theta):
    sites = python_sites(name, order, 0.5, theta, 24)
    assert any(g.families and any(e.lifted for e in g.problem.earlier) for g in sites.groups.values())
    same_sites(sites)
    same_taus(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["lorentzian", "pair-log"])
def test_a_pair_within_the_range_at_order_0_plans_in_the_core(name):
    same_sites(python_sites(name, 0, 0.5, 0.0, 24))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize("name", ["1+below", "1+above-log", "user-beyond"])
def test_a_plan_with_a_pair_beyond_the_range_plans_in_the_core(monkeypatch, name, backend):
    kernel, forms = case(name)
    grid = U(h=1 / 64, n=60, start=0.5 / 64)
    options: dict[str, Any] = {"order": 6, "backend": backend, **forms}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, grid, **options)
    conv = oc.Conv(kernel, grid, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(grid.r**2))[:, None] * np.array([1, 1j, 2])
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize("name", ["lorentzian", "gauss+pair-log", "gauss+pair+fam"])
def test_a_plan_with_a_pair_within_the_range_plans_in_the_core(monkeypatch, name, backend):
    kernel, forms = case(name)
    grid = U(h=1 / 64, n=60, start=0.5 / 64)
    options: dict[str, Any] = {"order": 6, "backend": backend, **forms}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, grid, **options)
    conv = oc.Conv(kernel, grid, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(grid.r**2))[:, None] * np.array([1, 1j, 2])
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["1+below", "6+beyond"])
def test_the_core_classes_pairs_beyond_the_range_as_python(name):
    kernel, forms = case(name)
    args = (kernel, U(h=1 / 64, n=24, start=0.5 / 64))
    python = Sites(*args, order=6, **forms)
    python.rule()
    sites = core.CoreSites(*args, order=6, **forms)
    sites.rule()
    assert sites.classes() == python.classes()


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    "name",
    ["lorentzian", "lorentzian-tight", "gauss+pair", "gauss+end-host", "two-pairs", "cut-host", "4+inpair"],
)
@pytest.mark.parametrize("n", [24, 60])
def test_the_core_classes_pairs_within_the_range_as_python(name, n):
    kernel, forms = case(name)
    args = (kernel, U(h=1 / 64, n=n, start=0.5 / 64))
    python = Sites(*args, order=6, **forms)
    python.rule()
    sites = core.CoreSites(*args, order=6, **forms)
    sites.rule()
    assert sites.classes() == python.classes()


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_pair_at_the_fold_gap_leaves_the_core():
    with pytest.raises(Fallback, match="at its bound"):
        core.CoreSites(K.lorentzian(np.sqrt(108) / 64), U(h=1 / 64, n=24, start=0.5 / 64), order=6).rule()


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", [*NOT_AFFINE, *COMPLEX_KERNELS])
def test_the_core_dense_matrix_of_points_not_affine_in_y_is_the_python_one(name):
    sites, rule = curved_points(name)
    got, want = core.CoreDense(describe(sites), rule.points).matrix, Dense(rule.points).matrix
    np.testing.assert_array_equal(got == 0, want == 0)
    assert np.all(np.abs(got - want) <= 1e-12 * np.abs(want).max(1, keepdims=True))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", [*NOT_AFFINE, *COMPLEX_KERNELS])
def test_the_core_fmm_takes_the_pairs_of_points_not_affine_in_y(name):
    sites, rule = curved_points(name)
    python, far, near = python_fmm_pairs(rule.points, FMM_EPS)
    backend = core.CoreFMM(describe(sites), rule.points, FMM_EPS)
    assert (backend.p, backend.tree.depth) == (python.p, python.tree.depth)
    np.testing.assert_allclose(backend.rates, python.rates, rtol=1e-12, atol=1e-12 / python.tree.width)
    assert core_fmm_pairs(backend) == (far, near)
    meets_criterion_4(sites, rule, data(CURVED_GRID.n))


def strict(y):
    if np.any(np.asarray(y) < 0):
        raise ValueError("a negative y")
    return np.sqrt(y)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("grid", ["sinh", "atomic", "uniform"])
def test_a_point_that_raises_off_the_outputs_plans_in_the_core(monkeypatch, grid):
    at = {**MAPPED_GRIDS, "uniform": CURVED_GRID}[grid]
    kernel = oc.Kernel(oc.Term(1.0, oc.power(0.5, at=strict)), support="r > y")
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, at, order=0, backend="dense")
    conv = oc.Conv(kernel, at, order=0, backend="dense")
    assert planner(conv) == "planner: core"
    f = np.exp(-(at.r**2))
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize(
    ("name", "order"),
    [("square", 0), ("root", 0), pytest.param("square", 6, marks=pytest.mark.slow)],
)
def test_a_point_that_is_not_affine_in_y_plans_in_the_core(monkeypatch, backend, name, order):
    grid = CURVED_GRID if order == 0 else GRID
    options: dict[str, Any] = {"order": order, "backend": backend}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(NOT_AFFINE[name](), grid, **options)
    conv = oc.Conv(NOT_AFFINE[name](), grid, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(grid.r**2))[:, None] * np.array([1, 1j])
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())


LONG_GRIDS = {
    "log": oc.grids.Log(r0=1e-3, h=1 / 40, n=300),
    "sinh": oc.grids.Sinh(r0=0.05, h=1 / 40, n=300, t0=1 / 80),
    "atomic": oc.grids.Atomic(r0=0.01, h=1 / 40, n=300, t0=1 / 80),
    "mapped": oc.grids.Mapped(np.sinh, np.cosh, np.arcsinh, h=1 / 40, n=300, t0=1 / 80),
}
T_NAMES = [
    (grid, name)
    for grid in LONG_GRIDS
    for name in ("1", "6", "9", "12", "16", "18-1", "19-1", "20")
    if (grid, name) not in {("log", "12"), ("log", "16")}
]
MAPPED_CONVS = [
    ("sinh", "12", 6, 0.5),
    ("mapped", "9", 6, 0.5),
    ("log", "20", 6, 0.5),
    ("atomic", "6", 6, 0.0),
    ("sinh", "12", 0, 0.5),
]


def mapped_points(grid, name):
    try:
        sites = Sites(mapped_case(name)[0], grid, order=0, theta=THETA.get(name, 0.0))
        return sites, sites.rule()
    except ValueError:
        pytest.skip("the Python planner rejects this plan")


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("grid", MAPPED_GRIDS)
@pytest.mark.parametrize("name", [*KERNELS, *NOT_AFFINE])
def test_the_core_kernel_agrees_with_numpy_on_mapped_grids(grid, name):
    t = MAPPED_GRIDS[grid].t
    try:
        sites = Sites({**KERNELS, **NOT_AFFINE}[name](), MAPPED_GRIDS[grid], order=0)
    except ValueError:
        pytest.skip("the Python planner rejects this plan")
    rng = np.random.default_rng(1)
    s, u = rng.uniform(t[0], t[-1], (40, 7)), rng.uniform(t[0], t[-1], (40, 9))
    got = describe(sites).outer(s, u)
    with np.errstate(all="ignore"):
        want = sites.kernel_in_t(s[:, :, None], u[:, None, :])
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_array_equal(np.isinf(got), np.isinf(want))
    ok = np.isfinite(want)
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-12, atol=0)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("grid", "name"), T_NAMES)
def test_the_core_dense_matrix_agrees_with_the_python_one_on_mapped_grids(grid, name):
    sites, rule = mapped_points(LONG_GRIDS[grid], name)
    got, want = core.CoreDense(describe(sites), rule.points).matrix, Dense(rule.points).matrix
    np.testing.assert_array_equal(got == 0, want == 0)
    assert np.all(np.abs(got - want) <= 1e-12 * np.abs(want).max(1, keepdims=True))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("grid", "name"), T_NAMES)
def test_the_core_fmm_takes_the_pairs_of_the_python_fmm_on_mapped_grids(grid, name):
    sites, rule = mapped_points(LONG_GRIDS[grid], name)
    python, far, near = python_fmm_pairs(rule.points, FMM_EPS)
    backend = core.CoreFMM(describe(sites), rule.points, FMM_EPS)
    assert (backend.p, backend.tree.depth) == (python.p, python.tree.depth)
    np.testing.assert_allclose(backend.rates, python.rates, rtol=1e-12, atol=1e-12 / python.tree.width)
    assert core_fmm_pairs(backend) == (far, near)
    meets_criterion_4(sites, rule, data(LONG_GRIDS[grid].n))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_drops_the_probes_that_a_map_takes_past_the_doubles():
    sites = Sites(K.gaussian(0.5), oc.grids.Log(r0=1e-3, h=1, n=200), order=0)
    s = np.array([[0.5]])
    want = sites.kernel_in_t(s[:, :, None], s[:, None, :])
    np.testing.assert_allclose(describe(sites).outer(s, s), want, rtol=1e-12, atol=0)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize(("grid", "name", "order", "theta"), MAPPED_CONVS)
def test_a_plan_on_a_mapped_grid_plans_in_the_core(monkeypatch, backend, grid, name, order, theta):  # noqa: PLR0913, PLR0917
    options: dict[str, Any] = {"order": order, "output_shift": theta, "backend": backend}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(mapped_case(name)[0], MAPPED_GRIDS[grid], **options)
    conv = oc.Conv(mapped_case(name)[0], MAPPED_GRIDS[grid], **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(MAPPED_GRIDS[grid].r ** 2))[:, None] * np.array([1, 1j, 2])
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())


DENSE = {**PLANS, "two-sided": lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y)))}


def core_points(name, n=60, start=0.5):
    args = (DENSE[name](), U(h=1 / 64, n=n, start=start / 64))
    try:
        Sites(*args, order=6).rule()
    except ValueError:
        pytest.skip("the Python planner rejects this plan")
    sites = core.CoreSites(*args, order=6)
    return sites, sites.rule()


def python_points(name, n=60, start=0.5):
    try:
        kernel = {**MULTI, **SINGULAR, **LATER, **LOGS}[name]()
        sites = Sites(kernel, U(h=1 / 64, n=n, start=start / 64), order=6, theta=THETA.get(name, 0.0))
        return sites, sites.rule()
    except ValueError:
        pytest.skip("the Python planner rejects this plan")


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", DENSE)
def test_the_core_dense_matrix_agrees_with_the_python_one(name):
    sites, rule = core_points(name)
    got, want = core.CoreDense(describe(sites), rule.points).matrix, Dense(rule.points).matrix
    np.testing.assert_array_equal(got == 0, want == 0)
    assert np.all(np.abs(got - want) <= 1e-12 * np.abs(want).max(1, keepdims=True))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", DIFFERENCE)
@pytest.mark.parametrize("start", [0, 0.5])
def test_the_core_dense_matrix_of_a_toeplitz_form_is_the_python_one(name, start):
    sites, rule = core_points(name, 60, start)
    assert rule.points.toeplitz is not None
    got = core.CoreDense(describe(sites), rule.points).matrix
    np.testing.assert_array_equal(got, Dense(rule.points).matrix)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_term_that_is_not_finite_leaves_the_core_dense():
    sites, rule = core_points("12")
    weights = np.array(rule.points.weights, float)
    weights[30] = np.inf
    with pytest.raises(Fallback, match="not finite"):
        core.CoreDense(describe(sites), dataclasses.replace(rule.points, weights=weights))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("shape", [(60,), (60, 3)])
def test_the_core_dense_executes_t_and_c(shape):
    sites, rule = core_points("13")
    backend = core.CoreDense(describe(sites), rule.points)
    rng = np.random.default_rng(4)
    f = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    want = backend.matrix @ f + rule.corrections @ f
    size = np.abs(backend.matrix) @ np.abs(f) + np.abs(rule.corrections) @ np.abs(f)
    assert np.all(np.abs(backend.execute(f, rule.corrections) - want) <= 1e-14 * size)


def python_fmm_pairs(points, eps):
    python = fmm.FMM(points, eps)
    far = [sorted(zip(level.a.tolist(), level.b.tolist(), level.rate.tolist(), strict=True)) for level in python.far]
    return python, far, sorted(zip(*(x.tolist() for x in python.near), strict=True))


def core_fmm_pairs(backend):
    far = [
        sorted((a, b, r) for r, group in enumerate(level) for a, b in core_far_pairs(group)) for level in backend.far
    ]
    held = core_far_pairs(backend.held) if backend.held is not None else []
    return far, sorted(core_far_pairs(backend.near) + held)


def core_far_pairs(group):
    if "d" in group:
        a = group["a"]
        d = np.repeat(group["d"], np.diff(np.r_[group["starts"], len(a)]))
        return list(zip(a.tolist(), (a + d).tolist(), strict=True))
    a = np.repeat(group["boxes"], np.diff(np.r_[group["starts"], len(group["b"])]))
    return list(zip(a.tolist(), group["b"].tolist(), strict=True))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", PLANS)
@pytest.mark.parametrize(("n", "start"), [(8, 0.5), (300, 0), (300, 0.5)])
def test_the_core_fmm_takes_the_pairs_of_the_python_fmm(name, n, start):
    sites, rule = core_points(name, n, start)
    python, far, near = python_fmm_pairs(rule.points, FMM_EPS)
    backend = core.CoreFMM(describe(sites), rule.points, FMM_EPS)
    assert (backend.p, backend.tree.depth) == (python.p, python.tree.depth)
    np.testing.assert_allclose(backend.rates, python.rates, rtol=1e-12, atol=1e-12 / python.tree.width)
    assert core_fmm_pairs(backend) == (far, near)


WAVES = {
    "toeplitz": (U(h=1 / 512, n=2000, start=0.5 / 512), 0.25, 1e-11),
    "general": (oc.grids.Sinh(r0=0.05, h=1 / 200, n=1500, t0=1 / 400), 0.25, 1e-12),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("grid", "period", "eps"), WAVES.values(), ids=WAVES.keys())
def test_the_core_fmm_takes_the_pairs_of_the_python_fmm_on_a_kernel_that_changes_sign(grid, period, eps):
    """A wave of period 0.25 on a Toeplitz form and off one: blocks of both signs."""
    sites = core.CoreSites(K.Fitted(lambda x: np.cos(2 * np.pi * x / period), difference=True), grid, order=6)
    rule = sites.rule()
    _, far, near = python_fmm_pairs(rule.points, eps)
    assert core_fmm_pairs(core.CoreFMM(describe(sites), rule.points, eps)) == (far, near)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_every_term_of_the_core_fmm_meets_criterion_4_on_an_oscillating_spline_at_twice_the_unit_roundoff():
    values, _, grid, theta = FMM_SAMPLED["oscillating"]
    eps = 2 * MACHINE
    kernel = K.Sampled(values(fmm_offsets(grid, theta) * grid.h)).bind(grid, theta, order=0, eps=eps)
    sites = core.CoreSites(kernel, grid, order=0, theta=theta, result=RESULT_FORM)
    points = sites.rule().points
    k, kappa = kept(points, np.arange(len(points.targets)))
    got = core.CoreFMM(describe(sites), points, eps).apply(np.eye(len(points.sources)))
    assert np.all(
        np.abs(got - k) <= np.maximum((10 * eps + 2 * MACHINE) * np.abs(k) + 10 * MACHINE * kappa + TINY, TINY),
    )


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", DIFFERENCE)
def test_the_core_fmm_shares_the_operators_of_the_python_fmm(name):
    sites, rule = core_points(name, 300, 0.5)
    python = fmm.FMM(rule.points, FMM_EPS)
    backend = core.CoreFMM(describe(sites), rule.points, FMM_EPS)
    assert backend.shared
    assert python.shared
    got = [len(group["d"]) for level in backend.far for group in level]
    assert got == [len(groups) for level in python.groups for groups in level]


COMPLEX_OFFSETS = {
    "lorentzian-0.3": lambda: K.lorentzian(0.3),
    "lorentzian-1e-3": lambda: K.lorentzian(1e-3),
    "soft-coulomb": lambda: K.soft_coulomb(0.5),
    "mixed-offsets": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y + 0.3j)),
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y)),
        difference=True,
    ),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", COMPLEX_OFFSETS)
def test_the_core_fmm_shares_complex_offsets_as_the_python_fmm(name):
    sites = Sites(COMPLEX_OFFSETS[name](), CURVED_GRID, order=0)
    rule = sites.rule()
    python, far, near = python_fmm_pairs(rule.points, FMM_EPS)
    backend = core.CoreFMM(describe(sites), rule.points, FMM_EPS)
    assert backend.shared
    assert python.shared
    got = [len(group["d"]) for level in backend.far for group in level]
    assert got == [len(groups) for level in python.groups for groups in level]
    assert core_fmm_pairs(backend) == (far, near)
    meets_criterion_4(sites, rule, data(CURVED_GRID.n))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_fmm_takes_far_pairs_at_rates_of_their_own():
    sites = core.CoreSites(OWN(), OWN_GRID, order=6)
    points = sites.rule().points
    python = fmm.FMM(points, EPS)
    backend = core.CoreFMM(describe(sites), points, EPS)
    want = [sorted(zip(o.a.tolist(), o.b.tolist(), strict=True)) for o in python.own]
    assert [sorted(zip(o.a.tolist(), o.b.tolist(), strict=True)) for o in backend.own] == want
    assert sum(map(len, want)) > 0
    f = data(OWN_GRID.n)
    Reference(points, f, np.arange(0, OWN_GRID.n, 5)).check(backend.apply(f), EPS)  # dense sums of 4000 rows take 3 s


H2_N = 1024
ATOMIC = oc.grids.Atomic(r0=0.01, h=0.0068, n=H2_N)
# The same range at twice the nodes: on ATOMIC the last box of screened-100 lies at the rounding floor, where a change of
# r0 by 2^-50 moves its ranks, and the Fitted ridge changes faster than the far end resolves
FINE = oc.grids.Atomic(r0=0.01, h=0.0034, n=2048)
GENERAL = {
    "screened-30": (lambda: K.screened_multipole(0, 30.0), ATOMIC, {"theta": 0.5, "data": Form(K.power(2.0, at=0.0))}),
    "screened-100": (
        lambda: K.screened_multipole(0, 100.0),
        ATOMIC,
        {"theta": 0.5, "data": Form(K.power(2.0, at=0.0))},
    ),
    "abel": (K.abel, ATOMIC, {"theta": 0.0}),
    "ridge": (
        lambda: K.Fitted(lambda x: 1 / (1 + x**2 / 25) + np.exp(-(((x - 1.5) / 0.1) ** 2)), difference=True),
        ATOMIC,
        {"theta": 0.5},
    ),
    "wave": (
        lambda: K.Fitted(lambda x: np.cos(10 * x) / (1 + x**2 / 25), difference=True),
        ATOMIC,
        {"theta": 0.5},
    ),
}


def general(name, grid=None):
    kernel, own, options = GENERAL[name]
    sites = core.CoreSites(kernel(), grid or own, order=0, **options)
    return sites, sites.rule()


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", GENERAL)
def test_the_core_h2_takes_the_bases_of_the_python_h2(name):
    sites, rule = general(name, FINE)
    plan = core_h2.setup(describe(sites), rule.points, 1e-10)
    python = H2(rule.points, 1e-10)
    assert plan["ranks"].keys() == python.ranks.keys()
    assert all(np.array_equal(plan["ranks"][k], python.ranks[k]) for k in python.ranks)
    assert (plan["boxes"], plan["limits"]) == (python.report.boxes, python.report.limits)


def pairs(a, b):
    return sorted(zip(a.tolist(), b.tolist(), strict=True))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", GENERAL)
def test_the_core_h2_takes_the_pairs_and_report_of_the_python_h2(name):
    sites, rule = general(name, FINE)
    plan = core_h2.setup(describe(sites), rule.points, 1e-10)
    python = H2(rule.points, 1e-10)
    assert [pairs(f.a, f.b) for f in plan["far"]] == [pairs(f.a, f.b) for f in python.far]
    assert pairs(*plan["near"]) == pairs(*python.near)
    fields = ("levels", "ranks", "checked", "failed", "exact", "boxes", "limits", "values")
    assert [getattr(plan["report"], k) for k in fields] == [getattr(python.report, k) for k in fields]
    assert plan["report"].largest == pytest.approx(python.report.largest, rel=1e-6)
    assert plan["report"].bound == max(np.abs(pool.tables).max(initial=0.0) for pool in plan["bases"].values())


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["ridge", "screened-30"])
def test_kernel_values_in_any_batches_give_the_same_core_plan(name, monkeypatch):
    """In batches of 97 values, a prime that splits the blocks of every descent: batches of 7 took 4 s on the ridge."""
    sites, rule = general(name)
    plan = core_h2.setup(describe(sites), rule.points, 1e-10)
    monkeypatch.setattr("openconv.backends.h2.CALL", 97)
    small = core_h2.setup(describe(sites), rule.points, 1e-10)
    assert [pairs(f.a, f.b) for f in small["far"]] == [pairs(f.a, f.b) for f in plan["far"]]
    assert pairs(*small["near"]) == pairs(*plan["near"])
    assert small["report"] == plan["report"]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("eps", [1e-6, 1e-10])
@pytest.mark.parametrize("name", GENERAL)
def test_the_core_h2_agrees_with_the_python_h2_within_eps_per_output(name, eps):
    sites, rule = general(name)
    f = data(H2_N)
    got = core.CoreH2(describe(sites), rule.points, eps).apply(f)
    want = H2(rule.points, eps).apply(f)
    assert np.all(np.abs(got - want) <= eps * Reference(rule.points, f).plain + TINY)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("eps", [1e-6, 1e-10, 1e-12])
@pytest.mark.parametrize("name", GENERAL)
def test_the_core_h2_meets_goal_2(name, eps):
    sites, rule = general(name)
    backend = core.CoreH2(describe(sites), rule.points, eps)
    f = data(H2_N)
    z = f + 1j * data(H2_N, seed=1)
    got = backend.apply(z)
    columns, sums = [f, f[:, :3], z.real, z.imag], [backend.apply(f), backend.apply(f[:, :3]), got.real, got.imag]
    goal(rule.points, np.hstack(columns), np.hstack(sums), eps)
    assert backend.messages == []
    if name == "abel":
        assert backend.report.boxes == ()


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["ridge", "screened-30"])
def test_the_core_h2_gives_the_same_outputs_bit_for_bit(name):
    sites, rule = general(name)
    first = core.CoreH2(describe(sites), rule.points, 1e-10)
    second = core.CoreH2(describe(sites), rule.points, 1e-10)
    assert np.array_equal(first.apply(data(H2_N)), second.apply(data(H2_N)))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["ridge", "screened-30"])
def test_the_core_h2_covers_every_pair_of_leaves_once(name):
    sites, rule = general(name)
    assert np.all(leaf_cover(core.CoreH2(describe(sites), rule.points, 1e-10)) == 1)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_h2_keeps_an_underflowing_far_field():
    sites, rule = general("screened-100")
    backend = core.CoreH2(describe(sites), rule.points, 1e-10)
    assert (backend.report.boxes, backend.report.limits, backend.messages) == ((), (), [])
    f = np.exp(100 * (ATOMIC.r - ATOMIC.r.max()))
    got = backend.apply(f)
    assert np.isfinite(got).all()
    goal(rule.points, f[:, None], got[:, None], 1e-10)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    ("kernel", "grid", "form"),
    [
        (K.abel, FMM_LOG, "shared"),
        (K.abel, FMM_LOG, "per-box"),
        (K.logarithmic, FMM_UNIFORM, "shared"),
        (K.logarithmic, FMM_LOG, "per-box"),
    ],
    ids=["abel-shared", "abel-per-box", "logarithmic-shared", "logarithmic-per-box"],
)
def test_the_core_h2_leaves_out_infinite_terms_like_the_core_fmm(kernel, grid, form):
    sites = core.CoreSites(kernel(), grid, order=6, theta=0.0)
    points = sites.rule().points
    if form == "per-box":
        points = dataclasses.replace(points, toeplitz=None)
    backend = core.CoreH2(describe(sites), points, 1e-10)
    assert backend.shared == (form == "shared")
    f = data(FMM_N)
    goal(points, f, backend.apply(f), 1e-10)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["gaussian-sinh", "abel-sinh", "gaussian", "hilbert", "abel"])
def test_the_core_h2_meets_criterion_4_from_a_later_node(name):
    kernel, grid, theta = FIRST[name]
    sites = core.CoreSites(kernel, grid, order=0, theta=theta, result=RESULT_FORM, first=FMM_N // 3)
    points = sites.rule().points
    matches(points, data(FMM_N), core.CoreH2(describe(sites), points, EPS).apply(data(FMM_N)))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    "plan",
    [lambda: general("screened-30"), lambda: toeplitz("gaussian")],
    ids=["per-box", "shared"],
)
@pytest.mark.parametrize("scale", [2.0**600, 2.0**-600])
def test_the_core_h2_scales_data_near_the_ends_of_float64(scale, plan):
    sites, rule = plan()
    backend = core.CoreH2(describe(sites), rule.points, 1e-10)
    f = data(H2_N)
    assert np.array_equal(backend.apply(f * scale), backend.apply(f) * scale)


SAMPLED_UNIFORM = U(h=0.04, n=H2_N, start=-20)
SAMPLED_OFFSETS = fmm_offsets(SAMPLED_UNIFORM, 0.25) * SAMPLED_UNIFORM.h
TOEPLITZ = {
    "abel": (K.abel, oc.grids.Log(r0=1e-4, h=12 / H2_N, n=H2_N), 0.0),
    "riesz": (lambda: K.riesz(0.5), U(h=0.02, n=H2_N, start=-10), 0.25),
    "gaussian": (lambda: K.gaussian(1.0), U(h=0.02, n=H2_N, start=-10), 0.25),
    "sampled-10": (
        lambda: K.Sampled(np.cos(10 * SAMPLED_OFFSETS) / (1 + SAMPLED_OFFSETS**2 / 25)).bind(
            SAMPLED_UNIFORM,
            0.25,
            order=0,
            eps=1e-10,
        ),
        SAMPLED_UNIFORM,
        0.25,
    ),
    "airy": (lambda: K.Fitted(lambda x: airy(x)[0], difference=True), U(h=0.08, n=H2_N, start=-41), 0.25),
}


def toeplitz(name):
    kernel, grid, theta = TOEPLITZ[name]
    sites = core.CoreSites(kernel(), grid, order=0, theta=theta)
    return sites, sites.rule()


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", TOEPLITZ)
def test_the_core_h2_takes_the_shared_bases_of_the_python_h2(name):
    sites, rule = toeplitz(name)
    plan = core_h2.setup(describe(sites), fmm.level(rule.points), 1e-10)
    python = H2(rule.points, 1e-10)
    assert plan["shared"]
    assert plan["ranks"].keys() == python.ranks.keys()
    assert all(np.array_equal(plan["ranks"][k], python.ranks[k]) for k in python.ranks)
    assert (plan["boxes"], plan["limits"]) == (python.report.boxes, python.report.limits)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", TOEPLITZ)
def test_the_core_h2_takes_the_shared_pairs_and_report_of_the_python_h2(name):
    sites, rule = toeplitz(name)
    plan = core_h2.setup(describe(sites), fmm.level(rule.points), 1e-10)
    python = H2(rule.points, 1e-10)
    assert [pairs(f.a, f.b) for f in plan["far"]] == [pairs(f.a, f.b) for f in python.far]
    assert pairs(*plan["near"]) == pairs(*python.near)
    fields = ("levels", "ranks", "checked", "failed", "exact", "boxes", "limits")
    assert [getattr(plan["report"], k) for k in fields] == [getattr(python.report, k) for k in fields]
    assert plan["report"].largest == pytest.approx(python.report.largest, rel=1e-6)
    assert plan["report"].bound == max(np.abs(table).max(initial=0.0) for table in plan["tables"].values())


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["sampled-10", "airy"])
def test_the_core_h2_takes_the_python_h2_on_rows_of_both_signs(name):
    sites, rule = toeplitz(name)
    plan = core_h2.setup(describe(sites), fmm.level(rule.points), 1e-12)
    python = H2(rule.points, 1e-12)
    assert plan["ranks"].keys() == python.ranks.keys()
    assert all(np.array_equal(plan["ranks"][k], python.ranks[k]) for k in python.ranks)
    common = total = 0
    for ours, theirs in zip(plan["far"], python.far, strict=True):
        a = {(x, y): c for x, y, c in zip(ours.a.tolist(), ours.b.tolist(), ours.check.tolist(), strict=True)}
        b = {(x, y): c for x, y, c in zip(theirs.a.tolist(), theirs.b.tolist(), theirs.check.tolist(), strict=True)}
        assert [a[k] for k in a.keys() & b.keys()] == [b[k] for k in a.keys() & b.keys()]
        common, total = common + len(a.keys() & b.keys()), total + len(b)
    assert common >= 0.99 * total


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["sampled-10", "airy"])
def test_kernel_values_in_any_batches_give_the_same_shared_core_plan(name, monkeypatch):
    sites, rule = toeplitz(name)
    plan = core_h2.setup(describe(sites), rule.points, 1e-10)
    monkeypatch.setattr("openconv.backends.h2.CALL", 7)
    small = core_h2.setup(describe(sites), rule.points, 1e-10)
    assert [pairs(f.a, f.b) for f in small["far"]] == [pairs(f.a, f.b) for f in plan["far"]]
    assert pairs(*small["near"]) == pairs(*plan["near"])
    assert small["report"] == plan["report"]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("eps", [1e-6, 1e-10])
@pytest.mark.parametrize("name", TOEPLITZ)
def test_the_shared_core_h2_agrees_with_the_python_h2_within_eps_per_output(name, eps):
    sites, rule = toeplitz(name)
    f = data(H2_N)
    got = core.CoreH2(describe(sites), rule.points, eps).apply(f)
    want = H2(rule.points, eps).apply(f)
    assert np.all(np.abs(got - want) <= eps * Reference(rule.points, f).plain + TINY)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("eps", [1e-6, 1e-10, 1e-12])
@pytest.mark.parametrize("name", TOEPLITZ)
def test_the_shared_core_h2_meets_goal_2(name, eps):
    sites, rule = toeplitz(name)
    backend = core.CoreH2(describe(sites), rule.points, eps)
    f = data(H2_N)
    z = f + 1j * data(H2_N, seed=1)
    got = backend.apply(z)
    columns, sums = [f, f[:, :3], z.real, z.imag], [backend.apply(f), backend.apply(f[:, :3]), got.real, got.imag]
    goal(rule.points, np.hstack(columns), np.hstack(sums), eps)
    assert backend.shared
    if eps >= 1e-10:
        assert backend.messages == []
    if name == "abel":
        assert backend.report.boxes == ()


def gabor(width, period):
    return lambda x: np.exp(-(x**2) / (2 * width**2)) * np.cos(x / period)


GABOR = {
    "general": (lambda: K.Fitted(gabor(0.05, 0.02), difference=True), ATOMIC, 0.5),
    "toeplitz": (
        lambda: K.Sampled(gabor(0.4, 0.16)(SAMPLED_OFFSETS)).bind(SAMPLED_UNIFORM, 0.25, order=0, eps=1e-10),
        SAMPLED_UNIFORM,
        0.25,
    ),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("eps", [1e-10, 1e-12])
@pytest.mark.parametrize("form", GABOR)
def test_the_core_h2_meets_goal_2_where_the_envelope_of_the_kernel_falls_by_orders(form, eps):
    kernel, grid, theta = GABOR[form]
    sites = core.CoreSites(kernel(), grid, order=0, theta=theta)
    rule = sites.rule()
    backend = core.CoreH2(describe(sites), rule.points, eps)
    f = data(H2_N)
    goal(rule.points, f, backend.apply(f), eps)
    assert backend.shared == (form == "toeplitz")


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["gaussian", "sampled-10"])
def test_the_shared_core_h2_gives_the_same_outputs_bit_for_bit(name):
    sites, rule = toeplitz(name)
    first = core.CoreH2(describe(sites), rule.points, 1e-10)
    second = core.CoreH2(describe(sites), rule.points, 1e-10)
    assert np.array_equal(first.apply(data(H2_N)), second.apply(data(H2_N)))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["gaussian", "sampled-10"])
def test_the_shared_core_h2_covers_every_pair_of_leaves_once(name):
    sites, rule = toeplitz(name)
    assert np.all(leaf_cover(core.CoreH2(describe(sites), rule.points, 1e-10)) == 1)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("n", [600, 1000, 3000])
def test_the_core_h2_keeps_shared_bases_where_the_points_end_inside_a_box(n):
    grid = U(h=0.02 * 2048 / n, n=n, start=-20)
    x = fmm_offsets(grid, 0.25) * grid.h
    kernel = K.Sampled(np.cos(10 * x) / (1 + x**2 / 25)).bind(grid, 0.25, order=0, eps=1e-10)
    sites = core.CoreSites(kernel, grid, order=0, theta=0.25)
    points = sites.rule().points
    backend = core.CoreH2(describe(sites), points, 1e-10)
    assert backend.shared
    assert backend.report.boxes == ()
    assert backend.report.exact < 0.01
    f = data(n)[:, SPREAD]
    goal(points, f, backend.apply(f), 1e-10)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_plan_on_h2_takes_the_core_off_toeplitz_forms():
    kernel, form = K.screened_multipole(0, 3.0), Form(K.power(2.0, at=0.0))
    conv = oc.Conv(kernel, ATOMIC, order=0, backend="h2", eps=1e-10, output_shift=0.5, data=form)
    dense = oc.Conv(kernel, ATOMIC, order=0, backend="dense", eps=1e-10, output_shift=0.5, data=form)
    text = conv.summary()
    assert "planner: core" in text
    assert "T: H² with" in text
    points = core.CoreSites(kernel, ATOMIC, order=0, theta=0.5, data=form).rule().points
    f = data(H2_N)
    reference = Reference(points, f)
    bound = 1e-10 * reference.plain + 10 * MACHINE * reference.conditioned + TINY * reference.data
    assert np.all(np.abs(conv.execute(f) - dense.execute(f)) <= np.maximum(bound, TINY))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_plan_on_h2_takes_the_core_on_toeplitz_forms():
    kernel, grid = K.gaussian(1.0), U(h=0.02, n=H2_N, start=-10)
    conv = oc.Conv(kernel, grid, order=6, output_shift=0.25, backend="h2", eps=1e-10)
    dense = oc.Conv(kernel, grid, order=6, output_shift=0.25, backend="dense", eps=1e-10)
    text = conv.summary()
    assert "planner: core" in text
    assert "shared bases" in text
    points = core.CoreSites(kernel, grid, order=6, theta=0.25).rule().points
    f = data(H2_N)
    reference = Reference(points, f)
    bound = 1e-10 * reference.plain + 10 * MACHINE * reference.conditioned + TINY * reference.data
    assert np.all(np.abs(conv.execute(f) - dense.execute(f)) <= np.maximum(bound, TINY))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_narrow_kernel_whose_far_levels_have_rank_0_plans_on_the_core_h2():
    kernel, grid = K.gaussian(0.02), U(h=0.01, n=H2_N, start=-5)
    conv = oc.Conv(kernel, grid, order=0, output_shift=0.25, backend="h2", eps=1e-10)
    dense = oc.Conv(kernel, grid, order=0, output_shift=0.25, backend="dense", eps=1e-10)
    assert "planner: core" in conv.summary()
    points = core.CoreSites(kernel, grid, order=0, theta=0.25).rule().points
    f = data(H2_N)
    reference = Reference(points, f)
    bound = 1e-10 * reference.plain + 10 * MACHINE * reference.conditioned + TINY * reference.data
    assert np.all(np.abs(conv.execute(f) - dense.execute(f)) <= np.maximum(bound, TINY))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    ("module", "name", "value"),
    [(skeleton, "MAX_RANK", 2), (python_h2, "MAX_ROWS", 4), (python_h2, "MAX_ROUNDS", 1)],
    ids=["MAX_RANK", "MAX_ROWS", "MAX_ROUNDS"],
)
def test_a_limit_falls_back_to_exact_sums_and_is_named_in_the_core(module, name, value, monkeypatch):
    monkeypatch.setattr(module, name, value)
    sites, rule = general("ridge")
    backend = core.CoreH2(describe(sites), rule.points, 1e-10)
    goal(rule.points, data(H2_N), backend.apply(data(H2_N)), 1e-10)
    python = H2(rule.points, 1e-10)
    assert name in backend.report.limits
    assert any(name in message for message in backend.messages) == (backend.report.exact > 1 / 4)
    assert (backend.report.limits, backend.messages) == (python.report.limits, python.messages)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_h2_warning_reaches_the_caller(monkeypatch):
    monkeypatch.setattr(skeleton, "MAX_RANK", 2)
    kernel, _, _ = GENERAL["ridge"]
    with pytest.warns(UserWarning, match="backend h2: ") as caught:
        conv = oc.Conv(kernel(), FINE, order=0, output_shift=0.5, backend="h2", eps=1e-10)
    assert "planner: core" in conv.summary()
    assert any("MAX_RANK" in str(warning.message) for warning in caught)


H2_FORMS = {"toeplitz": toeplitz, "general": general}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("form", "name"), [("toeplitz", "gaussian"), ("general", "ridge")])
def test_the_core_h2_stops_past_its_budget_before_its_exact_blocks(form, name, monkeypatch):
    sites, rule = H2_FORMS[form](name)

    def exact(*args):
        raise AssertionError(args)

    monkeypatch.setattr(core_h2, "near_field", exact)
    monkeypatch.setattr(core_h2, "diagonals", exact)
    with pytest.raises(OverBudgetError) as caught:
        core.CoreH2(describe(sites), rule.points, 1e-10, budget=1)
    assert caught.value.bound > 1


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    ("form", "name"),
    [*(("toeplitz", name) for name in TOEPLITZ), *(("general", name) for name in GENERAL)],
)
def test_the_bound_of_the_core_h2_lies_below_its_bytes(form, name):
    sites, rule = H2_FORMS[form](name)
    backend = core.CoreH2(describe(sites), rule.points, 1e-10)
    assert memory.held(vars(backend)["blocks"]["values"]) <= backend.bound <= memory.held(backend)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("form", "name"), [("toeplitz", "gaussian"), ("general", "ridge")])
def test_the_core_h2_stops_before_its_bases_where_its_exact_blocks_pass_the_budget(form, name, monkeypatch):
    sites, rule = H2_FORMS[form](name)

    def bases(*args):
        raise AssertionError(args)

    monkeypatch.setattr(core_h2.Plan, "level", bases)
    monkeypatch.setattr(core_h2.SharedPlan, "level", bases)
    with pytest.raises(OverBudgetError):
        core.CoreH2(describe(sites), rule.points, 1e-10, budget=1)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", GENERAL)
def test_the_core_h2_checks_the_pairs_of_its_leaves_first_to_the_same_plan(name, monkeypatch):
    sites, rule = general(name)
    first = core_h2.setup(describe(sites), rule.points, 1e-10)
    monkeypatch.setattr(core_h2.Plan, "descend", python_h2.Planner.descend)
    down = core_h2.setup(describe(sites), rule.points, 1e-10)
    assert len(first["couplings"][-1].a) > 0
    for level, (x, y) in enumerate(zip(first["couplings"], down["couplings"], strict=True)):
        assert all(np.array_equal(u, v) for u, v in zip(vars(x).values(), vars(y).values(), strict=True)), level
    for x, y in zip(first["far"], down["far"], strict=True):
        assert all(np.array_equal(u, v) for u, v in zip(vars(x).values(), vars(y).values(), strict=True))
    assert all(np.array_equal(u, v) for u, v in zip(first["near"], down["near"], strict=True))
    assert first["report"] == down["report"]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    ("form", "name"),
    [*(("toeplitz", name) for name in TOEPLITZ), *(("general", name) for name in GENERAL)],
)
def test_a_budget_it_meets_leaves_the_core_h2_as_without(form, name):
    sites, rule = H2_FORMS[form](name)
    plain = core.CoreH2(describe(sites), rule.points, 1e-10)
    budgeted = core.CoreH2(describe(sites), rule.points, 1e-10, budget=plain.bound)
    f = data(H2_N)
    assert np.array_equal(budgeted.apply(f), plain.apply(f))


AUTO: dict[str, tuple[Callable[[], oc.Kernel], oc.grids.Grid, dict[str, Any]]] = {
    "riesz": (lambda: K.riesz(0.5), U(h=0.008, n=1000), {"output_shift": 0.5}),
    "gaussian": (lambda: K.gaussian(1.0), U(h=0.02048, n=1000, start=-10), {"output_shift": 0.25}),
    "abel": (K.abel, U(h=8 / 599, n=600), {}),
}


def auto(name, backend="auto"):
    kernel, grid, options = AUTO[name]
    return oc.Conv(kernel(), grid, order=0, backend=backend, eps=1e-10, **options)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_auto_keeps_the_h2_where_it_holds_fewer_bytes():
    conv, dense = auto("riesz"), auto("riesz", "dense")
    assert "T: H²" in conv.summary()
    assert "auto kept it against the FMM of" in conv.summary()
    kernel, grid, _ = AUTO["riesz"]
    points = core.CoreSites(kernel(), grid, order=0, theta=0.5).rule().points
    f = data(1000)
    reference = Reference(points, f)
    bound = 1e-10 * reference.plain + 10 * MACHINE * reference.conditioned + TINY * reference.data
    assert np.all(np.abs(conv.execute(f) - dense.execute(f)) <= np.maximum(bound, TINY))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_auto_keeps_the_fmm_where_the_h2_holds_more():
    text = auto("gaussian").summary()
    assert "T: FMM" in text
    assert "auto kept it against the H²" in text


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_auto_keeps_the_fmm_where_the_h2_holds_more_than_its_share_of_the_fmm():
    conv = auto("abel")
    assert memory.held(auto("abel", "h2")) < memory.held(conv)
    assert "T: FMM" in conv.summary()
    assert "auto kept it against the H²" in conv.summary()


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_auto_drops_the_h2_of_abel_before_it_checks_the_pairs_above_its_leaves(monkeypatch):
    above = []
    check = core_h2.Plan.check_pairs

    def record(plan, level, a, b):
        if len(a):
            above.append(level < plan.tree.depth)
        return check(plan, level, a, b)

    monkeypatch.setattr(core_h2.Plan, "check_pairs", record)
    text = oc.Conv(K.abel(), U(h=8 / 999, n=1000), backend="auto").summary()
    assert "T: FMM" in text
    assert "stopped past" in text
    assert above == [False]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_auto_keeps_the_fmm_without_the_warning_of_an_h2_it_drops():
    grid = oc.grids.Atomic(r0=0.01, h=0.0034 * 2.048, n=1000)
    kernel = K.Fitted(lambda x: np.cos(40 * x) / (1 + x**2 / 25), difference=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        conv = oc.Conv(kernel, grid, order=0, output_shift=0.5)
    assert "auto kept it against the H²" in conv.summary()
    assert not any("backend h2: " in str(warning.message) for warning in caught)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_auto_keeps_the_fmm_where_the_core_builds_no_h2(monkeypatch):
    def refuse(*_args):
        raise Fallback("a probe")

    monkeypatch.setattr(core_h2, "setup", refuse)
    text = auto("riesz").summary()
    assert "planner: core" in text
    assert "T: FMM" in text
    assert "(a probe)" in text


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", AUTO)
def test_a_copy_of_an_auto_plan_keeps_its_far_field_and_its_line(name):
    conv = auto(name)
    other = copy.deepcopy(conv)
    f = data(AUTO[name][1].n)
    line = next(line for line in conv.summary().splitlines() if line.startswith("T: "))
    assert "; auto kept it against" in line
    assert line.split("; ")[-1] in other.summary()
    np.testing.assert_array_equal(other.execute(f), conv.execute(f))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    "make",
    [core.CoreDense, lambda kern, points: core.CoreH2(kern, points, EPS)],
    ids=["dense", "h2"],
)
def test_the_core_dense_refuses_samples_and_corrections_of_other_shapes(make):
    sites, rule = core_points("12")
    backend = make(describe(sites), rule.points)
    with pytest.raises(ValueError, match="rows"):
        backend.apply(np.ones(59))
    with pytest.raises(ValueError, match="corrections must have shape"):
        backend.execute(np.ones(60), sparse.csr_array((60, 61)))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_left_out_term_rounds_no_kept_term_of_its_leaf_away_in_the_core():
    n = 3000
    sites = core.CoreSites(K.exponential(20.0), U(h=1 / n, n=n), order=0)
    points = sites.rule().points
    f = np.zeros((n, 1))
    f[[n - 10, n - 8], 0] = 1e-12, 1.0
    backend = core.CoreFMM(describe(sites), points, EPS)
    assert backend.shared
    Reference(points, f).check(backend.apply(f), EPS)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", PLANS)
@pytest.mark.parametrize(("n", "start"), [(8, 0.5), (21, 0), (300, 0), (300, 0.5)])
def test_the_core_fmm_meets_criterion_4(name, n, start):
    sites, rule = core_points(name, n, start)
    f = data(n)
    Reference(rule.points, f).check(core.CoreFMM(describe(sites), rule.points, EPS).apply(f), EPS)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", {**MULTI, **SINGULAR, **LATER, **LOGS})
def test_the_core_kernel_of_several_terms_agrees_with_numpy(name):
    grid = U(h=1 / 64, n=60) if name == "pv+jump" else GRID
    sites = Sites({**MULTI, **SINGULAR, **LATER, **LOGS}[name](), grid, order=6, theta=THETA.get(name, 0.0))
    rng = np.random.default_rng(1)
    s, t = rng.uniform(0.01, 1.5, (40, 7)), rng.uniform(0.01, 1.5, (40, 9))
    s = np.concatenate([s, np.tile(GRID.t[:7], (5, 1))])
    t = np.concatenate([t, np.tile(np.r_[GRID.t[:7], GRID.t[3], GRID.t[5]], (5, 1))])
    got = describe(sites).outer(s, t)
    y, r = s[:, :, None], t[:, None, :]
    kernel = sites.kernel
    with np.errstate(all="ignore"):
        want = sites.kernel_in_t(y, r)
        size = np.sum(
            [np.abs(np.where(inside(kernel.support_of(q), y, r), q(y, r), 0.0)) for q in kernel.terms],
            axis=0,
        )
    if kernel.value is not None and name == "19-1":
        np.testing.assert_allclose(got, want, rtol=1e-13, atol=0)
        return
    if kernel.value is not None:
        np.testing.assert_array_equal(got, want)
        return
    np.testing.assert_array_equal(np.isfinite(got), np.isfinite(want))
    ok = np.isfinite(want)
    assert np.all(np.abs(got[ok] - want[ok]) <= 1e-12 * size[ok])


SEVERAL_TERMS = [
    *MULTI,
    *SINGULAR,
    *(name for name in LOG_POINTS if name != "log-out"),
    pytest.param("log-out", marks=pytest.mark.slow),
]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", SEVERAL_TERMS)
def test_the_core_dense_matrix_of_several_terms_agrees_with_the_python_one(name):
    sites, rule = python_points(name)
    got, want = core.CoreDense(describe(sites), rule.points).matrix, Dense(rule.points).matrix
    np.testing.assert_array_equal(got == 0, want == 0)
    assert np.all(np.abs(got - want) <= 1e-12 * np.abs(want).max(1, keepdims=True))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", SEVERAL_TERMS)
@pytest.mark.parametrize(("n", "start"), [(8, 0.5), (300, 0), (300, 0.5)])
def test_the_core_fmm_takes_the_pairs_of_a_kernel_of_several_terms(name, n, start):
    sites, rule = python_points(name, n, start)
    python, far, near = python_fmm_pairs(rule.points, FMM_EPS)
    backend = core.CoreFMM(describe(sites), rule.points, FMM_EPS)
    assert (backend.p, backend.tree.depth) == (python.p, python.tree.depth)
    np.testing.assert_allclose(backend.rates, python.rates, rtol=1e-12, atol=1e-12 / python.tree.width)
    assert core_fmm_pairs(backend) == (far, near)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", SEVERAL_TERMS)
@pytest.mark.parametrize(("n", "start"), [(8, 0.5), (21, 0), (300, 0), (300, 0.5)])
def test_the_core_fmm_meets_criterion_4_on_a_kernel_of_several_terms(name, n, start):
    sites, rule = python_points(name, n, start)
    f = data(n)
    meets_criterion_4(sites, rule, f)


def meets_criterion_4(sites, rule, f):
    reference = Reference(rule.points, f)
    got = core.CoreFMM(describe(sites), rule.points, EPS).apply(f)
    python = fmm.FMM(rule.points, EPS).apply(f)
    bound = np.maximum(10 * EPS * reference.plain + 10 * MACHINE * reference.conditioned + TINY * reference.data, TINY)
    missed = np.abs(python - reference.exact) > bound
    assert np.all(np.abs(got - reference.exact)[~missed] <= bound[~missed])
    assert np.all(np.abs(got - reference.exact)[missed] <= 2 * np.abs(python - reference.exact)[missed])


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_kernel_past_max_curves_leaves_the_core():
    terms = [oc.Term(1.0, oc.power(-0.5, at=lambda y, c=c: y + c)) for c in np.arange(40) / 7]
    sites = Sites(oc.Kernel(*terms, support="r > y"), GRID, order=6)
    assert len(describe(sites).curves()) == 41
    many = [oc.Term(1.0, oc.power(-0.5, at=lambda y, c=c: y + c)) for c in np.arange(70) / 7]
    with pytest.raises(Fallback, match="MAX_CURVES"):
        describe(Sites(oc.Kernel(*many, support="r > y"), GRID, order=6))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_fmm_takes_complex_data_and_columns():
    sites, rule = core_points("12", 300)
    backend = core.CoreFMM(describe(sites), rule.points, EPS)
    f = data(300)
    got = backend.apply(f[:, :4] + 1j * f[:, 4:8])
    assert got.shape == (len(rule.points.targets), 4)
    for part, value in ((f[:, :4], got.real), (f[:, 4:8], got.imag)):
        Reference(rule.points, part).check(value, EPS)
    column = backend.apply(f[:, 1])
    assert column.shape == (len(rule.points.targets),)
    Reference(rule.points, f[:, 1:2]).check(column[:, None], EPS)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("scale", [2.0**1010, 2.0**-1010])
def test_the_core_fmm_gives_data_near_the_ends_of_float64_at_unit_scale_times_their_scale(scale):
    sites, rule = core_points("13", 300)
    backend = core.CoreFMM(describe(sites), rule.points, EPS)
    f = data(300)[:, :8] * scale / scale
    np.testing.assert_allclose(backend.apply(f * scale), backend.apply(f) * scale, rtol=1e-15, atol=0)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_fmm_executes_t_and_c():
    sites, rule = core_points("12", 300)
    backend = core.CoreFMM(describe(sites), rule.points, EPS)
    f = data(300)
    size = np.abs(rule.corrections) @ np.abs(f) + Reference(rule.points, f).plain
    got = backend.execute(f, rule.corrections)
    assert np.all(np.abs(got - backend.apply(f) - rule.corrections @ f) <= 1e-14 * size)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_tree_past_the_ints_of_blas_leaves_the_core(monkeypatch):
    sites, rule = core_points("12", 300)
    monkeypatch.setattr(core.fmm, "MAX_BLAS", 64)
    with pytest.raises(Fallback, match="ints of BLAS"):
        core.CoreFMM(describe(sites), rule.points, EPS)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_fmm_takes_columns_in_chunks_that_blas_can_count(monkeypatch):
    sites, rule = core_points("12", 300)
    backend = core.CoreFMM(describe(sites), rule.points, EPS)
    f = data(300)
    monkeypatch.setattr(core.fmm, "MAX_BLAS", 2 << backend.depth)
    Reference(rule.points, f).check(backend.apply(f), EPS)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("backend", "kind"), [("dense", "CoreDense"), ("fmm", "CoreFMM"), ("auto", "CoreDense")])
def test_a_core_plan_builds_t_in_the_core(backend, kind):
    conv = oc.Conv(K.abel(), GRID, order=6, backend=backend)
    assert (planner(conv), type(conv._backend).__name__) == ("planner: core", kind)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_auto_takes_a_core_far_field_past_the_core_dense_limit():
    grid = U(h=1 / 64, n=core.CORE_DENSE_LIMIT + 1, start=0.5 / 64)
    assert "auto kept it against" in oc.Conv(K.abel(), grid, order=6).summary()


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_t_that_the_core_cannot_build_sends_the_whole_plan_to_python(monkeypatch):
    def refuse(*_args):
        raise Fallback("a probe")

    f = data(GRID.n)
    want = oc.Conv(K.abel(), GRID, order=6).execute(f)
    monkeypatch.setattr(core, "backend", refuse)
    conv = oc.Conv(K.abel(), GRID, order=6)
    assert planner(conv) == "planner: Python (a probe)"
    assert np.all(np.abs(conv.execute(f) - want) <= 1e-12 * np.abs(want).max(0))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_term_that_is_not_finite_in_t_raises_the_python_planners_error(monkeypatch):
    kernel = oc.Kernel(
        oc.Term(lambda y, r: np.where((r - y > 0.5) & (r < 0.75), np.inf, 1.0), oc.power(-0.5, at=lambda y: y)),
        support="r > y",
    )
    with pytest.raises(ValueError, match="overflows") as core_error:
        oc.Conv(kernel, GRID, order=6)
    monkeypatch.setattr(stored, "PURE", True)
    with pytest.raises(ValueError, match="overflows") as python_error:
        oc.Conv(kernel, GRID, order=6)
    assert str(core_error.value) == str(python_error.value)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", DIFFERENCE)
@pytest.mark.parametrize("n", [60, 500])
def test_a_difference_kernel_plans_in_the_core(name, n):
    grid = U(h=1 / 64, n=n, start=0.5 / 64)
    rule = Sites(DIFFERENCE[name](), grid, order=6).rule()
    conv = oc.Conv(DIFFERENCE[name](), grid, order=6)
    assert planner(conv) == "planner: core"
    f = data(n)
    Reference(rule.points, f).check(conv._backend.apply(f), EPS)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("name", MULTI)
@pytest.mark.parametrize("n", [60, 500])
def test_a_kernel_of_several_terms_plans_in_the_core(name, n):
    grid = U(h=1 / 64, n=n, start=0.5 / 64)
    rule = Sites(MULTI[name](), grid, order=6).rule()
    conv = oc.Conv(MULTI[name](), grid, order=6)
    assert planner(conv) == "planner: core"
    f = data(n)
    Reference(rule.points, f).check(conv._backend.apply(f), EPS)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(
    ("name", "start", "n"),
    [*((name, 0.5, n) for name in SINGULAR for n in (60, 500)), ("17", 0, 80)],
)
def test_a_principal_value_or_a_jump_plans_in_the_core(name, start, n):
    kernel = {**SINGULAR, **LATER}[name]
    grid = U(h=1 / 64, n=n, start=start / 64)
    rule = Sites(kernel(), grid, order=6, theta=0.5).rule()
    conv = oc.Conv(kernel(), grid, order=6, output_shift=0.5)
    assert planner(conv) == "planner: core"
    f = data(n)
    Reference(rule.points, f).check(conv._backend.apply(f), EPS)  # noqa: SLF001


def uniform(backend, name):
    grid = U(h=1 / 64, n=300, start=0.5 / 64)
    Sites({**PLANS, **MULTI}[name](), grid, order=6).rule()
    return oc.Conv({**PLANS, **MULTI}[name](), grid, order=6, backend=backend)


def screened_on_h2():
    form = Form(K.power(2.0, at=0.0))
    return oc.Conv(K.screened_multipole(0, 3.0), ATOMIC, order=0, backend="h2", eps=1e-10, output_shift=0.5, data=form)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(
    "make",
    [
        lambda: uniform("dense", "12"),
        lambda: uniform("fmm", "12"),
        lambda: uniform("fmm", "7-0.7"),
        lambda: uniform("fmm", "18-1"),
        screened_on_h2,
        lambda: oc.Conv(
            K.gaussian(1.0),
            U(h=0.01, n=2048, start=-10),
            order=6,
            output_shift=0.25,
            backend="h2",
            eps=1e-10,
        ),
    ],
    ids=["dense-12", "fmm-12", "fmm-7-0.7", "fmm-18-1", "h2-screened", "h2-shared"],
)
def test_a_core_plan_copies_and_executes_in_threads_alike(make):
    conv = make()
    assert planner(conv) == "planner: core"
    f = data(conv.output_grid.n)
    other = copy.deepcopy(conv)
    backend = pickle.loads(pickle.dumps(conv._backend))  # noqa: S301, SLF001
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(conv.execute, [f] * 8))
    for got in [other.execute(f), backend.execute(f, conv._corrections), *results]:  # noqa: SLF001
        np.testing.assert_array_equal(got, conv.execute(f))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_the_core_backends_meet_criterion_4_on_a_user_kernel(backend):
    grid = U(h=1 / 64, n=300, start=0.5 / 64)
    rule = Sites(USER["user"](), grid, order=6).rule()
    conv = oc.Conv(USER["user"](), grid, order=6, backend=backend)
    f = data(300)
    assert planner(conv) == "planner: core"
    Reference(rule.points, f).check(conv._backend.apply(f), EPS)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_steep_kernel_plans_in_the_core_fmm_without_a_numpy_warning():
    kernel = oc.Kernel(
        oc.Term(lambda y, r: np.exp(-100 * np.abs(r - y)), oc.power(-0.5, at=lambda y: y)),
        support="r > y",
    )
    grid = U(h=1 / 64, n=1000, start=0.5 / 64)
    Sites(kernel, grid, order=6).rule()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        conv = oc.Conv(kernel, grid, order=6, backend="fmm")
    assert planner(conv) == "planner: core"
