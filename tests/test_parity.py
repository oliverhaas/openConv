"""Parity (spec Section 7): data even or odd about r = 0, on the full line where the map is odd, else with the kernel
folded onto r > 0."""

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import dawsn, erfc, wofz

import openconv as oc
from openconv import parity
from openconv.trapezoid import Sites
from openconv.weights import prefetch

A = 0.1  # the half width of the Lorentzian
R0 = 1e-3  # the start of the Log grid, which leaves out [-R0, R0]
NAMES = {1: "even", -1: "odd"}
GRIDS = {  # grids that end past r = 6, where the data are below 1e-15
    "atomic": lambda h: oc.grids.Atomic(r0=1.0, h=h, n=round(2 / h) + 1),
    "atomic_half": lambda h: oc.grids.Atomic(r0=1.0, h=h, n=round(2 / h) + 1, t0=h / 2),
    "mapped_half": lambda h: oc.grids.Mapped(np.sinh, np.cosh, np.arcsinh, h=h, n=round(2.5 / h) + 1, t0=h / 2),
    "log": lambda h: oc.grids.Log(r0=R0, h=h, n=round(9 / h) + 1),
    "doubleexp": lambda h: oc.grids.DoubleExp(r0=1.0, h=h, n=round(5 / h) + 1, t0=-2.75),  # from 1e-8 to 8.5
    "uniform": lambda h: oc.grids.Uniform(h=h, n=round(6.5 / h) + 1),
    "uniform_half": lambda h: oc.grids.Uniform(h=h, n=round(6.5 / h) + 1, start=h / 2),
    "sinh": lambda h: oc.grids.Sinh(r0=1.0, h=h, n=round(2.5 / h) + 1),
    "sinh_half": lambda h: oc.grids.Sinh(r0=1.0, h=h, n=round(2.5 / h) + 1, t0=h / 2),
}
STEPS = dict.fromkeys(GRIDS, 1 / 32) | {"log": 1 / 16}  # h; the tests also take h/2
# On DoubleExp grids the image point of the even Hilbert case lies close to r = y in t next to the start: its error at
# order 10 is 8.5e-9 at h = 1/64 and 1.6e-13 at 1/256, while the odd case meets rounding below h = 1/32
CASE_STEPS = {("doubleexp", "hilbert", 1): 1 / 128}
# The odd Hilbert case on DoubleExp nears order 2 slowly: 1.70 from h = 1/32 to 1/64, 1.88 and 1.95 at the next halvings
ORDER_STEPS = {("log", "hilbert", 6): 1 / 8, ("doubleexp", "hilbert", 2): 1 / 64}


def step(grid, name, sign):
    """The step h of a case on a grid."""
    return CASE_STEPS.get((grid, name, sign), STEPS[grid])


def data(sign, r):
    return np.exp(-(r**2)) if sign > 0 else r * np.exp(-(r**2))


def hilbert(sign, y):
    """-(1/pi) PV int F(r) / (r - y) dr over the real line, from Dawson's function."""
    d = 2 / math.sqrt(math.pi) * dawsn(y)
    return d if sign > 0 else y * d - 1 / math.sqrt(math.pi)


def lorentzian(sign, y):
    """(a/pi) int F(r) / ((y - r)^2 + a^2) dr over the real line, from the Faddeeva function w."""
    w = wofz(y + 1j * A)
    return w.real if sign > 0 else y * w.real - A * w.imag


def causal(sign, y):
    """int F(r) e^{r - y} dr over r < y, from the complementary error function."""
    e = math.sqrt(math.pi) / 2 * erfc(0.5 - y)
    return np.exp(0.25 - y) * (e if sign > 0 else e / 2 - np.exp(-((y - 0.5) ** 2)) / 2)


CASES = {  # the kernel, its output shift, its value and the reference
    "hilbert": (oc.kernels.hilbert(), 0.5, lambda y, r: -1 / (math.pi * (r - y)), hilbert),
    "lorentzian": (oc.kernels.lorentzian(A), 0.0, lambda y, r: A / (math.pi * ((y - r) ** 2 + A**2)), lorentzian),
    "causal": (  # a term on r < y whose coefficient depends on r: its image takes c(y, -r)
        oc.kernels.causal_exponential(1.0),
        0.0,
        lambda y, r: np.where(r < y, np.exp(np.minimum(r - y, 0.0)), 0.0),
        causal,
    ),
}
FULL_LINE = ["hilbert", "lorentzian"]  # the full line has no images, so the causal case adds nothing there


def relative(got, exact):
    """The largest error, relative to the largest exact value."""
    return np.max(np.abs(got - exact)) / np.max(np.abs(exact))


def gap(name, sign, y, top=R0):
    """The integral over [-top, top], which a grid from r = top > 0 leaves out."""
    _, _, kernel, _ = CASES[name]

    def integrand(r):
        return (kernel(y, r) + sign * kernel(y, -r)) * data(sign, r)

    return quad(integrand, 0, top, epsabs=1e-16, epsrel=1e-12)[0]


def sites(kernel, grid, sign, **options):
    """The sites of a plan with parity, set up as Conv sets them up, for prefetch."""
    line = parity.resolve(kernel, grid, NAMES[sign], None)
    if line.sign is None:  # the full line
        return Sites(kernel, line.grid, first=line.first, **options)
    return Sites(parity.folded(kernel, line.sign), grid, start=line.start, images=len(kernel.terms), **options)


def prefetched(grid, plans, names):
    """The grid name, after the moments of the named cases on it are computed in parallel for the plans (k, h)."""
    prefetch(
        [
            p
            for kernel, theta, _, _ in (CASES[name] for name in names)
            for k, h in plans
            for p in sites(kernel, GRIDS[grid](h), 1, order=k, theta=theta).needed()
        ],
    )
    return grid


@pytest.fixture(
    scope="module",
    params=[
        "atomic",
        "atomic_half",
        "log",
        pytest.param("doubleexp", marks=pytest.mark.slow),
        pytest.param(  # Mapped grids lie outside the accuracy tests of every built-in, so these plans warn
            "mapped_half",
            marks=[pytest.mark.slow, pytest.mark.filterwarnings("ignore:the accuracy tests of")],
        ),
    ],
)
def fold(request):
    """A grid where parity folds the kernel, at the steps h and h/2. The default run takes each kind of grid, the slow
    job also a DoubleExp and a Mapped one (spec Section 14)."""
    steps = {STEPS[request.param]} | {h for (grid, _, _), h in CASE_STEPS.items() if grid == request.param}
    plans = [(k, s) for h in steps for k in (2, 6) for s in (h, h / 2)] + [(10, h / 2) for h in steps]
    plans += [(k, s) for (grid, _, k), h in ORDER_STEPS.items() if grid == request.param for s in (h, h / 2)]
    return prefetched(request.param, plans, CASES)


@pytest.fixture(
    scope="module",
    params=["uniform", "sinh_half", *(pytest.param(name, marks=pytest.mark.slow) for name in ("uniform_half", "sinh"))],
)
def full_line(request):
    """A grid that parity takes onto the full line, at the step h/2. The default run takes one start of each kind of
    grid, the slow job also the other one (spec Section 14)."""
    return prefetched(request.param, [(k, STEPS[request.param] / 2) for k in (2, 6, 10)], FULL_LINE)


def error(name, grid, sign, k, h):
    """The largest error over the outputs, relative to the largest output."""
    kernel, theta, _, reference = CASES[name]
    g = GRIDS[grid](h)
    conv = oc.Conv(kernel, g, order=k, output_shift=theta, parity=NAMES[sign])
    exact = reference(sign, conv.y)
    if grid in {"log", "doubleexp"}:
        exact -= [gap(name, sign, y, g.r[0]) for y in conv.y]
    return relative(conv.execute(data(sign, g.r)), exact)


def test_parity_starts_a_doubleexp_grid_like_a_log_grid():
    """Spec 6.8: r = 0 lies at t = -inf, so the fold starts at the first node, as on a Log grid."""
    grid = oc.grids.DoubleExp(r0=1.0, h=1 / 16, n=80, t0=-2.75)
    assert parity.start(grid) == 0
    conv = oc.Conv(oc.kernels.lorentzian(A), grid, parity="even")
    exact = lorentzian(1, conv.y) - [gap("lorentzian", 1, y, grid.r[0]) for y in conv.y]
    assert relative(conv.execute(data(1, grid.r)), exact) < 1e-6  # r < 0 counts: without it the error is near 1/2


@pytest.mark.parametrize("k", [2, 6])
@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
@pytest.mark.parametrize("name", CASES)
def test_parity_converges_at_order_k(name, fold, sign, k):
    """Criterion 3: the order between the steps h and h/2, with the fold's mirrored points. The order-6 Hilbert case on
    Log takes both steps where its kernel point holds an axis shape, h >= 0.0365 (M9e): below it h/2 meets rounding."""
    h = ORDER_STEPS.get((fold, name, k), step(fold, name, sign))
    coarse, fine = error(name, fold, sign, k, h), error(name, fold, sign, k, h / 2)
    assert math.log2(coarse / fine) >= k - 0.3


@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
@pytest.mark.parametrize("name", CASES)
def test_parity_at_order_10(name, fold, sign):
    h = step(fold, name, sign)
    assert error(name, fold, sign, 10, h / 2) < 1e-11  # 5 times the largest error, up to a power of ten


TOLERANCES = {2: 1e-8, 6: 1e-12, 10: 1e-12}  # 5 times the largest error at h/2, up to a power of ten


@pytest.mark.parametrize("k", [2, 6, 10])
@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
@pytest.mark.parametrize("name", FULL_LINE)
def test_the_full_line_meets_its_tolerances(name, full_line, sign, k):
    """Criterion 3 on the full line, which has no end at r = 0: the errors fall faster than order k, to rounding, so
    they are held to tolerances at the step h/2 instead (spec Section 14)."""
    assert error(name, full_line, sign, k, STEPS[full_line] / 2) < TOLERANCES[k]


@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
def test_the_fmm_sums_the_full_line_like_the_dense_backend(full_line, sign):
    """The full line starts at the mirrored first node, which the FMM's targets follow. eps = 1e-8 takes a lower order,
    so that these few points fill several levels of far pairs."""
    kernel, theta, _, _ = CASES["hilbert"]
    g = GRIDS[full_line](STEPS[full_line] / 2)
    f = data(sign, g.r)
    fmm, dense = (
        oc.Conv(kernel, g, order=6, output_shift=theta, parity=NAMES[sign], eps=1e-8, backend=b).execute(f)
        for b in ("fmm", "dense")
    )
    assert relative(fmm, dense) < 1e-10


@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
@pytest.mark.parametrize("grid", ["uniform", "uniform_half"])
def test_the_fft_sums_the_full_line_like_the_dense_backend(grid, sign):
    """The full line of a Uniform grid is a Uniform grid, with the targets from its node n - 1 or n (spec 7)."""
    kernel, theta, _, _ = CASES["hilbert"]
    g = GRIDS[grid](STEPS[grid])
    f = data(sign, g.r)
    fft, dense = (
        oc.Conv(kernel, g, output_shift=theta, parity=NAMES[sign], backend=b).execute(f) for b in ("fft", "dense")
    )
    assert relative(fft, dense) < 1e-13


@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
@pytest.mark.parametrize("grid", ["uniform", "sinh"])
def test_the_full_line_takes_the_principal_value_at_r_0(grid, sign):
    """On the full line the output y = 0 has nodes on both sides of its point r = y, where a fold raises (spec 7). The
    data F (R^2 - r^2) vanish at the ends r = -R and r = R, where a principal value has one side only."""
    g = GRIDS[grid](1 / 16)
    big = g.r[-1]
    form = oc.Form(oc.power(1, at=big), oc.power(1, at=-big))
    prefetch(sites(oc.kernels.hilbert(), g, sign, data=form).needed())  # a moment problem per output at each end
    conv = oc.Conv(oc.kernels.hilbert(), g, parity=NAMES[sign], data=form)
    y = conv.y
    exact = (big**2 - y**2) * hilbert(sign, y) + (y if sign > 0 else 0.5) / math.sqrt(math.pi)
    assert relative(conv.execute(data(sign, g.r)), exact) < 1e-5


def test_the_full_line_names_the_zeros_at_both_ends_where_its_principal_value_meets_the_far_end():
    """With theta = 0 the last output lies on the far end R, where the principal value has one side only; the data form
    on the full line must be even or odd, so the zeros lie at both ends (spec 13)."""
    with pytest.raises(
        ValueError,
        match=(
            r"diverges at y = 3: .* moves the outputs off the grid ends, or, if the data vanish at both ends, zeros"
            r" such as data=oc\.Form\(oc\.power\(1, at=R\), oc\.power\(1, at=-R\)\) with R = grid\.r\[-1\] = 3 make it"
            r" converge$"
        ),
    ):
        oc.Conv(oc.kernels.hilbert(), oc.grids.Uniform(h=1 / 16, n=49), parity="odd")


def test_the_full_line_pairs_the_zero_of_the_data_it_suggests_where_kernel_points_meet():
    """The kernel points at r = y and r = 0.5 meet at the output y = 0.5; the data form on the full line must be even."""
    kernel = oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=0.5)))
    with pytest.raises(
        ValueError,
        match=r"a declared zero such as data=oc\.Form\(oc\.power\(1, at=0\.5\), oc\.power\(1, at=-0\.5\)\) makes it",
    ):
        oc.Conv(kernel, oc.grids.Uniform(h=0.025, n=81), parity="even")


GRIDS_ABOVE = ["log", "uniform_half"]  # the fold, and openAbel's shift=0.5 on the full line


@pytest.mark.parametrize("grid", [GRIDS[name](STEPS[name]) for name in GRIDS_ABOVE], ids=GRIDS_ABOVE)
def test_parity_leaves_kernels_on_r_above_y_as_they_are(grid):
    """The mirror image of a term with support r > y is zero, since -r > y >= 0 holds nowhere."""
    f = np.exp(-(grid.r**2))
    plain = oc.Conv(oc.kernels.abel(), grid).execute(f)
    assert np.array_equal(oc.Conv(oc.kernels.abel(), grid, parity="even").execute(f), plain)


ATOMIC = oc.grids.Atomic(r0=1.0, h=0.05, n=61)
LOG = oc.grids.Log(r0=R0, h=0.1, n=61)


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
@pytest.mark.parametrize(
    ("args", "kwargs", "message"),
    [
        ((ATOMIC,), {"parity": "Even"}, r"parity must be None, 'even' or 'odd', got 'Even'"),
        ((ATOMIC,), {"parity": 1}, r"parity must be None, 'even' or 'odd', got 1"),
        (
            (oc.grids.Uniform(h=0.1, n=61, start=0.03),),
            {"parity": "even"},
            (
                r"parity needs a grid whose first node lies at r = 0 or half a step past it \(start or t0 = h/2\), or"
                r" a Log or DoubleExp grid, got Uniform with its first node at r = 0\.03$"
            ),
        ),
        (
            (oc.grids.Uniform(h=0.1, n=61, start=-0.05),),
            {"parity": "even"},
            r"\(start or t0 = h/2\), or a Log or DoubleExp grid, got Uniform with its first node at r = -0\.05$",
        ),
        (
            (oc.grids.Sinh(r0=1.0, h=0.05, n=61, t0=0.015),),
            {"parity": "even"},
            r"(?m)got Sinh with its first node at r = 0\.0150006$",
        ),
        ((oc.grids.Atomic(r0=1.0, h=0.05, n=61, t0=0.015),), {"parity": "odd"}, r"got Atomic with its first node at"),
        (
            (oc.grids.Uniform(h=0.1, n=61),),
            {"parity": "even", "data": oc.Form(oc.power(0.5, at=1.0))},
            (
                r"with parity on a Uniform or Sinh grid the plan sums over the full line, so the data form must be even"
                r" or odd too: its factor at r = 1\.0 needs an equal factor at r = -1\.0$"
            ),
        ),
        (
            (ATOMIC,),
            {"parity": "odd"},
            r"the integral diverges at y = 0: the exponents at r = 0 add up to -1: a principal value needs both sides",
        ),
    ],
    ids=[
        "name",
        "type",
        "uniform-start",
        "uniform-start-before-zero",
        "sinh-start",
        "atomic-start",
        "unpaired-data-form",
        "principal-value-at-the-start",
    ],
)
def test_conv_rejects_parity(args, kwargs, message):
    with pytest.raises(ValueError, match=message):
        oc.Conv(oc.kernels.hilbert(), *args, output_shift=0.0, **kwargs)


def test_parity_keeps_the_full_line_within_the_node_limit(monkeypatch):
    """The full line of a grid with n nodes has 2n - 1 or 2n of them (spec 7)."""
    monkeypatch.setattr(parity, "MAX_NODES", 100)
    message = r"parity on this grid doubles its nodes, to 121, but a grid takes at most 100$"
    with pytest.raises(ValueError, match=message):
        oc.Conv(oc.kernels.lorentzian(A), oc.grids.Uniform(h=0.1, n=61), parity="even")


def test_the_fold_counts_the_images_of_the_terms_against_the_term_limit():
    """The fold adds the image of each term, so 501 terms make 1002 (spec 7)."""
    message = r"a kernel takes at most 1000 terms, with their mirror images under parity, got 1002"
    with pytest.raises(ValueError, match=message):
        oc.Conv(oc.Kernel(*(oc.Term(1.0),) * 501), ATOMIC, parity="even")


@pytest.mark.parametrize(
    ("grid", "far"),
    [(oc.grids.Uniform(h=0.1, n=66), r"-6\.5"), (ATOMIC, r"-19\.0855")],
    ids=["full-line", "fold"],
)
def test_parity_checks_the_kernel_flags_at_r_below_0(grid, far):
    """Parity evaluates the kernel at r < 0 too, so its flags must hold there (spec 13). This one is a difference kernel
    on r >= 0 only."""
    kernel = oc.Kernel(oc.Term(lambda y, r: np.exp(-((y - np.abs(r)) ** 2))), difference=True)
    with pytest.raises(ValueError, match=rf"difference=True does not hold: K\(0, {far}\) = "):
        oc.Conv(kernel, grid, parity="even")


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
@pytest.mark.parametrize("grid", ["uniform", "sinh"])
def test_an_odd_factor_at_r_0_takes_even_samples_of_odd_data(grid):
    """The data r e^{-r^2} as the form r, odd at r = 0, times the even samples e^{-r^2} (spec 8). With the Gaussian of
    sigma = 1/2, g(y) = (2 y / 3) sqrt(pi / 3) e^{-2 y^2 / 3}."""
    g = GRIDS[grid](STEPS[grid])
    conv = oc.Conv(oc.kernels.gaussian(0.5), g, parity="odd", data=oc.Form(oc.power(1, at=0.0, odd=True)))
    exact = 2 * conv.y / 3 * math.sqrt(math.pi / 3) * np.exp(-2 * conv.y**2 / 3)
    assert relative(conv.execute(np.exp(-(g.r**2))), exact) < 1e-12


@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
@pytest.mark.parametrize(("alpha", "at"), [(0.5, 0.33), (-0.5, 0.35)], ids=["between-nodes", "infinite-on-a-node"])
def test_parity_mirrors_the_extra_families_of_the_data(sign, alpha, at):
    """Data with a family at a on the half line sum as on the full line with families at a and -a: the plan adds the
    mirror image, and reads no sample on node 7, which the full line takes at 0.35 and -0.35, for an infinite family
    at 0.35 (spec 7, 9.4)."""
    half, line = oc.grids.Uniform(h=0.05, n=21), oc.grids.Uniform(h=0.05, n=41, start=-1.0)

    def f(r):
        with np.errstate(divide="ignore"):  # the full line puts a node on -0.35 to the last bit
            return data(sign, r) + np.abs(r - at) ** alpha * (1 + r) + sign * np.abs(r + at) ** alpha * (1 - r)

    kernel = oc.Kernel(oc.Term(lambda y, r: np.exp(-((y - r) ** 2))))
    mirrored = oc.Conv(kernel, half, parity=NAMES[sign], data=oc.Form(extra=[oc.power(alpha, at=at)]))
    both = oc.Conv(kernel, line, data=oc.Form(extra=[oc.power(alpha, at=at), oc.power(alpha, at=-at)]))
    assert np.max(np.abs(mirrored.execute(f(half.r)) - both.execute(f(line.r))[20:])) < 1e-12


HALF = oc.grids.Uniform(h=0.05, n=21)


@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
@pytest.mark.parametrize(
    ("alpha", "at"),
    [(0.5, 0.35), (1.5, 0.35), (0.5, float(HALF.r[6]))],
    ids=["off-the-node", "off-the-node-smoother", "on-the-node"],
)
def test_parity_reads_a_family_on_a_node_at_both_images_or_at_neither(sign, alpha, at):
    """The full line has node 7 of the half line at 0.3500000000000001 and -0.35, and node 6 at 0.30000000000000004 and
    -0.29999999999999993: the plan decides at the r of the samples if they hold the family's 0, so data of degrees 5
    and 2 stay exact at order 6, as on the full line (spec 7, 9.4)."""
    line = oc.grids.Uniform(h=0.05, n=41, start=-1.0)

    def f(r):
        smooth = 0.3 - 1.2 * r**2 + 0.8 * r**4 if sign > 0 else r * (-1.2 + 2.0 * r**2 - 0.7 * r**4)
        image = sign * np.abs(r + at) ** alpha * (0.5 - 0.9 * r - 0.6 * r**2)
        return smooth + np.abs(r - at) ** alpha * (0.5 + 0.9 * r - 0.6 * r**2) + image

    kernel = oc.Kernel(oc.Term(1.0), support="r < y")
    mirrored = oc.Conv(kernel, HALF, parity=NAMES[sign], data=oc.Form(extra=[oc.power(alpha, at=at)]))
    both = oc.Conv(kernel, line, data=oc.Form(extra=[oc.power(alpha, at=at), oc.power(alpha, at=-at)]))
    assert np.max(np.abs(mirrored.execute(f(HALF.r)) - both.execute(f(line.r))[20:])) < 1e-12


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
@pytest.mark.parametrize(
    ("grid", "theta", "message"),
    [
        (ATOMIC, 0.0, r"the integral diverges at y = 0: the exponents at r = 0 add up to -1$"),
        (
            ATOMIC,
            0.5,
            (
                r"the integral diverges at y = 0\.0253151: the exponents at r = 0\.0253151 add up to -1: parity"
                r" mirrors the kernel's point at r = -0\.0253151 there$"
            ),
        ),
        (
            LOG,
            0.0,
            (
                r"the integral diverges at y = 0\.001: the exponents at r = 0\.001 add up to -1: parity mirrors"
                r" the kernel's point at r = -0\.001 there$"
            ),
        ),
        (
            oc.grids.Uniform(h=0.05, n=61),
            0.5,
            (
                r"(?m)the integral diverges at y = 0\.025: the exponents at r = -0\.025 add up to -1: parity sums over"
                r" the full line, r < 0 included$"
            ),
        ),
    ],
    ids=["atomic-from-0", "atomic", "log", "uniform"],
)
def test_parity_mirrors_points_at_minus_y_into_the_range(grid, theta, message):
    """Parity brings Stieltjes' point at r = -y into the range: the integral diverges at every output, at any shift."""
    with pytest.raises(ValueError, match=message):
        oc.Conv(oc.kernels.stieltjes(), grid, output_shift=theta, parity="even")


def test_homogeneous_fitted_rejects_parity():
    fitted = oc.kernels.Fitted(lambda x: 1 / (1 + x**2), homogeneous=-1)
    with pytest.raises(ValueError, match=r"parity folds K\(y, -r\) into the kernel, but a homogeneous Fitted kernel"):
        oc.Conv(fitted, LOG, parity="even")


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
@pytest.mark.parametrize("name", ["atomic", "uniform", "sinh"])
def test_fitted_kernels_take_parity_like_the_built_ins(name, sign):
    """The fit covers the full line, or s(y + r) up to twice the far end for the fold's images (spec 6.3)."""
    grid = GRIDS[name](1 / 32)
    f = data(sign, grid.r)
    fitted = oc.kernels.Fitted(lambda x: np.exp(-2 * x**2), difference=True)
    ours = oc.Conv(fitted, grid, parity=NAMES[sign]).execute(f)
    theirs = oc.Conv(oc.kernels.gaussian(0.5), grid, parity=NAMES[sign]).execute(f)
    assert relative(ours, theirs) < 1e-14


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
@pytest.mark.parametrize(
    ("kernel", "sign", "y"),
    [(oc.kernels.exponential(1.0), -1, r"0\.001"), (oc.kernels.multipole(1), 1, r"0\.403429")],
    ids=["exponential-odd", "multipole-1-even"],
)
def test_the_fold_points_to_the_full_line_where_the_image_cancels_the_kernel(kernel, sign, y):
    """Near r = 0 the image cancels the kernel: the odd fold of exponential(1) is about 2y e^{-r}, and its terms reach
    1.5e3 times it at y = 0.001; the even fold of multipole(1) is zero on r < y (spec 7)."""
    with pytest.raises(
        ValueError,
        match=(
            rf"(?m)at y = {y} the terms reach .*: parity adds the kernel at -r, which cancels it here; parity sums over the"
            r" full line instead on a Uniform or Sinh grid in place of this Log grid, from r = 0 or half a step past it$"
        ),
    ):
        oc.Conv(kernel, LOG, parity=NAMES[sign])


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
@pytest.mark.parametrize(
    ("kernel", "grid", "y"),
    [
        (oc.kernels.exponential(1.0), oc.grids.Log(r0=R0, h=1 / 32, n=250), r"2\.25015"),
        (oc.kernels.exponential(4.0), oc.grids.Atomic(r0=0.1, h=1 / 16, n=40), r"0\.1117"),
    ],
    ids=["log", "atomic"],
)
def test_the_fold_blames_no_cancellation_where_the_image_grows_by_itself(kernel, grid, y):
    """The even image e^{-kappa (r + y)} cancels nothing, but its terms cosh and sinh grow past it (spec 7)."""
    with pytest.raises(
        ValueError,
        match=rf"(?m)at y = {y} the terms reach .*: a finer grid or a lower order makes the terms smaller$",
    ):
        oc.Conv(kernel, grid, parity="even")


def overflowing_below_0(_y, r):
    with np.errstate(over="ignore"):
        return np.exp(-800 * r)


def root_of_r(y, r):
    """sqrt(r) e^{-(y - r)^2}, written for r >= 0 only."""
    with np.errstate(invalid="ignore"):
        return np.sqrt(r) * np.exp(-((y - r) ** 2))


ROOT = oc.Kernel(oc.Term(lambda y, r: np.sqrt(np.abs(r)) * np.exp(-((y - r) ** 2))), value=root_of_r)


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
@pytest.mark.parametrize(
    ("kernel", "grid", "sign", "message"),
    [
        (
            oc.kernels.thin_disc(),
            LOG,
            1,
            (
                r"the kernel is NaN at y = 0\.001, r = -0\.001: parity takes the kernel at r < 0, so its coefficient"
                r" must have a finite value there$"
            ),
        ),
        (
            oc.kernels.thin_disc(),
            oc.grids.Uniform(h=0.1, n=61, start=0.05),
            1,
            (
                r"(?m)the kernel is NaN at y = 0\.05, r = -0\.15: parity takes the kernel at r < 0, so its coefficient"
                r" must have a finite value there$"
            ),
        ),
        (
            ROOT,
            ATOMIC,
            1,
            (
                r"value is not finite at y = 0, r = -0\.0512711: parity takes the kernel at r < 0, so value must be"
                r" finite there$"
            ),
        ),
        (
            ROOT,
            oc.grids.Uniform(h=0.05, n=101),
            1,
            r"value is not finite at y = 0, r = -5: parity takes the kernel at r < 0, so value must be finite there$",
        ),
        (
            oc.Kernel(oc.Term(1.0, oc.power(124.25, at=300.0))),
            GRIDS["sinh"](1 / 32),
            1,
            r"the factor with exponent 124\.25 at r = 300 overflows at y = 0, r = -5\.86149: start the grid farther",
        ),
        (
            oc.Kernel(oc.Term(overflowing_below_0)),
            ATOMIC,
            1,
            r"the kernel overflows at y = 0, r = -14\.6426: scale it into the range of float64$",
        ),
        (
            oc.kernels.multipole(1),
            oc.grids.Uniform(h=0.1, n=61),
            1,
            (
                r"(?m)the kernel is not finite at y = 0, r = -0\.2, but it is at y = 0\.025: an output_shift such as"
                r" output_shift=0\.5 moves the outputs off y = 0$"
            ),
        ),
        (
            oc.kernels.multipole(1),
            ATOMIC,
            -1,
            r"the kernel is not finite at y = 0, r = 0, but it is at y = 0\.0125785: an output_shift such as",
        ),
    ],
    ids=["nan", "nan-full-line", "value", "value-full-line", "factor", "overflow", "y-0", "y-0-image"],
)
def test_parity_names_the_kernel_at_r_below_0_in_its_errors(kernel, grid, sign, message):
    """Parity takes the kernel at r < 0, and its errors name that r: there the thin disc and a value for r >= 0 only are
    not finite, |r - 300|^124.25 and e^{-800 r} overflow at r = -5.86 and -14.6 but not at 5.86 and 14.6, and
    multipole(1), r / y^2 at r < 0, has no value at y = 0, also where the fold takes it at -r = 0 (spec 7)."""
    with pytest.raises(ValueError, match=message):
        oc.Conv(kernel, grid, parity=NAMES[sign])


def test_errors_at_r_below_0_name_parity_only_under_parity():
    """A Uniform grid can start below r = 0 without parity, and then its errors there say nothing of parity."""
    with pytest.raises(
        ValueError,
        match=r"the kernel is NaN at y = -3, r = -3: its coefficient must have a finite value there$",
    ):
        oc.Conv(oc.Kernel(oc.Term(root_of_r)), oc.grids.Uniform(h=0.1, n=61, start=-3.0))


def test_the_fold_suggests_the_shift_for_a_pole_at_r_0():
    """A term on r > y has no image, so under the fold the pole of multipole(0) at r = 0 gets the hint it gets without
    parity (spec 13)."""
    with pytest.raises(
        ValueError,
        match=(
            r"diverges at y = 0: the exponents at r = 0 add up to -1: an output_shift such as output_shift=0\.5 moves"
            r" the outputs off the points, or, if the data vanish there, a declared zero such as"
            r" data=oc\.Form\(oc\.power\(1, at=0\)\) makes it converge$"
        ),
    ):
        oc.Conv(oc.kernels.multipole(0), ATOMIC, parity="even")
