"""Local problems (spec Section 9.1): exact inputs, validation, kinds and cache keys."""

import copy
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest

from openconv.weights import Earlier, Factor, Problem, weights
from openconv.weights.problem import check_convergent, check_families, check_lifted, merge

HALF = Fraction(1, 2)
EARLIER = (Earlier(Factor(-HALF, -3), (1, -1), [0]),)
LIFTED = (Factor(-2, Fraction(-13, 5), lift=HALF),)
GUARD = (Earlier(Factor(0, -3), (1,), [0], outside=(Factor(-HALF, -5),)),)  # a range end that holds the point beyond
STORED = Earlier.of(Problem(Factor(-HALF)), Fraction(-3), [0], 1)  # an earlier site with its own problem
WIDE = Fraction(1, 3 * 2**62)
COPIES = [
    pytest.param(lambda x: pickle.loads(pickle.dumps(x)), id="pickle"),  # noqa: S301
    pytest.param(copy.deepcopy, id="deepcopy"),
    pytest.param(copy.replace, id="replace"),
]


def test_floats_and_numpy_scalars_name_the_same_problem():
    assert Factor(np.float64(0.25), np.int64(-3)) == Factor(Fraction(1, 4), -3)
    assert Problem(Factor(-0.5), 0.5).key == Problem(Factor(-HALF), HALF).key


def test_a_decimal_float_is_its_binary_value():
    assert Factor(0.1).alpha == Fraction(0.1) != Fraction(1, 10)


@pytest.mark.parametrize(("alpha", "error"), [(True, TypeError), ("1/2", TypeError), (1j, TypeError)])
def test_factor_takes_real_exponents_only(alpha, error):
    with pytest.raises(error):
        Factor(alpha)


@pytest.mark.parametrize("logs", [-1, 1.5, True, 11, pytest.param(10**400, id="10**400")])
def test_factor_takes_log_powers_from_0_to_10(logs):
    with pytest.raises(ValueError, match="logs must be an integer from 0 to 10"):
        Factor(0, logs=logs)


@pytest.mark.parametrize("alpha", [float("inf"), float("nan"), np.longdouble("inf")])
def test_factor_takes_finite_exponents_only(alpha):
    with pytest.raises(ValueError, match="finite"):
        Factor(alpha)


@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= np.finfo(float).nmant, reason="long double is double here")
def test_a_long_double_exponent_keeps_its_digits():
    assert abs(Factor(np.longdouble(1) / 3).alpha - Fraction(1, 3)) < Fraction(1, 2**62)


def test_a_log_takes_a_positive_unit_which_is_1_without_logs():
    with pytest.raises(ValueError, match="the unit of a log must be positive, got 0"):
        Factor(0, logs=1, unit=0)
    assert Factor(HALF, unit=2).unit == 1


def test_logs_merge_only_with_the_same_unit():
    with pytest.raises(ValueError, match="logs with the units 2 and 1 at one point do not merge"):
        Factor(0, logs=1, unit=2).merged(Factor(-HALF, logs=1))
    assert Factor(HALF).merged(Factor(0, logs=1, unit=2)) == Factor(HALF, logs=1, unit=2)


def test_a_unit_of_1_keeps_the_keys_of_m3():
    assert Factor(-HALF, 2, logs=1, lift=0).canon() == ("-1/2", "2", 1, False)
    assert Factor(-HALF, 2, logs=1, unit=3).canon() == ("-1/2", "2", 1, False, "3")


@pytest.mark.parametrize(("lift", "odd"), [(-1, False), (1, True)])
def test_a_lift_is_0_or_more_and_0_for_an_odd_factor(lift, odd):
    with pytest.raises(ValueError, match="a lift must be 0 or more, and 0 for an odd factor"):
        Factor(-1, lift=lift, odd=odd)


def test_a_factor_of_exact_parts_takes_no_lift_when_odd():
    """Factor.of skips the conversions of __init__, but not its check of a lift on an odd factor."""
    with pytest.raises(ValueError, match="0 for an odd factor"):
        Factor.of(Fraction(-1), Fraction(0), 0, odd=True, unit=Fraction(1), lift=Fraction(1))


def test_complex_points_merge_by_position_and_lift():
    """A complex point does not merge with a real point at its real part, nor with another lift there."""
    p = Problem(lifted=(Factor(-1, HALF, lift=1), Factor(-1, HALF, lift=1), Factor(-2, HALF, lift=2)))
    assert p.lifted == (Factor(-2, HALF, lift=1), Factor(-2, HALF, lift=2))
    q = Problem(Factor(-HALF), 0, (1,), outside=(Factor(-HALF, -2), Factor(-2, -2, lift=1)))
    assert q.outside == (Factor(-HALF, -2), Factor(-2, -2, lift=1))
    assert Problem(lifted=(Factor(-2, HALF, lift=1),)).key != Problem(lifted=(Factor(-2, HALF, lift=2),)).key


def test_logged_orders_the_log_powers_of_the_weights():
    """The site, the earlier sites and the outside points; a grid end sorts its earlier sites by position."""
    a, b = Earlier(Factor(-HALF, -3, logs=1), (1, -1), [0]), Earlier(Factor(0, -5, logs=2), (1,), [0])
    later = Problem(Factor(0, logs=1), 0, (-1,), earlier=(a,), outside=(Factor(HALF, 4, logs=3),))
    assert [f.at for f in later.logged] == [0, -3, 4]
    assert [f.at for f in Problem(Factor(0), 0, (-1,), earlier=(a, b)).logged] == [-5, -3]
    reduced = later.reduced((1, 0, 2))
    assert (reduced.factor.logs, reduced.earlier[0].factor.logs, reduced.outside[0].logs) == (1, 0, 2)
    with pytest.raises(ValueError, match="expected 3 log powers, got 2"):
        later.reduced((1, 0))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"factor": Factor(-HALF, 1)}, "own factor must be at 0"),
        ({"factor": Factor(-HALF, lift=1)}, "own factor must be at 0, on the axis"),
        ({"lifted": (Factor(-2, HALF),)}, "the factors of complex points need a lift above 0"),
        ({"theta": 1}, "theta must lie in"),
        ({"sides": (1, 1)}, "sides must be"),
        ({"factor": Factor(-1)}, "diverges"),
        ({"factor": Factor(-1, odd=True), "sides": (1,)}, "diverges"),
        ({"outside": (Factor(-HALF, 3),)}, "outside point lies in the summed range"),
        ({"earlier": (*EARLIER, Earlier(Factor(0, -3), (1, -1), [0]))}, "distinct"),
        ({"sides": (1,), "earlier": EARLIER}, "outside the summed range"),
        ({"earlier": (Earlier(Factor(-HALF, -3), (-1,), [0]),)}, "outside the support"),
        ({"factor": Factor(HALF), "sides": (-1,), "earlier": GUARD}, "holds an outside point that the site does not"),
        ({"family": Factor(HALF, 2)}, "a family lies in the summed range away from the sites"),
        ({"sides": (1,), "family": Factor(HALF, -2, odd=True)}, "an extra family needs a real point, no odd version"),
        ({"sides": (1,), "family": Factor(0, -2)}, "an extra family needs a real point, no odd version"),
        ({"earlier": (STORED, STORED)}, "the earlier sites at -3 hold more than one factor there"),
        ({"theta": HALF, "earlier": (STORED,)}, "an earlier site's own problem has other nodes than the site's"),
    ],
)
def test_problem_rejects(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Problem(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"extra": 2}, "takes extra rows of xi\\^m only with families of its own"),
        ({"problem": Problem(Factor(HALF))}, "an earlier site's own problem must have its factor and sides"),
        ({"families": (Factor(HALF, -4, lift=1),)}, "an extra family needs a real point"),
        ({"carried": True, "problem": Problem(Factor(-HALF))}, "a carried earlier site takes neither a problem"),
        ({"carried": True, "families": (Factor(HALF, 2),)}, "a carried earlier site takes neither a problem"),
    ],
)
def test_earlier_site_rejects(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Earlier(Factor(-HALF, -3), (1, -1), [0], **kwargs)


def test_an_earlier_site_takes_complex_points_off_the_axis_only():
    with pytest.raises(ValueError, match="the factors of complex points need a lift above 0"):
        Earlier(Factor(-HALF, -3), (1, -1), [0], lifted=(Factor(-2, -3),))


@pytest.mark.parametrize(("stencil", "k"), [([0, 0, 1], 0), ([0, 1], 3), ([0, 1], -1)])
def test_earlier_site_needs_distinct_nodes_and_k_within_them(stencil, k):
    with pytest.raises(ValueError, match="distinct stencil nodes"):
        Earlier(Factor(-HALF, -3), (1, -1), stencil, k)


@pytest.mark.parametrize(
    "build",
    [lambda s: Earlier(Factor(-HALF, -3), (1,), s), lambda s: weights(Problem(Factor(-HALF)), s)],
    ids=["earlier site", "weights"],
)
@pytest.mark.parametrize("stencil", [[0, 1, 2.5], [0, 1.9, 2]])
def test_stencils_take_integer_nodes_only(build, stencil):
    with pytest.raises(TypeError, match="integer"):
        build(stencil)


def test_outside_factors_at_the_site_merge_into_its_own():
    p = Problem(Factor(-HALF), 0, (1,), outside=(Factor(1), Factor(-HALF), Factor(-HALF, -4)))
    assert p.factor == Factor(0)
    assert p.outside == (Factor(-HALF, -4),)


@pytest.mark.parametrize(
    ("problem", "kind"),
    [
        (Problem(Factor(-HALF)), "universal"),
        (Problem(Factor(-HALF), 0, (1,), outside=(Factor(-HALF, -2),)), "outside"),
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER), "boundary"),
        (Problem(Factor(HALF), 0, (-1,), earlier=EARLIER), "later"),
        (Problem(Factor(0), 0, (1, -1), earlier=EARLIER), "later"),
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER, outside=(Factor(-HALF, 2),)), "later"),
        (Problem(Factor(0), 0, (-1,), earlier=GUARD, outside=GUARD[0].outside), "boundary"),
        (Problem(lifted=(Factor(-2, HALF, lift=1),)), "outside"),
        (Problem(Factor(-HALF), 0, (1, -1), outside=(Factor(-1, 3, lift=2),)), "outside"),
        (Problem(Factor(0), 0, (-1,), earlier=(Earlier(Factor(0, -3), (1, -1), [0], lifted=LIFTED),)), "boundary"),
        (Problem(Factor(HALF), 0, (1, -1), earlier=EARLIER, lifted=LIFTED), "later"),
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER, outside=(Factor(-2, 0, lift=6),)), "boundary"),
        (Problem(Factor(0), 0, (1,), outside=(Factor(-2, 0, lift=12),)), "boundary"),
        (Problem(Factor(0), HALF, (-1,), outside=(Factor(-1, -9, lift=8), Factor(-2, -30, lift=6))), "boundary"),
        (Problem(Factor(0), 0, (1,), outside=(Factor(-2, -1, lift=12),)), "outside"),
        (Problem(Factor(0), 0, (1,), outside=(Factor(-2, 3, lift=12), Factor(-HALF, -2))), "outside"),
        (Problem(Factor(-HALF), 0, (1,), family=Factor(HALF, -2)), "outside"),
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER, family=Factor(HALF, -3)), "boundary"),
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER, family=Factor(HALF, 2)), "later"),
        (Problem(Factor(0), 0, (-1,), earlier=(STORED,)), "later"),
    ],
)
def test_kinds(problem, kind):
    assert problem.kind == kind


def test_a_family_at_the_site_merges_into_its_factor():
    """The row of a family at the site's own point is the plain site times the family, with its moments."""
    assert Problem(Factor(-HALF), HALF, (1,), family=Factor(HALF)).key == Problem(Factor(0), HALF, (1,)).key


def test_a_factor_that_cancels_that_of_an_earlier_site_at_its_point_leaves_its_own_as_the_rest():
    """A family 1/2 where a kernel's -1/2 sits: their product is trivial there, and the rest is the family (M5b)."""
    kernel = Earlier.of(Problem(Factor(-HALF), 0, (1,)), Fraction(0), [0, 1, 2, 3], 4)
    assert Problem(Factor(HALF), 0, (1,), earlier=[kernel]).rest(0) == [Factor(HALF)]


def test_a_grid_end_key_depends_on_the_product_of_the_earlier_factors_only():
    def end(*earlier):
        return Problem(Factor(0), 0, (-1,), earlier=earlier).key

    a, b = Earlier(Factor(-HALF, -3), (1, -1), [0, 1]), Earlier(Factor(HALF, -5), (1,), [-1, 0, 1])
    assert end(a, b) == end(b, a) == end(Earlier(a.factor, a.sides, [2]), b)
    assert end(a, b) != end(a)
    c = Earlier(Factor(0, -3), (1, -1), [0], lifted=(Factor(-HALF, -3, lift=1),))
    assert end(c) == end(Earlier(Factor(0, -4), (1, -1), [0, 1], lifted=c.lifted)) != end(a)
    held = Problem(Factor(0), 0, (-1,), earlier=GUARD, outside=GUARD[0].outside).key
    assert held == end(Earlier(Factor(-HALF, -5), (1,), [0])) != end(*GUARD)


def test_a_later_site_key_holds_the_earlier_stencils():
    def later(stencil):
        return Problem(Factor(HALF), 0, (1, -1), earlier=(Earlier(Factor(-HALF, -3), (1, -1), stencil),)).key

    assert later([0, 1]) != later([-1, 0])
    assert later([0, 1]) == later((0, 1))


def test_a_later_site_key_holds_the_outside_points_of_its_earlier_sites():
    def later(*held):
        guard = Earlier(Factor(0, -3), (1,), [0], outside=held)
        return Problem(Factor(HALF), 0, (1, -1), earlier=(guard,), outside=(Factor(-HALF, -5),)).key

    assert later() != later(Factor(-HALF, -5))


def test_a_later_site_key_holds_the_mixed_weights_of_its_earlier_sites():
    def later(**mixed):
        e = Earlier(Factor(-HALF, -3), (1, -1), range(-3, 3), **mixed)
        return Problem(Factor(HALF), 0, (1, -1), earlier=(e,)).key

    family = Factor(HALF, -4)
    keys = {later(), later(families=(family,)), later(families=(family,), extra=2), later(settled=(family,))}
    assert len(keys) == 4


@pytest.mark.parametrize(
    ("sides", "earlier", "at"),
    [((1,), (), -3), ((-1,), EARLIER, -3), ((-1,), EARLIER, 3)],
    ids=["outside", "boundary", "later"],
)
def test_a_row_key_holds_its_family(sides, earlier, at):
    def row(family):
        return Problem(Factor(0), 0, sides, earlier, family=family).key

    assert len({row(None), row(Factor(HALF, at)), row(Factor(3 * HALF, at))}) == 3


@pytest.mark.parametrize(
    ("at", "shift", "want"),
    [
        (2**63 - 1, -1, 2**63),
        (-(2**63), 1, -(2**63) - 1),
        (-(2**63) + 1, 1, -(2**63)),
        (0, -(2**63), 2**63),
        (1, -(2**63), 2**63 + 1),
        (2**62, -(2**63), 3 * 2**62),
        (Fraction(1, 2**62), Fraction(1, 5), Fraction(1, 2**62) - Fraction(1, 5)),
    ],
)
def test_moved_keeps_exact_positions_past_int64(at, shift, want):
    moved = Factor(-HALF, at).moved(shift)
    assert moved == Factor(-HALF, want)
    assert hash(moved) == hash(Factor(-HALF, want))
    assert moved.canon() == Factor(-HALF, want).canon()


@pytest.mark.parametrize(
    ("a", "b", "want"),
    [
        (HALF + Fraction(1, 2**60), HALF, Fraction(1)),
        (HALF + Fraction(1, 2**40), HALF, Fraction(1)),
        (-0.3, -0.7, Fraction(-1)),
        (HALF + WIDE, HALF, Fraction(1)),
        (Fraction(1, 3) + WIDE, Fraction(1, 3), Fraction(3074457345618258603, 2**62)),
        (Fraction(1, 3), Fraction(1, 3), Fraction(2, 3)),
    ],
)
def test_merged_exponents_tie_to_integers_within_1e_9(a, b, want):
    assert Factor(a).merged(Factor(b)).alpha == want


@pytest.mark.parametrize("factor", [Factor(-HALF, Fraction(-13, 5), 2, unit=3), Factor(-HALF, 2**70, lift=WIDE)])
def test_factor_hash_is_that_of_its_fields(factor):
    assert hash(factor) == hash((factor.alpha, factor.at, factor.logs, factor.odd, factor.unit, factor.lift))


@pytest.mark.parametrize("field", ["alpha", "at", "logs", "odd", "unit", "lift"])
def test_factor_is_read_only(field):
    with pytest.raises(AttributeError):
        setattr(Factor(0), field, Fraction(1))


def test_factors_compare_by_value():
    assert Factor(0.5, 2) == Factor(HALF, Fraction(2))
    assert Factor(HALF, 2) != Factor(HALF, 3)
    assert Factor(HALF) != HALF
    assert Factor(-HALF, WIDE) == Factor(-HALF, 2 * WIDE / 2)
    assert Factor(-HALF, WIDE) != Factor(-HALF, WIDE + Fraction(1, 2**63))


@pytest.mark.parametrize("copied", COPIES)
def test_factor_survives_pickle_copy_and_replace(copied):
    factor = Factor(-HALF, WIDE, 2, unit=3)
    found = copied(factor)
    assert found == factor
    assert hash(found) == hash(factor)
    assert found.canon() == factor.canon()


def test_replace_checks_the_new_fields():
    factor = Factor(-HALF, 1, 2, unit=3)
    with pytest.raises(ValueError, match="the unit of a log must be positive"):
        copy.replace(factor, unit=Fraction(0))
    assert copy.replace(factor, logs=0).unit == 1


@pytest.mark.parametrize("bad", [None, HALF, "0"])
def test_merge_and_merged_reject_what_is_not_a_factor(bad):
    with pytest.raises((TypeError, AttributeError)):
        merge([Factor(0), bad])
    with pytest.raises((TypeError, AttributeError)):
        merge([bad])
    with pytest.raises((TypeError, AttributeError)):
        Factor(0).merged(bad)


def test_factor_repr_names_its_fields():
    assert repr(Factor(-HALF, 1, 2, unit=3)) == (
        "Factor(alpha=Fraction(-1, 2), at=Fraction(1, 1), logs=2, odd=False, unit=Fraction(3, 1), lift=Fraction(0, 1))"
    )


def fresh():
    return [
        Problem(Factor(HALF), 0, (1, -1), earlier=EARLIER, lifted=LIFTED),
        Problem(Factor(0), 0, (-1,), earlier=GUARD, outside=GUARD[0].outside),
        Problem(Factor(0), 0, (-1,), earlier=(STORED,)),
    ]


@pytest.mark.parametrize("copied", COPIES)
@pytest.mark.parametrize("item", [STORED, GUARD[0], *fresh()[:2]], ids=["stored", "guard", "later", "boundary"])
def test_problems_survive_pickle_copy_and_replace(item, copied):
    found = copied(item)
    assert found == item
    assert hash(found) == hash(item)
    assert found.canon() == item.canon()


@pytest.mark.parametrize(
    ("item", "changes", "message"),
    [
        (Problem(Factor(-HALF)), {"theta": Fraction(1)}, "theta must lie in"),
        (STORED, {"carried": True}, "a carried earlier site takes neither"),
    ],
)
def test_replace_runs_the_checks_again(item, changes, message):
    with pytest.raises(ValueError, match=message):
        copy.replace(item, **changes)


@pytest.mark.parametrize(
    ("build", "bad"),
    [
        pytest.param(Problem, "0", id="problem-factor"),
        pytest.param(lambda bad: Problem(earlier=[bad]), None, id="problem-earlier"),
        pytest.param(lambda bad: Problem(outside=[bad]), None, id="problem-outside"),
        pytest.param(lambda bad: Problem(lifted=[bad]), None, id="problem-lifted"),
        pytest.param(lambda bad: Problem(Factor(-HALF), family=bad), HALF, id="problem-family"),
        pytest.param(lambda bad: Earlier(bad, (1,), [0]), None, id="earlier-factor"),
        pytest.param(lambda bad: Earlier(Factor(0, -3), (1,), [0], outside=[bad]), None, id="earlier-outside"),
        pytest.param(lambda bad: Earlier(Factor(0, -3), (1,), [0], problem=bad), Factor(0), id="earlier-problem"),
        pytest.param(lambda bad: check_convergent(bad, (1,)), None, id="check-convergent"),
        pytest.param(lambda bad: check_families([bad]), None, id="check-families"),
        pytest.param(lambda bad: check_lifted([bad]), "0", id="check-lifted"),
        pytest.param(lambda bad: Problem(earlier=[bad]), Earlier.__new__(Earlier), id="problem-bare-earlier"),
        pytest.param(
            lambda bad: Earlier(Factor(0, -3), (1,), [0], problem=bad),
            Problem.__new__(Problem),
            id="earlier-bare-problem",
        ),
        pytest.param(lambda bad: bad.check_nodes(), Problem.__new__(Problem), id="bare-problem-nodes"),
    ],
)
def test_wrong_types_raise_and_never_crash(build, bad):
    with pytest.raises((TypeError, AttributeError)):
        build(bad)


def test_earlier_and_problem_reprs_name_their_fields():
    e, p = Earlier(Factor(0, -3), (1,), [0]), Problem(Factor(-HALF))
    assert repr(e) == (
        f"Earlier(factor={e.factor!r}, sides=(1,), stencil=(0,), k=1, lifted=(), outside=(), families=(), "
        "settled=(), extra=0, problem=None, carried=False)"
    )
    assert repr(p) == (
        f"Problem(factor={p.factor!r}, theta=Fraction(0, 1), sides=(1, -1), earlier=(), outside=(), lifted=(), "
        "family=None)"
    )


def read_all(problems, barrier):
    barrier.wait()
    return [(p.key, p.whole, p.product, p.logged) for p in problems]


def test_first_reads_from_threads_agree_with_one_thread():
    want = read_all(fresh(), threading.Barrier(1))
    with ThreadPoolExecutor(8) as pool:
        for _ in range(20):
            problems, barrier = fresh(), threading.Barrier(8)
            found = [f.result() for f in [pool.submit(read_all, problems, barrier) for _ in range(8)]]
            assert found == [want] * 8
            assert all(reads[i][1] is p.whole for reads in found for i, p in enumerate(problems))


SHAPED = Factor(-2, Fraction(1, 3), lift=Fraction(5), shape=("exp", Fraction(1, 16)))
DE_SHAPE = ("de", Fraction(1, 8), Fraction(-3, 2), Fraction(-5))


def test_a_shape_survives_moved_and_merged():
    assert SHAPED.moved(Fraction(1)).shape == SHAPED.shape
    assert SHAPED.merged(Factor(0, Fraction(1, 3), lift=Fraction(5))).shape == SHAPED.shape
    assert SHAPED.merged(Factor(-1, Fraction(1, 3), lift=Fraction(5), shape=SHAPED.shape)).alpha == -3
    with pytest.raises(ValueError, match="two shapes"):
        SHAPED.merged(Factor(-2, Fraction(1, 3), lift=Fraction(5), shape=DE_SHAPE))
    with pytest.raises(ValueError, match="two shapes"):
        SHAPED.merged(Factor(-1, Fraction(1, 3), lift=Fraction(5)))


def test_reflected_flips_the_step_of_a_shape():
    assert SHAPED.reflected().shape == ("exp", Fraction(-1, 16))
    assert Factor(-2, 1, lift=5, shape=DE_SHAPE).reflected().shape == ("de", Fraction(-1, 8), *DE_SHAPE[2:])
    plain = Factor(-2, Fraction(1, 3), lift=Fraction(5))
    assert plain.reflected() == plain


def test_the_shape_enters_hash_eq_and_canon():
    plain = Factor(-2, Fraction(1, 3), lift=Fraction(5))
    assert plain.canon() == ("-2", "1/3", 0, False, ("lift", "5"))
    assert SHAPED.canon() == (*plain.canon(), ("shape", "exp", "1/16"))
    assert plain != SHAPED
    assert hash(SHAPED) != hash(plain)
    assert hash(plain) == hash((plain.alpha, plain.at, plain.logs, plain.odd, plain.unit, plain.lift))
    assert Problem(lifted=(SHAPED,)).key != Problem(lifted=(plain,)).key


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": ("exp", Fraction(1))},
        {"shape": ("exp", Fraction(1)), "lift": 1, "logs": 1},
        {"shape": ("exp", Fraction(0)), "lift": 1},
        {"shape": ("sinh", Fraction(1)), "lift": 1},
        {"shape": ("de", Fraction(1)), "lift": 1},
    ],
)
def test_a_shape_needs_a_complex_point_without_logs_and_a_step(kwargs):
    with pytest.raises(ValueError, match="a shape"):
        Factor(-2, 0, **kwargs)


@pytest.mark.parametrize("copied", COPIES)
def test_a_shaped_factor_survives_pickle_copy_and_replace(copied):
    found = copied(SHAPED)
    assert found == SHAPED
    assert found.shape == SHAPED.shape
    assert found.canon() == SHAPED.canon()


AXIS_SHAPED = Factor(-1, Fraction(1, 3), odd=True, shape=("dem1", Fraction(1, 16), Fraction(-3)))


def test_an_axis_shape_takes_a_real_point():
    assert AXIS_SHAPED.reflected().shape == ("dem1", Fraction(-1, 16), Fraction(-3))
    with pytest.raises(ValueError, match="axis shape"):
        Factor(-1, Fraction(1, 3), lift=Fraction(2), shape=("expm1", Fraction(1, 4)))
    with pytest.raises(ValueError, match="axis shape"):
        Factor(-1, Fraction(1, 3), logs=1, shape=("expm1", Fraction(1, 4)))
    for alpha in (Fraction(-3, 2), 0, Fraction(1, 2)):
        with pytest.raises(ValueError, match="axis shape"):
            Factor(alpha, Fraction(1, 3), shape=("expm1", Fraction(1, 4)))
    plain = copy.replace(AXIS_SHAPED, shape=None)
    assert plain != AXIS_SHAPED
    assert hash(plain) != hash(AXIS_SHAPED)
    assert plain.canon() != AXIS_SHAPED.canon()


def test_a_problem_of_an_axis_shape_is_outside():
    own = copy.replace(AXIS_SHAPED, at=Fraction(0))
    assert Problem(own).kind == "outside"
    assert Problem(copy.replace(own, shape=None)).kind == "universal"
