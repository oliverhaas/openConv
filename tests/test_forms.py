"""Data and result forms (spec Section 8): products of factors at constant points, and their extra families."""

import numpy as np
import pytest

from openconv.forms import Form
from openconv.kernels import log, power

X = np.array([0.2, 0.7, 1.5, 3.0])


def test_form_is_the_product_of_its_factors():
    assert np.allclose(Form(power(-2, at=0))(X), X**-2.0, rtol=1e-15, atol=0)
    s = 0.5 + 1j
    expected = np.abs(X - s) * np.log(np.abs(X - 0.4))
    assert np.allclose(Form(power(1, at=s), log(at=0.4))(X), expected, rtol=1e-14, atol=0)


def test_empty_form_is_one():
    assert np.array_equal(Form()(X), np.ones(4))


def test_extra_families_are_kept_as_declared():
    form = Form(power(-2, at=0), extra=[power(4, at=0, logs=1)])
    assert form.factors == (power(-2, at=0),)
    assert form.extra == (power(4, at=0, logs=1),)


@pytest.mark.parametrize(
    ("factors", "extra", "error", "message"),
    [
        (("r",), (), TypeError, "the factors of a form must come from power or log"),
        ((power(1, at=lambda y: y),), (), TypeError, "forms need constant points"),
        ((), (2.0,), TypeError, "the factors of a form must come from power or log"),
        ((), (power(1, at=lambda y: y),), TypeError, "forms need constant points"),
        (tuple(power(1, at=m) for m in range(17)), (), ValueError, "a form takes at most 16 factors, got 17"),
        ((), power(4, at=0), TypeError, "extra must be an iterable of factors from power or log, got Power"),
        ((), None, TypeError, "extra must be an iterable of factors from power or log, got None"),
    ],
)
def test_form_rejects(factors, extra, error, message):
    with pytest.raises(error, match=message):
        Form(*factors, extra=extra)
