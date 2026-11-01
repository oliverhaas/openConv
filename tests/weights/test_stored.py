from fractions import Fraction

import pytest

from openconv._core.keys import MAX_KEY, encode, hash128
from openconv.weights import shipped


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


def test_hash128_of_no_bytes_is_zero():
    assert hash128(b"") == (0, 0)


def test_hash128_is_murmur3_x64_128_by_the_smhasher_verification():
    hashes = b"".join(h.to_bytes(8, "little") for i in range(256) for h in hash128(bytes(range(i)), 256 - i))
    assert hash128(hashes)[0] & 0xFFFFFFFF == 0x6384BA69


def test_the_canons_of_the_shipped_problems_encode_apart():
    canons = {q.canon() for q in shipped.problems().values()}
    assert len({encode(c) for c in canons}) == len(canons)
