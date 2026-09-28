import re

import openconv


def test_version_is_a_release_or_dev_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", openconv.__version__)


def test_public_api_is_empty_until_m2():
    assert openconv.__all__ == []
