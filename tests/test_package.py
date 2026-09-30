import re

import openconv


def test_version_is_a_release_or_dev_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", openconv.__version__)


def test_public_api_holds_the_core():
    assert openconv.__all__ == ["Conv", "Form", "Kernel", "Term", "grids", "kernels", "log", "power"]
    assert all(hasattr(openconv, name) for name in openconv.__all__)
