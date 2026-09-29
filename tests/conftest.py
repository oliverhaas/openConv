import pytest


@pytest.fixture(autouse=True, scope="session")
def _cache_dir(tmp_path_factory):
    """Every test session starts with an empty moment cache of its own."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OPENCONV_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))
        yield
