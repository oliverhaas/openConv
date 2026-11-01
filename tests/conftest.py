import pytest

from openconv.weights import cache, stored, tables


@pytest.fixture(autouse=True, scope="session")
def _cache_dir(tmp_path_factory):
    """Every test session starts with an empty cache folder of its own, while the shipped moments still come from the
    package."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OPENCONV_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))
        yield


@pytest.fixture
def forget_moments(monkeypatch):
    """Empties the memory of moments for the test, now and at each call, and the rows made from them with it: rows
    whose moments are gone would outlive the test, and a later plan could not say where they came from (spec 13)."""

    def forget():
        monkeypatch.setattr(cache, "_MEMO", {})
        monkeypatch.setattr(tables, "_ROWS", {})
        monkeypatch.setattr(tables, "_FLOAT_ROWS", {})
        monkeypatch.setattr(stored, "_STORES", {})

    forget()
    return forget


@pytest.fixture
def nothing_shipped(monkeypatch, forget_moments):
    """No moments and no solved weights from the package, and none in memory: a plan computes what the cache folder
    lacks."""
    monkeypatch.setattr(cache, "packaged", dict)
    monkeypatch.setattr(stored, "shipped", lambda: None)
    return forget_moments
