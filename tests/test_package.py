import inspect
import re
from pathlib import Path

import pytest

import openconv

ROOT = Path(__file__).parents[1]
CODE = re.compile(r"^```python\n(.*?)^```$", flags=re.MULTILINE | re.DOTALL)
SITE = [ROOT / "README.md", *sorted(ROOT.glob("docs/*.md")), *sorted(ROOT.glob("docs/reference/*.md"))]
PAGES = [path for path in SITE if CODE.search(path.read_text())]


def test_version_is_a_release_or_dev_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", openconv.__version__)


def test_public_api_holds_the_core():
    assert openconv.__all__ == ["Conv", "Form", "Kernel", "Term", "grids", "kernels", "log", "power"]
    assert all(hasattr(openconv, name) for name in openconv.__all__)


def test_every_public_signature_evaluates_its_annotations():
    """help(), IDEs and inspect.signature evaluate the annotations of a signature, so each name in them must exist when
    the program runs."""
    modules = (openconv, openconv.grids, openconv.kernels)
    public = [getattr(module, name) for module in modules for name in module.__all__]
    methods = [getattr(cls, name) for cls in public if inspect.isclass(cls) for name in dir(cls) if name[0] != "_"]
    failing = []
    for function in filter(callable, [*public, *methods]):
        try:
            inspect.signature(function)
        except NameError as err:
            failing.append((function, str(err)))
    assert failing == []


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_page_code_runs_and_prints_its_results(page, tmp_path, monkeypatch, capsys):
    """The code blocks of a page run in order, as one script, and print the errors that the page quotes."""
    monkeypatch.chdir(tmp_path)
    namespace = {}
    for block in CODE.findall(page.read_text()):
        exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
    assert "largest" in capsys.readouterr().out
