import inspect
import os
import re
import runpy
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

import openconv
from openconv.weights import problem, routes, stored

ROOT = Path(__file__).parents[1]
TABLES = ROOT / "benchmarks" / "tables.py"
GRIDS = ("Uniform", "Log", "Sinh", "Atomic", "DoubleExp")
BLOCK = re.compile(r"^```(python|text)\n(.*?)^```$", flags=re.MULTILINE | re.DOTALL)
SITE = [ROOT / "README.md", *sorted(ROOT.glob("docs/*.md")), *sorted(ROOT.glob("docs/reference/*.md"))]
PAGES = [path for path in SITE if "```python\n" in path.read_text()]
NUMBER = re.compile(
    r"(?<![\w.(])(?:(\d+(?:\.\d+)?) \\times 10\^\{(-?\d+)\}|10\^\{(-?\d+)\}|(-?\d+(?:\.\d+)?(?:e[+-]\d+)?))",
)


def numbers(text):
    """The numbers of a text, a x 10^b and 10^b in LaTeX among them, but not the digits of a name such as h(0), each with
    whether it compares on a log scale: a power of 10, printed or in LaTeX."""
    found = []
    for mantissa, power, bare, plain in NUMBER.findall(text):
        if plain:
            found.append((float(plain), "e" in plain))
        else:
            found.append((float(mantissa or 1) * 10.0 ** int(power or bare), True))
    return found


def agree(printed, quoted):
    """A printed power of 10 agrees with a quote within a factor of 3, zero only with zero, any other number within 0.3."""
    (value, log), (quote, _) = printed, quoted
    if not log:
        return abs(value - quote) <= 0.3
    return value == quote or (value * quote > 0 and max(value / quote, quote / value) <= 3)


def in_order(printed, quoted):
    """Whether each printed number agrees with a quoted number, in the order of the quotes."""
    rest = iter(quoted)
    return all(any(agree(number, quote) for quote in rest) for number in printed)


def test_version_is_a_release_or_dev_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", openconv.__version__)


def test_public_api_holds_the_core():
    assert openconv.__all__ == ["Conv", "Form", "Kernel", "Term", "grids", "interpolate", "kernels", "log", "power"]
    assert all(hasattr(openconv, name) for name in openconv.__all__)


def test_every_public_signature_evaluates_its_annotations():
    """help(), IDEs and inspect.signature evaluate the annotations of a signature, so each name in them must exist when
    the program runs: in the public names, the classes their functions return, and the methods of these classes."""
    modules = (openconv, openconv.grids, openconv.kernels)
    found = [getattr(module, name) for module in modules for name in module.__all__]
    seen, failing = set(), []
    while found:
        function = found.pop()
        if function in seen or not callable(function):
            continue
        seen.add(function)
        try:
            returned = inspect.signature(function).return_annotation
        except NameError as err:
            failing.append((function, str(err)))
            continue
        if inspect.isclass(function):
            found += [getattr(function, name) for name in dir(function) if name[0] != "_"]
        if inspect.isclass(returned) and returned.__module__.startswith("openconv"):
            found.append(returned)
    assert failing == []


def test_local_problems_are_compiled_unless_pure():
    module = "openconv.weights.problem" if os.environ.get("OPENCONV_PURE") == "1" else "openconv.weights._problem"
    names = ("Earlier", "Factor", "Problem", "check_convergent", "check_families", "check_lifted", "merge")
    assert {getattr(problem, name).__module__ for name in names} == {module}


def test_moments_are_compiled_unless_pure():
    assert (os.environ.get("OPENCONV_PURE") != "1") == routes.COMPILED


@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="a build with the GIL")
def test_free_threaded_builds_keep_the_gil_off():
    assert not sys._is_gil_enabled()  # noqa: SLF001


def test_help_prints_the_default_eps_as_a_number():
    default = inspect.signature(openconv.Conv).parameters["eps"].default
    assert repr(default) == repr(10 * sys.float_info.epsilon)


@pytest.mark.usefixtures("forget_moments")
@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_page_code_prints_what_the_page_quotes(page, tmp_path, monkeypatch, capsys):
    """The code blocks of a page run in order, as one script, from an empty cache. The numbers of the lines of output
    that give a largest error or estimate agree, in order, with those of the paragraph after the block. Each line of a
    text block, but the plan time, and in pure mode the weights and planner lines, is a line of the block's output."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path / "cache"))
    text, namespace, output = page.read_text(), {}, []
    checked, stale = 0, []
    for kind, code, end in [(block[1], block[2], block.end()) for block in BLOCK.finditer(text)]:
        if kind == "text":
            exempt = ("plan time", "weights:", "planner:") if stored.PURE else ("plan time",)
            stale += [line for line in code.splitlines() if not line.startswith(exempt) and line not in output]
            continue
        exec(compile(code, str(page), "exec"), namespace)  # noqa: S102
        output = capsys.readouterr().out.splitlines()
        printed = [line for line in output if "largest" in line]
        paragraph = text[end:].lstrip("\n").split("\n\n")[0]
        checked += len(printed)
        if not in_order([number for line in printed for number in numbers(line)], numbers(paragraph)):
            stale += printed
    assert checked > 0
    assert stale == []


def tables():
    return runpy.run_path(str(TABLES))


def table_rows(*args):
    out = subprocess.run([sys.executable, TABLES, *args], capture_output=True, text=True, check=True)  # noqa: S603
    cells = [[cell.strip() for cell in line.split("|")[1:-1]] for line in out.stdout.splitlines()]
    return [row for row in cells if row and row[0] in GRIDS]


@pytest.mark.parametrize("name", GRIDS)
def test_benchmark_grids_end_at_r_8(name):
    grid = tables()["grid_of"](name, 100)
    assert grid.n == 100
    assert abs(grid.r[-1] - 8) < 1e-12


def test_benchmark_size_table_prints_a_row_per_grid():
    rows = table_rows("size", "--sizes", "64", "--grids", "Uniform", "Log", "--rounds", "1", "--executes", "1")
    assert [row[:3] for row in rows] == [["Uniform", "64", "dense"], ["Log", "64", "dense"]]
    assert all(float(x) > 0 for row in rows for x in row[3:6])
    assert all(float(row[6]) < 1e-2 for row in rows)


def test_benchmark_accuracy_takes_the_least_n_that_holds_from_there_on():
    least_meeting = tables()["least_meeting"]
    assert least_meeting({100: 1e-10, 200: 1e-8, 400: 1e-11, 800: 1e-13}, 1e-9) == 400
    assert least_meeting({100: 1e-5, 200: 1e-6}, 1e-9) is None


def test_benchmark_accuracy_table_says_when_no_size_meets_a_target():
    scan = ("--scan", "32", "64", "--grids", "Uniform", "--rounds", "1", "--executes", "1")
    rows = table_rows("accuracy", "--targets", "1e-3", "1e-30", *scan)
    assert [row[:2] for row in rows] == [["Uniform", "1e-03"], ["Uniform", "1e-30"]]
    assert rows[0][2] in {"32", "64"}
    assert rows[1][2] == "none up to 64"


@pytest.mark.parametrize(
    "table",
    [("size", "--sizes", "16"), ("accuracy", "--targets", "1e-1", "--scan", "16")],
    ids=["size", "accuracy"],
)
def test_benchmark_tables_leave_the_user_cache_alone(table, tmp_path, monkeypatch):
    """The accuracy table plans in its own process and in children, the size table in children only; on Atomic grids
    even 16 nodes need moments that the package does not ship."""
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    rows = table_rows(*table, "--grids", "Atomic", "--rounds", "1", "--executes", "1")
    assert "16" in rows[0]
    assert list(tmp_path.iterdir()) == []
