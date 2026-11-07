"""Build the Cython extension modules; everything else lives in pyproject.toml."""

from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup

SRC = Path("src")
COMPILER_DIRECTIVES = {"binding": True, "freethreading_compatible": True, "language_level": "3"}

extensions = [
    Extension(
        pyx.relative_to(SRC).with_suffix("").as_posix().replace("/", "."),
        [str(pyx)],
        extra_compile_args=["-O3", "-ffp-contract=off", "-fno-math-errno"],
        libraries=["mpfr", "gmp"],  # the exact numbers past int64 of ratio.pxd
    )
    for pyx in sorted((SRC / "openconv").rglob("*.pyx"))
]

setup(ext_modules=cythonize(extensions, compiler_directives=COMPILER_DIRECTIVES, include_path=[str(SRC)]))
