

import helper_unittests as he
from setuptools import setup, Extension
from Cython.Build import cythonize


compdir = {'language_level' : '3'}
extensions = [Extension(he.getModNameFromPath(curr), [str(curr)], 
	extra_compile_args = ['-O0', '-std=c++20', '-w'], language='c++') for curr in he.getAllPaths('.')]
setup(ext_modules = cythonize(extensions, compiler_directives = compdir))


