


########################################################################################################################
# TODO Logging. Same as in the package itself, but can't use cdef functions here.

########################################################################################################################
# Make callables from cython module
# From https://shwina.github.io/cython-testing/

import importlib
import sys

def moduleToCallable(cython_test_modules, modCaller):
    for mod in cython_test_modules:
        # For each callable in `mod` with name `test_*`,
        # set the result as an attribute of this module.
        mod = importlib.import_module(mod)
        for name in dir(mod):
            item = getattr(mod, name)
            if callable(item) and name.startswith("test_"):
                setattr(sys.modules[modCaller], name, item)

########################################################################################################################
# Function decorators to get pytest to run the cython functions
# From https://shwina.github.io/cython-testing/
import functools
import inspect

def cytest(func):
    """
    Wraps `func` in a plain Python function.
    """
    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        bound = inspect.signature(func).bind(*args, **kwargs)
        return func(*bound.args, **bound.kwargs)

    return wrapped

########################################################################################################################
# TODO
import pathlib as pl
def getFileNameFromPath(path):
    return str(path.stem)

def getModNameFromPath(path):
    return str(path.with_suffix('')).replace('/','.')

def getAllPaths(path):
    return pl.Path(path).glob('**/*.pyx')


    
