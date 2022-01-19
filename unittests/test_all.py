

import helper_unittests as he


# Get all test functions and expose them from Cython to py.test
he.moduleToCallable([str(pp.with_suffix('')).replace('/','.') for pp in he.getAllPaths('.')], __name__)


