"""openConv: one-dimensional integral transforms with singular kernels."""

from importlib.metadata import version

from openconv import grids, kernels
from openconv.forms import Form
from openconv.interpolant import interpolate
from openconv.kernels import Kernel, Term, log, power
from openconv.plan import Conv

__all__ = ["Conv", "Form", "Kernel", "Term", "grids", "interpolate", "kernels", "log", "power"]
__version__ = version("openconv")
