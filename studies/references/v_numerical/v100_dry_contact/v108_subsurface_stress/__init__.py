"""v108 subsurface stress: the numerical field of a given pressure (SlipPY Love kernels, one convolution per depth,
``slippy.jose.stresses``) against r101 Hertz fields, r102 Love patch and Love 1929 (README)."""
from . import literature
from .check import check
from .construction import PressureGrid, hertz_circle, hertz_line, one_cell, uniform_circle

__all__ = ["check", "literature", "PressureGrid", "one_cell", "hertz_circle", "hertz_line", "uniform_circle"]
