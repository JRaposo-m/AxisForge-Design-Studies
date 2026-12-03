"""v304 grid convergence: how SlipPY's smooth EHL film (point and line) changes with grid, domain and tolerance (README)."""
from . import literature
from .check import check, grid_convergence, richardson
from .construction import LINE, POINT, EhlCase, system

__all__ = ["check", "grid_convergence", "richardson", "literature", "EhlCase", "POINT", "LINE", "system"]
