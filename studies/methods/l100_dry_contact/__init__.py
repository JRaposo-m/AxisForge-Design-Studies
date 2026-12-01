"""Level 100, dry contact: the grid of a contact, its SlipPY surfaces and the static BEM solve with its record."""
from .grid import SPAN_X_0, Grid
from .static import StaticResult, solve
from .surfaces import surface_pair

__all__ = ["Grid", "SPAN_X_0", "surface_pair", "solve", "StaticResult"]
