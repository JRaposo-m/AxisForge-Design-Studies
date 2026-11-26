"""Inputs of s001: one module per bearing family, each a ``Family`` with its levels (``_base``)."""
from . import cylindrical_roller, deep_groove
from ._base import Family, Level

FAMILIES: dict[str, Family] = {f.name: f for f in (deep_groove.FAMILY, cylindrical_roller.FAMILY)}

__all__ = ["FAMILIES", "Family", "Level"]
