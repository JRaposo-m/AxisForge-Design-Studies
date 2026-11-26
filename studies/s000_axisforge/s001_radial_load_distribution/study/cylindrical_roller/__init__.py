"""Cylindrical roller bearings (NU, n = 10/9): inputs, level N0, figures."""
from .._base import Family
from .levels import LEVELS

FAMILY = Family(name="cylindrical_roller", kind="roller", n=10 / 9, levels=LEVELS)
