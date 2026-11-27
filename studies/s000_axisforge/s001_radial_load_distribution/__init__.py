"""s001 radial load distribution: bearing families and levels onto Harris Eq. 7.22 (README).

One sub-package per bearing family (inputs, levels, figures) and the shared modules; run with
``python -m studies.s000_axisforge.s001_radial_load_distribution.study [--family F] [--level L] [--export]``.
"""
from . import cylindrical_roller, deep_groove
from ._base import Family, Level

FAMILIES: dict[str, Family] = {f.name: f for f in (deep_groove.FAMILY, cylindrical_roller.FAMILY)}

__all__ = ["FAMILIES", "Family", "Level"]
