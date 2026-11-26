"""Cylindrical roller bearings (NU): the bearing builder of s001 (levels in ``levels.py``).

The family always applies the ISO reference profile (ISO/TS 16281 Eq. (41), R5-BE3): the roller law is not a
pure delta^(10/9); roller runs are recorded against r03, not judged. Units: mm, N.
"""
from __future__ import annotations

from axisforge.core.machine_elements.bearings import Bearing, BearingCatalog, CylindricalRollerFamily

from ..common import STEEL


def bearing(s_mm: float, *, Z: int = 14, Dwe: float = 11.0, Lwe: float = 12.0, Dpw: float = 70.0, n_s: int = 40,
            label: str = "NU210-like") -> Bearing:
    """NU210-like cylindrical roller bearing (ISO 15 envelope 50/90/20), diametral clearance ``s_mm``, unsolved."""
    return Bearing.assemble(family=CylindricalRollerFamily(),
                            catalog=BearingCatalog(d=50.0, D=90.0, b=20.0, designation="NU210-like",
                                                   arrangement="non-locating", label=label),
                            geometry=dict(Dwe=Dwe, Lwe=Lwe, Dpw=Dpw, Z=Z, n_s=n_s, s=s_mm, **STEEL))
