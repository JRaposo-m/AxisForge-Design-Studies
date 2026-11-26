"""Cylindrical roller bearings (NU): the data and the bearing builder of s001 (levels in ``levels.py``).

The family always applies the ISO reference profile (ISO/TS 16281 Eq. (41), R5-BE3): the roller law is not a
pure delta^(10/9). Units: mm, N.
"""
from __future__ import annotations

import numpy as np
from axisforge.core.machine_elements.bearings import Bearing, BearingCatalog, CylindricalRollerFamily

from ..common import STEEL

# NU210-like (ISO 15 envelope 50/90/20), ASSUMED internal geometry; n_s laminae of the ISO solver
NU210 = {"Z": 14, "Dwe": 11.0, "Lwe": 12.0, "Dpw": 70.0, "n_s": 40}
N0_FR_N = (2_000.0, 10_000.0, 40_000.0)
# N0, St(s = 0) against k = F_r / C0 (C0 Harris Eq. 9.9): 0.01 to 3, beyond the static limit of A4 (s = 0: k = 5 / St, about 1.2)
N0_ST_K = tuple(float(k) for k in np.geomspace(0.01, 3.0, 13))


def bearing(s_mm: float, *, label: str = "NU210-like", **geometry) -> Bearing:
    """NU210-like cylindrical roller bearing (``NU210``, overridable), diametral clearance ``s_mm``, unsolved."""
    g = {**NU210, **geometry}
    return Bearing.assemble(family=CylindricalRollerFamily(),
                            catalog=BearingCatalog(d=50.0, D=90.0, b=20.0, designation="NU210-like",
                                                   arrangement="non-locating", label=label),
                            geometry=dict(**g, s=s_mm, **STEEL))
