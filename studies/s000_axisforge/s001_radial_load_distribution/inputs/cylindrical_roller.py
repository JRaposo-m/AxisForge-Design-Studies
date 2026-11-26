"""Cylindrical roller bearings (NU): inputs of s001 level N0 (N1 later).

The family always applies the ISO reference profile (ISO/TS 16281 Eq. (41), R5-BE3): the roller law is not a
pure delta^(10/9); roller runs are recorded against r03, not judged. Units: mm, N.
"""
from __future__ import annotations

from axisforge.core.machine_elements.bearings import Bearing, BearingCatalog, CylindricalRollerFamily

from ._base import Family, Level
from .common import E_PRIME, S_UM, STEEL


def bearing(s_mm: float, *, Z: int = 14, Dwe: float = 11.0, Lwe: float = 12.0, Dpw: float = 70.0, n_s: int = 40,
            label: str = "NU210-like") -> Bearing:
    """NU210-like cylindrical roller bearing (ISO 15 envelope 50/90/20), diametral clearance ``s_mm``, unsolved."""
    return Bearing.assemble(family=CylindricalRollerFamily(),
                            catalog=BearingCatalog(d=50.0, D=90.0, b=20.0, designation="NU210-like",
                                                   arrangement="non-locating", label=label),
                            geometry=dict(Dwe=Dwe, Lwe=Lwe, Dpw=Dpw, Z=Z, n_s=n_s, s=s_mm, **STEEL))


def cases_n0() -> list[dict]:
    """N0: the NU210-like, s 0..120 um, F_r 2, 10, 40 kN."""
    out = []
    for Fr in (2_000.0, 10_000.0, 40_000.0):
        for s in S_UM:
            out.append({"bearing": bearing(1e-3 * s), "Fr_N": Fr,
                        "tags": {"family": "cylindrical_roller", "level": "N0", "envelope": "NU210", "Z": 14,
                                 "Dw_mm": 11.0, "Dpw_mm": 70.0, "gamma": 11.0 / 70.0, "s_um": float(s),
                                 "Fr_N": Fr}})
    return out


FAMILY = Family(name="cylindrical_roller", kind="roller", n=10 / 9, levels={
    "N0": Level("N0", "Does the clearance sweep of one roller bearing follow Harris Eq. 7.22 (profile aside)?",
                cases_n0),
})
