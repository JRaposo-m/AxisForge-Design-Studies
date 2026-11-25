"""Inputs of s001: the bearings, by family, and their sweeps, returned NOT solved. No system is built.

Geometries didactic (6210 envelope, ``OPEN R5-41``), as v003, which validates the two families.
Angular contact bearings are not here: a single row with alpha_0 > 0 carries no pure radial load
(Harris 2007 vol. 1 Sec. 7.5.1); they belong to a combined-load study.
Units: mm, N (AxisForge).
"""
from __future__ import annotations

from axisforge.core.machine_elements.bearings import (Bearing, BearingCatalog, ContactAnalysis,
                                                      CylindricalRollerFamily, DeepGrooveBallFamily)

__all__ = ["deep_groove", "cylindrical_roller", "SWEEPS", "S_UM"]

STEEL = dict(contact=ContactAnalysis.ISO16281, e1=210_000.0, e2=210_000.0, nu1=0.3, nu2=0.3)
ENVELOPE = dict(d=50.0, D=90.0, b=20.0)          # 6210 / NU210 [mm], required by Bearing.assemble


def deep_groove(s_mm: float, *, Z: int = 9, Dw: float = 12.7, Dpw: float = 70.0,
                label: str = "6210") -> Bearing:
    """Deep groove ball bearing, diametral clearance ``s_mm`` [mm] (family: ``s >= 0``), unsolved."""
    return Bearing.assemble(family=DeepGrooveBallFamily(),
                            catalog=BearingCatalog(**ENVELOPE, designation="6210-like",
                                                   arrangement="locating", label=label),
                            geometry=dict(Dw=Dw, Dpw=Dpw, Z=Z, s=s_mm, **STEEL))


def cylindrical_roller(s_mm: float, *, Z: int = 14, Dwe: float = 11.0, Lwe: float = 12.0,
                       Dpw: float = 70.0, n_s: int = 40, label: str = "NU210") -> Bearing:
    """Cylindrical roller bearing, diametral clearance ``s_mm`` [mm], ``n_s`` laminae (>= 30), unsolved.

    The family always applies the ISO reference profile (ISO/TS 16281 Eq. (41), R5-BE3): the roller law is
    not a pure ``Q ~ delta^(10/9)``, so r03 only records the roller runs (as v003).
    """
    return Bearing.assemble(family=CylindricalRollerFamily(),
                            catalog=BearingCatalog(**ENVELOPE, designation="NU210-like",
                                                   arrangement="non-locating", label=label),
                            geometry=dict(Dwe=Dwe, Lwe=Lwe, Dpw=Dpw, Z=Z, n_s=n_s, s=s_mm, **STEEL))


S_UM = tuple(10 * k for k in range(13))          # diametral clearance [um], 0..120

# one entry per family: builder, kind ("ball" / "roller": which AxisForge solver), Harris's exponent n
# (Eq. 7.4 balls; Eq. 7.9 rollers 10/9, while Table 7.1 is computed with 1.1), the sweep.
# Small eps is reached by the light load, not by an unrealistic clearance. Roller loads: first guess, to tune
SWEEPS = {
    "deep_groove": dict(bearing=deep_groove, kind="ball", n=1.5,
                        s_um=S_UM, Fr_N=(1_000.0, 5_000.0, 20_000.0)),
    "cylindrical_roller": dict(bearing=cylindrical_roller, kind="roller", n=10 / 9,
                               s_um=S_UM, Fr_N=(2_000.0, 10_000.0, 40_000.0)),
}
