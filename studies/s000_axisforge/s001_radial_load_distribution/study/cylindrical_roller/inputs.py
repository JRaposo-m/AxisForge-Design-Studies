"""Cylindrical roller bearings (NU): the data and the bearing builder of s001 (levels in ``levels.py``).

The family always applies the ISO reference profile (ISO/TS 16281 Eq. (42), R5-BE3): the roller law is not a
pure delta^(10/9) (derivation D5: ``Q = c_L delta_p^(10/9) Phi(u)``).
Deduced from the designation (ISO 15 via the SKF catalogue): d, D, B, hence D_pw = (d + D)/2 and the radial section
(D - d)/2; the radial clearance groups (ISO 5753-1 via the SKF catalogue, cylindrical roller bearings).
ASSUMED and varied in N1 (the catalogue gives no internal geometry): D_we as a fraction of the radial section; the
minimum gap between neighbouring rollers on the pitch circle, which gives Z (the family does not check that the
rollers fit, the study does); L_we as a fraction of B; the load classes k = F_r / C0 (as the deep groove N1).
Units: mm, N.
"""
from __future__ import annotations

import math

import numpy as np
from axisforge.core.machine_elements.bearings import Bearing, BearingCatalog, CylindricalRollerFamily

from ..common import STEEL
from ..deep_groove.inputs import K_CLASSES  # noqa: F401  (same load classes as the deep groove N1, read by levels)

# NU210-like (ISO 15 envelope 50/90/20), ASSUMED internal geometry; n_s laminae of the ISO solver
NU210 = {"Z": 14, "Dwe": 11.0, "Lwe": 12.0, "Dpw": 70.0, "n_s": 40}
N0_FR_N = (2_000.0, 10_000.0, 40_000.0)
# N0, St(s = 0) against k = F_r / C0 (C0 Harris Eq. 9.9): 0.01 to 3, beyond the static limit of A4 (s = 0: k = 5 / St, about 1.2)
N0_ST_K = tuple(float(k) for k in np.geomspace(0.01, 3.0, 13))

# ---- envelopes d, D, B [mm] and catalogue C, C0 [kN] (SKF Explorer, for comparison only): NU 2xx ECP, SKF PUB
#      BU/P1 10000/2 PT.BR (2015) printed pp. 604-624, vault 80_Inbox/2026-11-25/skf_catalogue_extract/skf_NU2xx_ECP.csv
ENVELOPES = {"NU204": (20, 47, 14), "NU206": (30, 62, 16), "NU208": (40, 80, 18), "NU210": (50, 90, 20),
             "NU212": (60, 110, 22), "NU216": (80, 140, 26), "NU220": (100, 180, 34)}
CATALOGUE_C_C0_KN = {"NU204": (25.1, 22.0), "NU206": (44.0, 36.5), "NU208": (62.0, 53.0), "NU210": (73.5, 69.5),
                     "NU212": (108.0, 102.0), "NU216": (160.0, 166.0), "NU220": (285.0, 305.0)}

# ---- radial internal clearance [um], cylindrical roller bearings, cylindrical bore: ISO 5753-1, as SKF (same
#      publication) Table 3, printed p. 590 (skf_clearance_radial_crb_cyl_bore.csv); (bore over, incl] -> group
CLEARANCE = [
    (0, 24, {"C2": (0, 25), "CN": (20, 45), "C3": (35, 60), "C4": (50, 75), "C5": (65, 90)}),
    (24, 30, {"C2": (0, 25), "CN": (20, 45), "C3": (35, 60), "C4": (50, 75), "C5": (70, 95)}),
    (30, 40, {"C2": (5, 30), "CN": (25, 50), "C3": (45, 70), "C4": (60, 85), "C5": (80, 105)}),
    (40, 50, {"C2": (5, 35), "CN": (30, 60), "C3": (50, 80), "C4": (70, 100), "C5": (95, 125)}),
    (50, 65, {"C2": (10, 40), "CN": (40, 70), "C3": (60, 90), "C4": (80, 110), "C5": (110, 140)}),
    (65, 80, {"C2": (10, 45), "CN": (40, 75), "C3": (65, 100), "C4": (90, 125), "C5": (130, 165)}),
    (80, 100, {"C2": (15, 50), "CN": (50, 85), "C3": (75, 110), "C4": (105, 140), "C5": (155, 190)}),
]

# ---- N1 domain (ASSUMED; OPEN: José fixes the ranges)
DWE_OVER_SECTION = (0.50, 0.55, 0.60)   # D_we / ((D - d)/2); the NU210-like of N0 has 11/20 = 0.55
GAP_OVER_DWE = (0.15, 0.30)             # smallest gap between neighbouring rollers on the pitch circle / D_we (cage
#                                         bars); the NU210-like of N0 (Z 14) has 0.416
LWE_OVER_B = 0.60                       # L_we / B; the NU210-like of N0 has 12/20. Only L_we <= 2.5 D_we is kept (ISO
#                                         Eq. (42); long rollers are out of scope)
N_S = 40                                # laminae (ISO/TS 16281 5.2.2: >= 30)
# C8 (similarity): states (s_hat_p, F_hat) built on every envelope with the same Z and n_s
C8_Z = 12
C8_STATES = ((0.0, 0.3), (2.0, 0.5), (5.0, 2.0))

# ---- N2 domain (r03, dimensionless as D5: delta_p = 1, c_L = 1, F_r = Z F_hat, s = 2 s_hat_p)
N2_Z = tuple(range(9, 20))                       # the roller counts of N1 (9-19), N2a and N2b
# N2b band: also larger Z, because N_zone <= Z/2 under pure radial load (as the deep groove N2b)
N2_Z_BAND = N2_Z + (24, 30)
N2_F_HAT = (0.1, 0.5, 2.0)                       # light, middle, heavy (k about 0.03, 0.15, 0.6; concept review sec. 4)
N2_PHASES = 11                                   # psi_0 = i/10 pi/Z, as the deep groove N2
N2_S_HAT_P = (0.0,) + tuple(float(x) for x in np.geomspace(0.02, 50.0, 30))   # covers N1 (0.30-9.5) and N_zone -> 1
N2_TOLERANCES = (0.02, 0.05, 0.10)               # as the deep groove N2b
# N2c: one geometry per envelope, ASSUMED (the middle D_we, the wider gap), P = F_r, C of ISO 281 (study)
N2_DWE_OVER_SECTION, N2_GAP_OVER_DWE = 0.55, 0.30
N2_P_OVER_C = (0.02, 0.05, 0.1, 0.2)


def clearance_groups(d_mm: float) -> dict[str, tuple[int, int]]:
    """ISO 5753-1 groups of the bore ``d_mm`` (row with over < d <= incl), cylindrical roller bearings."""
    return next(g for lo, hi, g in CLEARANCE if lo < d_mm <= hi)


def roller_Z(Dwe: float, Dpw: float, gap_over_dwe: float) -> int:
    """Largest roller count with the chord between neighbouring centres ``D_pw sin(pi / Z)`` at least
    ``(1 + gap) D_we`` (the rollers fit with the gap ``gap D_we`` between them)."""
    return int(math.floor(math.pi / math.asin((1.0 + gap_over_dwe) * Dwe / Dpw)))


def bearing(s_mm: float, *, envelope: str = "NU210", label: str = "NU210-like", **geometry) -> Bearing:
    """Cylindrical roller bearing in the ISO 15 envelope ``envelope`` (geometry ``NU210`` unless overridden),
    diametral clearance ``s_mm``, unsolved. Raises when the rollers do not fit (``D_pw sin(pi/Z) <= D_we``) or
    ``L_we > 2.5 D_we`` (ISO Eqs (43)-(44), out of scope)."""
    g = {**NU210, **geometry}
    if g["Dpw"] * math.sin(math.pi / g["Z"]) <= g["Dwe"]:
        raise ValueError(f"{g['Z']} rollers of {g['Dwe']} mm do not fit on the pitch circle {g['Dpw']} mm")
    if g["Lwe"] > 2.5 * g["Dwe"]:
        raise ValueError(f"L_we {g['Lwe']} > 2.5 D_we {g['Dwe']}: long roller, out of scope")
    d, D, B = ENVELOPES[envelope]
    return Bearing.assemble(family=CylindricalRollerFamily(),
                            catalog=BearingCatalog(d=d, D=D, b=B, designation=f"{envelope}-like",
                                                   arrangement="non-locating", label=label),
                            geometry=dict(**g, s=s_mm, **STEEL))
