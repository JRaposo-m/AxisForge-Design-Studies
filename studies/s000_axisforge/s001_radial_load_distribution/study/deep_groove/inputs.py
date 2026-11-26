"""Deep groove ball bearings (Conrad assembly), single row: the data and the bearing builder of s001 (levels in
``levels.py``).

Fixed by the AxisForge family: groove radii r_i = r_e = 0.52 Dw. Source of the range: Harris 2007 vol. 1
Sec. 1.2.1.1 (PDF p. 29): 51.5-53 % of Dw for most commercial bearings; Hamrock 1983 NASA RP-1105 (PDF p. 13):
0.51 <= f <= 0.54, 0.52 the most common.
Deduced from the designation (ISO 15 via the SKF catalogue): d, D, B, hence Dpw = (d + D)/2 and the radial
section (D - d)/2; the radial clearance groups (ISO 5753-1 via the SKF catalogue).
ASSUMED and varied in N1 (no source found in Harris vol. 1 or Hamrock): Dw as a fraction of the radial section;
the Conrad assembly limit phi_max, which gives Z through Harris Eq. 1.1; the load classes k = F_r / C0.
Units: mm, N.
"""
from __future__ import annotations

import math

import numpy as np
from axisforge.core.machine_elements.bearings import Bearing, BearingCatalog, DeepGrooveBallFamily

from ..common import STEEL

# ---- envelopes d, D, B [mm]: ISO 15, as SKF PUB BU/P1 10000/2 PT.BR (2015), printed pp. 324-332
ENVELOPES = {"6204": (20, 47, 14), "6206": (30, 62, 16), "6208": (40, 80, 18), "6210": (50, 90, 20),
             "6212": (60, 110, 22), "6216": (80, 140, 26), "6220": (100, 180, 34)}

# ---- radial internal clearance [um]: ISO 5753-1, as SKF (same publication) Table 6, printed p. 314
#      (bore over, incl] -> group: (min, max)
CLEARANCE = [
    (18, 24, {"C2": (0, 10), "CN": (5, 20), "C3": (13, 28), "C4": (20, 36), "C5": (28, 48)}),
    (24, 30, {"C2": (1, 11), "CN": (5, 20), "C3": (13, 28), "C4": (23, 41), "C5": (30, 53)}),
    (30, 40, {"C2": (1, 11), "CN": (6, 20), "C3": (15, 33), "C4": (28, 46), "C5": (40, 64)}),
    (40, 50, {"C2": (1, 11), "CN": (6, 23), "C3": (18, 36), "C4": (30, 51), "C5": (45, 73)}),
    (50, 65, {"C2": (1, 15), "CN": (8, 28), "C3": (23, 43), "C4": (38, 61), "C5": (55, 90)}),
    (65, 80, {"C2": (1, 15), "CN": (10, 30), "C3": (25, 51), "C4": (46, 71), "C5": (65, 105)}),
    (80, 100, {"C2": (1, 18), "CN": (12, 36), "C3": (30, 58), "C4": (53, 84), "C5": (75, 120)}),
]

# ---- N0: the 6210-like of v003 and its loads
N0_GEOMETRY = {"envelope": "6210", "Dw": 12.7, "Z": 9}
N0_FR_N = (1_000.0, 5_000.0, 20_000.0)
N0_FIGURE_FR_N, N0_FIGURE_S_UM = 5_000.0, (0.0, 40.0, 120.0)   # base load and clearances of F0-F2

# ---- N1 domain (OPEN: José fixes the ranges)
DW_OVER_SECTION = (0.55, 0.60, 0.65)     # ASSUMED: Dw / ((D - d)/2); the 6210-like of v003 has 12.7/20 = 0.635
PHI_MAX_DEG = (165.0, 180.0, 195.0)      # ASSUMED: Conrad assembly limit; the 6210-like has 166 deg
# ASSUMED, from practice (review F3.1): load classes k = F_r / C0 (C0 of the level's C0_source); P / C about
# 0.02-0.25 is k about 0.03-0.4. 0.005 (below: minimum load, A2) and 1.5 (above: static overload, A4) are the
# demonstrations outside that range.
K_CLASSES = (0.005, 0.03, 0.06, 0.1, 0.2, 0.4, 1.5)

# ---- N2 domain (r03, dimensionless: K_n = 1, delta* = 1, F_r = Z, s = 2 s_hat)
N2_Z = tuple(range(6, 13))                       # the ball counts of N1 (N2a)
# N2b band: also larger Z, because N_zone <= Z/2 under pure radial load and the 5 % and 2 % limits lie above 6
N2_Z_BAND = N2_Z + (14, 16, 20, 24, 30)
N2_PHASES = 11                                   # psi_0 = i/(N2_PHASES - 1) * pi / Z, i = 0..10 (0 and pi/Z symmetric)
N2_S_HAT = tuple(float(x) for x in np.geomspace(0.005, 50.0, 41))   # covers the N1 s_hat range (0.0055-45)
N2_PSI_L_DEG = tuple(float(x) for x in np.linspace(0.5, 90.0, 180))   # band of N2b at fixed eps = (1 - cos psi_l)/2
#                                                  (eps <= 0.5: half zone angle psi_l <= 90 deg, Harris Eq. 7.13)
N2_TOLERANCES = (0.02, 0.05, 0.10)               # |J_r,disc / J_r,cont - 1| for the A3 limit on N_zone
# N2c: one geometry per envelope. ASSUMED (no printed Z, D_w of 62xx bearings in the vault: searched 2026-11-26,
# Harris vol. 1-2, Hamrock 1983, ISO/TR 1281, ISO/TS 16281, the SKF extract): the middle of the N1 ranges.
N2_DW_OVER_SECTION, N2_PHI_MAX_DEG = 0.60, 180.0
N2_P_OVER_C = (0.02, 0.05, 0.1, 0.2)             # P = F_r (pure radial), C of ISO 281 (study); review F3.1 range
# ---- N3 (analytical): groove conformity f = r / D_w, range of Hamrock 1983 (PDF p. 13) 0.51-0.54; the AxisForge
#      family fixes f_i = f_e = 0.52 (RI_OVER_DW, RE_OVER_DW), so N3 is not run in AxisForge
N3_F = (0.51, 0.515, 0.52, 0.525, 0.53, 0.535, 0.54)
N3_GAMMA = (0.15, 12.7 / 70.0, 0.25)             # 12.7/70: the 6210-like of N0
# Catalogue ratings of the real bearings, for comparison only (SKF Explorer, includes material gains):
# SKF PUB BU/P1 10000/2 PT.BR (2015) printed pp. 324-332, vault 80_Inbox/2026-11-25/skf_catalogue_extract [kN]
CATALOGUE_C_C0_KN = {"6204": (13.5, 6.55), "6206": (20.3, 11.2), "6208": (32.5, 19.0), "6210": (37.1, 23.2),
                     "6212": (55.3, 36.0), "6216": (72.8, 55.0), "6220": (127.0, 93.0)}


def clearance_groups(d_mm: float) -> dict[str, tuple[int, int]]:
    """ISO 5753-1 groups of the bore ``d_mm`` (row with over < d <= incl)."""
    return next(g for lo, hi, g in CLEARANCE if lo < d_mm <= hi)


def conrad_Z(Dw: float, Dpw: float, phi_max_deg: float) -> int:
    """Largest ball count with assembly angle 2 (Z - 1) Dw / Dpw <= phi_max (Harris 2007 vol. 1 Eq. 1.1)."""
    return 1 + math.floor(math.radians(phi_max_deg) * Dpw / (2.0 * Dw))


def bearing(s_mm: float, *, envelope: str, Dw: float, Z: int, label: str = "") -> Bearing:
    """Deep groove ball bearing in the ISO 15 envelope ``envelope``, diametral clearance ``s_mm``, unsolved."""
    d, D, B = ENVELOPES[envelope]
    Dpw = 0.5 * (d + D)
    if Dpw * math.sin(math.pi / Z) <= Dw:
        raise ValueError(f"{Z} balls of {Dw} mm do not fit on the pitch circle {Dpw} mm")
    return Bearing.assemble(family=DeepGrooveBallFamily(),
                            catalog=BearingCatalog(d=d, D=D, b=B, designation=f"{envelope}-like",
                                                   arrangement="locating", label=label or envelope),
                            geometry=dict(Dw=Dw, Dpw=Dpw, Z=Z, s=s_mm, **STEEL))
