"""Deep groove ball bearings (Conrad assembly), single row: the inputs of s001, data only (``DeepGrooveInputs``).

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

from dataclasses import dataclass

import numpy as np

from .._base import FamilyInputs


@dataclass(frozen=True)
class DeepGrooveInputs(FamilyInputs):
    """The data of the deep groove family and its levels N0-N3 (defaults: the run of the README).

    Tables are tuples (frozen): ``envelopes`` ``((designation, (d, D, B)), ...)`` [mm];
    ``clearance`` ``((bore over, bore incl, ((group, (min, max)), ...)), ...)`` [mm, um];
    ``catalogue_C_C0_kN`` ``((designation, (C, C0)), ...)`` [kN]; ``n0_geometry`` ``((key, value), ...)``.
    """
    levels: tuple[str, ...] = ("N0", "N1", "N2", "N3")
    # ---- envelopes d, D, B [mm]: ISO 15, as SKF PUB BU/P1 10000/2 PT.BR (2015), printed pp. 324-332
    envelopes: tuple = (("6204", (20, 47, 14)), ("6206", (30, 62, 16)), ("6208", (40, 80, 18)),
                        ("6210", (50, 90, 20)), ("6212", (60, 110, 22)), ("6216", (80, 140, 26)),
                        ("6220", (100, 180, 34)))
    # ---- radial internal clearance [um]: ISO 5753-1, as SKF (same publication) Table 6, printed p. 314
    #      (bore over, incl] -> group: (min, max)
    clearance: tuple = (
        (18, 24, (("C2", (0, 10)), ("CN", (5, 20)), ("C3", (13, 28)), ("C4", (20, 36)), ("C5", (28, 48)))),
        (24, 30, (("C2", (1, 11)), ("CN", (5, 20)), ("C3", (13, 28)), ("C4", (23, 41)), ("C5", (30, 53)))),
        (30, 40, (("C2", (1, 11)), ("CN", (6, 20)), ("C3", (15, 33)), ("C4", (28, 46)), ("C5", (40, 64)))),
        (40, 50, (("C2", (1, 11)), ("CN", (6, 23)), ("C3", (18, 36)), ("C4", (30, 51)), ("C5", (45, 73)))),
        (50, 65, (("C2", (1, 15)), ("CN", (8, 28)), ("C3", (23, 43)), ("C4", (38, 61)), ("C5", (55, 90)))),
        (65, 80, (("C2", (1, 15)), ("CN", (10, 30)), ("C3", (25, 51)), ("C4", (46, 71)), ("C5", (65, 105)))),
        (80, 100, (("C2", (1, 18)), ("CN", (12, 36)), ("C3", (30, 58)), ("C4", (53, 84)), ("C5", (75, 120)))),
    )
    # Catalogue ratings of the real bearings, for comparison only (SKF Explorer, includes material gains):
    # SKF PUB BU/P1 10000/2 PT.BR (2015) printed pp. 324-332, vault 80_Inbox/2026-11-25/skf_catalogue_extract [kN]
    catalogue_C_C0_kN: tuple = (("6204", (13.5, 6.55)), ("6206", (20.3, 11.2)), ("6208", (32.5, 19.0)),
                                ("6210", (37.1, 23.2)), ("6212", (55.3, 36.0)), ("6216", (72.8, 55.0)),
                                ("6220", (127.0, 93.0)))
    # ---- N0: the 6210-like of v003 (ASSUMED internal geometry) and its loads
    n0_geometry: tuple = (("envelope", "6210"), ("Dw", 12.7), ("Z", 9))
    n0_Fr_N: tuple = (1_000.0, 5_000.0, 20_000.0)
    n0_figure_Fr_N: float = 5_000.0                   # base load and clearances of F0-F2
    n0_figure_s_um: tuple = (0.0, 40.0, 120.0)
    # ---- N1 domain (OPEN: José fixes the ranges)
    dw_over_section: tuple = (0.55, 0.60, 0.65)     # ASSUMED: Dw / ((D - d)/2); the 6210-like of v003: 12.7/20 = 0.635
    phi_max_deg: tuple = (165.0, 180.0, 195.0)      # ASSUMED: Conrad assembly limit; the 6210-like has 166 deg
    # ---- N2 domain (r03, dimensionless: K_n = 1, delta* = 1, F_r = Z, s = 2 s_hat)
    n2_Z: tuple = tuple(range(6, 13))                # the ball counts of N1 (N2a)
    # N2b band: also larger Z, because N_zone <= Z/2 under pure radial load and the 5 % and 2 % limits lie above 6
    n2_Z_band: tuple = tuple(range(6, 13)) + (14, 16, 20, 24, 30)
    n2_s_hat: tuple = tuple(float(x) for x in np.geomspace(0.005, 50.0, 41))   # covers the N1 s_hat range (0.0055-45)
    # band of N2b at fixed eps = (1 - cos psi_l)/2 (eps <= 0.5: half zone angle psi_l <= 90 deg, Harris Eq. 7.13)
    n2_psi_l_deg: tuple = tuple(float(x) for x in np.linspace(0.5, 90.0, 180))
    # N2c: one geometry per envelope. ASSUMED (no printed Z, D_w of 62xx bearings in the vault: searched 2026-11-26,
    # Harris vol. 1-2, Hamrock 1983, ISO/TR 1281, ISO/TS 16281, the SKF extract): the middle of the N1 ranges.
    n2_dw_over_section: float = 0.60
    n2_phi_max_deg: float = 180.0
    # ---- N3 (analytical): groove conformity f = r / D_w, range of Hamrock 1983 (PDF p. 13) 0.51-0.54; the AxisForge
    #      family fixes f_i = f_e = 0.52 (RI_OVER_DW, RE_OVER_DW), so N3 is not run in AxisForge
    n3_f: tuple = (0.51, 0.515, 0.52, 0.525, 0.53, 0.535, 0.54)
    n3_gamma: tuple = (0.15, 12.7 / 70.0, 0.25)      # 12.7/70: the 6210-like of N0


INPUTS = DeepGrooveInputs()   # the default instance the level modules read (until the family studies, group 2)
