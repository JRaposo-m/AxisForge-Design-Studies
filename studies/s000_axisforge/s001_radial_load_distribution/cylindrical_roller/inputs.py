"""Cylindrical roller bearings (NU): the inputs of s001, data only (``CylindricalRollerInputs``).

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

from dataclasses import dataclass

import numpy as np

from .._base import FamilyInputs


@dataclass(frozen=True)
class CylindricalRollerInputs(FamilyInputs):
    """The data of the cylindrical roller family and its levels N0-N2 (defaults: the run of the README).

    Tables as ``DeepGrooveInputs``. ``n0_geometry``: the NU210-like, ``Dw`` the roller diameter D_we [mm].
    """
    levels: tuple[str, ...] = ("N0", "N1", "N2")
    # ---- envelopes d, D, B [mm] and catalogue C, C0 [kN] (SKF Explorer, for comparison only): NU 2xx ECP, SKF PUB
    #      BU/P1 10000/2 PT.BR (2015) printed pp. 604-624, vault 80_Inbox/2026-11-25/skf_catalogue_extract/skf_NU2xx_ECP.csv
    envelopes: tuple = (("NU204", (20, 47, 14)), ("NU206", (30, 62, 16)), ("NU208", (40, 80, 18)),
                        ("NU210", (50, 90, 20)), ("NU212", (60, 110, 22)), ("NU216", (80, 140, 26)),
                        ("NU220", (100, 180, 34)))
    catalogue_C_C0_kN: tuple = (("NU204", (25.1, 22.0)), ("NU206", (44.0, 36.5)), ("NU208", (62.0, 53.0)),
                                ("NU210", (73.5, 69.5)), ("NU212", (108.0, 102.0)), ("NU216", (160.0, 166.0)),
                                ("NU220", (285.0, 305.0)))
    # ---- radial internal clearance [um], cylindrical roller bearings, cylindrical bore: ISO 5753-1, as SKF (same
    #      publication) Table 3, printed p. 590 (skf_clearance_radial_crb_cyl_bore.csv); (bore over, incl] -> group
    clearance: tuple = (
        (0, 24, (("C2", (0, 25)), ("CN", (20, 45)), ("C3", (35, 60)), ("C4", (50, 75)), ("C5", (65, 90)))),
        (24, 30, (("C2", (0, 25)), ("CN", (20, 45)), ("C3", (35, 60)), ("C4", (50, 75)), ("C5", (70, 95)))),
        (30, 40, (("C2", (5, 30)), ("CN", (25, 50)), ("C3", (45, 70)), ("C4", (60, 85)), ("C5", (80, 105)))),
        (40, 50, (("C2", (5, 35)), ("CN", (30, 60)), ("C3", (50, 80)), ("C4", (70, 100)), ("C5", (95, 125)))),
        (50, 65, (("C2", (10, 40)), ("CN", (40, 70)), ("C3", (60, 90)), ("C4", (80, 110)), ("C5", (110, 140)))),
        (65, 80, (("C2", (10, 45)), ("CN", (40, 75)), ("C3", (65, 100)), ("C4", (90, 125)), ("C5", (130, 165)))),
        (80, 100, (("C2", (15, 50)), ("CN", (50, 85)), ("C3", (75, 110)), ("C4", (105, 140)), ("C5", (155, 190)))),
    )
    # ---- N0: the NU210-like (ISO 15 envelope 50/90/20), ASSUMED internal geometry (same bearing as v003
    #      cylindrical_nu210); n_s laminae of the ISO solver
    n0_geometry: tuple = (("envelope", "NU210"), ("Z", 14), ("Dw", 11.0), ("Lwe", 12.0), ("Dpw", 70.0), ("n_s", 40))
    n0_Fr_N: tuple = (2_000.0, 10_000.0, 40_000.0)
    # St(s = 0) against k = F_r / C0 (C0 Harris Eq. 9.9): 0.01 to 3, beyond the static limit of A4 (s = 0: k = 5 / St,
    # about 1.2); solved with st_zero_k_tol
    n0_st_k: tuple = tuple(float(k) for k in np.geomspace(0.01, 3.0, 13))
    n0_law_delta_um: tuple = tuple(float(d) for d in np.geomspace(0.1, 200.0, 60))   # table of the roller law
    st_zero_k_tol: float = 1e-10
    # ---- N1 domain (ASSUMED; OPEN: José fixes the ranges)
    dwe_over_section: tuple = (0.50, 0.55, 0.60)   # D_we / ((D - d)/2); the NU210-like of N0 has 11/20 = 0.55
    gap_over_dwe: tuple = (0.15, 0.30)             # smallest gap between neighbouring rollers on the pitch circle /
    #                                                D_we (cage bars); the NU210-like of N0 (Z 14) has 0.416
    lwe_over_B: float = 0.60                       # L_we / B; the NU210-like of N0 has 12/20. Only L_we <= 2.5 D_we is
    #                                                kept (ISO Eq. (42); long rollers are out of scope)
    n_s: int = 40                                  # laminae (ISO/TS 16281 5.2.2: >= 30)
    # C8 (similarity): states (s_hat_p, F_hat) built on every envelope with the same Z and n_s, solved with c8_tol
    c8_Z: int = 12
    c8_states: tuple = ((0.0, 0.3), (2.0, 0.5), (5.0, 2.0))
    c8_tol: float = 1e-12
    n1_surface_s_hat_p: tuple = tuple(float(x) for x in np.geomspace(0.05, 50.0, 30))   # continuous surface (F13)
    n1_boundary_F_hat: tuple = tuple(float(x) for x in np.geomspace(0.01, 10.0, 16))    # A1 / A4 boundaries (F14)
    # ---- N2 domain (r03, dimensionless as D5: delta_p = 1, c_L = 1, F_r = Z F_hat, s = 2 s_hat_p)
    n2_Z: tuple = tuple(range(9, 20))               # the roller counts of N1 (9-19), N2a and N2b
    # N2b band: also larger Z, because N_zone <= Z/2 under pure radial load (as the deep groove N2b)
    n2_Z_band: tuple = tuple(range(9, 20)) + (24, 30)
    n2_F_hat: tuple = (0.1, 0.5, 2.0)               # light, middle, heavy (k about 0.03, 0.15, 0.6; concept review sec. 4)
    n2_s_hat_p: tuple = (0.0,) + tuple(float(x) for x in np.geomspace(0.02, 50.0, 30))   # covers N1 (0.30-9.5), N_zone -> 1
    # N2c: one geometry per envelope, ASSUMED (the middle D_we, the wider gap), P = F_r, C of ISO 281 (study)
    n2_dwe_over_section: float = 0.55
    n2_gap_over_dwe: float = 0.30


INPUTS = CylindricalRollerInputs()   # the default instance the level modules read (until the family studies, group 2)
