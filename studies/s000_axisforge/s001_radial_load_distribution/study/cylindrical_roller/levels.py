"""Cylindrical roller bearings: the levels of s001 (N0 one bearing; N1 deferred) and their cases.

Ratings: C and C0 from ``study`` (``ratings``), as the deep groove family.
"""
from __future__ import annotations

from .._base import Level
from ..common import S_UM
from .inputs import N0_FR_N, NU210, bearing

C_SOURCE, C0_SOURCE = "study", "study"


def cases_n0(level: Level) -> list[dict]:
    """N0: the NU210-like (``NU210``), s 0..120 um (``S_UM``), F_r of ``N0_FR_N``."""
    g = NU210
    return [{"bearing": bearing(1e-3 * s), "Fr_N": Fr,
             "tags": {"family": "cylindrical_roller", "level": level.name, "envelope": "NU210", "Z": g["Z"],
                      "Dw_mm": g["Dwe"], "Dpw_mm": g["Dpw"], "gamma": g["Dwe"] / g["Dpw"], "s_um": float(s),
                      "Fr_N": Fr}}
            for Fr in N0_FR_N for s in S_UM]


LEVELS = {
    "N0": Level("N0", "Does the clearance sweep of one roller bearing follow Harris Eq. 7.22 with the roller's own "
                      "load-deflection law?",
                cases_n0, C_source=C_SOURCE, C0_source=C0_SOURCE),
}
