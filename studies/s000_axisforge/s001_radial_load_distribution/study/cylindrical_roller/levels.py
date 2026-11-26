"""Cylindrical roller bearings: the levels of s001 (N0 one bearing; N1 later) and their cases.

Ratings: C and C0 from ``study`` (``ratings``), as the deep groove family.
"""
from __future__ import annotations

from .._base import Level
from ..common import S_UM
from .inputs import bearing

C_SOURCE, C0_SOURCE = "study", "study"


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


LEVELS = {
    "N0": Level("N0", "Does the clearance sweep of one roller bearing follow Harris Eq. 7.22 (profile aside)?",
                cases_n0, C_source=C_SOURCE, C0_source=C0_SOURCE),
}
