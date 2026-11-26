"""Cylindrical roller bearings: the levels of s001 (N0 one bearing; N1 deferred) and their cases.

Ratings: C and C0 from ``study`` (``ratings``), as the deep groove family. N0 is judged with the roller's own law
(``master.roller_law``); :func:`law_table` tabulates it beside the cases (``Level.extra``).
"""
from __future__ import annotations

import numpy as np

from studies.r00_analytical_references.r03_load_zone import stribeck_constant

from .._base import Level
from ..common import S_UM
from ..master import n_eff, roller_law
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


def law_table(fam, level, out: dict, results) -> tuple[dict, list[dict]]:
    """``Q(delta)`` of one roller (AxisForge lamina model, ISO profile) on 60 approaches 0.1-200 um, with
    ``n_eff = d ln Q / d ln delta``; criteria rows R7 (``n_eff`` at the most loaded roller, ``s = 0``, per load) and
    R8 (``Z Q_max / F_r`` at ``s = 0`` against Stribeck 4.08)."""
    law = roller_law(bearing(0.0))
    table = [{"delta_um": float(d), "Q_N": float(law(np.array([1e-6 * d]))[0]), "n_eff": n_eff(law, 1e-6 * d)}
             for d in np.geomspace(0.1, 200.0, 60)]
    zero = {k["Fr_N"]: k for k in out["judge"] if k.get("judged") and k["s_um"] == 0.0}
    st = {c["Fr_N"]: c["stribeck"] for c in out["cases"] if c["s_um"] == 0.0 and "stribeck" in c}
    rows = [{"family": fam.name, "level": level.name, "id": "R7", "verdict": "RECORD",
             "what": "n_eff = d ln Q / d ln delta of one roller at the most loaded roller, s = 0",
             "detail": "; ".join(f"F_r {Fr / 1e3:g} kN: {k['n_eff']:.3f} (delta {k['delta_max_um']:.1f} um)"
                                 for Fr, k in sorted(zero.items()))},
            {"family": fam.name, "level": level.name, "id": "R8", "verdict": "RECORD",
             "what": "Z Q_max / F_r at s = 0 against Stribeck (Harris Eq. 7.25)",
             "detail": "; ".join(f"F_r {Fr / 1e3:g} kN: {v:.4f}" for Fr, v in sorted(st.items()))
                       + f" vs {stribeck_constant(n=1.1):.4f} (n = 1.1), {stribeck_constant(n=10 / 9):.4f} (10/9)"}]
    return {"s001_roller_law": table}, rows


LEVELS = {
    "N0": Level("N0", "Does the clearance sweep of one roller bearing follow Harris Eq. 7.22 with the roller's own "
                      "load-deflection law?",
                cases_n0, C_source=C_SOURCE, C0_source=C0_SOURCE, extra=law_table),
}
