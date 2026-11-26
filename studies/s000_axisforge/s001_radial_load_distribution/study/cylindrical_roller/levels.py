"""Cylindrical roller bearings: the levels of s001 (N0 one bearing) and their cases.

Ratings: C and C0 from ``study`` (``ratings``), as the deep groove family. N0 is judged with the roller's own law
(``master.roller_law``) and with the continuous law of derivation D5 (r03 ``phi_roller``, ``ring_roller``);
:func:`n0_extra` tabulates the law and ``St(s = 0)`` against ``k`` beside the cases (``Level.extra``).
"""
from __future__ import annotations

import math

import numpy as np

from studies.r00_analytical_references.r03_load_zone import (n_eff_roller, ring_roller, solve_ring_displacement,
                                                              stribeck_constant)

from .._base import Level
from ..common import S_UM
from ..master import n_eff, roller_groups, roller_law
from ..ratings import c0_study
from ..results import solve_bearing
from .inputs import N0_FR_N, N0_ST_K, NU210, bearing

C_SOURCE, C0_SOURCE = "study", "study"


def cases_n0(level: Level) -> list[dict]:
    """N0: the NU210-like (``NU210``), s 0..120 um (``S_UM``), F_r of ``N0_FR_N``."""
    g = NU210
    return [{"bearing": bearing(1e-3 * s), "Fr_N": Fr,
             "tags": {"family": "cylindrical_roller", "level": level.name, "envelope": "NU210", "Z": g["Z"],
                      "Dw_mm": g["Dwe"], "Dpw_mm": g["Dpw"], "gamma": g["Dwe"] / g["Dpw"], "s_um": float(s),
                      "Fr_N": Fr}}
            for Fr in N0_FR_N for s in S_UM]


def st_zero_k(b) -> list[dict]:
    """``St = Z Q_max / F_r`` at zero clearance against ``k = F_r / C0`` (``N0_ST_K``; C0 Harris Eq. 9.9) for the
    bearing ``b`` (``s = 0``): AxisForge (phase 0, ``solve_contact``), r03 with AxisForge's roller law at the phase
    ``pi / Z`` (the other symmetric phase, where the 1-DOF ring is exact; review N-5) and the continuous ring of D5
    (``ring_roller(0, F_hat)``). Fields ``k``, ``Fr_N``, ``F_hat``, ``u_max``, ``St_AF``, ``St_phase_half``,
    ``St_cont``."""
    C0, Z, law = c0_study("roller", b), int(b.Z), roller_law(b)
    psi = np.asarray(b.phi_j) + math.pi / Z
    out = []
    for k in N0_ST_K:
        Fr = k * C0
        res = solve_bearing("roller", b, Fr, tol=1e-10)
        half = solve_ring_displacement(Fr, psi_rad=psi, K_n=float(b.cL) * 1e3 ** (10 / 9), n=10 / 9, law=law)
        g = roller_groups(b, Fr)
        cont = ring_roller(0.0, g["F_hat"])
        out.append({"k": float(k), "Fr_N": Fr, "F_hat": g["F_hat"], "u_max": cont["u_max"],
                    "St_AF": Z * float(np.max(res.row.Q_j)) / Fr, "St_phase_half": Z * float(np.max(half["Q_N"])) / Fr,
                    "St_cont": cont["St"]})
    return out


def n0_extra(fam, level, out: dict, results) -> tuple[dict, list[dict]]:
    """N0 tables beside the cases and their criteria rows.

    ``s001_roller_law``: ``Q(delta)`` of one roller (AxisForge lamina model, ISO profile) on 60 approaches
    0.1-200 um, with ``u = delta / delta_p``, the lamina exponent (finite difference, ``n_eff_lamina``) and the
    continuous one (r03 ``n_eff_roller``). ``s001_N0_St_zero_k``: :func:`st_zero_k` of the NU210-like.
    R7: ``n_eff`` at the most loaded roller, ``s = 0``, per load; R8: ``Z Q_max / F_r`` at ``s = 0`` against
    Stribeck; R10: ``St(s = 0)`` against ``k``, phase range.
    """
    b = bearing(0.0)
    law, dp = roller_law(b), roller_groups(b, 1.0)["delta_p_mm"]
    table = [{"delta_um": float(d), "u": 1e-3 * d / dp, "Q_N": float(law(np.array([1e-6 * d]))[0]),
              "n_eff_lamina": n_eff(law, 1e-6 * d), "n_eff_cont": n_eff_roller(1e-3 * d / dp)}
             for d in np.geomspace(0.1, 200.0, 60)]
    st_k = st_zero_k(b)
    zero = {k["Fr_N"]: k for k in out["judge"] if k.get("judged") and k["s_um"] == 0.0}
    st = {c["Fr_N"]: c["stribeck"] for c in out["cases"] if c["s_um"] == 0.0 and "stribeck" in c}
    rows = [{"family": fam.name, "level": level.name, "id": "R7", "verdict": "RECORD",
             "what": "n_eff at the most loaded roller, s = 0: continuous n_eff(u) (r03) [40-lamina finite difference]",
             "detail": "; ".join(f"F_r {Fr / 1e3:g} kN: u {k['u_max']:.4f}, {k['n_eff']:.3f} [{k['n_eff_lamina']:.3f}]"
                                 for Fr, k in sorted(zero.items()))},
            {"family": fam.name, "level": level.name, "id": "R8", "verdict": "RECORD",
             "what": "Z Q_max / F_r at s = 0 against Stribeck (Harris Eq. 7.25) and the continuous ring (D5)",
             "detail": "; ".join(f"F_r {Fr / 1e3:g} kN: {v:.4f} (continuous {zero[Fr]['St_cont']:.4f})"
                                 for Fr, v in sorted(st.items()))
                       + f" vs {stribeck_constant(n=1.1):.4f} (n = 1.1), {stribeck_constant(n=10 / 9):.4f} (10/9)"},
            {"family": fam.name, "level": level.name, "id": "R10", "verdict": "RECORD",
             "what": "St(s = 0) against k = F_r / C0: AxisForge (phase 0), r03 at phase pi/Z, continuous ring",
             "detail": f"k {st_k[0]['k']:g}-{st_k[-1]['k']:g}: continuous {st_k[0]['St_cont']:.3f}-"
                       f"{st_k[-1]['St_cont']:.3f}; phase 0 {st_k[0]['St_AF']:.3f}-{st_k[-1]['St_AF']:.3f}; phase pi/Z "
                       f"{st_k[0]['St_phase_half']:.3f}-{st_k[-1]['St_phase_half']:.3f}; max phase spread "
                       f"{max(abs(r['St_AF'] / r['St_phase_half'] - 1) for r in st_k):.2%}"}]
    return {"s001_roller_law": table, "s001_N0_St_zero_k": st_k}, rows


LEVELS = {
    "N0": Level("N0", "Does the clearance sweep of one roller bearing follow Harris Eq. 7.22 with the roller's own "
                      "load-deflection law, and is that law the continuous law Phi(u) of D5?",
                cases_n0, C_source=C_SOURCE, C0_source=C0_SOURCE, extra=n0_extra),
}
