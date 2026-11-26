"""Deep groove ball bearings: the levels of s001 (N0 one bearing, N1 the family) and their cases.

Ratings: both levels declare C and C0 from ``study`` (``ratings``; the decision note of 2026-11-26 leaves the
default open). N1 computes C0 once per geometry from the level's declared source, sets the load by
``F_r = k C0`` and passes the same C0 in the case (``C0_declared_N``), so the load and the record read one value;
it records ``Lambda = F_r / (Z E* D_w^2)`` (the exact collapse group) and solves with ``tol = 1e-8`` (the C2 case of
the run of f63d1f1 missed 1e-6 F_r by 0.3 % with AxisForge's default 1e-6, R-1021).
"""
from __future__ import annotations

from .._base import Level
from ..common import E_STAR, S_UM
from ..ratings import rating
from .inputs import (DW_OVER_SECTION, ENVELOPES, K_CLASSES, N0_FR_N, N0_GEOMETRY, PHI_MAX_DEG, bearing,
                     clearance_groups, conrad_Z)

C_SOURCE, C0_SOURCE = "study", "study"
N1_TOL = 1e-8


def _tags(level, envelope, Dw, Z, s_um, Fr, **extra):
    d, D, _ = ENVELOPES[envelope]
    Dpw = 0.5 * (d + D)
    return {"family": "deep_groove", "level": level, "envelope": envelope, "Dw_mm": Dw, "Dpw_mm": Dpw, "Z": Z,
            "gamma": Dw / Dpw, "s_um": s_um, "s_over_Dw": 1e-3 * s_um / Dw, "Fr_N": Fr,
            "Lambda": Fr / (Z * E_STAR * Dw**2), **extra}


def cases_n0(level: Level) -> list[dict]:
    """N0: the 6210-like of v003 (``N0_GEOMETRY``), s 0..120 um (``S_UM``), F_r of ``N0_FR_N``."""
    g = N0_GEOMETRY
    return [{"bearing": bearing(1e-3 * s, envelope=g["envelope"], Dw=g["Dw"], Z=g["Z"], label="6210-like"),
             "Fr_N": Fr, "tags": _tags(level.name, g["envelope"], g["Dw"], g["Z"], float(s), Fr)}
            for Fr in N0_FR_N for s in S_UM]


def cases_n1(level: Level, envelopes=None, dw_over_section=DW_OVER_SECTION) -> list[dict]:
    """N1: envelopes x Dw fraction x phi_max (-> Z) x clearance group limits x k (-> F_r = k C0), DISTINCT cases.

    A case is the physical key ``(envelope, D_w, Z, s, k)``: ``phi_max`` gives the same ``Z`` for some
    geometries and clearance limits repeat between groups (review F4.1), so the key is kept once and its origins
    are joined in the tags ``phi_max_deg`` (e.g. ``"165;180"``) and ``clearance`` (e.g. ``"CN max;C3 min"``).
    ``envelopes`` / ``dw_over_section`` restrict the domain (tests: a reduced N1).
    """
    keys: dict[tuple, dict] = {}
    for env in envelopes or ENVELOPES:
        d, D, _ = ENVELOPES[env]
        Dpw, section = 0.5 * (d + D), 0.5 * (D - d)
        for r in dw_over_section:
            Dw = round(r * section, 3)
            for phi in PHI_MAX_DEG:
                Z = conrad_Z(Dw, Dpw, phi)
                label = f"{env}_Dw{Dw:g}_Z{Z}"
                C0 = rating("C0", level.C0_source, "ball", bearing(0.0, envelope=env, Dw=Dw, Z=Z), {}, label)
                for group, limits in clearance_groups(d).items():
                    for bound, s in zip(("min", "max"), limits):
                        for k in K_CLASSES:
                            key = (env, Dw, Z, float(s), k)
                            if key in keys:
                                tags = keys[key]["tags"]
                                for name, new in (("phi_max_deg", f"{phi:g}"), ("clearance", f"{group} {bound}")):
                                    if new not in tags[name].split(";"):
                                        tags[name] += f";{new}"
                                continue
                            Fr = k * C0
                            keys[key] = {"bearing": bearing(1e-3 * s, envelope=env, Dw=Dw, Z=Z, label=label),
                                         "Fr_N": Fr, "C0_declared_N": C0,
                                         "tags": _tags(level.name, env, Dw, Z, float(s), Fr, dw_over_section=r,
                                                       phi_max_deg=f"{phi:g}", clearance=f"{group} {bound}", k=k)}
    return list(keys.values())


LEVELS = {
    "N0": Level("N0", "Does the clearance sweep of one bearing follow Harris Eq. 7.22?", cases_n0,
                C_source=C_SOURCE, C0_source=C0_SOURCE),
    "N1": Level("N1", "Do the geometries of the family collapse on eps(s_hat), and where do the ratings and the "
                      "continuous integral stop applying?",
                cases_n1, C_source=C_SOURCE, C0_source=C0_SOURCE, tol=N1_TOL),
}
