"""Deep groove ball bearings: the levels of s001 (N0 one bearing, N1 the family, N2 the limits) and their cases.

N2 has AxisForge cases (N2c, the St / 5 table) and the r03 analyses of ``n2`` (N2a phase, N2b band) as its
``Level.extra``. N3 (conformity) has no AxisForge case: the family fixes ``f = 0.52``; its ``extra`` is the
analytical table :func:`conformity_table`.

Ratings: both levels declare C and C0 from ``study`` (``evaluation.Ratings``; the decision note of 2026-11-26 leaves the
default open). N1 computes C0 once per geometry from the level's declared source, sets the load by
``F_r = k C0`` and passes the same C0 in the case (``C0_declared_N``), so the load and the record read one value;
it records ``Lambda = F_r / (Z E* D_w^2)`` (the exact collapse group) and solves with ``tol = 1e-8`` (the C2 case of
the run of f63d1f1 missed 1e-6 F_r by 0.3 % with AxisForge's default 1e-6, R-1021).
"""
from __future__ import annotations

import math

from axisforge.core.machine_elements.bearings import Bearing, BearingCatalog, ContactAnalysis, DeepGrooveBallFamily
from axisforge.core.machine_elements.bearings.contact_models.iso16281 import PointContactStiffness

from .._base import Level
from ..evaluation import TOL_C6, Ratings
from ..master import cp_hertz
from . import n2
from .inputs import INPUTS

ENVELOPES, CATALOGUE_C_C0_KN = dict(INPUTS.envelopes), dict(INPUTS.catalogue_C_C0_kN)
CLEARANCE = [(lo, hi, dict(g)) for lo, hi, g in INPUTS.clearance]
STEEL = dict(contact=ContactAnalysis.ISO16281, e1=INPUTS.E_MPa, e2=INPUTS.E_MPa, nu1=INPUTS.nu, nu2=INPUTS.nu)
RATINGS = Ratings("ball", INPUTS.C_source, INPUTS.C0_source)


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

N0_GEOMETRY, N0_FR_N, S_UM, K_CLASSES = dict(INPUTS.n0_geometry), INPUTS.n0_Fr_N, INPUTS.s_um, INPUTS.k_classes
DW_OVER_SECTION, PHI_MAX_DEG = INPUTS.dw_over_section, INPUTS.phi_max_deg
N2_DW_OVER_SECTION, N2_PHI_MAX_DEG, N2_P_OVER_C = INPUTS.n2_dw_over_section, INPUTS.n2_phi_max_deg, INPUTS.n2_P_over_C
N3_F, N3_GAMMA = INPUTS.n3_f, INPUTS.n3_gamma
E_MPA, NU, E_STAR = INPUTS.E_MPa, INPUTS.nu, INPUTS.E_STAR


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
                C0 = RATINGS.declared("C0", bearing(0.0, envelope=env, Dw=Dw, Z=Z), label)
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


def cases_n2(level: Level) -> list[dict]:
    """N2c: one ASSUMED geometry per envelope (``N2_DW_OVER_SECTION``, ``N2_PHI_MAX_DEG``), every clearance group at
    both limits, ``F_r = (P/C) C`` with C of the declared source (computed once per geometry, ``C_declared_N``)."""
    out = []
    for env, (d, D, _) in ENVELOPES.items():
        Dpw, section = 0.5 * (d + D), 0.5 * (D - d)
        Dw = round(N2_DW_OVER_SECTION * section, 3)
        Z = conrad_Z(Dw, Dpw, N2_PHI_MAX_DEG)
        label = f"{env}_Dw{Dw:g}_Z{Z}"
        C = RATINGS.declared("C", bearing(0.0, envelope=env, Dw=Dw, Z=Z), label)
        cat_c, cat_c0 = CATALOGUE_C_C0_KN[env]
        for group, limits in clearance_groups(d).items():
            for bound, s in zip(("min", "max"), limits):
                for p in N2_P_OVER_C:
                    out.append({"bearing": bearing(1e-3 * s, envelope=env, Dw=Dw, Z=Z, label=label),
                                "Fr_N": p * C, "C_declared_N": C,
                                "tags": _tags(level.name, env, Dw, Z, float(s), p * C, clearance_group=group,
                                              clearance_bound=bound, P_over_C=p, C_catalogue_kN=cat_c,
                                              C0_catalogue_kN=cat_c0)})
    return out


def conformity_table(fam, level, out: dict, results) -> tuple[dict, list[dict]]:
    """N3, analytical: ``cp_tilde = cp / (E* D_w^0.5)`` against the groove conformities ``f_i``, ``f_e``
    (``N3_F``) at ``N3_GAMMA``; exact Hertz (r02, ``master.cp_hertz``) and AxisForge ``PointContactStiffness``
    (ISO/TS 16281 Eq. (11), which takes any ``r_i``, ``r_e``; the family does not). ``D_w = 1`` mm, study steel.

    With ``F_a = 0`` the conformity enters Eq. 7.22 only through ``cp`` (derivation D2): it moves a case along the
    master curve ``eps(s_hat)`` (through ``delta*``), it does not change the curve. Criterion C6f: AxisForge
    Eq. (11) = exact Hertz within ``TOL_C6`` over every ``(gamma, f_i, f_e)``.
    """
    table = []
    for g in N3_GAMMA:
        ref = cp_hertz(1.0, g, 0.52, 0.52, E_MPA, NU)
        for fi in N3_F:
            for fe in N3_F:
                cp_r02 = cp_hertz(1.0, g, fi, fe, E_MPA, NU)
                cp_af = PointContactStiffness(1.0, 1.0 / g, g, fi, fe, 0.0, E_MPA, E_MPA, NU, NU).cp
                table.append({"gamma": g, "f_i": fi, "f_e": fe, "cp_tilde_r02": cp_r02 / E_STAR,
                              "cp_tilde_axisforge": cp_af / E_STAR, "af_over_r02_minus_1": cp_af / cp_r02 - 1.0,
                              "r02_over_f052_minus_1": cp_r02 / ref - 1.0})
    c6 = max(abs(r["af_over_r02_minus_1"]) for r in table)
    span = [r["r02_over_f052_minus_1"] for r in table]
    rows = [{"family": fam.name, "level": level.name, "id": "C6f", "verdict": "PASS" if c6 <= TOL_C6 else "FAIL",
             "what": "AxisForge cp (Eq. (11)) = exact Hertz (r02) over f_i, f_e 0.51-0.54 and gamma",
             "detail": f"max |cp/cp_r02 - 1| = {c6:.2e} over {len(table)} (gamma, f_i, f_e)"},
            {"family": fam.name, "level": level.name, "id": "R9", "verdict": "RECORD",
             "what": "cp_tilde(f_i, f_e) / cp_tilde(0.52, 0.52) - 1 (r02), f 0.51-0.54",
             "detail": f"from {min(span):+.1%} to {max(span):+.1%}; master curve unchanged (D2), N3 not run "
                       "(the AxisForge family fixes f = 0.52)"}]
    return {"s001_N3_conformity": table}, rows


LEVELS = {
    "N0": Level("N0", "Does the clearance sweep of one bearing follow Harris Eq. 7.22?", cases_n0),
    "N1": Level("N1", "Do the geometries of the family collapse on eps(s_hat), and where do the ratings and the "
                      "continuous integral stop applying?",
                cases_n1),
    "N2": Level("N2", "Where do the continuous integral (phase of the ball set) and the rating approximation "
                      "Eq. 7.24 stop holding?",
                cases_n2, extra=n2.analyses),
    "N3": Level("N3", "Does the groove conformity change the master curve? (analytical: the AxisForge family "
                      "fixes f = 0.52)",
                lambda level: [], extra=conformity_table),
}
