"""Cylindrical roller bearings: the levels of s001 (N0 one bearing, N1 the family, N2 the limits) and their cases.

Ratings: C and C0 from ``study`` (``evaluation.Ratings``), as the deep groove family. N0 is judged with the roller's own law
(``master.roller_law``) and with the continuous law of derivation D5 (r03 ``phi_roller``, ``ring_roller``);
:func:`n0_extra` tabulates the law and ``St(s = 0)`` against ``k`` beside the cases (``Level.extra``).
"""
from __future__ import annotations

import math

import numpy as np
from axisforge.core.machine_elements.bearings import (Bearing, BearingCatalog, ContactAnalysis,
                                                CylindricalRollerFamily)
from scipy.optimize import brentq

from studies.r00_analytical_references.r03_load_zone import (n_eff_roller, phi_roller, ring_roller,
                                                              solve_ring_displacement, stribeck_constant)

from .._base import Level
from ..evaluation import TOL_C8, Ratings
from ..master import n_eff, roller_groups, roller_law
from ..results import solve_bearing
from . import n2
from .inputs import INPUTS

ENVELOPES, CATALOGUE_C_C0_KN = dict(INPUTS.envelopes), dict(INPUTS.catalogue_C_C0_kN)
CLEARANCE = [(lo, hi, dict(g)) for lo, hi, g in INPUTS.clearance]
_G0 = dict(INPUTS.n0_geometry)
NU210 = {"Z": _G0["Z"], "Dwe": _G0["Dw"], "Lwe": _G0["Lwe"], "Dpw": _G0["Dpw"], "n_s": _G0["n_s"]}
N0_FR_N, N0_ST_K, S_UM, K_CLASSES = INPUTS.n0_Fr_N, INPUTS.n0_st_k, INPUTS.s_um, INPUTS.k_classes
DWE_OVER_SECTION, GAP_OVER_DWE, LWE_OVER_B, N_S = (INPUTS.dwe_over_section, INPUTS.gap_over_dwe, INPUTS.lwe_over_B,
                                                   INPUTS.n_s)
C8_Z, C8_STATES = INPUTS.c8_Z, INPUTS.c8_states
N2_DWE_OVER_SECTION, N2_GAP_OVER_DWE, N2_P_OVER_C = (INPUTS.n2_dwe_over_section, INPUTS.n2_gap_over_dwe,
                                                     INPUTS.n2_P_over_C)
STEEL = dict(contact=ContactAnalysis.ISO16281, e1=INPUTS.E_MPa, e2=INPUTS.E_MPa, nu1=INPUTS.nu, nu2=INPUTS.nu)
RATINGS = Ratings("roller", INPUTS.C_source, INPUTS.C0_source)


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
    C0, Z, law = RATINGS.c0_study(b), int(b.Z), roller_law(b)
    psi = np.asarray(b.phi_j) + math.pi / Z
    out = []
    for k in N0_ST_K:
        Fr = k * C0
        res = solve_bearing("roller", b, Fr, tol=INPUTS.st_zero_k_tol)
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
             for d in INPUTS.n0_law_delta_um]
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


def n1_geometries(envelopes=None, dwe_over_section=DWE_OVER_SECTION) -> list[dict]:
    """The N1 roller geometries, DISTINCT on ``(envelope, D_we, Z)``: ``D_we = r (D - d)/2`` (``r`` of
    ``DWE_OVER_SECTION``), ``L_we = LWE_OVER_B B``, ``D_pw = (d + D)/2``, ``Z = roller_Z`` for each gap of
    ``GAP_OVER_DWE`` (a gap that gives the same ``Z`` is joined in ``gap_over_dwe``). Every geometry has
    ``L_we <= 2.5 D_we`` (checked by ``bearing``)."""
    out: dict[tuple, dict] = {}
    for env in envelopes or ENVELOPES:
        d, D, B = ENVELOPES[env]
        Dpw, section = 0.5 * (d + D), 0.5 * (D - d)
        for r in dwe_over_section:
            Dwe = round(r * section, 3)
            for gap in GAP_OVER_DWE:
                Z = roller_Z(Dwe, Dpw, gap)
                key = (env, Dwe, Z)
                if key in out:
                    out[key]["gap_over_dwe"] += f";{gap:g}"
                    continue
                out[key] = {"envelope": env, "d": d, "Dwe": Dwe, "Lwe": round(LWE_OVER_B * B, 3), "Dpw": Dpw,
                            "Z": Z, "n_s": N_S, "dwe_over_section": r, "gap_over_dwe": f"{gap:g}"}
    return list(out.values())


def _bearing(g: dict, s_mm: float):
    return bearing(s_mm, envelope=g["envelope"], label=f"{g['envelope']}_Dwe{g['Dwe']:g}_Z{g['Z']}",
                   Dwe=g["Dwe"], Lwe=g["Lwe"], Dpw=g["Dpw"], Z=g["Z"], n_s=g["n_s"])


def cases_n1(level: Level, envelopes=None, dwe_over_section=DWE_OVER_SECTION) -> list[dict]:
    """N1: the geometries of :func:`n1_geometries` x clearance group limits (and ``s = 0``) x ``k`` (``F_r = k C0``,
    C0 of the declared source, once per geometry), DISTINCT on ``(envelope, D_we, Z, s, k)`` (origins joined in the
    tag ``clearance``). ``envelopes`` / ``dwe_over_section`` restrict the domain (tests)."""
    keys: dict[tuple, dict] = {}
    for g in n1_geometries(envelopes, dwe_over_section):
        b0 = _bearing(g, 0.0)
        C0 = RATINGS.declared("C0", b0, b0.label)
        cat_c, cat_c0 = CATALOGUE_C_C0_KN[g["envelope"]]
        limits = [("zero", 0)] + [(f"{grp} {bound}", s) for grp, lim in clearance_groups(g["d"]).items()
                                  for bound, s in zip(("min", "max"), lim)]
        for clearance, s in limits:
            for k in K_CLASSES:
                key = (g["envelope"], g["Dwe"], g["Z"], float(s), k)
                if key in keys:
                    keys[key]["tags"]["clearance"] += f";{clearance}"
                    continue
                Fr = k * C0
                keys[key] = {"bearing": _bearing(g, 1e-3 * s), "Fr_N": Fr, "C0_declared_N": C0,
                             "tags": {"family": "cylindrical_roller", "level": level.name, "envelope": g["envelope"],
                                      "Dw_mm": g["Dwe"], "Lwe_mm": g["Lwe"], "Dpw_mm": g["Dpw"], "Z": g["Z"],
                                      "gamma": g["Dwe"] / g["Dpw"], "s_um": float(s), "Fr_N": Fr,
                                      "dwe_over_section": g["dwe_over_section"], "gap_over_dwe": g["gap_over_dwe"],
                                      "clearance": clearance, "k": k, "C_catalogue_kN": cat_c,
                                      "C0_catalogue_kN": cat_c0}}
    return list(keys.values())


def similarity(level: Level) -> list[dict]:
    """C8: the states ``(s_hat_p, F_hat)`` of ``C8_STATES`` built on one geometry per envelope (``D_we`` the middle
    fraction, ``Z = C8_Z``, ``n_s = N_S``): ``s = 2 s_hat_p delta_p``, ``F_r = F_hat Z c_L delta_p^(10/9)``.
    D5: the lamina model depends on the geometry only through ``(s_hat_p, F_hat, Z, n_s)``, so ``eps`` and ``St``
    must not depend on the envelope. Solved with ``tol = 1e-12``."""
    out = []
    for env, (d, D, B) in ENVELOPES.items():
        g = {"envelope": env, "Dwe": round(DWE_OVER_SECTION[1] * 0.5 * (D - d), 3), "Lwe": round(LWE_OVER_B * B, 3),
             "Dpw": 0.5 * (d + D), "Z": C8_Z, "n_s": N_S}
        for s_hat_p, F_hat in C8_STATES:
            dp = 0.0007 * g["Dwe"]
            b = _bearing(g, 2.0 * s_hat_p * dp)
            Fr = F_hat * C8_Z * float(b.cL) * dp ** (10.0 / 9.0)
            res = solve_bearing("roller", b, Fr, tol=INPUTS.c8_tol)
            Q = float(np.max(res.row.Q_j))
            dr = float(res.delta_r)
            out.append({"envelope": env, "Dwe_mm": g["Dwe"], "Lwe_mm": g["Lwe"], "s_hat_p": s_hat_p, "F_hat": F_hat,
                        **{k: v for k, v in roller_groups(b, Fr).items() if k != "delta_p_mm"},
                        "u_r": dr / dp, "epsilon": 0.5 * (1.0 - float(b.s) / (2.0 * dr)), "St": C8_Z * Q / Fr,
                        "residual_rel": float(res.residual) / Fr})
    return out


def n1_extra(fam, level, out: dict, results) -> tuple[dict, list[dict]]:
    """N1 tables beside the cases: geometries with their ratings against the catalogue, C8 (similarity), the
    continuous surface at the load classes and the A1 / A4 boundaries for the figures.

    ``s001_N1_geometries``: per geometry the study C, C0 and the SKF catalogue C, C0 (ASSUMED geometry: comparison
    only), ``L_we / D_we``, ``delta_p``. ``s001_N1_C8``: :func:`similarity`. ``s001_N1_surface``: the continuous
    ring (r03 ``ring_roller``) on ``s_hat_p`` 0.05-50 at the median ``F_hat`` of each ``k`` class.
    ``s001_N1_boundaries``: per ``F_hat`` the ``s_hat_p`` where ``St = 5`` (A1) on the continuous surface, and per
    ``s_hat_p`` the ``F_hat`` where ``St F_hat = 5 F_hat(k = 1)`` (A4, geometry factor of the median geometry).
    Rows: C8 (PASS within ``TOL_C8``), R11 (catalogue ratio), R12 (A1 boundary).
    """
    cases = [c for c in out["cases"] if "error" not in c]
    geo = {}
    for c in cases:
        key = (c["envelope"], c["Dw_mm"], c["Z"])
        if key not in geo:
            geo[key] = {"envelope": c["envelope"], "Dwe_mm": c["Dw_mm"], "Lwe_mm": c["Lwe_mm"], "Z": c["Z"],
                        "gamma": c["gamma"], "Lwe_over_Dwe": c["Lwe_mm"] / c["Dw_mm"], "delta_p_um": 1e3 * c["delta_p_mm"],
                        "gap_over_dwe": c["gap_over_dwe"], "C_kN": c["C_N"] / 1e3, "C0_kN": c["C0_N"] / 1e3,
                        "C_catalogue_kN": c["C_catalogue_kN"], "C0_catalogue_kN": c["C0_catalogue_kN"],
                        "C_over_catalogue": c["C_N"] / 1e3 / c["C_catalogue_kN"],
                        "C0_over_catalogue": c["C0_N"] / 1e3 / c["C0_catalogue_kN"],
                        "F_hat_per_k": c["F_hat"] / c["k"]}
    sim = similarity(level)
    spread = 0.0
    for s_hat_p, F_hat in C8_STATES:
        rows = [r for r in sim if r["s_hat_p"] == s_hat_p and r["F_hat"] == F_hat]
        for q in ("epsilon", "St"):
            vals = [r[q] for r in rows]
            spread = max(spread, (max(vals) - min(vals)) / abs(np.mean(vals)))
    surface = []
    for k in K_CLASSES:
        F_hat = float(np.median([c["F_hat"] for c in cases if c["k"] == k]))
        for s_hat_p in INPUTS.n1_surface_s_hat_p:
            r = ring_roller(float(s_hat_p), F_hat)
            surface.append({"k": k, "F_hat": F_hat, "s_hat_p": float(s_hat_p), "epsilon": r["epsilon"], "St": r["St"],
                            "u_max": r["u_max"]})
    f1 = float(np.median([g["F_hat_per_k"] for g in geo.values()]))     # F_hat at k = 1, median geometry
    bounds = []
    for F_hat in INPUTS.n1_boundary_F_hat:
        F_hat = float(F_hat)
        a1 = brentq(lambda x: ring_roller(x, F_hat)["St"] - 5.0, 0.0, 200.0, xtol=1e-6)
        bounds.append({"F_hat": F_hat, "k": F_hat / f1, "s_hat_p_A1": a1})
    for b in bounds:                                                     # A4: F_hat St(s_hat_p, F_hat) = 5 f1
        s = b["s_hat_p_A1"]
        b["F_hat_A4"] = brentq(lambda F: F * ring_roller(s, F)["St"] - 5.0 * f1, 0.2 * f1, 2.0 * f1, xtol=1e-8)
        b["k_A4"] = b["F_hat_A4"] / f1
    cat = [g["C_over_catalogue"] for g in geo.values()], [g["C0_over_catalogue"] for g in geo.values()]
    # A4 in u: Q_max = Q_lim = C0 / (0.2 Z) is Phi(u_max) = 5 F_hat(k = 1), per geometry
    u_a4 = [brentq(lambda u: phi_roller(u) - 5.0 * g["F_hat_per_k"], 1.0, 100.0, xtol=1e-10) for g in geo.values()]
    rows = [{"family": fam.name, "level": level.name, "id": "C8", "verdict": "PASS" if spread <= TOL_C8 else "FAIL",
             "what": "similarity: equal (s_hat_p, F_hat, Z, n_s) on every envelope give equal eps and St (D5)",
             "detail": f"max relative spread {spread:.1e} over {len(ENVELOPES)} envelopes x {len(C8_STATES)} states"},
            {"family": fam.name, "level": level.name, "id": "R11", "verdict": "RECORD",
             "what": "ratings of the ASSUMED geometry against the SKF catalogue (Explorer), comparison only",
             "detail": f"C/C_cat {min(cat[0]):.2f}-{max(cat[0]):.2f}; C0/C0_cat {min(cat[1]):.2f}-{max(cat[1]):.2f} "
                       f"over {len(geo)} geometries"},
            {"family": fam.name, "level": level.name, "id": "R12", "verdict": "RECORD",
             "what": "A1 boundary St = 5 on the continuous surface: s_hat_p at F_hat; A4 in u_max",
             "detail": "; ".join(f"F_hat {b['F_hat']:.3g}: {b['s_hat_p_A1']:.2f}" for b in bounds[::3])
                       + f"; A4 at u_max {min(u_a4):.1f}-{max(u_a4):.1f} (Phi(u) = 5 F_hat(k = 1))"}]
    return {"s001_N1_geometries": list(geo.values()), "s001_N1_C8": sim, "s001_N1_surface": surface,
            "s001_N1_boundaries": bounds}, rows


def cases_n2(level: Level) -> list[dict]:
    """N2c: one ASSUMED geometry per envelope (``N2_DWE_OVER_SECTION``, ``N2_GAP_OVER_DWE``), every clearance group
    at both limits, ``F_r = (P/C) C`` with C of the declared source (once per geometry, ``C_declared_N``)."""
    out = []
    for g in n1_geometries(dwe_over_section=(N2_DWE_OVER_SECTION,)):
        if str(N2_GAP_OVER_DWE) not in g["gap_over_dwe"].split(";"):
            continue
        b0 = _bearing(g, 0.0)
        C = RATINGS.declared("C", b0, b0.label)
        cat_c, cat_c0 = CATALOGUE_C_C0_KN[g["envelope"]]
        for group, lim in clearance_groups(g["d"]).items():
            for bound, s in zip(("min", "max"), lim):
                for p in N2_P_OVER_C:
                    out.append({"bearing": _bearing(g, 1e-3 * s), "Fr_N": p * C, "C_declared_N": C,
                                "tags": {"family": "cylindrical_roller", "level": level.name,
                                         "envelope": g["envelope"], "Dw_mm": g["Dwe"], "Lwe_mm": g["Lwe"],
                                         "Dpw_mm": g["Dpw"], "Z": g["Z"], "gamma": g["Dwe"] / g["Dpw"],
                                         "s_um": float(s), "Fr_N": p * C, "clearance_group": group,
                                         "clearance_bound": bound, "P_over_C": p, "C_catalogue_kN": cat_c,
                                         "C0_catalogue_kN": cat_c0}})
    return out


LEVELS = {
    "N0": Level("N0", "Does the clearance sweep of one roller bearing follow Harris Eq. 7.22 with the roller's own "
                      "load-deflection law, and is that law the continuous law Phi(u) of D5?",
                cases_n0, extra=n0_extra),
    "N1": Level("N1", "Do the roller geometries of the family lie on the master surface eps(s_hat_p; F_hat) of D5, "
                      "and where do the ratings stop applying?",
                cases_n1, extra=n1_extra),
    "N2": Level("N2", "Where do the continuous ring of D5 (phase of the roller set, N_zone) and the rating "
                      "approximation Eq. 7.24 stop holding for rollers?",
                cases_n2, extra=n2.analyses),
}
