"""Comparator of v003: one bearing solved by AxisForge ISO/TS 16281 against r03 (and r02 for c_p) (README 6).

:func:`check` takes one AxisForge bearing and its solved ``load_distribution`` result (from this case, its
literature or a study) and returns one comparison record per quantity. The judge is r03 fed the
bearing's own constants (:func:`r03_inputs`, the one place where AxisForge units become SI):

* Deep groove ball bearing under a radial load (``Fa = 0``): **judged**. With ``Fa = 0`` the curvature-centre
  model of AxisForge (ISO/TS 16281 Eqs (12)-(15)) drives ``delta_a`` to ``-A sin(alpha_0)`` and every
  ``alpha_j`` to 0, which is Harris Eq. 7.10, r03 at ``alpha = 0`` with the diametral clearance ``s`` as
  ``P_d`` (bearing-expert review of r03). ``delta_a`` is not compared: AxisForge measures it from the
  touching state at ``alpha_0``, r03 has none.
* Angular contact ball bearing (contact angle follows the load in AxisForge, fixed in r03; gap of order
  ``delta/A``) and cylindrical roller bearing (ISO/TS 16281 reference profile in laminae, absent in r03):
  the same records, **RECORD** only (OPEN R5-12).

The element-by-element comparison uses the LOCAL azimuth ``phi_j`` of AxisForge (0 on the radial-load line,
``families/family.py``), which is r03's ``psi`` (0 on ``delta_r``): no convention enters it. Only the global
azimuth of the sign check is convention-dependent (R-003, ``study.sign_check``).

Two literature comparators (README section 6, L8 and L11; the harvest's numbers, L9 and L10 are priority 2):

* :func:`check_thrust` (L8, **RECORD**): an angular contact ball bearing under a pure thrust load, AxisForge's
  contact angle ``alpha`` and axial approach ``delta_a`` against r002 ``thrust_contact_angle`` (Harris Eqs 7.30,
  7.36) fed the same ``K_n``, ``B``, ``D``, ``alpha_0``.
* :func:`check_hamrock_crb` (L11): Hamrock (1983) sec. 14.1 cylindrical roller bearing; the contact radii and the
  effective modulus of the library roller contacts (L11a, L11b, half a unit of the printed digit) and
  AxisForge's ``Q_max`` (L11c, RECORD).

One ratings comparator (README section 6, V1-V2; plan item 6, decision D7):

* :func:`check_ratings`: AxisForge's basic dynamic radial load rating (``Bearing.C``, with the family's ``b_m``)
  and the element capacities ``Q_ci``, ``Q_ce`` (``family.per_element_dynamic_capacity``, from the rating without
  ``b_m``: AxisForge decision A) against r005 (ISO/TR 1281-1 Formulae (13)-(15), Harris Eq. 11.172 and Table 11.11,
  ISO/TS 16281 Eqs (19)-(20) with Cor. 1). Both work in mm and N: no conversion.

Units: AxisForge mm, N, MPa, N/mm^n; r03 and r02 SI. Records carry the unit of each quantity.
"""
from __future__ import annotations

import math

import numpy as np

from axisforge.core.machine_elements.bearings.families.capacity import LineContactCapacityRadial
from axisforge.outputs.solvers.bearings.load_distribution.load_distribution_results import element_records

from studies.methods.l100_dry_contact import bearing_contacts
from studies.methods.l100_dry_contact import hertz as contact_hertz
from studies.references.r_analytical.r100_dry_contact.r101_hertz_contact import hertz
from studies.references.r_analytical.r000_axisforge.r002_load_zone import (N_LINE, ball_deflection,
                                                             ring_load_distribution, solve_ring_displacement,
                                                             stribeck_constant, thrust_contact_angle)
from studies.references.r_analytical.r000_axisforge.r005_bearing_ratings import (B_M, basic_dynamic_radial_rating,
                                                                   element_capacities)

from . import literature
from .construction import hamrock_crb

__all__ = ["check", "elements", "r03_inputs", "hertz_series_cp", "r02_bodies", "check_thrust", "check_hamrock_crb",
           "check_ratings", "TOL_LOAD_ZONE", "TOL_CP", "HALF_UNIT_HAMROCK_CRB", "TOL_RATINGS", "MM", "MPA",
           "N_ROLLER"]

MM = 1e-3                    # [m/mm]: the one conversion of lengths of this case
MPA = 1e6                    # [Pa/MPa]
N_ROLLER = 10.0 / 9.0        # AxisForge's line-contact exponent (ISO/TS 16281), not r03's N_LINE = 1.1
# C1-C6: AxisForge solves its equilibrium with SciPy root (hybr) at SOLVER_TOLERANCE = 1e-6, a relative step
# tolerance on (delta_r, delta_a) (iso_16281/numerics.py); Q ~ delta^1.5 carries 1.5x that into the loads. 1e-5
# is an order above it: anything larger is a model difference, not the root
TOL_LOAD_ZONE = 1e-5
# C7: ISO/TS 16281 Eq. (11) replaces the elliptic integrals of Hertz by a fitted expression of the curvature
# sum and difference; 0.5 % is the accuracy the bearing-expert review proposed for that fit (fixed before the run)
TOL_CP = 5e-3
# L11a, L11b: half a unit of the last printed digit of Hamrock 1983 sec. 14.1 (R_x 0.0064 / 0.0096 m: 1e-4 m;
# E' 2.28e11 Pa: 1e9 Pa), fixed before the run (plan item 7)
HALF_UNIT_HAMROCK_CRB = {"R_xi": 0.5e-4, "R_xo": 0.5e-4, "E_prime": 0.5e9}
# V1, V2: the same closed formulas evaluated twice in double precision (AxisForge and r005, same inputs); 1e-12
# leaves room for a different order of the products only (plan item 6, fixed before the run)
TOL_RATINGS = 1e-12
# AxisForge family name -> the row of Harris Table 11.11 (r005 B_M) whose b_m the family carries
_TABLE_11_11_ROW = {"deep_groove_ball": "radial ball", "angular_contact": "angular-contact ball",
                    "cylindrical_roller": "radial cylindrical roller"}


def r03_inputs(bearing) -> dict:
    """r03 inputs of one AxisForge bearing, converted to SI here and only here.

    Returns
    -------
    dict
        ``kind`` ("deep_groove", "angular_contact", "roller"); ``n`` [-] (1.5 balls, 10/9 rollers, as
        AxisForge); ``K_n`` [N/m^n] (AxisForge ``cp`` [N/mm^1.5] times ``1e3^1.5``, or ``cL`` [N/mm^(10/9)]
        times ``1e3^(10/9)``: the whole element, both contacts); ``alpha_rad`` (0 for deep groove and roller,
        ``alpha_0`` for angular contact); ``clearance_m`` (diametral ``s`` [mm] times 1e-3; 0 for angular
        contact, whose ``s`` is derived from ``alpha_0`` and is not a clearance).
    """
    family = bearing.family.name
    if family == "deep_groove_ball":
        return {"kind": "deep_groove", "n": 1.5, "K_n": bearing.cp * (1.0 / MM) ** 1.5, "alpha_rad": 0.0,
                "clearance_m": bearing.s * MM}
    if family == "angular_contact":
        return {"kind": "angular_contact", "n": 1.5, "K_n": bearing.cp * (1.0 / MM) ** 1.5,
                "alpha_rad": float(bearing.alpha_0), "clearance_m": 0.0}
    if family == "cylindrical_roller":
        return {"kind": "roller", "n": N_ROLLER, "K_n": bearing.cL * (1.0 / MM) ** N_ROLLER, "alpha_rad": 0.0,
                "clearance_m": bearing.s * MM}
    raise ValueError(f"v003 has no r03 mapping for the family {family!r}")


def r02_bodies(bearing, race: str) -> dict:
    """r02 inputs of one ball-groove contact from AxisForge's own attributes (r02 README section 4), SI.

    Returns ``r1_m`` (ball radius), ``r2_m`` (the groove's own principal radii ``(r_x, r_y)``: inner
    ``(r_bx_inner, -ri)``, outer ``(-r_bx_outer, -re)``; AxisForge stores the outer rolling radius as a positive
    magnitude, its concave sign is put here; radii at ``alpha_0``), ``E_Pa``, ``nu`` (ball, ring) and ``r_g_m``
    (groove radius). The one place where a ball contact of AxisForge becomes SI for r02 (v003 C7, v105).
    """
    if race == "inner":
        r2, r_g = (bearing.r_inner[0] * MM, bearing.r_inner[1] * MM), bearing.ri * MM
    elif race == "outer":
        r2, r_g = (-bearing.r_outer[0] * MM, bearing.r_outer[1] * MM), bearing.re * MM
    else:
        raise ValueError(f"race must be 'inner' or 'outer', got {race!r}")
    return {"r1_m": bearing.r_rolling_el[0] * MM, "r2_m": r2, "E_Pa": (bearing.e1 * MPA, bearing.e2 * MPA),
            "nu": (bearing.nu1, bearing.nu2), "r_g_m": r_g}


# radii at alpha_0, as AxisForge's c_p; under F_a = 0 the deep-groove contacts run at alpha = 0: a c_p change
# <= 0.03 % for s <= 60 um (6210, physics review of v003)
def hertz_series_cp(bearing) -> float:
    """``c_p`` [N/mm^1.5] of a ball as the Hertz series of its two contacts, r02 (``hertz_full``) and r03 Eq. 7.6.

    The ball against the inner and the outer groove as :func:`r02_bodies` builds them (radii at ``alpha_0``);
    ``K = F / delta^1.5`` of each contact (exact for Hertz, any ``F``), then
    ``K_n = [(1/K_i)^(2/3) + (1/K_o)^(2/3)]^(-3/2)`` (r03 ``ball_deflection``).
    """
    F_N = 1000.0                                               # any load: delta ~ F^(2/3) exactly
    K = []
    for race in ("inner", "outer"):
        b = r02_bodies(bearing, race)
        K.append(F_N / hertz(b["r1_m"], b["r2_m"], b["E_Pa"], b["nu"], F_N).delta_m ** 1.5)
    K_n = ball_deflection(1.0, K_i=K[0], K_o=K[1])["K_n_N_per_m_pow_n"]
    return K_n * MM ** 1.5                                     # [N/m^1.5] -> [N/mm^1.5]


def _judge(bearing, result) -> dict:
    """r03 at AxisForge's own ring displacement, and r03's own solve at AxisForge's loads."""
    inp = r03_inputs(bearing)
    row = result.rows[0]
    psi = np.asarray(row.phi_j, dtype=float)
    common = dict(psi_rad=psi, K_n=inp["K_n"], n=inp["n"], alpha_rad=inp["alpha_rad"], clearance_m=inp["clearance_m"])
    # AxisForge's delta_a is from its alpha_0 touching state: zero it for the radial families (Fa = 0, alpha = 0)
    da_m = result.delta_a * MM if inp["kind"] == "angular_contact" else 0.0
    same = ring_load_distribution(result.delta_r * MM, da_m, **common)
    own = solve_ring_displacement(result.Fr, result.Fa if inp["kind"] == "angular_contact" else 0.0, **common)
    return {"inp": inp, "row": row, "same": same, "own": own}


def elements(bearing, result, *, case: str = "v003", label: str = "") -> list[dict]:
    """Per-element records: AxisForge ``Q_j``, ``delta_j`` and r03 at the same displacement and at the same load.

    Fields: ``case``, ``label``, ``j``, ``phi_j_rad`` (local, 0 on the load line), ``alpha_j_rad``,
    ``Q_axisforge_N``, ``Q_r03_same_dr_N``, ``Q_r03_solve_N``, ``delta_axisforge_m``, ``delta_r03_solve_m``.
    """
    J = _judge(bearing, result)
    # AxisForge's own element records (phi wrapped to [-pi, pi), delta [mm]), in element order j, plus the r03 columns
    return [{"case": case, "label": label or bearing.label, "j": e["j"], "phi_j_rad": e["phi_rad"],
             "alpha_j_rad": e["alpha_rad"], "Q_axisforge_N": e["Q_N"],
             "Q_r03_same_dr_N": float(J["same"]["Q_N"][e["j"]]), "Q_r03_solve_N": float(J["own"]["Q_N"][e["j"]]),
             "delta_axisforge_m": e["delta_mm"] * MM,
             "delta_r03_solve_m": max(float(J["own"]["delta_psi_m"][e["j"]]), 0.0)} for e in element_records(result)]


def _record(case, label, cid, quantity, unit, measured, reference, rel_err, tol, verdict, note="") -> dict:
    return {"case": case, "label": label, "id": cid, "quantity": quantity, "unit": unit, "measured": float(measured),
            "reference": float(reference), "rel_err": float(rel_err), "tol": float(tol), "verdict": verdict,
            "note": note}


def check(bearing, result, *, case: str = "v003", label: str = "") -> list[dict]:
    """Comparison records of one solved bearing against r03 (C1-C6) and r02 + r03 (C7, balls).

    Parameters
    ----------
    bearing : axisforge Bearing
        Deep groove, angular contact or cylindrical roller, assembled for ISO/TS 16281.
    result : BallBearingResult or RollerBearingResult
        Its ``load_distribution`` with ``psi = 0`` (no tilt: r03 has none). Single row.
    case, label : str
        Written into the records (an s passes its own).

    Returns
    -------
    list of dict
        ``case``, ``label``, ``id``, ``quantity``, ``unit``, ``measured`` (AxisForge), ``reference`` (r03 / r02),
        ``rel_err`` (signed for scalars; for the element sets the largest ``|dQ_j| / Q_max``), ``tol``,
        ``verdict`` (PASS / MISS / RECORD), ``note``. C1 ``Q_j`` vs r03 at AxisForge's ``delta_r`` (the
        distribution law), C2 ``Q_j`` vs r03's own solve at the same ``F_r`` (law and equilibrium), C3 ``Q_max``,
        C4 ``delta_r``, C5 ``eps`` from AxisForge's ``delta_r`` and ``s`` (Harris Eq. 7.12; restates C4), C6
        equilibrium ``sum Q_j cos(alpha_j) cos(phi_j) = F_r`` (AxisForge against its own input: self-consistency, not
        a judge), C7 ``c_p`` vs the Hertz series of r02 (balls).
    """
    label = label or bearing.label
    J = _judge(bearing, result)
    inp, row, same, own = J["inp"], J["row"], J["same"], J["own"]
    judged = inp["kind"] == "deep_groove" and result.Fa == 0.0
    note = "" if judged else f"RECORD: {inp['kind']} (OPEN R5-12)"

    def verdict(err, tol):
        return ("PASS" if abs(err) <= tol else "MISS") if judged else "RECORD"

    Q = np.asarray(row.Q_j, dtype=float)
    Q_max = float(Q.max())
    rows = []
    for cid, quantity, ref in (("C1", "Q_j at AxisForge delta_r", same["Q_N"]), ("C2", "Q_j, r03 solve at F_r", own["Q_N"])):
        err = float(np.max(np.abs(Q - ref))) / Q_max
        rows.append(_record(case, label, cid, quantity, "N", Q_max, float(np.max(ref)), err, TOL_LOAD_ZONE,
                            verdict(err, TOL_LOAD_ZONE), note))
    ref_Qmax = float(np.max(own["Q_N"]))
    rows.append(_record(case, label, "C3", "Q_max", "N", Q_max, ref_Qmax, Q_max / ref_Qmax - 1.0, TOL_LOAD_ZONE,
                        verdict(Q_max / ref_Qmax - 1.0, TOL_LOAD_ZONE), note))
    dr = result.delta_r * MM
    rows.append(_record(case, label, "C4", "delta_r", "m", dr, own["delta_r_m"], dr / own["delta_r_m"] - 1.0,
                        TOL_LOAD_ZONE, verdict(dr / own["delta_r_m"] - 1.0, TOL_LOAD_ZONE), note))
    eps_af = same["epsilon"]          # Harris Eq. 7.12 at alpha = 0, 7.61 with alpha
    # C5 restates C4: eps of AxisForge is r03's definition at AxisForge's delta_r (AxisForge has no eps field), and
    # it is identically 0.5 at s = 0 for any delta_r
    rows.append(_record(case, label, "C5", "eps = (1 - s/(2 delta_r))/2 from AxisForge delta_r (restates C4)", "-",
                        eps_af, own["epsilon"], eps_af / own["epsilon"] - 1.0,
                        TOL_LOAD_ZONE, verdict(eps_af / own["epsilon"] - 1.0, TOL_LOAD_ZONE), note))
    radial = float(np.sum(Q * np.cos(np.asarray(row.alpha_j)) * np.cos(np.asarray(row.phi_j))))
    rows.append(_record(case, label, "C6", "sum Q_j cos(alpha_j) cos(phi_j) (self-consistency, not a judge)", "N",
                        radial, result.Fr,
                        radial / result.Fr - 1.0, TOL_LOAD_ZONE, verdict(radial / result.Fr - 1.0, TOL_LOAD_ZONE),
                        note))
    if inp["kind"] != "roller":
        cp_ref = hertz_series_cp(bearing)
        err = bearing.cp / cp_ref - 1.0
        # c_p is a property of the geometry: judged for every ball bearing, also the RECORD families
        rows.append(_record(case, label, "C7", "c_p vs Hertz series (r02, r03 Eq. 7.6)", "N/mm^1.5", bearing.cp,
                            cp_ref, err, TOL_CP, "PASS" if abs(err) <= TOL_CP else "MISS",
                            f"radii at alpha_0 = {math.degrees(bearing.alpha_0):.3f} deg"))
    return rows


def check_thrust(bearing, result, *, case: str = "v003", label: str = "") -> list[dict]:
    """L8 records (RECORD): an angular contact ball bearing under pure thrust, AxisForge against Harris Eqs 7.30, 7.36.

    Physics: under a centric thrust ``F_a`` (no radial load) every ball carries the same load and runs at the same
    contact angle ``alpha > alpha_0``; the groove curvature centres, a distance ``A = B D`` apart, move apart
    axially by ``delta_a``. Harris (2007, vol. 1, Sec. 7.5.1, Eqs 7.30 and 7.36, PDF p. 160-163):
    ``F_a / (Z K_n (B D)^1.5) = sin(alpha) (cos(alpha_0)/cos(alpha) - 1)^1.5`` and
    ``delta_a = B D sin(alpha - alpha_0) / cos(alpha)``, solved by r002 ``thrust_contact_angle``. AxisForge
    (ISO/TS 16281 Eqs (12)-(15)) uses the same curvature-centre geometry and ``Q = c_p delta^1.5`` with ``c_p`` at
    ``alpha_0`` (``iso16281.py`` Warnings, R-019); r002 is fed that same ``c_p`` as ``K_n`` (Harris also takes
    ``K_n`` independent of ``alpha``), so the records compare the geometry and the two solves at one constant; the
    effect of ``c_p`` not following ``alpha`` is not measured here. ISO/TR 1281-1:2021 Formula (64) (printed p. 20,
    PDF p. 26) is the same relation as Eq. 7.30 with the compression constant ``c_c`` in place of ``K_n`` (Table 9,
    PDF p. 40, applies it at one load); it is not a separate judge here. RECORD in this first version (plan item 7);
    the gap sets the tolerance of version 2.

    Parameters
    ----------
    bearing : axisforge Bearing
        Angular contact ball bearing (single row) assembled for ISO/TS 16281.
    result : BallBearingResult
        Its ``load_distribution`` under ``F_r = 0``, ``F_a > 0`` (the load ON the bearing, seating the row).
    case, label : str
        Written into the records.

    Returns
    -------
    list of dict
        Two records, id "L8": ``alpha`` [deg] (AxisForge: the mean of ``alpha_j``, all equal under pure thrust)
        and ``delta_a`` [m] (AxisForge's, from its touching state at ``alpha_0``, the same origin as Eq. 7.36);
        fields as :func:`check`, ``tol`` NaN, verdict RECORD. The note carries the spread of AxisForge's
        ``alpha_j`` (a check that the load is centric).
    """
    label = label or bearing.label
    inp = r03_inputs(bearing)                                   # K_n [N/m^1.5] = AxisForge c_p: the SI conversion
    # B = f_i + f_o - 1 = A / D: the curvature-centre distance over the ball diameter (Harris Eq. 2.10)
    B = (bearing.ri + bearing.re - bearing.Dw) / bearing.Dw
    ref = thrust_contact_angle(result.Fa, Z=bearing.Z, D=bearing.Dw * MM, B=B, alpha0_rad=float(bearing.alpha_0),
                               K_n=inp["K_n"])
    alpha_j = np.asarray(result.rows[0].alpha_j, dtype=float)
    alpha_af = float(np.mean(alpha_j))
    da_af = result.delta_a * MM                                  # [mm] -> [m]
    # both hold K_n = c_p(alpha_0): the gap is the two solves, not the c_p of R-019 (which neither follows)
    note = (f"RECORD (L8, first version): r002 fed AxisForge c_p at alpha_0 (R-019 not measured); ISO/TR 1281-1 "
            f"Formula (64) (PDF p. 26) is Eq. 7.30 with c_c; "
            f"spread of alpha_j {math.degrees(float(np.ptp(alpha_j))):.1e} deg")
    nan = float("nan")
    return [_record(case, label, "L8", "contact angle alpha under pure F_a (Harris Eq. 7.30)", "deg",
                    math.degrees(alpha_af), math.degrees(ref["alpha_rad"]), alpha_af / ref["alpha_rad"] - 1.0, nan,
                    "RECORD", note),
            _record(case, label, "L8", "axial approach delta_a under pure F_a (Harris Eq. 7.36)", "m", da_af,
                    ref["delta_a"], da_af / ref["delta_a"] - 1.0, nan, "RECORD", note)]


def check_hamrock_crb(bearing, result, *, case: str = "v003", label: str = "") -> list[dict]:
    """L11 records: Hamrock (1983) sec. 14.1 cylindrical roller bearing, the bridge contacts and AxisForge's ``Q_max``.

    * L11a ``R_x,i``, ``R_x,o``: the effective radius along rolling of the roller-inner and roller-outer line
      contacts. Hamrock Eq. (21) (printed p. 37, PDF p. 42): ``R_x = d (d_e -/+ d) / (2 d_e)``, the roller
      (``d/2``, convex) in series with the raceway (``(d_e -/+ d)/2``, convex inner, concave outer). Measured:
      ``1 / kappa_max`` of ``studies.methods.l100_dry_contact.bearing_contacts`` (line contact:
      ``kappa_min = 0``, ``kappa_max`` is the relative curvature along rolling, with the concave sign of the outer
      raceway put by AxisForge). Half a unit of the printed digit.
    * L11b ``E'``: Hamrock Eq. (43) (PDF p. 43), ``E' = 2 / [(1 - nu_a^2)/E_a + (1 - nu_b^2)/E_b]``, which is
      ``2 E*`` of Johnson (1985, Sec. 4.2(a)); measured: ``2 E_star`` of the library ``hertz`` (the code that
      computes it: ``studies/methods/l100_dry_contact/hertz_tools.py``) with ``nu`` 0.3. Half a
      unit. The printed ``nu`` 0.03 is a proven misprint (AF-F11); the ``E'`` it would give is in the note.
    * L11c ``Q_max`` against the printed ``F_max = 4 F_r / n`` = 4800 N (Hamrock Eq. (59)): **RECORD**. Stribeck's
      4 is approximate (Harris Eq. 7.25 prints 4.08 for line contact, r002 ``stribeck_constant``), and AxisForge
      applies the ISO/TS 16281 reference profile in laminae.

    The rolling speed ``u`` (Hamrock Eq. (33)) is not judged: no code computes it (no kinematics in AxisForge or the
    bridge); it stays in the published CSV for the film item.

    Parameters
    ----------
    bearing : axisforge Bearing
        ``construction.hamrock_crb()`` (nu 0.3).
    result : RollerBearingResult
        Its ``load_distribution`` under the printed ``F_r`` 10800 N, ``F_a = 0``.
    case, label : str
        Written into the records.

    Returns
    -------
    list of dict
        Records L11a (two), L11b, L11c; fields as :func:`check`; ``tol`` relative (half a unit over the printed
        value) for L11a-b, NaN for L11c. L11a-b pass when ``abs(measured - printed) <= half a unit``.
    """
    label = label or bearing.label
    p = literature.published("hamrock1983_sec14_1")
    # the contacts of the most loaded roller; the radii and E* do not depend on the load
    contacts = {c.labels["race"]: c for c in bearing_contacts(bearing, result, elements="max")}
    rows = []
    for race, sym in (("inner", "R_xi"), ("outer", "R_xo")):
        R_x = MM / contacts[race].geometry.kappa_max             # [m]; line contact: kappa_min = 0
        rows.append(_half_unit_record(case, label, "L11a",
                                      f"R_x of the roller-{race} contact (bridge, Hamrock Eq. (21))", "m", R_x,
                                      p[sym]["value"], HALF_UNIT_HAMROCK_CRB[sym]))
    inner = contacts["inner"]
    E_prime = 2.0 * contact_hertz(inner.geometry, inner.load, inner.materials).E_star_Pa   # Hamrock's E' = 2 E* (Johnson) [Pa]
    # the printed nu, shown only (AF-F11): the same bridge code on the bearing built with nu 0.03
    (printed,) = bearing_contacts(hamrock_crb(p["nu"]["value"]), load=1.0, races=("inner",))
    E_prime_printed_nu = 2.0 * contact_hertz(printed.geometry, printed.load, printed.materials).E_star_Pa
    rows.append(_half_unit_record(case, label, "L11b", "E' = 2 E* of the bridge contact, nu 0.3 (Hamrock Eq. (43))",
                                  "Pa", E_prime, p["E_prime"]["value"], HALF_UNIT_HAMROCK_CRB["E_prime"],
                                  f"printed nu {p['nu']['value']:g} (misprint AF-F11) gives E' "
                                  f"{E_prime_printed_nu:.4e} Pa"))
    Q_max = float(np.max(result.rows[0].Q_j))
    F_r, Z = p["F_r"]["value"], bearing.Z
    k_line = stribeck_constant(n=N_LINE)                         # Harris Eq. 7.25, 4.08 (rollers, zero clearance)
    rows.append(_record(case, label, "L11c", "Q_max vs F_max = 4 F_r / n (Hamrock Eq. (59))", "N", Q_max,
                        p["F_max"]["value"], Q_max / p["F_max"]["value"] - 1.0, float("nan"), "RECORD",
                        f"RECORD: Stribeck 4 approximate (r002 stribeck_constant(n={N_LINE:g}) = {k_line:.3f} gives "
                        f"{k_line * F_r / Z:.1f} N); AxisForge Z Q_max / F_r = {Q_max * Z / F_r:.3f}, "
                        "ISO/TS 16281 profile in laminae"))
    return rows


def _half_unit_record(case, label, cid, quantity, unit, measured, printed, half, note="") -> dict:
    """A record judged to half a unit of the printed digit: PASS when ``abs(measured - printed) <= half``."""
    return _record(case, label, cid, quantity, unit, measured, printed, measured / printed - 1.0, half / abs(printed),
                   "PASS" if abs(measured - printed) <= half else "MISS", note)


def check_ratings(bearing, *, case: str = "v003", label: str = "") -> list[dict]:
    """V1-V2 records: AxisForge's dynamic rating and element capacities of one bearing against r005.

    * V1 ``b_m``: the family's rating factor (``bearing.b_m``, AxisForge ``families/family.py`` ``B_M``) against its
      row of Harris (2007, vol. 1) Table 11.11 (r005 ``B_M``); exact.
    * V1 ``C_r`` (ball bearings): ``Bearing.C`` against r005 ``basic_dynamic_radial_rating`` (ISO/TR 1281-1
      Formulae (13)-(15) times ``b_m``, Harris Eq. 11.172) fed the bearing's own ``Z``, ``Dw``, ``Dpw``, ``ri``,
      ``re``, reduction factor, ``i`` and its initial contact angle ``alpha_0`` (AxisForge uses ``alpha_0`` where the
      standard prints the nominal angle, ``capacity.py`` Warnings: the same angle on both sides, so that choice is
      not judged here); ``b_m`` from Table 11.11.
    * V1 ``C_r / C_r(b_m = 1)`` (roller bearings): ``Bearing.C`` over AxisForge's own rating built with ``b_m = 1``
      equals the Table 11.11 ``b_m`` (the form of Harris Eq. 11.172: ``b_m`` applied once). r005 writes no roller
      rating (ISO/TR 1281-1 Formula (33) has no harvest row), so the roller rating itself is not judged.
    * V2 ``Q_ci``, ``Q_ce`` (ball bearings): ``family.per_element_dynamic_capacity`` against r005
      ``element_capacities`` (ISO/TS 16281 Eqs (19)-(20), Cor. 1) fed r005's rating **without** ``b_m`` (AxisForge
      decision A). ISO/TS 16281 uses one ``C_r`` in Eqs (19)-(20) and in ``P_ref`` (Eqs (30)/(66)); with ``C_r``
      carrying ``b_m`` the capacities would be ``b_m`` times these (issue BM-02, open; README section 6). Roller
      capacities (Eqs (47)-(48)) have no r005 judge: no V2 record.

    Parameters
    ----------
    bearing : axisforge Bearing
        Deep groove, angular contact or cylindrical roller bearing, assembled (no solve needed).
    case, label : str
        Written into the records.

    Returns
    -------
    list of dict
        Fields as :func:`check`; ``tol`` 0 for ``b_m`` and ``TOL_RATINGS`` otherwise; verdict PASS / MISS.
    """
    label = label or bearing.label
    family = bearing.family.name
    if family not in _TABLE_11_11_ROW:
        raise ValueError(f"v003 has no Table 11.11 row for the family {family!r}")
    row_name = _TABLE_11_11_ROW[family]
    b_m_table = B_M[row_name]
    rows = [_record(case, label, "V1", f"b_m vs Harris Table 11.11 ({row_name})", "-", bearing.b_m, b_m_table,
                    bearing.b_m / b_m_table - 1.0, 0.0, "PASS" if bearing.b_m == b_m_table else "MISS")]

    def judged(cid, quantity, unit, measured, reference, note=""):
        err = measured / reference - 1.0
        return _record(case, label, cid, quantity, unit, measured, reference, err, TOL_RATINGS,
                       "PASS" if abs(err) <= TOL_RATINGS else "MISS", note)

    if family == "cylindrical_roller":
        without_b_m = LineContactCapacityRadial(Z=bearing.Z, Dwe=bearing.Dwe, Lwe=bearing.Lwe,
                                                alpha_0=bearing.alpha_0, gamma=bearing.gamma,
                                                lambda_v=bearing.lambda_v, n_s=bearing.n_s, b_m=1.0, i=bearing.i).Cr
        rows.append(judged("V1", "C_r / C_r(b_m = 1) vs Table 11.11 b_m (Harris Eq. 11.172 form)", "-",
                           bearing.C / without_b_m, b_m_table, "roller rating itself not judged (no r005 formula)"))
        return rows
    geo = dict(Z=bearing.Z, D_w=bearing.Dw, D_pw=bearing.Dpw, alpha=float(bearing.alpha_0), r_i=bearing.ri,
               r_e=bearing.re, i=bearing.i)
    lam = bearing.reduction_factor
    rows.append(judged("V1", "C_r (ISO/TR 1281-1 (13)-(15) x b_m, Harris Eq. 11.172)", "N", bearing.C,
                       basic_dynamic_radial_rating(**geo, lam=lam, b_m=b_m_table)["C_r_N"],
                       f"alpha_0 = {math.degrees(bearing.alpha_0):.3f} deg on both sides"))
    # decision A: AxisForge's Q_ci, Q_ce come from the rating without b_m (BM-02 open)
    ref = element_capacities(basic_dynamic_radial_rating(**geo, lam=lam, b_m=1.0)["C_r_N"], **geo)
    Q_ci, Q_ce = bearing.family.per_element_dynamic_capacity(bearing)
    note = f"r005 fed C_r without b_m (decision A, BM-02); with b_m the reference is x{b_m_table:g}"
    rows.append(judged("V2", "Q_ci (ISO/TS 16281 Eq. (19), Cor. 1)", "N", Q_ci, ref["Q_ci_N"], note))
    rows.append(judged("V2", "Q_ce (ISO/TS 16281 Eq. (20), Cor. 1)", "N", Q_ce, ref["Q_ce_N"], note))
    return rows
