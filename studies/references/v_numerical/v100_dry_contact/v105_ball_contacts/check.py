"""Comparator of v105: the library's ball-raceway contacts of a solved bearing against r101 Hertz (README 6).

:func:`check` takes the contacts ``studies.methods.l100_dry_contact.bearing_contacts`` builds from an AxisForge bearing and its
solved ISO/TS 16281 result and returns one record per contact and quantity. It checks the TRANSFER AxisForge geometry
-> library ``hertz(geometry, load, materials)``, not Hertz: both sides run SlipPY ``hertz_full`` (judged in
v101/v102); what is cross-checked is the raceway rolling radius of AxisForge's ``contact_surfaces`` (at ``alpha_j``)
against AxisForge's stored radii (at ``alpha_0``), the concave outer sign, the mm/MPa -> SI conversion, the
equivalent-body reduction and the element's load, azimuth and angle. The independent judges of the contact geometry
are Hamrock's printed radii (``study.literature_series``, L1-L4) and the radii by hand of the cross-check cases
(:func:`crosscheck_records`, X1-X3). Per contact:

* C0 the element's load ``Q``, local azimuth ``phi`` and angle ``alpha`` of the library contact against the
  AxisForge result's ``Q_j``, ``phi_j``, ``alpha_j`` (AxisForge's ``element_records``): exact.
* C1-C4 ``a``, ``b``, ``p0``, ``delta`` of the library's Hertz (``studies.methods.l100_dry_contact.hertz``, on
  AxisForge's geometry) against r101 ``hertz`` of the ball and the groove from AxisForge's own attributes (v003
  ``r02_bodies``, radii at ``alpha_0``) at AxisForge's ``Q_j``. r101 runs at ``root_error`` 1e-12, the library at
  SlipPY's 1e-6, which leaves up to 6.5e-8 (OPEN RC-01): tolerance 1e-7. Judged whenever the element runs at
  ``alpha_0`` (same contact; the geometry is the raceway at ``alpha_j``, AxisForge's radii are at ``alpha_0``:
  SB-48, a real difference, RECORD). The error does not depend on the size of the contact, so the conformity
  does not gate it (SlipPY-expert review).
* C5 the size of the contact, RECORD (OPEN R5-88): r101's per-body ratio (``validity.ratio``, governed by the ball
  ``a/r1``, 3.8 % above ``a/r_g``) and the library's ratio on the relative radii (SB-07).

:func:`series_records` (S1): the Hertz series of the two library contacts of one element, ``K_n = Q /
(delta_i + delta_o)^1.5``, against the same series from r02 (v003 ``hertz_series_cp``, reused, OPEN R5-80),
and AxisForge's ``c_p`` (RECORD here: judged as v003 C7).

Units: SI (library and r101); AxisForge's mm and MPa are converted once, in v003 ``r02_bodies``.
"""
from __future__ import annotations

import math

import numpy as np
from axisforge.outputs.solvers.bearings.load_distribution.load_distribution_results import element_records

from studies.methods.l100_dry_contact import MM, hertz as contact_hertz
from studies.references.r_analytical.r100_dry_contact.r101_hertz_contact import hertz
# OPEN R5-80 (R2-02 pattern): v003's r02 inputs and Hertz series of a bearing's ball, imported, not duplicated
from studies.references.v_numerical.v000_axisforge.v003_iso16281_load_zone import hertz_series_cp, r02_bodies

__all__ = ["check", "series_records", "crosscheck_records", "TOL_IDENTITY", "TOL_RADII", "SIZE_RATIO_MAX"]

TOL_IDENTITY = 1e-7          # both are hertz_full; SlipPY's root_error 1e-6 in the library leaves <= 6.5e-8 (RC-01)
TOL_RADII = 1e-9             # X1: AxisForge's kappa against the radii by hand (README section 6)
SIZE_RATIO_MAX = 0.1         # r02's per-body size ratio of a contact inside Hertz's range (P-02 policy; OPEN R5-88)
_ANGLE_SAME = 1e-12          # [rad] the element is at alpha_0 (both radii sets are the same contact)


def check(contacts, bearing, result, *, case: str = "v105", label: str = "") -> list[dict]:
    """Comparison records of the library's ball contacts of one bearing against AxisForge and r101 (C0-C5).

    Parameters
    ----------
    contacts : list of ElementContact
        From ``bearing_contacts(bearing, result, ...)``: each carries its ``labels`` (race, element ``j``, ``phi_rad``
        (local), ``alpha_rad``) and its load ``Q`` [N].
    bearing : axisforge Bearing
        The bearing they were built from.
    result : BallBearingResult
        The AxisForge load distribution the contacts were built from (its ``Q_j`` is r02's load).
    case, label : str
        Written into the records.

    Returns
    -------
    list of dict
        ``case``, ``label``, ``contact``, ``race``, ``j``, ``phi_deg`` (local, 0 on the load line), ``alpha_deg``,
        ``Q_N`` (AxisForge), ``a_over_rg``, ``size_ratio_r02`` (per body), ``size_governing``,
        ``size_ratio`` (relative radii, SB-07), ``valid``, ``id``, ``quantity``, ``unit``,
        ``measured`` (library), ``reference`` (AxisForge / r02), ``rel_err``, ``tol``, ``verdict``, ``note``.
    """
    af = {e["j"]: e for e in element_records(result)}
    rows = []
    for c in contacts:
        lab = c.labels
        e = af[lab["j"]]
        body = r02_bodies(bearing, lab["race"])
        ref = hertz(body["r1_m"], body["r2_m"], body["E_Pa"], body["nu"], e["Q_N"])
        got = contact_hertz(c.geometry, c.load, c.materials)
        same = abs(lab["alpha_rad"] - bearing.alpha_0) <= _ANGLE_SAME
        note = "" if same else (f"element at alpha_j {math.degrees(lab['alpha_rad']):.3f} deg, AxisForge radii at alpha_0 "
                                f"{math.degrees(bearing.alpha_0):.3f} deg (SB-48)")
        common = {"case": case, "label": label or bearing.label, "contact": c.label, "race": lab["race"], "j": lab["j"],
                  "phi_deg": math.degrees(lab["phi_rad"]), "alpha_deg": math.degrees(lab["alpha_rad"]),
                  "Q_N": e["Q_N"], "a_over_rg": ref.a_m / body["r_g_m"], "size_ratio_r02": ref.validity.ratio,
                  "size_governing": ref.validity.governing, "size_ratio": got.size_ratio, "valid": bool(got.valid)}
        # C0: the transfer of the element itself (exact: the library copies AxisForge's values)
        for quantity, unit, m, r in (("Q", "N", c.load, e["Q_N"]), ("phi", "rad", lab["phi_rad"], e["phi_rad"]),
                                     ("alpha", "rad", lab["alpha_rad"], e["alpha_rad"])):
            diff = m - r
            rows.append({**common, "id": "C0", "quantity": f"{quantity} of the element", "unit": unit, "measured": m,
                         "reference": r, "rel_err": diff / r if r else diff, "tol": 0.0,
                         "verdict": "PASS" if diff == 0.0 else "MISS", "note": "library vs AxisForge element record"})
        for cid, quantity, unit, m, r in (("C1", "a", "m", got.a_m, ref.a_m), ("C2", "b", "m", got.b_m, ref.b_m),
                                          ("C3", "p0", "Pa", got.p0_Pa, ref.p0_Pa),
                                          ("C4", "delta", "m", got.delta_m, ref.delta_m)):
            err = m / r - 1.0
            rows.append({**common, "id": cid, "quantity": quantity, "unit": unit, "measured": m, "reference": r,
                         "rel_err": err, "tol": TOL_IDENTITY,
                         "verdict": ("PASS" if abs(err) <= TOL_IDENTITY else "MISS") if same else "RECORD",
                         "note": note})
        rows.append({**common, "id": "C5", "quantity": f"size ratio r101 per body ({ref.validity.governing}); library on "
                     f"the relative radii {got.size_ratio:.3f} (SB-07), valid {got.valid}", "unit": "-",
                     "measured": ref.validity.ratio, "reference": SIZE_RATIO_MAX, "rel_err": math.nan,
                     "tol": math.nan, "verdict": "RECORD",
                     "note": "inside" if ref.validity.ratio <= SIZE_RATIO_MAX else "outside the P-02 policy 0.1"})
    return rows


def series_records(contacts, bearing, *, case: str = "v105", label: str = "") -> list[dict]:
    """S1: Hertz series of the two library contacts of each element against r101's series and AxisForge's ``c_p``.

    For each element with both races: ``K_n = Q / (delta_i + delta_o)^1.5`` [N/mm^1.5] from the library's Hertz
    approaches (Harris Eq. 7.5-7.7), against v003 ``hertz_series_cp`` (r101, radii at ``alpha_0``; judged at
    ``TOL_IDENTITY`` when the element is at ``alpha_0``, RECORD otherwise) and against AxisForge's ``c_p``
    (ISO/TS 16281 Eq. (11) fit: RECORD here, judged in v003 C7).
    """
    by_j = {}
    for c in contacts:
        by_j.setdefault(c.labels["j"], {})[c.labels["race"]] = c
    cp_r02 = hertz_series_cp(bearing)
    rows = []
    for j, pair in by_j.items():
        if set(pair) != {"inner", "outer"}:
            continue
        Q = pair["inner"].load
        delta_n = sum(contact_hertz(c.geometry, c.load, c.materials).delta_m for c in (pair["inner"], pair["outer"]))
        K_n = Q / delta_n ** 1.5 * MM ** 1.5                     # [N/m^1.5] -> [N/mm^1.5]
        inner = pair["inner"].labels
        same = abs(inner["alpha_rad"] - bearing.alpha_0) <= _ANGLE_SAME
        common = {"case": case, "label": label or bearing.label, "contact": f"element {j}", "race": "both", "j": j,
                  "phi_deg": math.degrees(inner["phi_rad"]), "alpha_deg": math.degrees(inner["alpha_rad"]),
                  "Q_N": Q, "unit": "N/mm^1.5", "measured": K_n, "tol": TOL_IDENTITY}
        err = K_n / cp_r02 - 1.0
        rows.append({**common, "id": "S1", "quantity": "K_n library series vs r101 series (v003 hertz_series_cp)",
                     "reference": cp_r02, "rel_err": err,
                     "verdict": ("PASS" if abs(err) <= TOL_IDENTITY else "MISS") if same else "RECORD",
                     "note": "" if same else "element not at alpha_0 (SB-48)"})
        rows.append({**common, "id": "S2", "quantity": "K_n library series vs AxisForge c_p (ISO Eq. (11) fit)",
                     "reference": bearing.cp, "rel_err": K_n / bearing.cp - 1.0, "verdict": "RECORD",
                     "tol": math.nan, "note": "judged in v003 C7 (0.5 %)"})
    return rows


def crosscheck_records(cases, *, case: str = "v105") -> list[dict]:
    """X1-X3 of README section 6 for the cross-check cases of ``construction.crosscheck_cases``.

    Parameters
    ----------
    cases : list of dict
        ``name``, ``contacts`` (library contacts), ``hand`` (their ``(r1, r2)`` by hand [m], same order), ``judged``
        (per contact: False is RECORD, an element away from ``alpha_0``, SB-48) and ``refusals`` (name -> callable that must raise ``ValueError``).

    Returns
    -------
    list of dict
        ``case``, ``cross_case``, ``contact``, ``id`` (X1 ``R_x``, ``R_y``; X2 ``a``, ``b``, ``p0``, ``delta``; X3
        refusal), ``quantity``, ``unit``, ``measured`` (AxisForge geometry / library), ``reference`` (by hand / r101),
        ``rel_err``, ``tol``, ``verdict``.
    """
    rows = []
    for cc in cases:
        for c, (r1, r2), judged in zip(cc["contacts"], cc["hand"], cc["judged"]):
            g, line = c.geometry, c.geometry.line
            m1, m2 = c.materials
            ref = hertz(r1, r2, (m1.E, m2.E), (m1.nu, m2.nu), c.load, line=line)
            got = contact_hertz(g, c.load, c.materials)
            # relative curvatures by hand: the principal axes of every body are along x and y (psi = 0)
            K = [sum(1.0 / (r if isinstance(r, tuple) else (r, r))[i] for r in (r1, r2)) for i in (0, 1)]
            pairs = [("X1", "kappa_max (1/R_x)", "1/m", g.kappa_max / MM, max(K), TOL_RADII)]
            if min(K) > 0.0:
                pairs.append(("X1", "kappa_min (1/R_y)", "1/m", g.kappa_min / MM, min(K), TOL_RADII))
            if line:
                pairs += [("X2", "b", "m", got.b_m, ref.b_m, TOL_IDENTITY), ("X2", "p0", "Pa", got.p0_Pa, ref.p0_Pa, TOL_IDENTITY)]
            else:
                pairs += [("X2", q, u, m, r, TOL_IDENTITY) for q, u, m, r in (
                    ("a", "m", got.a_m, ref.a_m), ("b", "m", got.b_m, ref.b_m), ("p0", "Pa", got.p0_Pa, ref.p0_Pa),
                    ("delta", "m", got.delta_m, ref.delta_m))]
            for xid, quantity, unit, m, r, tol in pairs:
                err = m / r - 1.0
                rows.append({"case": case, "cross_case": cc["name"], "contact": c.label, "id": xid,
                             "quantity": quantity, "unit": unit, "measured": m, "reference": r, "rel_err": err,
                             "tol": tol, "verdict": ("PASS" if abs(err) <= tol else "MISS") if judged else "RECORD"})
        for name, call in cc["refusals"].items():
            try:
                call()
                raised = False
            except ValueError:
                raised = True
            rows.append({"case": case, "cross_case": cc["name"], "contact": name, "id": "X3", "quantity": "refused",
                         "unit": "-", "measured": float(raised), "reference": 1.0, "rel_err": float(raised) - 1.0,
                         "tol": 0.0, "verdict": "PASS" if raised else "MISS"})
    return rows
