"""The systems of v105: ball bearings and their load cases, and the cross-check cases, returned NOT solved.

The bearings are v003's (``deep_groove_6210``, ``angular_contact_7210``: 12.7 mm balls on a 70 mm pitch
diameter, grooves 0.52 Dw, steel), imported from v003, not rebuilt (OPEN R5-80, the R2-02 pattern). A load
case is a bearing, its radial and axial load and whether it is judged:

* ``LIGHT``: the 6210 at zero clearance (``alpha_j = alpha_0 = 0``: library and AxisForge radii are the same
  contact) under radial loads from 100 N, where the most loaded contact is just inside r02's size ratio 0.1
  (``a/r1``, the ball), to 10 kN, far outside it: the size sweep.
* ``CLEARANCE``: the 6210 with 20 um diametral clearance under 5000 N: the elements run at ``alpha_j = 0``,
  AxisForge's radii are at ``alpha_0`` = 11.4 deg (SB-48): RECORD.
* ``ANGULAR``: the 7210 (``alpha_0`` 40 deg) under 3000 N radial, 4000 N axial: ``alpha_j`` 40.2-42.4 deg,
  RECORD.

The cross-check cases (README section 6, X1-X3; ``t4_crosscheck.md``): every bearing family and the gears, each with
the radii by hand from the catalogue data (:func:`hand_radii`) that judge the AxisForge geometry.

Units: mm, N (AxisForge); r101 works in SI (``MM``, the one conversion of the hand radii).
"""
from __future__ import annotations

import math

from axisforge.core.machine_elements.gears import CylindricalFamily, CylindricalGearData, Gear, GearPair

from studies.methods.l100_dry_contact import MM, bearing_contacts, gear_contacts
# OPEN R5-80 (R2-02 pattern): the bearings of v003 are imported, not duplicated
from studies.references.v_numerical.v000_axisforge.v003_iso16281_load_zone import angular_contact_7210, deep_groove_6210
from studies.references.v_numerical.v000_axisforge.v003_iso16281_load_zone.construction import hamrock_crb
from studies.references.v_numerical.v100_dry_contact.v107_fzg_contact_path.construction import build_pair

__all__ = ["load_cases", "crosscheck_cases", "hand_radii", "internal_pair", "LIGHT_FR_N", "BALL_LOAD_N",
           "LINE_LOAD_N_PER_M", "GEAR_E_MPA", "GEAR_NU"]

LIGHT_FR_N = (100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0)     # [N] size sweep, 6210, s = 0


def load_cases() -> list[dict]:
    """Every load case: ``name``, ``build`` (the bearing, unsolved), ``Fr_N``, ``Fa_N`` and ``role``."""
    cases = [{"name": f"6210 s 0 Fr {Fr:g} N", "build": lambda: deep_groove_6210(0.0), "Fr_N": Fr, "Fa_N": 0.0,
              "role": "size sweep"} for Fr in LIGHT_FR_N]
    cases.append({"name": "6210 s 20 um Fr 5000 N", "build": lambda: deep_groove_6210(0.02), "Fr_N": 5000.0,
                  "Fa_N": 0.0, "role": "RECORD: alpha_j != alpha_0 (SB-48)"})
    cases.append({"name": "7210 Fr 3000 N Fa 4000 N", "build": angular_contact_7210, "Fr_N": 3000.0,
                  "Fa_N": 4000.0, "role": "RECORD: alpha_j != alpha_0 (SB-48)"})
    return cases


BALL_LOAD_N = 1000.0                 # [N] element load of the point cross-check cases
LINE_LOAD_N_PER_M = 1e5              # [N/m] load per unit length of the line cross-check cases
GEAR_E_MPA, GEAR_NU = 206000.0, 0.3  # ISO 6336-2 Table 1 generic steel, as the FZG cases (R-118)


def internal_pair() -> GearPair:
    """A 24 / -60 internal spur pair (module 2 mm, face width 20 mm), assembled and NOT solved: the concave ring flank."""
    family = CylindricalFamily()
    return GearPair.assemble(
        family, gear1=Gear.assemble(family, CylindricalGearData(2.0, 24, b=20.0)),
        gear2=Gear.assemble(family, CylindricalGearData(2.0, -60, b=20.0)), label="internal")


def hand_radii(bearing_or_pair, race_or_point: str, alpha: float = 0.0):
    """Signed principal radii ``(r1, r2)`` [m] of the two bodies of a contact by hand from the catalogue data (X1).

    Ball (deep groove, angular contact), contact angle ``alpha`` [rad]: ball ``Dw/2`` (a sphere); inner raceway rolling
    radius ``(Dpw - Dw cos a)/(2 cos a)``, outer ``(Dpw + Dw cos a)/(2 cos a)`` (concave: negative), the groove
    ``-ri``, ``-re`` across rolling. Cylindrical roller: ``Dwe/2`` against ``Dpw/2 -+ Dwe/2``, the axes along y.
    Gears at the pitch point ``"C"``: the transverse involute radii ``rho_i = r_b,i tan(alpha_wt)`` (an internal ring, ``z < 0``,
    is concave: its radius is negative), divided by ``cos(beta_b)`` for the normal section of a helical line contact
    (``sin(beta_b) = sin(beta) cos(alpha_n)``, from the catalogue ``beta_n_deg`` of the gear data). Each radius is a number (a sphere) or an ``(r_x, r_y)`` pair.
    The gear radii are not wholly from the catalogue: ``r_b,i`` and ``alpha_wt`` are AxisForge's (``Gear.rb``,
    ``GearPair.alphatw``), so X1 of a gear pair judges the involute radius and its sign built on them, not ``rb`` or
    ``alphatw`` themselves.
    """
    b = bearing_or_pair
    if hasattr(b, "alphatw"):                                   # a gear pair
        d = b.gear1.data
        beta, alpha_n = math.radians(d.beta_n_deg), math.radians(d.alpha_n_deg)
        cos_bb = math.sqrt(1.0 - (math.sin(beta) * math.cos(alpha_n)) ** 2)
        rho1, rho2 = (math.copysign(abs(g.rb) * math.tan(b.alphatw), g.z) / cos_bb for g in (b.gear1, b.gear2))
        return (rho1 * MM, math.inf), (rho2 * MM, math.inf)
    if type(b.family).__name__ == "CylindricalRollerFamily":
        r = b.Dwe / 2.0
        raceway = b.Dpw / 2.0 - r if race_or_point == "inner" else -(b.Dpw / 2.0 + r)
        return (r * MM, math.inf), (raceway * MM, math.inf)
    c = math.cos(alpha)
    r_ball = b.Dw / 2.0
    if race_or_point == "inner":
        return (r_ball * MM, r_ball * MM), (((b.Dpw - b.Dw * c) / (2 * c)) * MM, -b.ri * MM)
    return (r_ball * MM, r_ball * MM), (-((b.Dpw + b.Dw * c) / (2 * c)) * MM, -b.re * MM)


def crosscheck_cases() -> list[dict]:
    """The cross-check cases of ``t4_crosscheck.md``: ``name``, ``contacts`` (library contacts), ``hand`` (their
    ``(r1, r2)`` by hand, same order), ``judged`` (per contact: the element runs at ``alpha_0``, SB-48, else RECORD) and ``refusals`` (name -> callable that must raise ValueError)."""
    cases = []

    def bearing_case(name, bearing, alphas):
        cs, hand, judged = [], [], []
        for a in alphas:
            for c in bearing_contacts(bearing, load=BALL_LOAD_N, alpha=a):
                cs.append(c)
                hand.append(hand_radii(bearing, c.labels["race"], a))
                judged.append(abs(a - bearing.alpha_0) <= 1e-12)
        return {"name": name, "contacts": cs, "hand": hand, "judged": judged, "refusals": {}}

    d6210, d6210_s = deep_groove_6210(0.0), deep_groove_6210(0.015)
    acbb25, acbb40 = angular_contact_7210(25.0), angular_contact_7210(40.0)
    cases += [bearing_case("6210 s 0", d6210, (0.0, math.radians(10.0))),
              bearing_case("6210 s 0.015 mm", d6210_s, (d6210_s.alpha_0, math.radians(17.954))),
              bearing_case("ACBB 25 deg", acbb25, (acbb25.alpha_0, math.radians(27.489))),
              bearing_case("ACBB 40 deg", acbb40, (acbb40.alpha_0,))]
    # X3 judges AxisForge as written: its own contact_surfaces is called, not the library (which refuses first)
    cases[2]["refusals"] = {"ACBB 25 deg relieved side -5 deg": lambda: acbb25.family.contact_surfaces(
        acbb25, "inner", math.radians(-5.0))}
    roller = hamrock_crb()
    cs = bearing_contacts(roller, load=BALL_LOAD_N * 10)
    cases.append({"name": "NU 10 x 10", "contacts": cs, "hand": [hand_radii(roller, c.labels["race"]) for c in cs], "judged": [True] * len(cs),
                  "refusals": {"NU 10 x 10 roller angle 0.1 rad": lambda: roller.family.contact_surfaces(
                      roller, "inner", 0.1)}})
    for name, pair in (("FZG C40 C", build_pair("C40")), ("FZG H501 C", build_pair("H501")),
                       ("internal 24/-60 C", internal_pair())):
        dy1 = 2.0 * math.hypot(pair.T1C, pair.gear1.rb)
        cs = gear_contacts(pair, points={"C": dy1}, driver="gear1", load=LINE_LOAD_N_PER_M, E=(GEAR_E_MPA,) * 2,
                           nu=(GEAR_NU,) * 2)
        cases.append({"name": name, "contacts": cs, "hand": [hand_radii(pair, "C")], "judged": [True], "refusals": {}})
    return cases
