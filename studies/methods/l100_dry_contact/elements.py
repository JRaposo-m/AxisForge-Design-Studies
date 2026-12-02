"""AxisForge machine element -> library contact: the load, the material and the labels that AxisForge's geometry does not carry.

The geometry of a contact is AxisForge's (``family.contact_surfaces`` for a rolling element on a raceway,
``family.flank_surfaces`` for two gear flanks: bodies and :class:`axisforge.core.machine_elements.Contact`, in mm, no load,
no material; D3, D4, D5). What a SlipPY solve needs besides it is read here from the element and its result, once:

* the load of the contact: the element load ``Q_j`` of an ISO/TS 16281 result (a roller: the load per unit length, or per
  lamina ``q_jk``), a load given by hand, or the load per unit length of a gear line from AxisForge's load sharing;
* the elastic constants of the two bodies, from the element's own AxisForge material (a bearing's ``e1, e2, nu1, nu2``, a
  gear's registered material, or values given for a gear without one), checked and in Pa (:class:`.surfaces.Solid`);
* the labels that identify the contact in a record (race, element index, azimuth, lamina; gear point, path position,
  sliding, flank ends).

:class:`ElementContact` is the plain record a study holds: geometry, load, materials, label, labels. Units: AxisForge
mm, N, MPa in; the load in N (point) or N/m (line) and E in Pa out (the geometry stays in mm, converted by
:func:`.hertz_tools.hertz` and :func:`.surfaces.surface_pair`).

References
----------
ISO/TS 16281:2008 (4.2.2 Eqs. (13)-(15), 5.2.2, 5.2.3: element and lamina loads), through AxisForge
``BearingResult`` rows; ISO 21771:2007 4.3, 5.4.5.3, 5.6 through AxisForge ``CylindricalFamily.pair_values_at``,
``path_points`` and ``axisforge.solvers.machine_elements.gears.contact.load_sharing``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from axisforge.core.machine_elements import Contact, SweptCircleBody
from axisforge.core.machine_elements.bearings.families.family import (AngularContactFamily, CylindricalRollerFamily,
                                                                       DeepGrooveBallFamily)
from axisforge.core.machine_elements.gears.cylindrical import CylindricalFamily
from axisforge.core.materials import available_materials, get_material
from axisforge.outputs.solvers.bearings.load_distribution.load_distribution_results import wrap_angle
from axisforge.solvers.machine_elements.gears.contact import load_sharing

from .hertz_tools import MM
from .static import Kinematics
from .surfaces import Solid

__all__ = ["ElementContact", "contact_of", "bearing_contacts", "gear_contacts"]

_MPA = 1e6                                       # [Pa/MPa]
# the elastic constants AxisForge only stores on a bearing assembled with contact=ContactAnalysis.ISO16281
_MATERIAL = ("e1", "e2", "nu1", "nu2")
_BEARING_FAMILIES = (DeepGrooveBallFamily, AngularContactFamily, CylindricalRollerFamily)


@dataclass(frozen=True, eq=False, kw_only=True)
class ElementContact:
    """One contact of a study: AxisForge geometry with the load, the materials and the labels of the contact.

    Parameters
    ----------
    geometry : axisforge.core.machine_elements.Contact
        The undeformed contact (mm, 1/mm): bodies, ``kappa_max``, ``kappa_min``, ``psi``, ``line``, ``end_distances()``.
    load : float
        Normal load: [N] for a point contact, per unit length [N/m] for a line contact; positive and finite.
    materials : (Solid, Solid)
        Elastic constants of body 1 and body 2 [Pa, -].
    label : str, optional
        Identifier used in error messages, file names and records.
    kind : str, optional
        What the contact is (the AxisForge family class name, or a case's own word); a record column.
    labels : dict, optional
        Identification columns of the record, in order (race, element index, azimuth ...; gear point, ...). A
        ``"kinematics"`` entry (a :class:`.static.Kinematics` or None) adds the four speed columns to the record.

    Raises
    ------
    ValueError
        If the load is not positive and finite.
    """

    geometry: Contact
    load: float
    materials: tuple[Solid, Solid]
    label: str = ""
    kind: str = ""
    labels: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (self.load > 0 and math.isfinite(self.load)):
            raise ValueError(f"Contact {self.label!r}: load must be positive and finite, got {self.load}")


def contact_of(r1, r2, load: float, *, E: float, nu: float, angle: float = 0.0, line: bool = False,
               label: str = "") -> ElementContact:
    """Two bodies of one material given by their radii [m], under ``load``, unsolved: the validation cases' and the
    tests' contact (no machine element).

    Parameters
    ----------
    r1, r2 : float or (float, float)
        Signed principal radii [m] of body 1 and body 2 (a number: a sphere; ``(r_x, r_y)``; ``math.inf`` flat). The
        AxisForge bodies are in mm: divided by ``MM`` here (the one conversion of radii given in SI).
    load : float
        [N] (a point contact), [N/m] (a line contact).
    E, nu : float
        Young's modulus [Pa] and Poisson's ratio of both bodies.
    angle : float
        Angle of body 2 from body 1 [rad].
    line : bool
        A line contact (``kind`` ``"LineContact"``) or a point contact (``"PointContact"``).

    Returns
    -------
    ElementContact
        Both bodies in mm, ``load`` as given, the two ``Solid`` of ``E``, ``nu``; ``labels`` empty.

    Raises
    ------
    ValueError
        As :class:`ElementContact` (the load), :class:`.surfaces.Solid` (``E``, ``nu``) and the checks of the AxisForge
        bodies and contact.
    """
    def body(r):
        return SweptCircleBody(r=r / MM if np.ndim(r) == 0 else tuple(v / MM for v in r))

    return ElementContact(geometry=Contact(body1=body(r1), body2=body(r2), angle=angle, line=line), load=load,
                          materials=(Solid(E=E, nu=nu), Solid(E=E, nu=nu)), label=label,
                          kind="LineContact" if line else "PointContact")


# ---- bearings

def _loads(bearing, result, *, line, load, alpha, elements, row):
    """The elements to build: ``(row_result, [(fields, Q [N]), ...])``.

    With ``load``: one item, no element index, ``alpha_rad`` = ``alpha`` or the family angle ``alpha_0``, ``row_result``
    None. With ``result`` (ISO/TS 16281): one item per selected loaded element of the row, with its ``Q_j``, ``alpha_j``,
    ``phi_j`` (wrapped to [-pi, pi) as the AxisForge element records) and, from a ``BearingResult``, ``phi_j_global``.

    ``result`` may be what AxisForge returns: one value of the dict of ``SolverBase.solve`` (its ``load_distribution`` is
    read), the ``BearingResult`` of ``solve_contact``, or one row of it. A ``BearingResult`` must be converged (``ok``;
    AxisForge does not enforce it) and, when both carry a label, belong to ``bearing``. A bare row carries neither flag
    nor label and is taken as given. The row must be of the family's kind (point or line).
    """
    if (result is None) == (load is None):
        raise ValueError("give either result (ISO/TS 16281) or load, not both")
    if result is None:
        if row != 0:
            raise ValueError("row applies to result= only")
        return None, [({"alpha_rad": float(bearing.alpha_0 if alpha is None else alpha)}, float(load))]
    if alpha is not None:
        raise ValueError("alpha applies to load= only; with result= the solved alpha_j is used")
    result = getattr(result, "load_distribution", result)   # BearingAnalysisResult -> BearingResult
    if hasattr(result, "rows"):
        if not result.ok:
            raise ValueError(f"result {result.label!r} is not converged (ok=False, residual {result.residual:.3g} N)")
        if result.label and bearing.label and result.label != bearing.label:
            raise ValueError(f"result {result.label!r} is not of bearing {bearing.label!r}")
        if not 0 <= row < len(result.rows):
            raise ValueError(f"row {row} is not a row of result {result.label!r} ({len(result.rows)} row(s))")
        phi_global, row_result = result.phi_j_global(row), result.rows[row]
    else:
        if row != 0:
            raise ValueError("row applies to a BearingResult; a single row object was given")
        phi_global, row_result = None, result
    if row_result.IS_LINE_CONTACT != line:
        raise ValueError(f"the result row is a {'line' if row_result.IS_LINE_CONTACT else 'point'} contact row, "
                         f"{type(bearing.family).__name__} a {'line' if line else 'point'} contact")
    Q = row_result.Q_j
    if elements in ("loaded", "max"):
        if not np.any(Q > 0.0):
            raise ValueError(f"elements={elements!r}: no loaded element in the row (every Q_j <= 0)")
        js = np.flatnonzero(Q > 0.0) if elements == "loaded" else [np.argmax(Q)]
    else:
        if not all(0 <= j < len(Q) for j in elements):
            raise ValueError(f"elements {list(elements)} must be indices in [0, {len(Q)}) of the row")
        js = [j for j in elements if Q[j] > 0.0]               # unloaded elements of a list are skipped
    phi = wrap_angle(row_result.phi_j)
    return row_result, [({"row": row, "j": int(j), "phi_rad": float(phi[j]),
                          "phi_global_rad": None if phi_global is None else float(phi_global[j]),
                          "alpha_rad": float(row_result.alpha_j[j])}, float(Q[j])) for j in js]


def bearing_contacts(bearing, result=None, *, load: float | None = None, alpha: float | None = None,
                     races=("inner", "outer"), elements="loaded", row: int = 0,
                     laminae: bool = False) -> list[ElementContact]:
    """Contacts of one AxisForge single-row bearing: a rolling element on a raceway, one per element and race.

    The geometry is ``bearing.family.contact_surfaces(bearing, race, alpha_rad)`` (the raceway at the element's angle, its
    groove fixed in the ring, ISO/TS 16281 Eqs. (13)-(15); a ball on a groove, a roller on a cylinder), a point contact
    for the ball families (deep groove, angular contact), a line contact along y for the cylindrical roller family. Inner
    and outer contacts of an element carry the same load and angle (AxisForge has no centrifugal or gyroscopic term).

    Two ways to give the load: ``result`` (the ISO/TS 16281 result: each selected element gives its ``Q_j`` and operating
    angle ``alpha_j``) or ``load`` (one contact per race, no element index; ``alpha`` optional, default ``alpha_0``). A
    roller's load is per unit length: the mean ``Q_j / Lwe`` [N/m], or with ``laminae=True`` one contact per loaded lamina
    (``q_jk / (Lwe / n_s)``, ISO/TS 16281 5.2.2).

    Parameters
    ----------
    bearing : axisforge Bearing
        Assembled single-row deep groove, angular contact or cylindrical roller bearing with the elastic constants
        (``contact=ContactAnalysis.ISO16281``).
    result : BearingAnalysisResult, BearingResult or a row, optional
    load : float, optional
        Element normal load ``Q`` [N] when no ``result`` is given.
    alpha : float, optional
        Contact angle [rad] with ``load`` (ball families only; refused for rollers: their raceway has no angle).
    races : sequence of {"inner", "outer"}
    elements : "loaded" | "max" | sequence of int
        Which elements (with ``result``); unloaded elements in a list are skipped.
    row : int
        Row of the result.
    laminae : bool
        Roller with ``result``: one contact per loaded lamina instead of the mean over the roller.

    Returns
    -------
    list of ElementContact
        Element by element (lamina by lamina), races in the order given. ``label`` ``"<bearing label or designation>_<race>"``
        plus ``_e<j>`` and ``_l<k>`` with a result; ``labels`` ``race, alpha_rad, row, j, phi_rad, phi_global_rad`` (a roller
        also ``k, x_mm``), None where not given; ``kind`` the AxisForge family class name.

    Raises
    ------
    TypeError
        If the bearing is not of one of the three families.
    NotImplementedError
        If the bearing has more than one row (``i != 1``): AxisForge's ISO/TS 16281 solve ignores ``i``.
    ValueError
        As :func:`_loads`; if the bearing has no elastic constants; ``alpha`` for a roller; ``laminae`` without ``result`` or
        for a ball; an angular contact angle on the relieved side (``alpha * alpha_0 <= 0``: an axial load against the
        contact angle, which a single-row angular contact bearing does not carry; AxisForge solves a symmetric groove);
        a point contact whose principal axes are not on the contact axes (``psi != 0``); and the checks of the AxisForge
        bodies and contact.

    Notes
    -----
    ``alpha_j`` is taken as the inner ring's own angle also under tilt (OPEN SB-53). AxisForge's ``Q_j`` comes from its
    contact constant ``c_p`` at ``alpha_0`` (R-019) while the bodies are at ``alpha_j``: the stiffnesses differ slightly.
    A roller's mean line load understates the peak under tilt or edge load: use ``laminae=True``; the bodies are straight
    (the lamina loads include the ISO/TS 16281 roller profile, the bodies do not).
    """
    family = type(bearing.family)
    if family not in _BEARING_FAMILIES:
        raise TypeError(f"bearing_contacts takes a deep groove, angular contact or cylindrical roller bearing, got "
                        f"{family.__name__} (bearing {bearing.label or bearing.designation!r})")
    line = family is CylindricalRollerFamily
    if bearing.i != 1:
        raise NotImplementedError(f"bearing_contacts: a {bearing.i}-row bearing is not translated (AxisForge's ISO/TS "
                                  "16281 solve ignores i: one row of elements carries the whole load)")
    if line and alpha is not None:
        raise ValueError("alpha has no effect on a cylindrical roller raceway (radius independent of the angle)")
    if laminae and (result is None or not line):
        raise ValueError("laminae applies to a cylindrical roller bearing with result= only")
    # rolling element and raceway constants (MPa -> Pa): AxisForge stores them only on a bearing assembled with contact
    if not all(hasattr(bearing, a) for a in _MATERIAL):
        raise ValueError(f"{family.__name__}: the bearing has no elastic constants; assemble it "
                         "with contact=ContactAnalysis.ISO16281 and e1, e2, nu1, nu2")
    solids = Solid(E=bearing.e1 * _MPA, nu=bearing.nu1), Solid(E=bearing.e2 * _MPA, nu=bearing.nu2)
    row_result, items = _loads(bearing, result, line=line, load=load, alpha=alpha, elements=elements, row=row)
    if family is AngularContactFamily:
        wrong_side = [f.get("j") for f, _ in items if not f["alpha_rad"] * bearing.alpha_0 > 0]
        if wrong_side:
            raise ValueError(f"AngularContactFamily: contact angle on the relieved side (alpha * alpha_0 <= 0; "
                             f"element(s) {wrong_side}): an axial load against the contact angle, which a single-row "
                             "angular contact bearing does not carry (AxisForge solves a symmetric groove)")
    Lwe_m = bearing.Lwe * MM if line else math.nan                   # [m], whole roller
    out = []
    for fields, Q in items:
        if line and laminae:
            j, lamina_m = fields["j"], Lwe_m / row_result.n_s        # [m], equal laminae
            parts = [({**fields, "k": int(k), "x_mm": float(row_result.x_k[k])},
                      float(row_result.q_jk[j, k]) / lamina_m) for k in np.flatnonzero(row_result.q_jk[j] > 0.0)]
        else:
            parts = [(fields, Q / Lwe_m if line else Q)]             # roller: mean load per unit length [N/m]
        for part, w in parts:
            for race in races:
                body1, body2 = bearing.family.contact_surfaces(bearing, race, part["alpha_rad"])
                geometry = Contact(body1=body1, body2=body2, angle=0.0, line=line)
                # a point contact must have its minor semi-axis along rolling (more curved across than along otherwise)
                if not line and geometry.psi != 0.0:
                    raise ValueError(f"bearing_contacts: psi = 0 expected (principal axes on the contact axes, minor "
                                     f"semi-axis along rolling), got psi = {geometry.psi} rad")
                suffix = "".join(f"_{tag}{part[key]}" for key, tag in (("j", "e"), ("k", "l")) if key in part)
                labels = {"race": race, "alpha_rad": None, "row": None, "j": None, "phi_rad": None,
                          "phi_global_rad": None, **({"k": None, "x_mm": None} if line else {}), **part}
                out.append(ElementContact(geometry=geometry, load=w, materials=solids, kind=family.__name__,
                                          label=f"{bearing.label or bearing.designation}_{race}{suffix}",
                                          labels=labels))
    return out


# ---- gears

def _gear_solids(pair, tag: str, E, nu) -> tuple[list[Solid], list[str]]:
    """Constants and their source per gear: the registered AxisForge material, or the values given for a gear without
    one (``E`` [MPa], ``nu``)."""
    for key, value in (("E", E), ("nu", nu)):
        if value is not None and not (isinstance(value, (tuple, list)) and len(value) == 2):
            raise ValueError(f"{tag}: {key} must be (gear1, gear2), each a value or None, got {value!r}")
    E, nu = (None, None) if E is None else tuple(E), (None, None) if nu is None else tuple(nu)
    solids, source = [], []
    for i, name in enumerate(("gear1", "gear2")):
        material_id = getattr(pair, name).material_id
        given = E[i] is not None or nu[i] is not None
        if material_id != "" and material_id in available_materials():
            if given:
                raise ValueError(f"{tag}: {name} has material_id {material_id!r}; "
                                 "E and nu are given only for a gear without one")
            material = get_material(material_id)
            solids.append(Solid(E=material.E * _MPA, nu=material.poisson_ratio))
            source.append(material_id)
        else:
            if E[i] is None or nu[i] is None:
                raise ValueError(f"{tag}: {name} has no AxisForge material (material_id {material_id!r} "
                                 "empty or not registered) and E, nu are not given for it")
            solids.append(Solid(E=E[i] * _MPA, nu=nu[i]))
            # an id that AxisForge does not have stays visible
            source.append("given" if material_id == "" else f"given:{material_id}")
    return solids, source


def gear_contacts(pair, *, points="path", driver: str, F_bn_N: float | None = None, load: float | None = None,
                  n1_rpm: float | None = None, E=None, nu=None, label: str | None = None) -> list[ElementContact]:
    """Contacts of an AxisForge cylindrical pair at points of the path of contact: two involute flanks, a line contact.

    The geometry at the point of the path where the flank of gear 1 has diameter ``dy1`` is
    ``pair.family.flank_surfaces(pair, g_y)`` (``g_y`` from ``pair_values_at``), pressed by a load per unit length. At a
    given ``dy1`` the radii, position, load share and load per unit length do not depend on which gear drives; the driver
    names the points A..E and gives the sense of the entrainment (``entrainment_sign_x``: -1 with gear 1 driving, +1 with
    gear 2 driving, at every point, external or internal). A helical contact is a mid-face slice (AxisForge
    ``InvoluteFlank``).

    Parameters
    ----------
    pair : GearPair
        AxisForge pair of ``CylindricalFamily`` (the exact class). E and nu of each gear come from its ``material_id``
        registered in ``axisforge.core.materials``, unless given below.
    points : "path", sequence of float, or mapping of str to float
        ``"path"``: the points A..E for ``driver`` (AxisForge ``path_points``, at ``dy1 = 2 sqrt((T1C + g_y)^2 + rb1^2)``).
        Otherwise diameter(s) ``dy1`` of gear 1 [mm] on the path ``2 rA1 <= dy1 <= da1``: a mapping gives the labels, a
        sequence gets ``f"dy1={dy1:.6g}"``.
    driver : {"gear1", "gear2"}
    F_bn_N : float, optional
        Total normal force of the mesh [N], > 0: ``load = F_bn / l_sum`` from ``load_sharing``; ``share``, ``l_mm``,
        ``l_sum_mm``, ``n_pairs`` recorded.
    load : float, optional
        Load per unit length of the contact line [N/m], > 0, the same at every point; the sharing labels are nan. Exactly one
        of ``F_bn_N`` and ``load``.
    n1_rpm : float, optional
        Speed of gear 1 [rpm], > 0, whichever gear drives: fills the ``kinematics`` label (``surface_speeds``).
    E, nu : (value or None, value or None), optional
        Young's modulus [MPa] and Poisson's ratio of gear 1 and gear 2, only for a gear without a registered material.
    label : str, optional
        Prefix of the labels; default ``pair.label`` or ``"gear"``.

    Returns
    -------
    list of ElementContact
        One per point, in the order given; label ``f"{prefix}_{point}"``; ``labels`` point, dy1_mm, dy2_mm, g_y_mm, share,
        l_mm, l_sum_mm, n_pairs, driver, z2, material1, material2, zeta1, zeta2, Kg, kinematics, beta_b_rad, the four flank
        end distances ``d_end_{tip,root}_{1,2}_m`` [m] and ``entrainment_sign_x``.

    Raises
    ------
    TypeError
        If the pair is not of ``CylindricalFamily``.
    ValueError
        If not exactly one of ``F_bn_N`` and ``load`` is given, or it is not positive and finite; ``driver`` unknown;
        ``points`` a string other than "path"; a label with ``:`` (it goes into file names); the path starts beyond T1
        (``T1A < 0``); a ``dy1`` off the path; the material errors; and the checks of the AxisForge flanks and contact (a
        point beyond T2 of an external pair).
    """
    tag = label or pair.label or "gear"
    if type(pair.family) is not CylindricalFamily:
        raise TypeError(f"gear_contacts takes a {CylindricalFamily.__name__} pair, got {type(pair.family).__name__} "
                        f"(pair {tag!r})")
    if driver not in ("gear1", "gear2"):
        raise ValueError(f"{tag}: driver must be 'gear1' or 'gear2', got {driver!r}")
    if (F_bn_N is None) == (load is None):
        raise ValueError(f"{tag}: give either F_bn_N or load, not both")
    for key, value in (("F_bn_N", F_bn_N), ("load", load)):
        if value is not None and not (value > 0 and math.isfinite(value)):
            raise ValueError(f"{tag}: {key} must be positive and finite, got {value}")
    if isinstance(points, str):
        if points != "path":
            raise ValueError(f"{tag}: points must be 'path', diameters dy1 or a mapping label -> dy1, got {points!r}")
        rb1 = pair.gear1.rb
        points = {k: float(2.0 * math.hypot(pair.T1C + g_y, rb1))
                  for k, g_y in CylindricalFamily.path_points(pair, driver).items()}
    if isinstance(points, Mapping):
        labels, diameters = list(points), [float(v) for v in points.values()]
    else:
        diameters = [float(v) for v in np.atleast_1d(points)]
        labels = [f"dy1={d:.6g}" for d in diameters]
    bad = [lab for lab in labels if ":" in lab]
    if bad:
        raise ValueError(f"{tag}: point labels go into file names, no ':' (NTFS stream): {bad}")
    # OPEN SB-59: the dy1 input folds a point beyond T1 onto its mirror: refused for the whole pair
    if pair.T1A < 0.0:
        raise ValueError(f"{tag}: the path starts beyond the base-tangent point T1 (T1A = {pair.T1A:.6g} mm < 0): "
                         "a pair assembled with check=False is not translated")
    solids, source = _gear_solids(pair, tag, E, nu)

    values = CylindricalFamily.pair_values_at(pair, np.asarray(diameters), n1_rpm)
    g_y = values["g_y_mm"]                     # signed position on the path, + toward the tip of gear 1
    # on the path: distance from the stored A within [0, AE], with the end tolerance of load_sharing (1e-9 p_bt);
    # a dy1 below the base circle gives nan and fails too
    s, tol = g_y + pair.AC, 1e-9 * pair.gear1.pbt
    for lab, d, s_i in zip(labels, diameters, s):
        if not -tol <= s_i <= pair.AE + tol:
            raise ValueError(f"{tag}_{lab}: dy1 = {d} mm is off the path [{2.0 * pair.rA1:.6g}, "
                             f"{pair.gear1.da:.6g}] mm (2 rA1 to da1)")
    sharing = load_sharing(pair, g_y) if F_bn_N is not None else None
    z2 = int(pair.gear2.z)
    out = []
    for i, lab in enumerate(labels):
        flank1, flank2 = pair.family.flank_surfaces(pair, float(g_y[i]))
        geometry = Contact(body1=flank1, body2=flank2, angle=0.0, line=True)
        if sharing is None:
            w, share = load, dict(share=math.nan, l_mm=math.nan, l_sum_mm=math.nan, n_pairs=math.nan)
        else:
            w = F_bn_N / float(sharing["l_sum_mm"][i]) / MM                  # [N/mm] -> [N/m]
            share = dict(share=float(sharing["share"][i]), l_mm=float(sharing["l_mm"][i]),
                         l_sum_mm=float(sharing["l_sum_mm"][i]), n_pairs=int(sharing["n_pairs"][i]))
        kinematics = None if n1_rpm is None else Kinematics(
            **{k: float(values[f"{k}_m_per_s"][i]) for k in ("ue", "vg", "u1", "u2")})
        ends = {key.removesuffix("_mm") + "_m": d * MM for key, d in geometry.end_distances().items()}
        out.append(ElementContact(
            geometry=geometry, load=w, materials=tuple(solids), kind=CylindricalFamily.__name__, label=f"{tag}_{lab}",
            labels=dict(point=lab, dy1_mm=diameters[i], dy2_mm=float(values["dy2_mm"][i]), g_y_mm=float(g_y[i]), **share,
                        driver=driver, z2=z2, material1=source[0], material2=source[1], zeta1=float(values["zeta1"][i]),
                        zeta2=float(values["zeta2"][i]), Kg=float(values["Kg"][i]), kinematics=kinematics,
                        beta_b_rad=pair.gear1.betab, **ends, entrainment_sign_x=-1 if driver == "gear1" else 1)))
    return out
