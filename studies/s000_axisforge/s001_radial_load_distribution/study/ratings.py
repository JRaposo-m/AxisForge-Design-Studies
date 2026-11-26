"""Basic load ratings C (dynamic) and C0 (static) of a radial bearing, by the source the level declares.

A level declares ``C_source`` and ``C0_source`` (``_base.Level``), one of:

- ``input``: the value given in the case dict (``C_N``, ``C0_N``).
- ``axisforge``: C is ``Bearing.C`` (``family.dynamic_capacity``: ISO/TR 1281-1 clause 6 formulae, Formulae
  (13)-(15) balls, (33)-(34) rollers, WITHOUT the rating factor b_m and with cos(alpha_0) of the initial contact
  angle, see the AxisForge ``PointContactCapacityRadial`` Warnings). C0 does not exist in AxisForge (every
  ``C0`` property raises, ISO 76 not implemented, OPEN R5-40): declaring it raises here.
- ``study``: the formulas of this module (:func:`c_study`, :func:`c0_study`), at the NOMINAL contact angle of a
  radial deep groove or cylindrical roller bearing, alpha = 0 (ISO 281, ISO 76), so the rating of a geometry
  does not change with its clearance. C0 of balls is computed with the rating steel ``RATING_STEEL`` (207 GPa),
  the steel the constants of ISO 76 / Harris Eqs 9.6-9.9 carry, not with the study steel of ``common`` (210 GPa,
  used for the physics): ``Q_lim`` goes as ``1 / E*^2``, so the study steel would lower C0 by ``(207/210)^2``.

The declared source is the one used; if it gives no value for a case, :func:`rating` raises (case id, source).
No fallback to another source. A level may compute the declared value once per bearing and pass it in the case
(``C_declared_N`` / ``C0_declared_N``; N1: the C0 that also sets the load). The other sources are recorded
beside it as a cross-check only (:func:`ratings`). Units: mm, N, MPa.
"""
from __future__ import annotations

import math

from axisforge.core.machine_elements.bearings.contact_models.iso16281 import PointContactStiffness
from axisforge.core.machine_elements.bearings.families.capacity import (LineContactCapacityRadial,
                                                                       PointContactCapacityRadial)
from scipy.special import ellipe

from ._base import RATING_SOURCES, Level

# Rating factor b_m for contemporary bearings: Harris 2007 vol. 1 Sec. 11.7, Eq. 11.172 and Table 11.11 (PDF
# p. 257, vault 06_Library/bearings/_pdf/Harris2007_vol1_EssentialConcepts.pdf), quoting ISO 281: "radial ball
# (except filling slot and self-aligning types)" 1.3, "radial cylindrical roller" 1.1.
B_M = {"ball": 1.3, "roller": 1.1}
# Contact stress at the centre of the most loaded contact that gives a permanent deformation 0.0001 D_w:
# Harris 2007 vol. 1 Table 9.1 (PDF p. 194, ISO 76): "other ball bearings" 4200 MPa, "roller bearings" 4000 MPa.
P_LIMIT_MPA = {"ball": 4200.0, "roller": 4000.0}
# Steel of the ratings: E 207 GPa, nu 0.3, the values inside the constants of Harris 2007 vol. 1 Eqs 9.6-9.9
# (re-derived in the review of 2026-11-26: 23.8 balls, 44 rollers). Only C0 of balls is computed with it.
RATING_STEEL = {"E_MPA": 207_000.0, "nu": 0.3}


def q_limit_ball(bearing) -> tuple[float, float]:
    """Ball load ``(Q_i, Q_e)`` [N] that gives the Hertz pressure ``P_LIMIT_MPA["ball"]`` at the inner / outer contact.

    Material: ``RATING_STEEL`` (207 GPa, 0.3) for both bodies, not the bearing's (module docstring).
    Geometry of the AxisForge bearing at the nominal contact angle 0 (``gamma = D_w / D_pw``): AxisForge's
    ``PointContactStiffness`` (ISO/TS 16281:2008 4.2.1) gives the curvature sum ``Sum rho`` (Eqs (5)-(6)) and the
    ellipse axis ratio ``chi = a/b`` (root of Eq. (2) for ``F(rho)``, Eqs (7)-(8)), the same quantities that give
    ``cp``. Hertz with them (Hamrock and Brewe 1983, the exact form; Harris 2007 vol. 1 Eqs 6.39-6.40, PDF p. 128)::

        a b = (36 chi E(m)^2 Q^2 / (pi^2 E'^2 Sum rho^2))^(1/3),  m = 1 - 1/chi^2,  E' = 2 E* = E / (1 - nu^2)
        p_max = 3 Q / (2 pi a b)                                     (Harris Eq. 6.47, PDF p. 131)

    ``p_max`` grows as ``Q^(1/3)``, so ``Q_lim = (2 pi c p_lim / 3)^3`` with ``a b = c Q^(2/3)``. Checked against
    r02 ``hertz`` (SlipPY ``hertz_full``) in the tests. For a deep groove bearing the inner contact governs.
    """
    g = bearing.Dw / bearing.Dpw
    E, nu = RATING_STEEL["E_MPA"], RATING_STEEL["nu"]
    k = PointContactStiffness(bearing.Dw, bearing.Dpw, g, bearing.ri, bearing.re, 0.0, E, E, nu, nu)
    e_prime = E / (1.0 - nu ** 2)                       # Hamrock's E' of the formula above, rating steel
    out = []
    for chi, rho in ((k.chi_inner, k.curvature_sum_inner), (k.chi_outer, k.curvature_sum_outer)):
        c = (36.0 * chi * ellipe(1.0 - 1.0 / chi ** 2) ** 2 / (math.pi ** 2 * e_prime ** 2 * rho ** 2)) ** (1 / 3)
        out.append((2.0 * math.pi * c * P_LIMIT_MPA["ball"] / 3.0) ** 3)
    return out[0], out[1]


def c_study(kind: str, bearing) -> float:
    """Basic dynamic radial load rating C [N], ISO 281 form with b_m, nominal contact angle 0.

    Balls: ``C_r = b_m f_c (i cos a)^0.7 Z^(2/3) D_w^1.8`` (``D_w <= 25.4`` mm; above it ``3.647 ... D_w^1.4``);
    rollers: ``C_r = b_m f_c (i L_we cos a)^(7/9) Z^(3/4) D_we^(29/27)`` (Harris 2007 vol. 1 Eqs 11.172, 11.176,
    PDF pp. 257-258). ``b_m`` of Table 11.11 (``B_M``). TO CHECK: ISO 281:2007 is not in the vault, so ``f_c`` is
    not read from its tables: it is AxisForge's ``f_c`` formula (ISO/TR 1281-1 Formulae (15), (34), from which the
    ISO 281 tables are computed), called with ``alpha_0 = 0`` and ``gamma = D_w / D_pw``. Hence ``C_study`` is
    ``b_m`` times AxisForge's ``Cr`` of the nominal geometry.
    """
    if kind == "ball":
        calc = PointContactCapacityRadial(Z=bearing.Z, Dw=bearing.Dw, alpha_0=0.0, ri=bearing.ri, re=bearing.re,
                                          gamma=bearing.Dw / bearing.Dpw, reduction_factor=bearing.reduction_factor,
                                          i=bearing.i)
    else:
        calc = LineContactCapacityRadial(Z=bearing.Z, Dwe=bearing.Dwe, Lwe=bearing.Lwe, alpha_0=0.0,
                                         gamma=bearing.Dwe / bearing.Dpw, lambda_v=bearing.lambda_v,
                                         n_s=bearing.n_s, i=bearing.i)
    return float(B_M[kind] * calc.Cr)


def c0_study(kind: str, bearing) -> float:
    """Basic static radial load rating C0 [N], Harris 2007 vol. 1 Sec. 9.3 (PDF p. 194), nominal contact angle 0.

    Balls: Eq. 9.5, ``C_s = 0.2 i Z Q_max cos a``, the ``F_r`` at which Eq. 7.24 (``Q_max = 5 F_r / (i Z cos a)``)
    loads the most loaded ball to ``Q_lim``, the load that gives 4200 MPa (Table 9.1) at the governing contact
    (:func:`q_limit_ball`, min of inner and outer, rating steel 207 GPa); this is Eqs 9.6 / 9.7 with the Hertz terms of the actual
    geometry. Rollers: Eq. 9.9 (ISO 76, 4000 MPa), ``C_s = 44 (1 - gamma) i L_we Z D_we cos a`` with
    ``gamma = D_we cos a / D_pw`` [N, mm].
    """
    if kind == "ball":
        return float(0.2 * bearing.i * bearing.Z * min(q_limit_ball(bearing)))
    g = bearing.Dwe / bearing.Dpw
    return float(44.0 * (1.0 - g) * bearing.i * bearing.Lwe * bearing.Z * bearing.Dwe)


def q_lim(kind: str, bearing) -> float:
    """Element load ``Q_lim`` [N] of the static rating: the most loaded element at the rating's stress limit.

    Balls: ``min(q_limit_ball)`` (4200 MPa at the governing contact). Rollers: Eq. 9.9 through Eq. 9.5,
    ``Q_lim = C0 / (0.2 i Z)`` with C0 of :func:`c0_study`: the total roller load at which the line-contact model
    of the rating reaches 4000 MPa; with the ISO profile of the AxisForge roller the actual peak pressure is not a
    function of ``Q`` alone. Independent of the declared C0 source: rule A4 compares the solver's ``Q_max`` with it.
    """
    if kind == "ball":
        return float(min(q_limit_ball(bearing)))
    return c0_study(kind, bearing) / (0.2 * bearing.i * bearing.Z)


def source_text(which: str, source: str, kind: str) -> str:
    """The recorded name of a rating source: the key and what it computes (``C_source``, ``C0_source``)."""
    if source == "input":
        return "input (case)"
    if source == "axisforge":
        return "axisforge (ISO/TR 1281-1, no b_m, cos alpha_0)"
    if which == "C":
        return "study (ISO 281, Harris 11.172)"
    return "study (Harris 9.5, Hertz 4200 MPa, 207 GPa)" if kind == "ball" else "study (Harris 9.9, 4000 MPa)"


def rating(which: str, source: str, kind: str, bearing, case: dict, case_id: str = "") -> float:
    """The rating ``which`` ("C" / "C0") [N] from the declared ``source``; raises when that source has no value."""
    if source not in RATING_SOURCES:
        raise ValueError(f"{case_id}: rating source {source!r} not in {RATING_SOURCES}")
    if source == "input":
        if case.get(f"{which}_N") is None:
            raise ValueError(f"{case_id}: {which} declared from 'input' but the case has no {which}_N")
        return float(case[f"{which}_N"])
    if source == "axisforge":
        if which == "C0":
            raise NotImplementedError(f"{case_id}: C0 from 'axisforge' does not exist (ISO 76 not in AxisForge, "
                                      "OPEN R5-40)")
        return float(bearing.C)
    return c_study(kind, bearing) if which == "C" else c0_study(kind, bearing)


def _gives_value(which: str, source: str, case: dict) -> bool:
    """Whether ``source`` has ``which`` for this case: ``input`` needs ``<which>_N``; C0 never from ``axisforge``."""
    if source == "input":
        return case.get(f"{which}_N") is not None
    return not (source == "axisforge" and which == "C0")


def ratings(level: Level, kind: str, bearing, case: dict, case_id: str = "") -> dict:
    """Case fields of the ratings: ``C_N, C_source, C0_N, C0_source`` (declared, used) and the cross-check.

    The declared value is ``case["<X>_declared_N"]`` when the level computed it (N1), else :func:`rating`;
    ``C_source`` / ``C0_source`` are recorded as :func:`source_text`. Cross-check (recorded, never used): for every
    OTHER source that has a value (:func:`_gives_value`; any other error raises), ``<X>_<source>_N`` and
    ``<X>_<source>_over_declared``. Always recorded, for the rules: ``C_iso281_N`` (:func:`c_study`, the C of
    rule A2 whatever the declared source) and ``Q_lim_N`` (:func:`q_lim`, rule A4).
    """
    out = {}
    for which, declared in (("C", level.C_source), ("C0", level.C0_source)):
        value = case.get(f"{which}_declared_N")
        if value is None:
            value = rating(which, declared, kind, bearing, case, case_id)
        out.update({f"{which}_N": float(value), f"{which}_source": source_text(which, declared, kind)})
        for other in RATING_SOURCES:
            if other == declared or not _gives_value(which, other, case):
                continue
            v = rating(which, other, kind, bearing, case, case_id)
            out.update({f"{which}_{other}_N": v, f"{which}_{other}_over_declared": v / value})
    out.update(C_iso281_N=c_study(kind, bearing), Q_lim_N=q_lim(kind, bearing))
    return out
