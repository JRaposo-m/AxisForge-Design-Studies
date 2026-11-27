"""How s001 evaluates a solved case: the load ratings, the application rules and the judge (r03, r02).

- :class:`Ratings`: the basic load ratings C (dynamic) and C0 (static) of a radial bearing from the source the
  family inputs declare (``C_source``, ``C0_source``).
- :class:`Rule`, :class:`Rules`: the application limits A1-A4 of the ratings and of the continuous load integral.
- the judge (module functions): r03 / r02 against one case (:func:`judge`) and the criteria S0, C0-C10, R1, R2 of
  a level (:func:`criteria`); the master curve of derivation D2 (:func:`s_hat_master`, :func:`eps_master`).

A criterion asks whether AxisForge reproduces Harris; a rule asks whether the case lies where an equation of
Harris is meant to be used. Units: AxisForge mm, N, MPa, rad; r03 SI (m, N).
"""
from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import Callable

import numpy as np
from axisforge.core.machine_elements.bearings.contact_models.iso16281 import PointContactStiffness
from axisforge.core.machine_elements.bearings.families.capacity import (LineContactCapacityRadial,
                                                                       PointContactCapacityRadial)
from scipy.optimize import brentq
from scipy.special import ellipe

from studies.r00_analytical_references.r03_load_zone import (ring_load_distribution, ring_roller,
                                                              sjovall_integrals, solve_ring_displacement,
                                                              stribeck_constant)

RATING_SOURCES = ("input", "axisforge", "study")   # declared source of C and C0


# ------------------------------------------------------------------------------------------- ratings
class Ratings:
    """Basic load ratings C (dynamic) and C0 (static) of a radial bearing, by the declared source.

    ``C_source``, ``C0_source`` (the family inputs), one of ``RATING_SOURCES``:

    - ``input``: the value given in the case dict (``C_N``, ``C0_N``).
    - ``axisforge``: C is ``Bearing.C`` (``family.dynamic_capacity``: ISO/TR 1281-1 clause 6 formulae, Formulae
      (13)-(15) balls, (33)-(34) rollers, WITHOUT the rating factor b_m and with cos(alpha_0) of the initial
      contact angle, see the AxisForge ``PointContactCapacityRadial`` Warnings). C0 does not exist in AxisForge
      (every ``C0`` property raises, ISO 76 not implemented, OPEN R5-40): declaring it raises.
    - ``study``: :meth:`c_study`, :meth:`c0_study`, at the NOMINAL contact angle of a radial deep groove or
      cylindrical roller bearing, alpha = 0 (ISO 281, ISO 76), so the rating of a geometry does not change with
      its clearance. C0 of balls is computed with the rating steel ``RATING_STEEL`` (207 GPa), the steel the
      constants of ISO 76 / Harris Eqs 9.6-9.9 carry, not with the study steel (210 GPa, used for the physics):
      ``Q_lim`` goes as ``1 / E*^2``, so the study steel would lower C0 by ``(207/210)^2``.

    The declared source is the one used; if it gives no value for a case, :meth:`rating` raises (case id,
    source). No fallback to another source. A level may compute the declared value once per bearing and pass it
    in the case (``C_declared_N`` / ``C0_declared_N``; N1: the C0 that also sets the load). The other sources are
    recorded beside it as a cross-check only (:meth:`case_fields`). Units: mm, N, MPa.
    """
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

    def __init__(self, kind: str, C_source: str = "study", C0_source: str = "study"):
        for src in (C_source, C0_source):
            if src not in RATING_SOURCES:
                raise ValueError(f"rating source {src!r} not in {RATING_SOURCES}")
        self.kind, self.C_source, self.C0_source = kind, C_source, C0_source

    def q_limit_ball(self, bearing) -> tuple[float, float]:
        """Ball load ``(Q_i, Q_e)`` [N] that gives the Hertz pressure ``P_LIMIT_MPA["ball"]`` at the inner / outer
        contact.

        Material: ``RATING_STEEL`` (207 GPa, 0.3) for both bodies, not the bearing's (class docstring).
        Geometry of the AxisForge bearing at the nominal contact angle 0 (``gamma = D_w / D_pw``): AxisForge's
        ``PointContactStiffness`` (ISO/TS 16281:2008 4.2.1) gives the curvature sum ``Sum rho`` (Eqs (5)-(6)) and
        the ellipse axis ratio ``chi = a/b`` (root of Eq. (2) for ``F(rho)``, Eqs (7)-(8)), the same quantities
        that give ``cp``. Hertz with them (Hamrock and Brewe 1983, the exact form; Harris 2007 vol. 1 Eqs
        6.39-6.40, PDF p. 128)::

            a b = (36 chi E(m)^2 Q^2 / (pi^2 E'^2 Sum rho^2))^(1/3),  m = 1 - 1/chi^2,  E' = 2 E* = E / (1 - nu^2)
            p_max = 3 Q / (2 pi a b)                                     (Harris Eq. 6.47, PDF p. 131)

        ``p_max`` grows as ``Q^(1/3)``, so ``Q_lim = (2 pi c p_lim / 3)^3`` with ``a b = c Q^(2/3)``. Checked
        against r02 ``hertz`` (SlipPY ``hertz_full``) in the tests. For a deep groove bearing the inner contact
        governs.
        """
        g = bearing.Dw / bearing.Dpw
        E, nu = self.RATING_STEEL["E_MPA"], self.RATING_STEEL["nu"]
        k = PointContactStiffness(bearing.Dw, bearing.Dpw, g, bearing.ri, bearing.re, 0.0, E, E, nu, nu)
        e_prime = E / (1.0 - nu ** 2)                       # Hamrock's E' of the formula above, rating steel
        out = []
        for chi, rho in ((k.chi_inner, k.curvature_sum_inner), (k.chi_outer, k.curvature_sum_outer)):
            c = (36.0 * chi * ellipe(1.0 - 1.0 / chi ** 2) ** 2 / (math.pi ** 2 * e_prime ** 2 * rho ** 2)) ** (1 / 3)
            out.append((2.0 * math.pi * c * self.P_LIMIT_MPA["ball"] / 3.0) ** 3)
        return out[0], out[1]

    def c_study(self, bearing) -> float:
        """Basic dynamic radial load rating C [N], ISO 281 form with b_m, nominal contact angle 0.

        Balls: ``C_r = b_m f_c (i cos a)^0.7 Z^(2/3) D_w^1.8`` (``D_w <= 25.4`` mm; above it ``3.647 ... D_w^1.4``);
        rollers: ``C_r = b_m f_c (i L_we cos a)^(7/9) Z^(3/4) D_we^(29/27)`` (Harris 2007 vol. 1 Eqs 11.172, 11.176,
        PDF pp. 257-258). ``b_m`` of Table 11.11 (``B_M``). TO CHECK: ISO 281:2007 is not in the vault, so ``f_c``
        is not read from its tables: it is AxisForge's ``f_c`` formula (ISO/TR 1281-1 Formulae (15), (34), from
        which the ISO 281 tables are computed), called with ``alpha_0 = 0`` and ``gamma = D_w / D_pw``. Hence
        ``C_study`` is ``b_m`` times AxisForge's ``Cr`` of the nominal geometry.
        """
        if self.kind == "ball":
            calc = PointContactCapacityRadial(Z=bearing.Z, Dw=bearing.Dw, alpha_0=0.0, ri=bearing.ri, re=bearing.re,
                                              gamma=bearing.Dw / bearing.Dpw,
                                              reduction_factor=bearing.reduction_factor, i=bearing.i)
        else:
            calc = LineContactCapacityRadial(Z=bearing.Z, Dwe=bearing.Dwe, Lwe=bearing.Lwe, alpha_0=0.0,
                                             gamma=bearing.Dwe / bearing.Dpw, lambda_v=bearing.lambda_v,
                                             n_s=bearing.n_s, i=bearing.i)
        return float(self.B_M[self.kind] * calc.Cr)

    def c0_study(self, bearing) -> float:
        """Basic static radial load rating C0 [N], Harris 2007 vol. 1 Sec. 9.3 (PDF p. 194), nominal contact angle 0.

        Balls: Eq. 9.5, ``C_s = 0.2 i Z Q_max cos a``, the ``F_r`` at which Eq. 7.24 (``Q_max = 5 F_r / (i Z cos
        a)``) loads the most loaded ball to ``Q_lim``, the load that gives 4200 MPa (Table 9.1) at the governing
        contact (:meth:`q_limit_ball`, min of inner and outer, rating steel 207 GPa); this is Eqs 9.6 / 9.7 with
        the Hertz terms of the actual geometry. Rollers: Eq. 9.9 (ISO 76, 4000 MPa),
        ``C_s = 44 (1 - gamma) i L_we Z D_we cos a`` with ``gamma = D_we cos a / D_pw`` [N, mm].
        """
        if self.kind == "ball":
            return float(0.2 * bearing.i * bearing.Z * min(self.q_limit_ball(bearing)))
        g = bearing.Dwe / bearing.Dpw
        return float(44.0 * (1.0 - g) * bearing.i * bearing.Lwe * bearing.Z * bearing.Dwe)

    def q_lim(self, bearing) -> float:
        """Element load ``Q_lim`` [N] of the static rating: the most loaded element at the rating's stress limit.

        Balls: ``min(q_limit_ball)`` (4200 MPa at the governing contact). Rollers: Eq. 9.9 through Eq. 9.5,
        ``Q_lim = C0 / (0.2 i Z)`` with C0 of :meth:`c0_study`: the total roller load at which the line-contact
        model of the rating reaches 4000 MPa; with the ISO profile of the AxisForge roller the actual peak pressure
        is not a function of ``Q`` alone. Independent of the declared C0 source: rule A4 compares the solver's
        ``Q_max`` with it.
        """
        if self.kind == "ball":
            return float(min(self.q_limit_ball(bearing)))
        return self.c0_study(bearing) / (0.2 * bearing.i * bearing.Z)

    def source_text(self, which: str, source: str) -> str:
        """The recorded name of a rating source: the key and what it computes (``C_source``, ``C0_source``)."""
        if source == "input":
            return "input (case)"
        if source == "axisforge":
            return "axisforge (ISO/TR 1281-1, no b_m, cos alpha_0)"
        if which == "C":
            return "study (ISO 281, Harris 11.172)"
        return "study (Harris 9.5, Hertz 4200 MPa, 207 GPa)" if self.kind == "ball" else "study (Harris 9.9, 4000 MPa)"

    def rating(self, which: str, source: str, bearing, case: dict, case_id: str = "") -> float:
        """The rating ``which`` ("C" / "C0") [N] from ``source``; raises when that source has no value."""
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
        return self.c_study(bearing) if which == "C" else self.c0_study(bearing)

    def declared(self, which: str, bearing, case_id: str = "") -> float:
        """The declared rating ``which`` of a bearing (``C_source`` / ``C0_source``), e.g. once per geometry."""
        return self.rating(which, self.C_source if which == "C" else self.C0_source, bearing, {}, case_id)

    @staticmethod
    def _gives_value(which: str, source: str, case: dict) -> bool:
        """Whether ``source`` has ``which`` for this case: ``input`` needs ``<which>_N``; C0 never from ``axisforge``."""
        if source == "input":
            return case.get(f"{which}_N") is not None
        return not (source == "axisforge" and which == "C0")

    def case_fields(self, bearing, case: dict, case_id: str = "") -> dict:
        """Case fields of the ratings: ``C_N, C_source, C0_N, C0_source`` (declared, used) and the cross-check.

        The declared value is ``case["<X>_declared_N"]`` when the level computed it (N1), else :meth:`rating`;
        ``C_source`` / ``C0_source`` are recorded as :meth:`source_text`. Cross-check (recorded, never used): for
        every OTHER source that has a value (:meth:`_gives_value`; any other error raises), ``<X>_<source>_N`` and
        ``<X>_<source>_over_declared``. Always recorded, for the rules: ``C_iso281_N`` (:meth:`c_study`, the C of
        rule A2 whatever the declared source) and ``Q_lim_N`` (:meth:`q_lim`, rule A4).
        """
        out = {}
        for which, declared in (("C", self.C_source), ("C0", self.C0_source)):
            value = case.get(f"{which}_declared_N")
            if value is None:
                value = self.rating(which, declared, bearing, case, case_id)
            out.update({f"{which}_N": float(value), f"{which}_source": self.source_text(which, declared)})
            for other in RATING_SOURCES:
                if other == declared or not self._gives_value(which, other, case):
                    continue
                v = self.rating(which, other, bearing, case, case_id)
                out.update({f"{which}_{other}_N": v, f"{which}_{other}_over_declared": v / value})
        out.update(C_iso281_N=self.c_study(bearing), Q_lim_N=self.q_lim(bearing))
        return out


# ------------------------------------------------------------------------------------------- rules
@dataclass(frozen=True)
class Rule:
    """One application limit: ``fires = op(value(case, kind), limit(case, kind))``.

    ``limits``: the equation whose range of use the rule bounds; ``why``: which hypothesis breaks;
    ``recommended``: the analysis to run instead.
    """
    id: str
    name: str
    limits: str
    limit_text: str
    source: str
    why: str
    recommended: str
    value: Callable[[dict, str], float]
    limit: Callable[[dict, str], float]
    op: Callable[[float, float], bool]

    def check(self, case: dict, kind: str) -> tuple[float, float, bool]:
        """``(value, limit, fired)`` of this rule on one solved case."""
        v, lim = float(self.value(case, kind)), float(self.limit(case, kind))
        return v, lim, bool(self.op(v, lim))


class Rules:
    """Application limits of the ratings and of the continuous load integral: rules A1-A4 on a solved case.

    Each rule names the equation it limits (``limits``): A1 and A4 the ratings (Eq. 7.24 behind Eq. 9.5, and the
    static rating), A2 the static model itself, A3 the continuous integral (sum -> integral, Eq. 7.17 -> Eq. 7.20,
    approximation A1 of D1). Eq. 7.22 with the discrete sum holds at any ``eps``: what the rules mark is an
    approximation leaving its range, not a wrong load distribution. A rule FIRES (a finding) when its condition is
    true; a case is inside every limit when no rule fires. The rules read a solved case record
    (``FamilyStudy.record`` plus ``Ratings.case_fields``): ``stribeck``, ``N_zone``, ``Q_max_N``, ``Fr_N``,
    ``C_iso281_N``, ``Q_lim_N``. ``kind`` ("ball" / "roller") selects the limits that differ.
    """
    # A3 limit from the phase band of N2b (deep groove N2, criterion B2 checks it against each run): the N_zone
    # above which J_r,disc / J_r,cont - 1 stays within +-5 % over every phase of the ball set (run of 2026-11-26:
    # 6.04, Z 6-30, 1-DOF band; 2 %: 9.5, 10 %: 4.5). Under pure radial load N_zone <= Z/2, so every bearing with
    # Z <= 12 is below it.
    A3_PROVISIONAL = False
    A3_N_ZONE_LIMIT = 6.05
    ST_BANDS = ((1.0, "<= 1"), (1.1, "1-1.1"), (1.25, "1.1-1.25"), (float("inf"), "> 1.25"))   # St / 5, rule A1

    RULES = (
        Rule("A1", "St = Z Q_max / F_r above the rating hypothesis",
             "Eq. 7.24 (Q_max = 5 F_r / Z) and the ratings built on it (Eq. 9.5)",
             "St > 5 (balls, continuous curve: s_hat > 1.32; rollers: a line in (s_hat_p, F_hat), R12); St / 5 "
             "recorded in bands",
             "Harris 2007 vol. 1 Eq. 7.24 (PDF p. 159), Eq. 9.5 (PDF p. 194); rating condition 4 'only a nominal "
             "internal clearance' (PDF p. 259)",
             "Eq. 7.24 assumes the load zone of a nominal clearance (St = 5: eps = 0.345, a load zone of about 144 "
             "deg; zero clearance gives 4.37, 180 deg). With more clearance the zone narrows and the most loaded "
             "element carries St / 5 times the load the ratings assume (life goes with its cube). The clearance of "
             "the study is the unmounted one (ISO 5753-1 groups): fits and temperature reduce it in service. "
             "Rollers: Harris calls Eq. 7.24 'also a valid approximation for radial roller bearings having nominal "
             "radial clearance' and, on the same page, 'not adequate' for light loads (PDF p. 159); with the ISO "
             "profile the roller law is not a power (derivation D5) and St = 5 is a line in (s_hat_p, F_hat), not "
             "one s_hat",
             "use Q_max of the solver (discrete Eq. 7.17 with the real Z and phase), not 5 F_r / Z",
             lambda c, k: c["stribeck"], lambda c, k: 5.0, operator.gt),
        Rule("A2", "below the minimum load", "the static load distribution (no inertia, pure rolling)",
             "F_r < 0.01 C (balls), 0.02 C (rollers), C of ISO 281 (C_iso281_N) whatever the declared C source",
             "SKF PUB BU/P1 10000/2 (2015) p. 86 (general rule; roller value 0.02 C to confirm on the page)",
             "under minimum load the elements are not driven by the rings (skidding): the static load distribution "
             "does not describe the bearing. SKF also gives a speed- and viscosity-dependent minimum load for deep "
             "groove bearings; a static study cannot evaluate it and does not",
             "skidding check (cage and element dynamics, traction), apply the minimum load",
             lambda c, k: c["Fr_N"] / c["C_iso281_N"], lambda c, k: 0.01 if k == "ball" else 0.02, operator.lt),
        Rule("A3", "few elements in the load zone", "the continuous integral J_r(eps) of Eq. 7.20 (sum -> integral)",
             f"N_zone = Z psi_l / pi < {A3_N_ZONE_LIMIT:g}, balls (n = 3/2)"
             + (" (PROVISIONAL, fixed by N2b)" if A3_PROVISIONAL else ""),
             "derivation D1 (approximation A1: sum to integral); limit: +-5 % band over the phase, s001 N2b",
             "with few elements in the load zone the discrete sum of Eq. 7.17 departs from the integral J_r of Eq. "
             "7.20 and depends on the phase of the element set (an element on the load line or not); N_zone, the "
             "mean number of elements in the zone, does not depend on the phase",
             "discrete solver (Eq. 7.17 / ISO/TS 16281) over the phase (rotate the set by up to pi / Z)",
             # balls only: the band of N2b is computed with n = 3/2; rollers record N_zone, the rule does not fire
             lambda c, k: c["N_zone"], lambda c, k: Rules.A3_N_ZONE_LIMIT if k == "ball" else float("nan"),
             operator.lt),
        Rule("A4", "static overload", "the static rating C0 (Eqs 9.5-9.9) and the elastic law",
             "Q_max > Q_lim (balls: 4200 MPa at the governing contact; rollers: Q_lim = C0 / (0.2 Z) of Eq. 9.9)",
             "Harris 2007 vol. 1 Eqs 9.5-9.7 (balls), 9.9 (rollers), Table 9.1 (PDF p. 194)",
             "balls: the most loaded contact is above 4200 MPa, permanent deformation beyond 0.0001 D_w, the Hertz "
             "law and the rating no longer hold. Rollers: the most loaded roller is above the load at which the "
             "line-contact model of the rating reaches 4000 MPa; with the ISO profile the actual peak pressure "
             "depends on the profile, so this is the rating's condition, not a computed contact stress",
             "static safety s0 = C0 / P0 (ISO 76); elastic-plastic contact if the load is real",
             lambda c, k: c["Q_max_N"], lambda c, k: c["Q_lim_N"], operator.gt),
    )

    def __init__(self, kind: str):
        self.kind = kind

    @classmethod
    def st_band(cls, st_over_5: float) -> str:
        """Band of ``St / 5`` (``ST_BANDS``), the factor on ``Q_max`` that the ratings ignore."""
        return next(name for top, name in cls.ST_BANDS if st_over_5 <= top)

    def apply(self, case: dict, case_id: str = "") -> list[dict]:
        """Check every rule on one solved case; add ``<id>_value``, ``St_over_5``, ``St_band``, ``rules_failed``
        (every fired rule, ``;``-joined) and ``correct`` (no rule fires) to ``case``.

        Returns one finding per FIRED rule: ``case_id``, ``rule``, ``name``, ``value``, ``limit``, ``source`` and
        the case's ``k``, ``Fr_N``, ``s_um``.
        """
        findings = []
        for rule in self.RULES:
            v, lim, fired = rule.check(case, self.kind)
            case[f"{rule.id}_value"] = v
            if fired:
                findings.append({"case_id": case_id, "rule": rule.id, "name": rule.name, "value": v, "limit": lim,
                                 "source": rule.source, "k": case.get("k"), "Fr_N": case["Fr_N"],
                                 "s_um": case["s_um"]})
        ids = [f["rule"] for f in findings]
        st5 = case["stribeck"] / 5.0
        case.update(St_over_5=st5, St_band=self.st_band(st5), rules_failed=";".join(ids), correct=not ids)
        return findings


# ------------------------------------------------------------------------------------------- judge (r03, r02)
# README section 6: the criteria tolerances, fixed before the run (D-0036 B.2)
BALANCE_RTOL = 1e-6   # |residual| <= 1e-6 F_r (ISO Eq. (16)); AxisForge's ``ok`` is recorded, not trusted (R-1021)
TOL_C0 = 1e-9         # ball azimuths [rad]: first on the load line, spacing 2 pi / Z
TOL_C1 = 1e-4         # max |Q_j(AxisForge) - Q_j(r03 discrete)| / Q_max
TOL_C3 = 1e-4         # |J_r(AxisForge) / J_r(r03 discrete at the run's eps) - 1|
TOL_C5 = 1e-6         # |delta_a + A sin(alpha_0)| [mm]: ring axially centred under F_a = 0 (derivation D1, step 1)
TOL_C6 = 2e-3         # |cp(AxisForge, ISO/TS 16281 Eq. (11)) / cp(exact Hertz, r02) - 1|, per geometry
TOL_C7A = 1e-10       # |Q(AxisForge) / Q(independent lamina sum of ISO Eqs (36), (37), (41), (42)) - 1|, one roller
TOL_C8 = 1e-8         # relative spread of eps and St over the envelopes at equal (s_hat_p, F_hat, Z, n_s)
TOL_C10 = 1e-12       # |C_study / C_axisforge - b_m|, rollers (alpha_0 = 0, AxisForge prints C without b_m)
TOL_B1 = 1e-6         # AxisForge N1 point (phase 0) inside its r03 band over the phase, = its phase-0 member
TOLERANCES = {"BALANCE_RTOL": BALANCE_RTOL, "C0": TOL_C0, "C1": TOL_C1, "C3": TOL_C3, "C5": TOL_C5, "C6": TOL_C6,
              "C7a": TOL_C7A, "C7": "min(0.15, 0.8/max(u,1))/n_s, u 0.3-20", "C10": TOL_C10}


def named_constants() -> dict:
    """The named constants of the evaluation, recorded by name in the provenance: rating constants, rule limits
    and St bands (the criteria tolerances are recorded apart, ``criteria_tolerances``)."""
    return {"ratings": {"B_M": Ratings.B_M, "P_LIMIT_MPA": Ratings.P_LIMIT_MPA, "RATING_STEEL": Ratings.RATING_STEEL},
            "rules": {"A3_PROVISIONAL": Rules.A3_PROVISIONAL, "A3_N_ZONE_LIMIT": Rules.A3_N_ZONE_LIMIT,
                      "ST_BANDS": Rules.ST_BANDS, "limits": {r.id: r.limit_text for r in Rules.RULES}},
            "other_tolerances": {"C8": TOL_C8, "B1": TOL_B1}}


def j_r_discrete(eps: float, psi_rad, *, n: float = 1.5) -> float:
    """``J_r`` of the discrete sum (Harris Eq. 7.17) at ``eps`` for the azimuths ``psi_rad``; load-free.

    r03's ring at ``delta_r = 1`` with the clearance that gives ``eps`` (Eq. 7.12: ``P_d = 2 delta_r (1 - 2 eps)``);
    ``J_r = F_r / (Z Q_max)`` depends neither on ``K_n`` nor on the scale.
    """
    ring = ring_load_distribution(1.0, psi_rad=psi_rad, K_n=1.0, n=n, clearance_m=2.0 * (1.0 - 2.0 * eps))
    return ring["Fr_N"] / (len(psi_rad) * ring["Q_max_N"])


def s_hat_master(eps: float, *, n: float = 1.5) -> float:
    """``s_hat`` on the continuous master curve at ``eps`` (derivation D2): ``s_hat^-n = (2 eps/(1 - 2 eps))^n J_r``.

    Eq. 7.22 divided by ``Z K_n delta_star^n = F_r``, with Eq. 7.12 (``delta_r - s/2 = (s/2) 2 eps / (1 - 2 eps)``);
    ``J_r`` of Eq. 7.20 (r03). ``eps = 0.5`` (zero clearance) gives 0.
    """
    if eps >= 0.5:
        return 0.0
    return ((2.0 * eps / (1.0 - 2.0 * eps)) ** n * sjovall_integrals(eps, n=n)["J_r"]) ** (-1.0 / n)


def eps_master(s_hat: float, *, n: float = 1.5) -> float:
    """``eps`` on the continuous master curve at ``s_hat``: the inverse of :func:`s_hat_master`.

    New because r03 gives ``J_r(eps)`` and not this inverse. Root of ``s_hat (2 eps/(1 - 2 eps)) J_r^(1/n) = 1``,
    increasing in ``eps`` and finite over the bracket; ``s_hat = 0`` gives 0.5.
    """
    if s_hat <= 0.0:
        return 0.5

    def f(e):
        return s_hat * 2.0 * e / (1.0 - 2.0 * e) * sjovall_integrals(e, n=n)["J_r"] ** (1.0 / n) - 1.0
    return brentq(f, 1e-9, 0.5 - 1e-12, xtol=1e-14)


def s_hat_at_st(st: float, n: float) -> float:
    """``s_hat`` on the continuous master curve where ``St = 1 / J_r(eps) = st`` (A1 boundary: 5 -> 1.32)."""
    return s_hat_master(brentq(lambda e: 1.0 / sjovall_integrals(e, n=n)["J_r"] - st, 1e-6, 0.5 - 1e-9), n=n)


def jr_line(n: float, label: str, eps_min: float = 0.01) -> list[dict]:
    """Records of the continuous curve ``J_r(eps)`` (Harris Eq. 7.20, r03) for ``plots.load_zone_sweep``."""
    return [{"epsilon": float(e), "quantity": "J_r", "y": sjovall_integrals(float(e), n=n)["J_r"], "series": label,
             "source": "r03"} for e in np.linspace(eps_min, 0.5, 100)]


def _judge_roller(bearing, case, Q, phi, n, out) -> dict:
    """Roller part of :func:`judge` (moves to the roller family study)."""
    from .master import law_check, n_eff, roller_law
    law = roller_law(bearing)
    Z = len(phi)
    ring = solve_ring_displacement(case["Fr_N"], psi_rad=phi, K_n=float(bearing.cL) * 1e3 ** n, n=n,
                                   clearance_m=1e-6 * case["s_um"], law=law)
    q_r03 = float(np.max(ring["Q_N"]))
    cont = ring_roller(case["s_hat_p"], case["F_hat"])
    return dict(r03_delta_r_um=1e6 * ring["delta_r_m"], C3_power_rel=out["C3_rel"],
                C1_dQ_over_Qmax=float(np.max(np.abs(Q - ring["Q_N"])) / case["Q_max_N"]),
                C3_rel=abs(case["J_r"] / (case["Fr_N"] / (Z * q_r03)) - 1.0),
                delta_max_um=1e6 * ring["delta_max_m"], n_eff_lamina=n_eff(law, ring["delta_max_m"]),
                s_hat_p=case["s_hat_p"], F_hat=case["F_hat"], u_max=case["u_max"], n_eff=case["n_eff"],
                St_AF=case["stribeck"], St_cont=cont["St"], epsilon_cont=cont["epsilon"],
                N_zone=case["N_zone"], C9_St_rel=case["stribeck"] / cont["St"] - 1.0,
                C10_C_ratio=1.0 / case["C_axisforge_over_declared"], **law_check(bearing))


def _judge_ball(bearing, case, Q, phi, n) -> dict:
    """Ball part of :func:`judge` (moves to the deep groove family study)."""
    from .master import cp_hertz
    eps = case["epsilon"]
    ring = solve_ring_displacement(case["Fr_N"], psi_rad=phi, K_n=float(bearing.cp) * 1e3 ** 1.5, n=n,
                                   clearance_m=1e-6 * case["s_um"])
    e_cont = eps_master(case["s_hat"], n=n)
    cp_r02 = cp_hertz(float(bearing.Dw), float(bearing.gamma), float(bearing.ri), float(bearing.re),
                      float(bearing.e1), float(bearing.nu1))
    return dict(r03_delta_r_um=1e6 * ring["delta_r_m"],
                C1_dQ_over_Qmax=float(np.max(np.abs(Q - ring["Q_N"])) / case["Q_max_N"]),
                s_hat=case["s_hat"], epsilon_master=e_cont, R2_eps_minus_master=eps - e_cont,
                N_zone=case["N_zone"], cp_r02=cp_r02, C6_cp_rel=float(bearing.cp) / cp_r02 - 1.0)


def judge(family, bearing, case: dict, elements: list[dict]) -> dict:
    """r03 / r02 against one case: C0, C1, C3, C6 (balls), R1, R2 (balls) fields.

    Balls: r03 with ``K_n = cp`` (ISO ``cp`` [N/mm^1.5] as r03's ``K_n`` [N/m^1.5]: ``cp (1e3)^1.5``),
    ``n = 3/2``; C3 against the load-free discrete ``J_r(eps)``. Rollers: r03 with the roller's own law
    (``master.roller_law``; ``K_n = cL``, ``n = 10/9`` only for the first bracket), C1 element by element and C3
    ``|J_r(AxisForge) / J_r(r03, same F_r, s) - 1|`` (with a law that is not a power ``J_r`` depends on the load,
    not on ``eps`` only); ``n_eff`` at the most loaded roller; R1 against the power-law curve."""
    out = {"family": case["family"], "level": case.get("level", ""), "s_um": case["s_um"], "Fr_N": case["Fr_N"],
           "kind": family.kind}
    if not elements or not math.isfinite(case["epsilon"]):
        return {**out, "judged": False}
    phi = np.radians([e["phi_deg"] for e in elements])
    Q = np.array([e["Q_N"] for e in elements])
    Z, eps, n = len(phi), case["epsilon"], family.n
    order = np.sort(np.mod(phi, 2.0 * np.pi))
    spacing = np.diff(np.r_[order, order[0] + 2.0 * np.pi])
    J_disc = j_r_discrete(eps, phi, n=n)
    out.update(judged=True, Z=Z, C0_phi0_rad=float(order[0]),
               C0_spacing_err_rad=float(np.max(np.abs(spacing - 2.0 * np.pi / Z))),
               epsilon=eps, J_r_AF=case["J_r"], J_r_r03_discrete=J_disc,
               J_r_r03_continuous=sjovall_integrals(eps, n=n)["J_r"],
               J_r_r03_continuous_n1p1=sjovall_integrals(eps, n=1.1)["J_r"] if family.kind == "roller" else math.nan,
               C3_rel=abs(case["J_r"] / J_disc - 1.0),
               R1_rel_to_continuous=case["J_r"] / sjovall_integrals(eps, n=n)["J_r"] - 1.0)
    if family.kind == "roller":
        out.update(_judge_roller(bearing, case, Q, phi, n, out))
    if family.kind == "ball":
        out.update(_judge_ball(bearing, case, Q, phi, n))
    return out


def criteria(family, level: str, cases: list[dict], judged: list[dict]) -> list[dict]:
    """S0, C0-C10, R1, R2 of README section 6 for the runs of one family and level.

    Rows: ``family``, ``level``, ``id``, ``what``, ``verdict`` (PASS / FAIL / RECORD), ``detail``.
    """
    rows = []
    js = [k for k in judged if k["judged"]]
    ball = family.kind == "ball"

    def add(cid, what, ok, detail):
        verdict = "PASS" if ok is True else "FAIL" if ok is False else "RECORD"
        rows.append({"family": family.name, "level": level, "id": cid, "what": what, "verdict": verdict,
                     "detail": detail})

    solved = [c for c in cases if "residual_N" in c]
    add("S0", "every case solved", len(solved) == len(cases), f"{len(solved)}/{len(cases)}")
    if not js:
        return rows
    c0 = max(max(abs(k["C0_phi0_rad"]), k["C0_spacing_err_rad"]) for k in js)
    add("C0", "element azimuths: first on the load line, spacing 2 pi / Z", c0 <= TOL_C0, f"max {c0:.2e} rad")
    c1 = max(k["C1_dQ_over_Qmax"] for k in js)
    add("C1", "AxisForge = discrete Harris Eq. 7.17 (r03), element by element" + ("" if ball else
        ", with the roller's own law (lamina model, ISO profile)"), c1 <= TOL_C1, f"max |dQ|/Q_max = {c1:.2e}")
    nb = sum(c["balanced"] for c in solved)
    add("C2", "radial balance |residual| <= 1e-6 F_r", nb == len(solved),
        f"{nb}/{len(solved)}; AxisForge ok flag {sum(c['ok'] for c in solved)}/{len(solved)}")
    c3 = max(k["C3_rel"] for k in js)
    if ball:
        add("C3", "J_r depends on eps only: every F_r on the discrete curve J_r(eps)", c3 <= TOL_C3,
            f"max |J_r/J_r,disc - 1| = {c3:.2e}")
    else:
        add("C3", "J_r = r03 discrete J_r with the roller's own law at the same F_r and s", c3 <= TOL_C3,
            f"max |J_r/J_r,r03 - 1| = {c3:.2e} (power law 10/9 instead: "
            f"{max(k['C3_power_rel'] for k in js):.2e}, recorded)")
    zero = [c for c in solved if c["s_um"] == 0.0]
    if zero:
        e = max(abs(c["epsilon"] - 0.5) for c in zero)
        st = sorted({round(c["stribeck"], 4) for c in zero})
        st = st if len(st) <= 6 else f"{st[0]}-{st[-1]} ({len(st)} values)"
        add("C4", "s = 0: eps = 0.5; Z Q_max / F_r vs Stribeck (Harris Eq. 7.23 / 7.25)", e <= 1e-9,
            f"max |eps - 0.5| = {e:.1e}; Z Q_max/F_r = {st} vs {stribeck_constant(n=family.n):.4f} "
            "(continuous; the difference is " + ("the finite-Z effect A1 of derivation D1, at phase 0)" if ball
                                                 else "the ISO profile and the finite Z at phase 0, README sec. 6)"))
    if ball:
        c5 = max(c["C5_delta_a_err_mm"] for c in solved)
        add("C5", "ring axially centred under F_a = 0: delta_a = -A sin(alpha_0) (Eq. (12) -> Harris 7.10)",
            c5 <= TOL_C5, f"max |delta_a + A sin(alpha_0)| = {c5:.1e} mm")
        geo = {k["cp_r02"]: k["C6_cp_rel"] for k in js}          # one entry per geometry (D_w, gamma, r_i, r_e)
        c6 = [abs(v) for v in geo.values()]
        add("C6", "stiffness: AxisForge cp (ISO/TS 16281 Eq. (11)) = exact Hertz (r02), per geometry",
            max(c6) <= TOL_C6, f"max |cp/cp_r02 - 1| = {max(c6):.2e} over {len(geo)} geometries")
    if not ball:
        geo = {k["roller_law"]: (k["C7a_rel"], k["C7_ratio"]) for k in js}   # one entry per law (D_we/L_we/n_s)
        c7a, c7 = max(g[0] for g in geo.values()), max(g[1] for g in geo.values())
        add("C7a", "one roller: AxisForge Q = lamina sum written from ISO Eqs (35)-(37), (41), (42) alone",
            c7a <= TOL_C7A, f"max |Q/Q_sum - 1| = {c7a:.1e} over {len(geo)} roller laws (D_we, L_we, n_s), u 0.3-20")
        worst = max(js, key=lambda k: k["C7_ratio"])
        add("C7", "one roller: AxisForge Q = c_L delta_p^(10/9) Phi(u) within the midpoint bound "
            "min(0.15, 0.8/max(u,1))/n_s (u 0.3-20)", c7 <= 1.0,
            f"max |e|/bound = {c7:.2f} at u = {worst['C7_u_worst']:.2f} (|e| {worst['C7_e_worst']:.2e}); largest "
            f"|e| {worst['C7_e_max']:.2e} at u = {worst['C7_u_emax']:.2f}")
        c9 = [k["C9_St_rel"] for k in js]
        add("C9", "St(AxisForge, Z rollers, n_s laminae, phase 0) / St(continuous ring of D5 at s_hat_p, F_hat) - 1",
            None, f"from {min(c9):+.2%} to {max(c9):+.2%} (finite Z and n_s; judged in N2)")
        c10 = max(abs(k["C10_C_ratio"] - 1.1) for k in js)
        add("C10", "C_study / C_axisforge = b_m = 1.1 exactly (alpha_0 = 0; AxisForge C without b_m)",
            c10 <= TOL_C10, f"max |ratio - 1.1| = {c10:.1e}")
    r1 = [k["R1_rel_to_continuous"] for k in js]
    add("R1", "distance to the continuous curve Eq. 7.20 (finite Z at phase 0; rollers also the ISO profile)", None,
        f"J_r/J_r,cont - 1 from {min(r1):+.2%} to {max(r1):+.2%}")
    if ball:
        r2 = [k["R2_eps_minus_master"] for k in js]
        add("R2", "distance to the continuous master curve eps(s_hat) (derivation D2; finite Z at phase 0, as R1)",
            None, f"eps - eps_cont(s_hat) from {min(r2):+.4f} to {max(r2):+.4f}")
    return rows
