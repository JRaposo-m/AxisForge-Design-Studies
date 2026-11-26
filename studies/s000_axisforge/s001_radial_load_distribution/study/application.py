"""Application limits of the ratings and of the continuous load integral: rules A1-A4 on a solved case.

Separate from the validation criteria C0-C6 (``master.criteria``): a criterion asks whether AxisForge reproduces
Harris; a rule asks whether the case lies where an equation of Harris is meant to be used. Each rule names the
equation it limits (``limits``): A1 and A4 the ratings (Eq. 7.24 behind Eq. 9.5, and the static rating), A2 the
static model itself, A3 the continuous integral (sum -> integral, Eq. 7.17 -> Eq. 7.20, approximation A1 of D1).
Eq. 7.22 with the discrete sum holds at any ``eps``: what the rules mark is an approximation leaving its range,
not a wrong load distribution. A rule FIRES (a finding) when its condition is true; a case is inside every limit
when no rule fires. The rules read a solved case record (``results.records`` plus ``ratings.ratings``):
``stribeck``, ``N_zone``, ``Q_max_N``, ``Fr_N``, ``C_iso281_N``, ``Q_lim_N``.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Callable

# A3 limit from the phase band of N2b (deep groove N2, criterion B2 checks it against each run): the N_zone above
# which J_r,disc / J_r,cont - 1 stays within +-5 % over every phase of the ball set (run of 2026-11-26: 6.04, Z 6-30,
# 1-DOF band; 2 %: 9.5, 10 %: 4.5). Under pure radial load N_zone <= Z/2, so every bearing with Z <= 12 is below it.
A3_PROVISIONAL = False
A3_N_ZONE_LIMIT = 6.05
ST_BANDS = ((1.0, "<= 1"), (1.1, "1-1.1"), (1.25, "1.1-1.25"), (float("inf"), "> 1.25"))   # St / 5, rule A1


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


RULES = (
    Rule("A1", "St = Z Q_max / F_r above the rating hypothesis",
         "Eq. 7.24 (Q_max = 5 F_r / Z) and the ratings built on it (Eq. 9.5)",
         "St > 5 (balls, continuous curve: s_hat > 1.32; rollers: a line in (s_hat_p, F_hat), R12); St / 5 recorded "
         "in bands",
         "Harris 2007 vol. 1 Eq. 7.24 (PDF p. 159), Eq. 9.5 (PDF p. 194); rating condition 4 'only a nominal "
         "internal clearance' (PDF p. 259)",
         "Eq. 7.24 assumes the load zone of a nominal clearance (St = 5: eps = 0.345, a load zone of about 144 deg; "
         "zero clearance gives 4.37, 180 deg). With more clearance the zone narrows and the most loaded element "
         "carries St / 5 times the load the ratings assume (life goes with its cube). The clearance of the study is "
         "the unmounted one (ISO 5753-1 groups): fits and temperature reduce it in service. Rollers: Harris calls "
         "Eq. 7.24 'also a valid approximation for radial roller bearings having nominal radial clearance' and, on "
         "the same page, 'not adequate' for light loads (PDF p. 159); with the ISO profile the roller law is not a "
         "power (derivation D5) and St = 5 is a line in (s_hat_p, F_hat), not one s_hat",
         "use Q_max of the solver (discrete Eq. 7.17 with the real Z and phase), not 5 F_r / Z",
         lambda c, k: c["stribeck"], lambda c, k: 5.0, operator.gt),
    Rule("A2", "below the minimum load", "the static load distribution (no inertia, pure rolling)",
         "F_r < 0.01 C (balls), 0.02 C (rollers), C of ISO 281 (C_iso281_N) whatever the declared C source",
         "SKF PUB BU/P1 10000/2 (2015) p. 86 (general rule; roller value 0.02 C to confirm on the page)",
         "under minimum load the elements are not driven by the rings (skidding): the static load distribution "
         "does not describe the bearing. SKF also gives a speed- and viscosity-dependent minimum load for deep groove "
         "bearings; a static study cannot evaluate it and does not",
         "skidding check (cage and element dynamics, traction), apply the minimum load",
         lambda c, k: c["Fr_N"] / c["C_iso281_N"], lambda c, k: 0.01 if k == "ball" else 0.02, operator.lt),
    Rule("A3", "few elements in the load zone", "the continuous integral J_r(eps) of Eq. 7.20 (sum -> integral)",
         f"N_zone = Z psi_l / pi < {A3_N_ZONE_LIMIT:g}, balls (n = 3/2)"
         + (" (PROVISIONAL, fixed by N2b)" if A3_PROVISIONAL else ""),
         "derivation D1 (approximation A1: sum to integral); limit: +-5 % band over the phase, s001 N2b",
         "with few elements in the load zone the discrete sum of Eq. 7.17 departs from the integral J_r of Eq. 7.20 "
         "and depends on the phase of the element set (an element on the load line or not); N_zone, the mean "
         "number of elements in the zone, does not depend on the phase",
         "discrete solver (Eq. 7.17 / ISO/TS 16281) over the phase (rotate the set by up to pi / Z)",
         # balls only: the band of N2b is computed with n = 3/2; rollers record N_zone, the rule does not fire (NaN)
         lambda c, k: c["N_zone"], lambda c, k: A3_N_ZONE_LIMIT if k == "ball" else float("nan"), operator.lt),
    Rule("A4", "static overload", "the static rating C0 (Eqs 9.5-9.9) and the elastic law",
         "Q_max > Q_lim (balls: 4200 MPa at the governing contact; rollers: Q_lim = C0 / (0.2 Z) of Eq. 9.9)",
         "Harris 2007 vol. 1 Eqs 9.5-9.7 (balls), 9.9 (rollers), Table 9.1 (PDF p. 194)",
         "balls: the most loaded contact is above 4200 MPa, permanent deformation beyond 0.0001 D_w, the Hertz law "
         "and the rating no longer hold. Rollers: the most loaded roller is above the load at which the line-contact "
         "model of the rating reaches 4000 MPa; with the ISO profile the actual peak pressure depends on the "
         "profile, so this is the rating's condition, not a computed contact stress",
         "static safety s0 = C0 / P0 (ISO 76); elastic-plastic contact if the load is real",
         lambda c, k: c["Q_max_N"], lambda c, k: c["Q_lim_N"], operator.gt),
)


def st_band(st_over_5: float) -> str:
    """Band of ``St / 5`` (``ST_BANDS``), the factor on ``Q_max`` that the ratings ignore."""
    return next(name for top, name in ST_BANDS if st_over_5 <= top)


def apply_rules(case: dict, kind: str, case_id: str = "") -> list[dict]:
    """Check every rule on one solved case; add ``<id>_value``, ``St_over_5``, ``St_band``, ``rules_failed``
    (every fired rule, ``;``-joined) and ``correct`` (no rule fires) to ``case``.

    Returns one finding per FIRED rule: ``case_id``, ``rule``, ``name``, ``value``, ``limit``, ``source`` and the
    case's ``k``, ``Fr_N``, ``s_um``.
    """
    findings = []
    for rule in RULES:
        v, lim, fired = rule.check(case, kind)
        case[f"{rule.id}_value"] = v
        if fired:
            findings.append({"case_id": case_id, "rule": rule.id, "name": rule.name, "value": v, "limit": lim,
                             "source": rule.source, "k": case.get("k"), "Fr_N": case["Fr_N"],
                             "s_um": case["s_um"]})
    ids = [f["rule"] for f in findings]
    st5 = case["stribeck"] / 5.0
    case.update(St_over_5=st5, St_band=st_band(st5), rules_failed=";".join(ids), correct=not ids)
    return findings
