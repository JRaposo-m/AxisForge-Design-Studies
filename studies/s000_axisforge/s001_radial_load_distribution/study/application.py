"""Application rules A1-A4 of Harris Eq. 7.22 and of the ratings: is a case a correct application?

Separate from the validation criteria C0-C5 (``master.criteria``): a criterion asks whether AxisForge reproduces
Harris; a rule asks whether the case lies where Harris's equation and the ratings are meant to be used. A rule
FIRES (a finding) when its condition is true; a case is a correct application when no rule fires.
The rules read a solved case record (``results.records`` plus ``ratings.ratings``): ``stribeck``, ``n_loaded``,
``Q_max_N``, ``Fr_N``, ``C_N``, ``C0_N``, ``Z``.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Rule:
    """One application rule: ``fires = op(value(case, kind), limit(case, kind))``.

    ``why``: which hypothesis of Eq. 7.22 or of a rating breaks; ``recommended``: the analysis to run instead.
    """
    id: str
    name: str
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
    Rule("A1", "St = Z Q_max / F_r above the rating hypothesis", "St > 5 (s_hat > 1.32), no margin",
         "Harris 2007 vol. 1 Eq. 7.24 (PDF p. 159), Eq. 9.5 (PDF p. 194)",
         "Eq. 7.24 (Q_max = 5 F_r / Z) behind the ratings allows for a moderate clearance (St = 5 against Stribeck's "
         "4.37 at zero clearance); with more clearance the load zone narrows and the most loaded element carries "
         "more than the ratings assume",
         "discrete Eq. 7.17 with the real Z and phase; use Q_max from the solver, not 5 F_r / Z",
         lambda c, k: c["stribeck"], lambda c, k: 5.0, operator.gt),
    Rule("A2", "below the minimum load", "F_r < 0.01 C (balls), 0.02 C (rollers)",
         "SKF PUB BU/P1 10000/2 (2015) p. 86",
         "under minimum load the elements are not driven by the rings (skidding): the static load distribution "
         "(no inertia, pure rolling) of Eq. 7.22 does not describe the bearing",
         "skidding check (cage and element dynamics, traction), apply the minimum load",
         lambda c, k: c["Fr_N"] / c["C_N"], lambda c, k: 0.01 if k == "ball" else 0.02, operator.lt),
    Rule("A3", "degenerate load zone", "n_loaded <= 2",
         "derivation D1 (approximation A1: sum to integral), N1",
         "with one or two loaded elements the sum of Eq. 7.17 is far from the integral J_r of Eq. 7.20 "
         "(J_r -> 1/Z), and the result depends on the phase of the element set",
         "discrete solver (Eq. 7.17 / ISO/TS 16281), check the phase sensitivity (rotate the set by pi / Z)",
         lambda c, k: c["n_loaded"], lambda c, k: 2.0, operator.le),
    Rule("A4", "static overload", "Q_max > 5 C0 / Z (i = 1, cos a = 1)",
         "Harris 2007 vol. 1 Eqs 9.5-9.7 (balls), 9.9 (rollers), Table 9.1 (PDF p. 194)",
         "the most loaded contact is above 4200 MPa (balls) / 4000 MPa (rollers): permanent deformation beyond "
         "0.0001 D_w, the elastic (Hertz) load-deflection law and the rating no longer hold",
         "static safety s0 = C0 / P0 (ISO 76), elastic-plastic contact if the load is real",
         lambda c, k: c["Q_max_N"], lambda c, k: 5.0 * c["C0_N"] / c["Z"], operator.gt),
)


def apply_rules(case: dict, kind: str, case_id: str = "") -> list[dict]:
    """Check every rule on one solved case; add ``rules_failed``, ``first_rule``, ``correct`` to ``case``.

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
    case.update(rules_failed=";".join(ids), first_rule=ids[0] if ids else "", correct=not ids)
    return findings
