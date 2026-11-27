"""The format of the inputs of s001: what the study knows about a family and its levels.

``FamilyInputs`` (frozen dataclass, data only) holds the shared fields; each family subclasses it
(``deep_groove.inputs.DeepGrooveInputs``, ``cylindrical_roller.inputs.CylindricalRollerInputs``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .evaluation import RATING_SOURCES


@dataclass(frozen=True)
class FamilyInputs:
    """What s001 takes as input for one bearing family, shared fields (a family subclass adds its own).

    Data only, frozen, defaults = the run of the README, so ``DeepGrooveInputs()`` reproduces it; another study
    passes a changed copy (``dataclasses.replace``). Containers are tuples; the tables (``envelopes``,
    ``clearance``, ``catalogue_C_C0_kN``, ``tol``) are tuples of pairs, read as dicts by the study. Validated at
    construction (:meth:`__post_init__`); rebuilt from a recorded run by :meth:`from_json`.
    Units: mm, N, MPa; clearances um.
    """
    levels: tuple[str, ...] = ()      # the levels to run; the subclass default is every level of the family
    E_MPa: float = 210_000.0          # ASSUMED: steel of the study, rolling element and both raceways
    nu: float = 0.3
    s_um: tuple = tuple(10 * k for k in range(13))   # uniform clearance grid of N0 [um], 0..120
    # ASSUMED, from practice (review F3.1): load classes k = F_r / C0 (C0 of C0_source); P / C about 0.02-0.25 is k
    # about 0.03-0.4. 0.005 (below: minimum load, A2) and 1.5 (above: static overload, A4) are the demonstrations
    # outside that range.
    k_classes: tuple = (0.005, 0.03, 0.06, 0.1, 0.2, 0.4, 1.5)
    C_source: str = "study"           # declared source of C and C0 (evaluation.Ratings; D-0043), never switched
    C0_source: str = "study"
    # AxisForge solver tolerance per level (absent: AxisForge's default 1e-6). 1e-8: the C2 case of the run of
    # f63d1f1 missed 1e-6 F_r by 0.3 % with the default (R-1021)
    tol: tuple = (("N1", 1e-8), ("N2", 1e-8))
    n2_phases: int = 11               # psi_0 = i/(n2_phases - 1) * pi / Z, i = 0..10 (0 and pi/Z symmetric)
    n2_tolerances: tuple = (0.02, 0.05, 0.10)   # |J_r,disc / J_r,cont - 1| for the A3 limit on N_zone
    n2_P_over_C: tuple = (0.02, 0.05, 0.1, 0.2)  # ASSUMED (review F3.1 range): P = F_r (pure radial), C of ISO 281
    envelopes: tuple = ()             # ((designation, (d, D, B)), ...) [mm]
    clearance: tuple = ()             # ((bore over, bore incl, ((group, (min, max)), ...)), ...) [mm, um]
    catalogue_C_C0_kN: tuple = ()     # ((designation, (C, C0)), ...) [kN], comparison only

    def __post_init__(self):
        known = type(self).__dataclass_fields__["levels"].default
        bad = [lv for lv in self.levels if lv not in known]
        if bad or not self.levels:
            raise ValueError(f"{type(self).__name__}: levels {self.levels} not among {known}")
        for src in (self.C_source, self.C0_source):
            if src not in RATING_SOURCES:
                raise ValueError(f"{type(self).__name__}: rating source {src!r} not in {RATING_SOURCES}")
        if self.C0_source == "axisforge":
            raise ValueError(f"{type(self).__name__}: C0 from 'axisforge' does not exist (ISO 76 not in AxisForge, "
                             "OPEN R5-40)")
        if min(self.s_um) < 0 or min(self.k_classes) <= 0 or min(self.n2_P_over_C) <= 0 or self.n2_phases < 2:
            raise ValueError(f"{type(self).__name__}: s_um >= 0, k_classes > 0, n2_P_over_C > 0, n2_phases >= 2")

    @property
    def E_STAR(self) -> float:
        """Johnson's contact modulus ``E* = 1 / ((1 - nu1^2)/E1 + (1 - nu2^2)/E2)`` [MPa] of the study steel
        (Johnson 1985, ch. 4), NOT Hamrock's ``E' = 2 E*``; ``Lambda = F_r / (Z E* Dw^2)`` and
        ``cp_tilde = cp / (E* Dw^0.5)`` use it (README section 5)."""
        return 1.0 / (2.0 * (1.0 - self.nu**2) / self.E_MPa)

    @classmethod
    def from_json(cls, source):
        """The inputs of a recorded run: ``source`` a path to a provenance JSON (its ``inputs`` key) or to a JSON
        of ``dataclasses.asdict``, or that dict itself. JSON lists become tuples again."""
        data = source if isinstance(source, dict) else json.loads(Path(source).read_text(encoding="utf-8"))
        data = data.get("inputs", data)

        def tup(x):
            return tuple(tup(v) for v in x) if isinstance(x, (list, tuple)) else x
        return cls(**{k: tup(v) for k, v in data.items()})


@dataclass(frozen=True)
class Level:
    """One level of a family: what is varied, what is fixed, the question (README section 1).

    ``cases(level)`` returns ``[{"bearing": Bearing, "Fr_N": float, "tags": dict}, ...]``, the bearings NOT
    solved; ``tags`` carry the domain of each case (family, level, envelope, gamma, ...) so results subdivide by
    them. A level that computes a declared rating once per bearing passes it as ``C_declared_N`` /
    ``C0_declared_N`` (``evaluation.Ratings.case_fields``). The declared rating sources and the solver tolerance
    are fields of the family inputs. ``extra``: further analyses of the level after its cases,
    ``extra(family, level, out, results) -> ({table name: records}, criteria rows)`` (``results.run_level``; N2:
    the r03 analyses).
    """
    name: str
    question: str
    cases: Callable[["Level"], list[dict]]
    extra: Callable | None = None


@dataclass(frozen=True)
class Family:
    """One bearing family: the AxisForge solver it needs, Harris's load-deflection exponent and its inputs."""
    name: str
    kind: str                     # "ball" / "roller"
    n: float                      # Harris 2007 vol. 1 Eq. 7.4 (balls 3/2), Eq. 7.9 (rollers 10/9)
    levels: dict[str, Level] = field(default_factory=dict)
    inputs: FamilyInputs | None = None
