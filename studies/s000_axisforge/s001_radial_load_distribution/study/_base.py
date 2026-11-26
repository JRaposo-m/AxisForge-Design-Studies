"""The format of the inputs of s001: what the study knows about a family and its levels."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

RATING_SOURCES = ("input", "axisforge", "study")   # declared source of C and C0 (``ratings``)


@dataclass(frozen=True)
class Level:
    """One level of a family: what is varied, what is fixed, the question (README section 1).

    ``cases(level)`` (called with this level, so a level changed by ``dataclasses.replace`` generates its cases
    with its own declared sources) returns ``[{"bearing": Bearing, "Fr_N": float, "tags": dict}, ...]``, the
    bearings NOT solved; ``tags`` carry the domain of each case (family, level, envelope, gamma, ...) so results
    subdivide by them. A case of a level with source ``input`` also carries ``C_N`` / ``C0_N``; a level that
    computes a declared rating once per bearing passes it as ``C_declared_N`` / ``C0_declared_N``
    (``ratings.ratings``).

    ``C_source``, ``C0_source``: the declared source of the basic dynamic and static radial ratings, one of
    ``RATING_SOURCES`` (``ratings.rating``); never switched at run time. ``tol``: the AxisForge solver tolerance
    (``None``: the solver default, 1e-6). ``extra``: further analyses of the level after its cases,
    ``extra(family, level, out, results) -> ({table name: records}, criteria rows)`` (``results.run_level``; N2:
    the r03 analyses).
    """
    name: str
    question: str
    cases: Callable[["Level"], list[dict]]
    C_source: str = "study"
    C0_source: str = "study"
    tol: float | None = None
    extra: Callable | None = None

    def __post_init__(self):
        for src in (self.C_source, self.C0_source):
            if src not in RATING_SOURCES:
                raise ValueError(f"level {self.name}: rating source {src!r} not in {RATING_SOURCES}")


@dataclass(frozen=True)
class Family:
    """One bearing family: the AxisForge solver it needs and Harris's load-deflection exponent."""
    name: str
    kind: str                     # "ball" / "roller"
    n: float                      # Harris 2007 vol. 1 Eq. 7.4 (balls 3/2), Eq. 7.9 (rollers 10/9)
    levels: dict[str, Level] = field(default_factory=dict)
