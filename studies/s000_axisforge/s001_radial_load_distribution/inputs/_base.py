"""The format of the inputs of s001: what study.py knows about a family and its levels."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class Level:
    """One level of a family: what is varied, what is fixed, the question (README section 1).

    ``cases()`` returns ``[{"bearing": Bearing, "Fr_N": float, "tags": dict}, ...]``, the bearings NOT solved;
    ``tags`` carry the domain of each case (family, level, envelope, gamma, ...) so results subdivide by them.
    """
    name: str
    question: str
    cases: Callable[[], list[dict]]


@dataclass(frozen=True)
class Family:
    """One bearing family: the AxisForge solver it needs and Harris's load-deflection exponent."""
    name: str
    kind: str                     # "ball" / "roller"
    n: float                      # Harris 2007 vol. 1 Eq. 7.4 (balls 3/2), Eq. 7.9 (rollers 10/9)
    levels: dict[str, Level] = field(default_factory=dict)
