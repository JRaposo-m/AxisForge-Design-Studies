"""The system of v103: two steel rollers in line contact (radii 10 and 20 mm), returned NOT solved.

Plane-strain contact of two long cylinders with parallel axes along bridge y under a load per unit
length (Johnson 1985, section 4.2(c), Eqs (4.43)-(4.45), PDF p. 110-111). The BEM models one period of a
strip periodic along y (a library line contact). SI units (m, Pa, N/m).
"""
from __future__ import annotations

import math
from pathlib import Path

from studies.methods.l100_dry_contact import ElementContact, contact_of
from studies.references.v_numerical.v100_dry_contact.v101_hertz_point.construction import E_STEEL, NU_STEEL

__all__ = ["rollers", "R1", "R2", "LOAD_PER_LENGTH", "PUBLISHED"]

R1, R2 = 10e-3, 20e-3          # roller radii [m] (the line case of r02's tests)
LOAD_PER_LENGTH = 1e5          # [N/m] (chosen)
PUBLISHED = Path(__file__).with_name("literature") / "published"


def rollers(load: float = LOAD_PER_LENGTH, *, r1: float = R1, r2: float = R2) -> ElementContact:
    """Two steel rollers of radii ``r1``, ``r2`` [m], axes along y, ``load`` [N/m], unsolved."""
    return contact_of((r1, math.inf), (r2, math.inf), load, E=E_STEEL, nu=NU_STEEL, line=True,
                      label="rollers")
