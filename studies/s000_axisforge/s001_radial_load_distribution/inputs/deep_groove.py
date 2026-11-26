"""Deep groove ball bearings (Conrad assembly), single row: inputs of s001 levels N0 and N1.

Fixed by the AxisForge family: groove radii r_i = r_e = 0.52 Dw. Source of the range: Harris 2007 vol. 1
Sec. 1.2.1.1 (PDF p. 29): 51.5-53 % of Dw for most commercial bearings; Hamrock 1983 NASA RP-1105 (PDF p. 13):
0.51 <= f <= 0.54, 0.52 the most common.
Deduced from the designation (ISO 15 via the SKF catalogue): d, D, B, hence Dpw = (d + D)/2 and the radial
section (D - d)/2; the radial clearance groups (ISO 5753-1 via the SKF catalogue).
ASSUMED and varied in N1 (no source found in Harris vol. 1 or Hamrock): Dw as a fraction of the radial section;
the Conrad assembly limit phi_max, which gives Z through Harris Eq. 1.1.
Units: mm, N.
"""
from __future__ import annotations

import math

from axisforge.core.machine_elements.bearings import Bearing, BearingCatalog, DeepGrooveBallFamily

from ._base import Family, Level
from .common import E_PRIME, S_UM, STEEL

# ---- envelopes d, D, B [mm]: ISO 15, as SKF PUB BU/P1 10000/2 PT.BR (2015), printed pp. 324-332
ENVELOPES = {"6204": (20, 47, 14), "6206": (30, 62, 16), "6208": (40, 80, 18), "6210": (50, 90, 20),
             "6212": (60, 110, 22), "6216": (80, 140, 26), "6220": (100, 180, 34)}

# ---- radial internal clearance [um]: ISO 5753-1, as SKF (same publication) Table 6, printed p. 314
#      (bore over, incl] -> group: (min, max)
CLEARANCE = [
    (18, 24, {"C2": (0, 10), "CN": (5, 20), "C3": (13, 28), "C4": (20, 36), "C5": (28, 48)}),
    (24, 30, {"C2": (1, 11), "CN": (5, 20), "C3": (13, 28), "C4": (23, 41), "C5": (30, 53)}),
    (30, 40, {"C2": (1, 11), "CN": (6, 20), "C3": (15, 33), "C4": (28, 46), "C5": (40, 64)}),
    (40, 50, {"C2": (1, 11), "CN": (6, 23), "C3": (18, 36), "C4": (30, 51), "C5": (45, 73)}),
    (50, 65, {"C2": (1, 15), "CN": (8, 28), "C3": (23, 43), "C4": (38, 61), "C5": (55, 90)}),
    (65, 80, {"C2": (1, 15), "CN": (10, 30), "C3": (25, 51), "C4": (46, 71), "C5": (65, 105)}),
    (80, 100, {"C2": (1, 18), "CN": (12, 36), "C3": (30, 58), "C4": (53, 84), "C5": (75, 120)}),
]

# ---- N1 domain (OPEN: José fixes the ranges)
DW_OVER_SECTION = (0.55, 0.60, 0.65)     # ASSUMED: Dw / ((D - d)/2); the 6210-like of v003 has 12.7/20 = 0.635
PHI_MAX_DEG = (165.0, 180.0, 195.0)      # ASSUMED: Conrad assembly limit; the 6210-like has 166 deg
LAMBDA = (3e-6, 1e-5, 3e-5, 1e-4)        # F_r / (Z E' Dw^2); 6210-like at 5 kN: 3.0e-5


def clearance_groups(d_mm: float) -> dict[str, tuple[int, int]]:
    """ISO 5753-1 groups of the bore ``d_mm`` (row with over < d <= incl)."""
    return next(g for lo, hi, g in CLEARANCE if lo < d_mm <= hi)


def conrad_Z(Dw: float, Dpw: float, phi_max_deg: float) -> int:
    """Largest ball count with assembly angle 2 (Z - 1) Dw / Dpw <= phi_max (Harris 2007 vol. 1 Eq. 1.1)."""
    return 1 + math.floor(math.radians(phi_max_deg) * Dpw / (2.0 * Dw))


def bearing(s_mm: float, *, envelope: str, Dw: float, Z: int, label: str = "") -> Bearing:
    """Deep groove ball bearing in the ISO 15 envelope ``envelope``, diametral clearance ``s_mm``, unsolved."""
    d, D, B = ENVELOPES[envelope]
    Dpw = 0.5 * (d + D)
    if Dpw * math.sin(math.pi / Z) <= Dw:
        raise ValueError(f"{Z} balls of {Dw} mm do not fit on the pitch circle {Dpw} mm")
    return Bearing.assemble(family=DeepGrooveBallFamily(),
                            catalog=BearingCatalog(d=d, D=D, b=B, designation=f"{envelope}-like",
                                                   arrangement="locating", label=label or envelope),
                            geometry=dict(Dw=Dw, Dpw=Dpw, Z=Z, s=s_mm, **STEEL))


def _tags(level, envelope, Dw, Z, s_um, Fr, **extra):
    d, D, _ = ENVELOPES[envelope]
    Dpw = 0.5 * (d + D)
    return {"family": "deep_groove", "level": level, "envelope": envelope, "Dw_mm": Dw, "Dpw_mm": Dpw, "Z": Z,
            "gamma": Dw / Dpw, "s_um": s_um, "s_over_Dw": 1e-3 * s_um / Dw, "Fr_N": Fr,
            "Lambda": Fr / (Z * E_PRIME * Dw**2), **extra}


def cases_n0() -> list[dict]:
    """N0: the 6210-like of v003 (Dw 12.7 mm, Z 9), s 0..120 um, F_r 1, 5, 20 kN."""
    out = []
    for Fr in (1_000.0, 5_000.0, 20_000.0):
        for s in S_UM:
            out.append({"bearing": bearing(1e-3 * s, envelope="6210", Dw=12.7, Z=9, label="6210-like"),
                        "Fr_N": Fr, "tags": _tags("N0", "6210", 12.7, 9, float(s), Fr)})
    return out


def cases_n1() -> list[dict]:
    """N1: envelopes x Dw fraction x phi_max (-> Z) x clearance group limits x Lambda (-> F_r)."""
    out = []
    for env, (d, D, _) in ENVELOPES.items():
        Dpw, section = 0.5 * (d + D), 0.5 * (D - d)
        for r in DW_OVER_SECTION:
            Dw = round(r * section, 3)
            for phi in PHI_MAX_DEG:
                Z = conrad_Z(Dw, Dpw, phi)
                for group, limits in clearance_groups(d).items():
                    for bound, s in zip(("min", "max"), limits):
                        for lam in LAMBDA:
                            Fr = lam * Z * E_PRIME * Dw**2
                            out.append({"bearing": bearing(1e-3 * s, envelope=env, Dw=Dw, Z=Z,
                                                           label=f"{env}_r{r:.2f}_phi{phi:.0f}"),
                                        "Fr_N": Fr,
                                        "tags": _tags("N1", env, Dw, Z, float(s), Fr, dw_over_section=r,
                                                      phi_max_deg=phi, clearance_group=group,
                                                      clearance_bound=bound)})
    return out


FAMILY = Family(name="deep_groove", kind="ball", n=1.5, levels={
    "N0": Level("N0", "Does the clearance sweep of one bearing follow Harris Eq. 7.22?", cases_n0),
    "N1": Level("N1", "Do the geometries of the family collapse on eps(s_hat), and how does gamma move c_p?",
                cases_n1),
})
