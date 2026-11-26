"""Deep groove ball bearings: the levels of s001 (N0 one bearing, N1 the family) and their cases.

Ratings: both levels declare C and C0 from ``study`` (``ratings``; the decision note of 2026-11-26 leaves the
default open). N1 sets the load by ``k = F_r / C0`` with C0 from the declared source and records
``Lambda = F_r / (Z E' D_w^2)`` (the exact collapse group); it solves with ``tol = 1e-8`` (the C2 case of the run
of f63d1f1 missed 1e-6 F_r by 0.3 % with AxisForge's default 1e-6, R-1021).
"""
from __future__ import annotations

from .._base import Level
from ..common import E_PRIME, S_UM
from ..ratings import rating
from .inputs import DW_OVER_SECTION, ENVELOPES, K_CLASSES, PHI_MAX_DEG, bearing, clearance_groups, conrad_Z

C_SOURCE, C0_SOURCE = "study", "study"
N1_TOL = 1e-8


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
    """N1: envelopes x Dw fraction x phi_max (-> Z) x clearance group limits x k (-> F_r = k C0)."""
    out = []
    for env, (d, D, _) in ENVELOPES.items():
        Dpw, section = 0.5 * (d + D), 0.5 * (D - d)
        for r in DW_OVER_SECTION:
            Dw = round(r * section, 3)
            for phi in PHI_MAX_DEG:
                Z = conrad_Z(Dw, Dpw, phi)
                label = f"{env}_r{r:.2f}_phi{phi:.0f}"
                C0 = rating("C0", C0_SOURCE, "ball", bearing(0.0, envelope=env, Dw=Dw, Z=Z), {}, label)
                for group, limits in clearance_groups(d).items():
                    for bound, s in zip(("min", "max"), limits):
                        for k in K_CLASSES:
                            Fr = k * C0
                            out.append({"bearing": bearing(1e-3 * s, envelope=env, Dw=Dw, Z=Z, label=label),
                                        "Fr_N": Fr,
                                        "tags": _tags("N1", env, Dw, Z, float(s), Fr, dw_over_section=r,
                                                      phi_max_deg=phi, clearance_group=group,
                                                      clearance_bound=bound, k_class=k)})
    return out


LEVELS = {
    "N0": Level("N0", "Does the clearance sweep of one bearing follow Harris Eq. 7.22?", cases_n0,
                C_source=C_SOURCE, C0_source=C0_SOURCE),
    "N1": Level("N1", "Do the geometries of the family collapse on eps(s_hat), and where is Eq. 7.22 misapplied?",
                cases_n1, C_source=C_SOURCE, C0_source=C0_SOURCE, tol=N1_TOL),
}
