"""The systems of v302: the two elliptical EHL contacts of Kweh et al. as used by Nijenbanning et al. (1994), NOT solved.

Nijenbanning, Venner and Moes (1994) Table 1 (printed p. 220) give two contacts of a ball (``R_x`` 0.01905 m) on a flat of the
curvature ratio ``D = R_x / R_y`` 0.125, ``F`` 992.4 N, sum speed ``u_s`` 49.74 m/s, steel (``E`` 2.068e11 Pa, ``nu`` 0.3), Barus
viscosity and Dowson-Higginson density: case A ``eta_0`` 17.9e-3 Pa s, ``alpha`` 1.48e-8 1/Pa (``M`` 221.56, ``L`` 12.74); case B
2.4e-3 Pa s, 0.96e-8 (``M`` 1000, ``L`` 5). They solve them on X -2.5..1.5, Y -8..8 with ``X = x / a_x``, ``Y = y / a_x`` and
``a_x`` the Hertz semi-axis along rolling (p. 218, 219), the finest grid 257 x 1025 (level 8, first-order scheme). **The scale of the
ellipse** (settled here, J4 of the C1 review): the rolling direction is x, along the short axis of the ellipse (``R_x < R_y``); the
reduced radius ``R_x`` and the half-width ``a_x`` handed to SlipPY are the Hertz values of that contact; ``solve_ehl`` reads both from
``geometry`` (``psi`` 0, ``a_x`` the half-extent along x); the domain is in units of ``a_x`` (``Grid.around`` ``span_x`` in
``a_x``, ``span_y`` in the major semi-axis ``a_y``: ``8 a_x / a_y``).

Geometric similarity gives the free length scale: ``R -> k R``, ``F -> k^2 F``, ``u -> k u`` at fixed ``E``, ``eta_0``, ``alpha`` keeps
``p_h`` (so Dowson-Higginson in Pa), ``M``, ``L``, ``D`` and the dimensionless film. ``k`` puts the nodes on a power-of-two spacing
with the published node count along x (``node_scale``). SI units (m, Pa, N, Pa s).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import slippy.contact as c

from studies.methods.l100_dry_contact import ElementContact, contact_of, hertz
from studies.methods.l100_dry_contact.hertz_tools import half_extents
from studies.methods.l300_lubrication import node_scale

__all__ = ["KwehCase", "System", "CASES", "system", "printed_scales", "SPAN_ELLIPSE", "SPAN_Y", "RHO_0"]

SPAN_ELLIPSE = (2.5, 1.5)    # (inlet, outlet) in half-widths a_x: Nijenbanning 1994 p. 219 (X from -2.5 to 1.5)
SPAN_Y = 8.0                 # half-widths a_x each side of the centre: Nijenbanning 1994 p. 219 (Y from -8 to 8)
RHO_0 = 872.0                # [kg/m^3] density at ambient pressure: only ratios enter


@dataclass(frozen=True)
class KwehCase:
    """A contact of Nijenbanning 1994 Table 1 as printed (SI): ``u_sum`` is the sum of the surface speeds, ``D = R_x / R_y``."""

    name: str
    case: str
    R_x: float
    F: float
    u_sum: float
    E: float
    nu: float
    D: float
    eta0: float
    alpha: float

    @property
    def u_mean(self) -> float:
        """Mean entrainment speed [m/s] (the film depends on this one: ``u_sum / 2``)."""
        return 0.5 * self.u_sum


def _kweh(case, eta0, alpha):
    return KwehCase(f"Nijenbanning1994_{case}", case, 0.01905, 992.4, 49.74, 2.068e11, 0.3, 0.125, eta0, alpha)


CASES = {k.case: k for k in (_kweh("A", 17.9e-3, 1.48e-8), _kweh("B", 2.4e-3, 0.96e-8))}


class System(NamedTuple):
    """An unsolved EHL system: the contact, the lubricant arguments of ``solve_ehl`` and those of ``Grid.around``."""

    contact: ElementContact
    fluid: dict
    grid_args: dict


def _contact(case: KwehCase, k: float, label: str) -> ElementContact:
    """The printed ellipse scaled by ``k``: radii ``k R_x``, ``k R_x / D``, load ``k^2 F`` (flat counter-body)."""
    return contact_of((k * case.R_x, k * case.R_x / case.D), math.inf, k * k * case.F, E=case.E, nu=case.nu, label=label)


def printed_scales(case: KwehCase) -> tuple[float, float]:
    """``(R_x, a_x)`` [m] of the printed contact (``k`` = 1): the scales the printed film of Table 2 is made dimensionless with."""
    ct = _contact(case, 1.0, case.name)
    hz = hertz(ct.geometry, ct.load, ct.materials)
    return case.R_x, half_extents(hz, hz.psi, 0.0)[0]


def system(case: KwehCase, n_x: int) -> System:
    """The contact, lubricant and grid arguments of ``case`` on ``n_x`` nodes along rolling (the printed contact scaled by ``k``).

    Raises
    ------
    ValueError
        From ``node_scale``, or if the ellipse is not elongated across the rolling direction (``a_x`` must be the short axis).
    """
    h, a = node_scale(n_x, SPAN_ELLIPSE)
    R_x, a_x = printed_scales(case)
    k = a / a_x
    ct = _contact(case, k, f"{case.name}_{n_x}")
    hz = hertz(ct.geometry, ct.load, ct.materials)
    X_half, Y_half = half_extents(hz, hz.psi, 0.0)
    if not Y_half > X_half:
        raise ValueError(f"system {case.name}: the ellipse must be elongated along y (a_y > a_x), got {Y_half} <= {X_half}")
    return System(ct, {"viscosity": c.lubricant_models.barus(case.eta0, case.alpha),
                       "density": c.lubricant_models.dowson_higginson(RHO_0), "eta_ref": case.eta0, "rho_ref": RHO_0,
                       "u_mean_m_per_s": k * case.u_mean},
                  {"h": h, "span_x": SPAN_ELLIPSE, "span_y": SPAN_Y * X_half / Y_half})
