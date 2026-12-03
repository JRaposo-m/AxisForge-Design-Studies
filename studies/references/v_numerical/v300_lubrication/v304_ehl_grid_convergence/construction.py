"""The systems of v304: the circular (point) and the line EHL contact of Venner and Lubrecht 2000 / Venner and Bos 1994, NOT solved.

Two systems, each given by its Moes ``M`` and ``L``, its Roelands law and Dowson-Higginson density, as in v301 and v303 (a v case
imports no other v, so this module has its own copy of the construction):

* ``POINT``: Venner and Lubrecht 2000 case 1, ``M`` 20, ``L`` 10, ``alpha`` 2.2e-8 1/Pa, ``eta_0`` 0.04 Pa s (``z`` 0.668 from
  Eq. 6.22), ``p_0`` 1.96e8 Pa, domain X -4.5..1.5, Y -3..3 (LC1-R4);
* ``LINE``: Venner and Bos 1994 Table 1, ``M`` 20, ``L`` 10, ``alpha`` 1.7e-8, ``z`` 0.69, ``p_0`` 1.96e8 Pa (assumed, OPEN GL-18),
  domain X -4..1.5, a strip of ``n_y`` nodes.

``E' = L (2U)^(-1/4) / alpha`` for the speed group ``U``; ``eta_0``, the speed and the load from ``alpha``, ``z``, ``p_0`` and r301
``moes_inverse``; ``R_x`` is the free length scale that puts the nodes on a power-of-two spacing with the published node count
(``node_scale``). SI units (m, Pa, N or N/m, Pa s).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import slippy.contact as c

from studies.methods.l100_dry_contact import ElementContact, contact_of, hertz
from studies.methods.l300_lubrication import SPAN_EHL, node_scale
from studies.references.r_analytical.r300_lubrication.r301_ehl_film_and_rheology import moes_inverse

__all__ = ["EhlCase", "System", "POINT", "LINE", "system", "U_MEAN", "NU", "RHO_0", "P_0"]

U_MEAN = 1e-11        # [-] eta_0 u_m / (E' R_x), mean-speed form: any value gives the same dimensionless problem
NU = 0.3              # [-] Poisson's ratio of both bodies: only E' enters the contact
RHO_0 = 870.0         # [kg/m^3] density at ambient pressure: only ratios enter
P_0 = 1.96e8          # [Pa] Roelands reference pressure (VL2000 p. 184; assumed for VB 1994, OPEN GL-18)


@dataclass(frozen=True)
class EhlCase:
    """A published EHL case (Roelands, Dowson-Higginson): groups, law constants, domain and the rows to compare with.

    ``span_x`` (inlet, outlet) is in half-widths of the contact; ``span_y`` (half-widths of a point contact, unused for a line).
    ``published`` and ``published_case`` select the rows of ``literature/published``.
    """

    name: str
    line: bool
    M: float
    L: float
    alpha: float
    z: float
    span_x: tuple[float, float]
    span_y: float
    published: str
    published_case: str
    p0: float = P_0

    @property
    def eta0(self) -> float:
        """Viscosity at ambient pressure [Pa s] from Eq. (6.22) of Venner and Lubrecht 2000: ``alpha p_0 / z = ln(eta_0) + 9.67``."""
        return math.exp(self.alpha * self.p0 / self.z - 9.67)


_VL_Z = 2.2e-8 * P_0 / (math.log(0.04) + 9.67)         # VL2000: eta_0 0.04 Pa s with alpha 2.2e-8 -> z 0.668 (printed "0.67")
POINT = EhlCase("VL2000_M20_roelands", False, 20.0, 10.0, 2.2e-8, _VL_Z, SPAN_EHL, 3.0, "VennerLubrecht2000_circular_M20", "case1")
LINE = EhlCase("VB1994_line_M20_dh", True, 20.0, 10.0, 1.7e-8, 0.69, (4.0, 1.5), 0.0, "VennerBos1994_line", "line_M20")


class System(NamedTuple):
    """An unsolved EHL system: the contact, the lubricant arguments of ``solve_ehl`` and those of ``Grid.around``."""

    contact: ElementContact
    fluid: dict
    grid_args: dict


def system(case: EhlCase, n_x: int, n_y: int = 16, *, span_x: tuple[float, float] | None = None) -> System:
    """The contact, lubricant and grid arguments of ``case`` on ``n_x`` nodes along rolling.

    Parameters
    ----------
    case : EhlCase
    n_x : int
        Nodes along grid x over ``span_x``.
    n_y : int
        Nodes along the strip period of a line (ignored for a point contact, whose y extent is ``case.span_y``).
    span_x : (float, float), optional
        (inlet, outlet) in half-widths, default ``case.span_x`` (the domain sweep G3 passes another).

    Raises
    ------
    ValueError
        If r301 ``moes_inverse`` does not return the ``eta_0`` and ``alpha`` of the law, or from ``node_scale``.
    """
    span_x = span_x or case.span_x
    h, a = node_scale(n_x, span_x)

    def build(R: float):
        E_prime = case.L * (2.0 * U_MEAN) ** -0.25 / case.alpha
        u_mean = U_MEAN * E_prime * R / case.eta0
        inv = moes_inverse(M=case.M, L=case.L, line=case.line, E_prime_Pa=E_prime, R_x_m=R, u_mean_m_per_s=u_mean,
                           roelands_z=case.z, roelands_p0_Pa=case.p0)
        if not (math.isclose(inv["eta0_Pa_s"], case.eta0, rel_tol=1e-9)
                and math.isclose(inv["alpha_initial_per_Pa"], case.alpha, rel_tol=1e-9)):
            raise ValueError(f"system {case.name}: moes_inverse gives eta0 {inv['eta0_Pa_s']}, alpha "
                             f"{inv['alpha_initial_per_Pa']}, not {case.eta0}, {case.alpha}")
        E, label = E_prime * (1.0 - NU**2), f"{case.name}_{n_x}"
        if case.line:
            ct = contact_of((R, math.inf), (math.inf, math.inf), inv["w_N_per_m"], E=E, nu=NU, line=True, label=label)
        else:
            ct = contact_of(R, math.inf, inv["load_N"], E=E, nu=NU, label=label)
        return ct, u_mean

    R_trial = 1e-2
    ct, _ = build(R_trial)
    R = R_trial * a / hertz(ct.geometry, ct.load, ct.materials).b_m          # the half-width is linear in R_x at fixed M
    ct, u_mean = build(R)
    return System(ct, {"viscosity": c.lubricant_models.roelands(case.eta0, case.p0, case.z),
                       "density": c.lubricant_models.dowson_higginson(RHO_0), "eta_ref": case.eta0, "rho_ref": RHO_0,
                       "u_mean_m_per_s": u_mean},
                  {"h": h, "span_x": span_x, **({"n_y_line": n_y} if case.line else {"span_y": case.span_y})})
