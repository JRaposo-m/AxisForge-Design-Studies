"""The systems of v303: a line EHL contact (a roller on a flat, periodic strip along y) of given Moes ``M`` and ``L``, NOT solved.

Venner and Bos (1994) Table 1 (p. 155-156) print ``M`` 20, ``L`` 10, ``G`` 4730, ``U`` 1e-11 (mean-speed form), ``p_h`` 1.05 GPa,
Roelands ``alpha`` 1.7e-8 1/Pa and ``z`` 0.69 (p. 152), Dowson-Higginson 0.59 GPa / 1.34, domain X -4..1.5. The dimensional
inputs are built from them as for the circular case of v301: ``E' = L (2U)^(-1/4) / alpha`` gives ``G = alpha E'`` 4730,
``eta_0`` follows from ``alpha p_0 / z = ln(eta_0) + 9.67`` (``p_0`` 1.96e8 Pa is not printed for these cases and is assumed as in
Venner and Lubrecht 2000, OPEN GL-18), the speed from ``U`` and the load per unit length from r301 ``moes_inverse``; ``p_h`` then
follows from ``M``, ``L`` and ``alpha`` (``alpha_bar = L sqrt(M / 2 pi)``) and is the printed 1.05 GPa. ``R_x`` is the one free length
scale: ``node_scale`` puts the nodes on a power-of-two spacing with exactly the published node count.

The contact is one period of a strip periodic along y (``line=True``): the load is per unit length, the period is ``n_y h``.
SI units (m, Pa, N/m, Pa s).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import slippy.contact as c

from studies.methods.l100_dry_contact import ElementContact, contact_of, hertz
from studies.methods.l300_lubrication import node_scale
from studies.references.r_analytical.r300_lubrication.r301_ehl_film_and_rheology import moes_inverse

__all__ = ["LineCase", "System", "CASES", "system", "SPAN_LINE", "U_MEAN", "NU", "RHO_0", "P_0"]

U_MEAN = 1e-11        # [-] eta_0 u_m / (E' R_x), mean-speed form (VB 1994 p. 155 "U")
NU = 0.3              # [-] Poisson's ratio of both bodies: only E' enters the contact
RHO_0 = 870.0         # [kg/m^3] density at ambient pressure: only ratios enter
P_0 = 1.96e8          # [Pa] Roelands reference pressure (assumed for VB 1994, OPEN GL-18)
SPAN_LINE = (4.0, 1.5)   # (inlet, outlet) in half-widths: Venner and Bos 1994 p. 156 (X from -4 to 1.5)


@dataclass(frozen=True)
class LineCase:
    """A published line EHL case: groups, Roelands law (``alpha``, ``z``, ``p0``), density law and source rows."""

    name: str
    M: float
    L: float
    alpha: float
    z: float
    compressible: bool
    span_x: tuple[float, float]
    published: str
    published_case: str
    p0: float = P_0

    @property
    def eta0(self) -> float:
        """Viscosity at ambient pressure [Pa s] from Eq. (6.22) of Venner and Lubrecht 2000: ``alpha p_0 / z = ln(eta_0) + 9.67``."""
        return math.exp(self.alpha * self.p0 / self.z - 9.67)


CASES = {c_.name: c_ for c_ in (
    LineCase("VB1994_line_M20_dh", 20.0, 10.0, 1.7e-8, 0.69, True, SPAN_LINE, "VennerBos1994_line", "line_M20"),
    LineCase("VB1994_line_M20_incompressible", 20.0, 10.0, 1.7e-8, 0.69, False, SPAN_LINE, "VennerBos1994_line", "line_M20"))}


class System(NamedTuple):
    """An unsolved line EHL system: the contact, the lubricant arguments of ``solve_ehl``, the ``Grid.around`` arguments."""

    contact: ElementContact
    fluid: dict
    grid_args: dict


def system(case: LineCase, n_x: int, n_y: int = 16) -> System:
    """The contact, lubricant and grid arguments of ``case`` on ``n_x`` nodes along rolling and ``n_y`` along the strip period.

    Raises
    ------
    ValueError
        If r301 ``moes_inverse`` does not return the ``eta_0`` and ``alpha`` of the law, or from ``node_scale``.
    """
    h, a = node_scale(n_x, case.span_x)

    def build(R: float):
        E_prime = case.L * (2.0 * U_MEAN) ** -0.25 / case.alpha
        u_mean = U_MEAN * E_prime * R / case.eta0
        inv = moes_inverse(M=case.M, L=case.L, line=True, E_prime_Pa=E_prime, R_x_m=R, u_mean_m_per_s=u_mean,
                           roelands_z=case.z, roelands_p0_Pa=case.p0)
        if not (math.isclose(inv["eta0_Pa_s"], case.eta0, rel_tol=1e-9)
                and math.isclose(inv["alpha_initial_per_Pa"], case.alpha, rel_tol=1e-9)):
            raise ValueError(f"system {case.name}: moes_inverse gives eta0 {inv['eta0_Pa_s']}, alpha "
                             f"{inv['alpha_initial_per_Pa']}, not {case.eta0}, {case.alpha}")
        ct = contact_of((R, math.inf), (math.inf, math.inf), inv["w_N_per_m"], E=E_prime * (1.0 - NU**2), nu=NU, line=True,
                        label=f"{case.name}_{n_x}x{n_y}")
        return ct, u_mean

    R_trial = 1e-2
    ct, _ = build(R_trial)
    R = R_trial * a / hertz(ct.geometry, ct.load, ct.materials).b_m          # the half-width is linear in R_x at fixed M
    ct, u_mean = build(R)
    rho = (c.lubricant_models.dowson_higginson(RHO_0) if case.compressible
           else lambda pressure, **kwargs: np.full(np.shape(pressure), RHO_0))
    return System(ct, {"viscosity": c.lubricant_models.roelands(case.eta0, case.p0, case.z), "density": rho,
                       "eta_ref": case.eta0, "rho_ref": RHO_0, "u_mean_m_per_s": u_mean},
                  {"h": h, "span_x": case.span_x, "n_y_line": n_y})
