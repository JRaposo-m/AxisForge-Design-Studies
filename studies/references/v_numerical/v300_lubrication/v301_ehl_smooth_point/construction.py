"""The systems of v301: a circular EHL contact (a steel ball on a flat) of given Moes ``M`` and ``L``, returned NOT solved.

A smooth, isothermal, Newtonian circular EHL contact is fixed by its dimensionless groups, and Venner and Lubrecht
(2000) and Venner and Bos (1994) print ``M``, ``L``, the viscosity law and the density law. The dimensional inputs are
built from them so that every printed derived input is reproduced (``alpha_bar = alpha p_h``, ``p_h``):

* the lubricant law of the book is fixed: ``alpha``, the Roelands ``z`` and ``p_0`` (VL2000 p. 213 and the listing App. H
  print ``alpha`` and ``eta_0``; ``z`` follows from Eq. (6.22), ``alpha p_0 / z = ln(eta_0) + 9.67``; VB 1994 p. 152 prints
  ``alpha`` and ``z``; ``p_0`` is not printed there and is assumed 1.96e8 Pa as in VL2000, OPEN GL-18);
* ``E' = L (2 U)^(-1/4) / alpha`` for the speed ``U`` (mean-speed form, ``eta_0 u_m / (E' R_x)``): ``L = alpha E' U_sum^(1/4)``;
* ``p_h`` then follows from ``M``, ``L`` and ``alpha`` alone (it does not depend on ``U``), which keeps the Roelands law at
  the book's ``p_h / p_0``; ``u_m = U E' R_x / eta_0`` and the load come from r301 ``moes_inverse``;
* ``R_x`` is the one free length scale (the problem is dimensionless): it puts the nodes on a power-of-two spacing
  with exactly the published node count (:func:`studies.methods.l300_lubrication.node_scale`).

SI units (m, Pa, N, Pa s); the lubricant is Roelands or Barus, Dowson-Higginson or incompressible.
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

__all__ = ["CircularCase", "System", "CASES", "system", "U_MEAN", "NU", "RHO_0", "P_0"]

U_MEAN = 1e-11        # [-] speed group eta_0 u_m / (E' R_x), mean-speed form: any value gives the same dimensionless problem
NU = 0.3              # [-] Poisson's ratio of both bodies: only E' enters the contact
RHO_0 = 870.0         # [kg/m^3] density at ambient pressure: only ratios enter
P_0 = 1.96e8          # [Pa] Roelands reference pressure (VL2000 p. 184; assumed for VB 1994, OPEN GL-18)
_VL_ETA_0 = 0.04      # [Pa s] VL2000 p. 213 / listing App. H, with alpha 2.2e-8: z from Eq. (6.22)
_VL_ALPHA = 2.2e-8    # [1/Pa]
_VL_Z = _VL_ALPHA * P_0 / (math.log(_VL_ETA_0) + 9.67)         # 0.668 (printed "0.67")


@dataclass(frozen=True)
class CircularCase:
    """A published circular EHL case: its groups, lubricant law, domain, source rows and whether it is judged.

    ``viscosity`` is ``"roelands"`` or ``"barus"``; ``compressible`` means Dowson-Higginson (0.59 GPa, 1.34), else a constant
    density. ``span_x`` (inlet, outlet) and ``span_y`` are in half-widths of the contact (``Grid.around``). ``published``
    and ``published_case`` select the rows of ``literature/published`` to compare with; ``judged`` is False for the cases
    the README records only.
    """

    name: str
    M: float
    L: float
    alpha: float
    z: float
    viscosity: str
    compressible: bool
    span_x: tuple[float, float]
    span_y: float
    published: str
    published_case: str
    judged: bool
    p0: float = P_0

    @property
    def eta0(self) -> float:
        """Viscosity at ambient pressure [Pa s] from Eq. (6.22): ``alpha p_0 / z = ln(eta_0) + 9.67``."""
        return math.exp(self.alpha * self.p0 / self.z - 9.67)


def _vl(name, M, span_x, span_y, viscosity, case):
    return CircularCase(name, M, 10.0, _VL_ALPHA, _VL_Z, viscosity, viscosity == "roelands", span_x, span_y,
                        "VennerLubrecht2000_circular", case, True)


def _vb(name, compressible):
    return CircularCase(name, 50.0, 10.0, 1.7e-8, 0.69, "roelands", compressible, SPAN_EHL, 3.0,
                        "VennerBos1994_circular_M50", "M50", False)


# VL2000 Tables 6.9-6.15 (judged, V1): M 20 domain X -4.5..1.5, Y -3..3 (p. 195); M 200 X -2.5..1.5, Y -2..2 (p. 198).
# VB 1994 Table 3 (M 50, L 10; RECORD, V3 with the errata doubt LP-11).
CASES = {c_.name: c_ for c_ in (
    _vl("VL2000_M20_barus", 20.0, SPAN_EHL, 3.0, "barus", "case1"),
    _vl("VL2000_M20_roelands", 20.0, SPAN_EHL, 3.0, "roelands", "case1"),
    _vl("VL2000_M200_barus", 200.0, (2.5, 1.5), 2.0, "barus", "case2"),
    _vl("VL2000_M200_roelands", 200.0, (2.5, 1.5), 2.0, "roelands", "case2"),
    _vb("VB1994_M50_roelands_dh", True), _vb("VB1994_M50_roelands_incompressible", False))}


class System(NamedTuple):
    """An unsolved EHL system: the contact, the lubricant arguments of ``solve_ehl`` and those of ``Grid.around``."""

    contact: ElementContact
    fluid: dict
    grid_args: dict


def system(case: CircularCase, n_x: int) -> System:
    """The contact, lubricant and grid arguments of ``case`` on a grid of ``n_x`` nodes along the rolling axis.

    Raises
    ------
    ValueError
        If r301 ``moes_inverse`` does not return the ``eta_0`` and ``alpha`` of the law (the construction is then not
        the case), or from ``node_scale``.
    """
    h, a = node_scale(n_x, case.span_x)

    def build(R: float):
        E_prime = case.L * (2.0 * U_MEAN) ** -0.25 / case.alpha
        u_mean = U_MEAN * E_prime * R / case.eta0
        inv = moes_inverse(M=case.M, L=case.L, line=False, E_prime_Pa=E_prime, R_x_m=R, u_mean_m_per_s=u_mean,
                           roelands_z=case.z, roelands_p0_Pa=case.p0)
        if not (math.isclose(inv["eta0_Pa_s"], case.eta0, rel_tol=1e-9)
                and math.isclose(inv["alpha_initial_per_Pa"], case.alpha, rel_tol=1e-9)):
            raise ValueError(f"system {case.name}: moes_inverse gives eta0 {inv['eta0_Pa_s']}, alpha "
                             f"{inv['alpha_initial_per_Pa']}, not {case.eta0}, {case.alpha}")
        ct = contact_of(R, math.inf, inv["load_N"], E=E_prime * (1.0 - NU**2), nu=NU, label=f"{case.name}_{n_x}")
        return ct, u_mean

    R_trial = 1e-2
    ct, _ = build(R_trial)
    R = R_trial * a / hertz(ct.geometry, ct.load, ct.materials).b_m          # the half-width is linear in R_x at fixed M
    ct, u_mean = build(R)
    eta = (c.lubricant_models.roelands(case.eta0, case.p0, case.z) if case.viscosity == "roelands"
           else c.lubricant_models.barus(case.eta0, case.alpha))
    rho = (c.lubricant_models.dowson_higginson(RHO_0) if case.compressible
           else lambda pressure, **kwargs: np.full(np.shape(pressure), RHO_0))
    return System(ct, {"viscosity": eta, "density": rho, "eta_ref": case.eta0, "rho_ref": RHO_0, "u_mean_m_per_s": u_mean},
                  {"h": h, "span_x": case.span_x, "span_y": case.span_y})
