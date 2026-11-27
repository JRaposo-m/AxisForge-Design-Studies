"""The roller law and the ball stiffness judge of s001 (the family-specific part of the judge, until the family
studies of the restructure take it): the AxisForge roller law, the independent lamina sum (C7a), the groups of
derivation D5, the law check C7a / C7, and the exact-Hertz ``cp`` (C6, r02).
Units: AxisForge mm, N, rad; r03 SI (m, N).
"""
from __future__ import annotations

import functools
import math

import numpy as np
from axisforge.solvers.machine_elements.bearings.load_distribution.iso_16281.contact_solver import ISO16281RollerSolver

from studies.r00_analytical_references.r02_hertz_contact.hertz import hertz
from studies.r00_analytical_references.r03_load_zone import DELTA_P_OVER_DWE, phi_roller

# C7: |Q(AxisForge) / (c_L delta_p^(10/9) Phi(u)) - 1| <= min(0.15, 0.8 / max(u, 1)) / n_s on C7_U (review of D5,
# section 4: first-order midpoint error of the logarithmic ends, (10/9) ln 2 / (n_s u), and the oscillating edge,
# n_s |e| <= 0.126; worst |e| / bound 0.97 over n_s 30-200). Below u = 0.3 only recorded.
C7_U = tuple(float(u) for u in np.geomspace(0.3, 20.0, 60))


def roller_law(bearing):
    """The load-deflection law of ONE roller of the AxisForge lamina model, ``Q(delta)`` [N] of the approach
    ``delta`` [m] (r03 SI), as r03's ``law``.

    AxisForge's own ``ISO16281RollerSolver.elements`` (ISO/TS 16281 Eqs (36), (38)-(41), the ISO profile of
    Eqs (42)-(44), ``psi = 0``) at the ring displacement ``delta_r = delta + s/2``: the load of the roller on the load
    line, ``Q = sum_k c_s max(delta - 2 P(x_k), 0)^(10/9)``. Not a power law (the crowned laminae engage one after
    the other): :func:`n_eff` gives its local exponent.
    """
    j0 = int(np.argmin(np.abs(np.mod(np.asarray(bearing.phi_j) + np.pi, 2.0 * np.pi) - np.pi)))
    s = float(bearing.s)

    def law(delta_m):
        d = np.atleast_1d(np.asarray(delta_m, dtype=float))
        return np.array([float(np.sum(ISO16281RollerSolver.elements(bearing, 1e3 * x + 0.5 * s, 0.0)[3][j0]))
                         for x in d.ravel()]).reshape(d.shape)
    return law


def roller_lamina_sum(Dwe: float, Lwe: float, n_s: int, delta_mm: float) -> float:
    """Load [N] of one roller with the approach ``delta_mm`` [mm], written from ISO/TS 16281 alone (criterion C7a).

    Independent of AxisForge (its ``cs``, ``x_k``, ``P_xk`` are not read): ``n_s`` laminae of width ``L_we / n_s``
    centred at ``x_k = (L_we / n_s)(k + 1/2) - L_we / 2``; ``P(x) = 0.00035 D_we ln(1 / (1 - (2x / L_we)^2))``
    (Eq. (42), ``L_we <= 2.5 D_we`` only); ``q_k = (c_L / n_s) max(delta - 2 P(x_k), 0)^(10/9)``,
    ``c_L = 35 948 L_we^(8/9)`` (Eqs (35)-(37), (41) with ``psi = 0``). New: the judge of AxisForge's law cannot be
    AxisForge's own ``elements`` (that is ``roller_law``).
    """
    if Lwe > 2.5 * Dwe:
        raise ValueError(f"L_we {Lwe} > 2.5 D_we {Dwe}: Eqs (43)-(44), not covered by s001")
    x = (Lwe / n_s) * (np.arange(n_s) + 0.5) - 0.5 * Lwe
    P = 0.00035 * Dwe * np.log(1.0 / (1.0 - (2.0 * x / Lwe) ** 2))
    return float(35948.0 * Lwe ** (8.0 / 9.0) / n_s * np.sum(np.clip(delta_mm - 2.0 * P, 0.0, None) ** (10.0 / 9.0)))


def roller_groups(bearing, Fr_N: float) -> dict:
    """The groups of the roller ring (derivation D5): ``delta_p_mm = 0.0007 D_we``, ``s_hat_p = s / (2 delta_p)``,
    ``F_hat = F_r / (Z c_L delta_p^(10/9))`` (``c_L`` of AxisForge, ISO Eq. (35)). Units mm, N."""
    dp = DELTA_P_OVER_DWE * float(bearing.Dwe)
    return {"delta_p_mm": dp, "s_hat_p": 0.5 * float(bearing.s) / dp,
            "F_hat": Fr_N / (int(bearing.Z) * float(bearing.cL) * dp ** (10.0 / 9.0))}



_LAW_CHECKS: dict[tuple, dict] = {}


def law_check(bearing) -> dict:
    """C7a and C7 of one roller geometry (cached on ``(D_we, L_we, n_s)``) on the approaches ``u`` of ``C7_U``.

    ``C7a_rel``: max ``|Q_AF / Q_sum - 1|`` (``roller_law`` against :func:`roller_lamina_sum`); ``C7_e_max``: max
    ``|e|``, ``e = Q_AF / (c_L delta_p^(10/9) Phi(u)) - 1`` (r03 ``phi_roller``); ``C7_ratio``: max ``|e| / bound``,
    ``bound = min(0.15, 0.8 / max(u, 1)) / n_s``; ``C7_u_worst``, ``C7_e_worst`` the ``u`` and ``|e|`` of that maximum,
    ``C7_u_emax`` the ``u`` of the largest ``|e|``.
    """
    key = (float(bearing.Dwe), float(bearing.Lwe), int(bearing.n_s))
    if key not in _LAW_CHECKS:
        Dwe, Lwe, n_s = key
        dp, cL = DELTA_P_OVER_DWE * Dwe, float(bearing.cL)
        u = np.array(C7_U)
        q_af = roller_law(bearing)(1e-3 * dp * u)
        q_sum = np.array([roller_lamina_sum(Dwe, Lwe, n_s, dp * x) for x in u])
        e = q_af / (cL * dp ** (10.0 / 9.0) * phi_roller(u)) - 1.0
        ratio = np.abs(e) / (np.minimum(0.15, 0.8 / np.maximum(u, 1.0)) / n_s)
        i, j = int(np.argmax(ratio)), int(np.argmax(np.abs(e)))
        _LAW_CHECKS[key] = {"C7a_rel": float(np.max(np.abs(q_af / q_sum - 1.0))),
                            "C7_e_max": float(abs(e[j])), "C7_u_emax": float(u[j]), "C7_ratio": float(ratio[i]),
                            "C7_e_worst": float(abs(e[i])), "C7_u_worst": float(u[i]), "roller_law": f"{Dwe:g}/{Lwe:g}/{n_s}"}
    return _LAW_CHECKS[key]



def n_eff(law, delta_m: float, h: float = 1e-4) -> float:
    """Local exponent ``d ln Q / d ln delta`` of an element law at ``delta_m`` (central difference in ``ln delta``).

    On the AxisForge lamina law it returns the rippled exponent of the finite ``n_s`` (review of D5, N-4: up to 0.05
    around the continuous one): recorded only; the continuous ``n_eff(u)`` is r03 ``n_eff_roller``."""
    lo, hi = law(np.array([delta_m * (1.0 - h), delta_m * (1.0 + h)]))
    return float(math.log(hi / lo) / math.log((1.0 + h) / (1.0 - h)))



@functools.lru_cache(maxsize=None)
def cp_hertz(Dw: float, gamma: float, ri: float, re: float, E_MPa: float, nu: float) -> float:
    """Ball-raceway stiffness ``cp`` [N/mm^1.5] by exact Hertz (r02 ``hertz``, SlipPY ``hertz_full``; Johnson 1985
    Sec. 4.2): the ball on each raceway, approaches in series, ``cp = Q / (delta_i + delta_e)^1.5`` (ISO Eq. (10)).

    Same geometry as AxisForge's ``cp`` at ``gamma`` (AxisForge's ``D_w cos(alpha_0) / D_pw``): rolling-direction
    raceway radii ``D_w (1 - gamma) / (2 gamma)`` (inner, convex) and ``-D_w (1 + gamma) / (2 gamma)`` (outer,
    concave), groove radii ``-ri``, ``-re`` (concave); ``Dw, ri, re`` [mm], ``E_MPa`` [MPa]. ``cp`` does not
    depend on the load (``Q`` = 1 N is used).
    """
    Q, r_ball = 1.0, 0.5e-3 * Dw
    d = sum(hertz((r_ball, r_ball), (r_roll, -1e-3 * r_groove), 1e6 * E_MPa, nu, Q).delta_m
            for r_roll, r_groove in ((1e-3 * Dw * (1 - gamma) / (2 * gamma), ri),
                                     (-1e-3 * Dw * (1 + gamma) / (2 * gamma), re)))
    return Q / (1e3 * d) ** 1.5

