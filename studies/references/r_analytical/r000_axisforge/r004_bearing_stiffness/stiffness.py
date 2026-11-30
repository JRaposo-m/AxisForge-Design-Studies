"""Stiffness of a single-row angular-contact ball bearing and the dimensionless Hertz point contact (r004).

Two analytical pieces that AxisForge's bearing stiffness rests on (README sections 1-3):

* Hernot, Sartor and Guillot (2000): with rigid rings and a contact angle that does not change under load,
  every ball is a nonlinear spring ``Q = k delta^n`` whose compression is the projection of the inner-ring
  displacement ``(delta_a, delta_r)`` on its contact line (Eqs 1-2). Rewriting ``Q = k delta^(n-1) delta``
  (Eq. 10) turns the load-displacement law into ``[K]{delta} = {F}`` (Eq. 12) with a 2x2 *secant* matrix
  ``K`` built from three load-distribution integrals ``J_aa``, ``J_ra``, ``J_rr`` (Eqs 13-14); the tangent
  matrix is ``K_T = n K`` (Eq. 16).
* Harris and Kotzalas (2007, vol. 1, ch. 6): the Hertz point contact in dimensionless form, ``a*``, ``b*``,
  ``delta*`` as functions of the curvature difference ``F(rho)`` through the ellipticity ``kappa = a/b`` and
  the complete elliptic integrals (Eqs 6.30-6.32, 6.44-6.46, Table 6.1).

An independent judge (D-0036 amendment rule 13): NumPy, SciPy and the standard library only, nothing from
``studies/`` (r002's Sjovall quadrature is the same technique, written again here, not imported), no AxisForge
and no SlipPY (``hertz_full`` could give ``a*``, ``b*``, ``delta*``; own elliptic integrals keep r004 free of it).

Conventions:

* Units: any consistent set; the docstrings quote SI (m, N, ``k`` in N/m^n, ``K`` in N/m). Hernot's own example
  uses mm and N (``k`` in N mm^-1.5); the formulas do not care.
* ``psi`` [rad] is the azimuth of a ball measured from the direction of the radial displacement ``delta_r``
  (Hernot Fig. 2: ``psi = 0`` is the most heavily loaded ball).
* ``delta_r >= 0`` (the radial axis is chosen along the displacement); ``delta_a`` is positive when it
  compresses the contacts of contact angle ``alpha`` (Hernot Fig. 1).
* ``alpha`` [rad] is the same for every ball and does not change under load (Hernot Sec. 2.1).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ellipe, ellipkm1

__all__ = ["N_POINT", "stiffness_integrals", "hernot_fits", "stiffness_matrix", "hertz_dimensionless"]

N_POINT = 1.5   # load-deflection exponent of a Hertz point (ball) contact, Q ~ delta^(3/2) (Hernot Eq. 3)


def _check_n(n: float) -> None:
    if not (math.isfinite(n) and n >= 1.0):
        # n >= 1: Hertz gives 3/2 (point contact); n < 1 would be a softening contact and the integrand
        # exponent n - 1 would become a non-integrable singularity at the zone edge for n - 1 <= -1
        raise ValueError(f"load-deflection exponent n must be finite and >= 1, got {n}")


def _check_eps(eps: float) -> None:
    if not eps >= 0.0:                       # also rejects nan
        raise ValueError(f"eps must be >= 0, got {eps}")


def stiffness_integrals(eps: float, n: float = N_POINT) -> dict:
    """Hernot's load-distribution integrals ``J_aa``, ``J_ra``, ``J_rr`` of the secant stiffness matrix.

    The compression of the ball at azimuth ``psi`` is ``delta_psi = A f(psi)`` with
    ``A = delta_a sin(alpha) + delta_r cos(alpha)`` (the most loaded ball, Eq. 5) and
    ``f(psi) = max(0, 1 - (1 - cos psi) / (2 eps))`` (Eqs 1, 2, 8). Writing the ball load as
    ``Q = k A^(n-1) f^(n-1) delta_psi`` (Eq. 10) and spreading the ``Z`` balls evenly round the circle
    (continuous limit) gives the stiffness integrals of Eq. (14)::

        J_aa(eps) = 1/(2 pi) int_0^{2 pi} f^(n-1)              dpsi
        J_ra(eps) = 1/(2 pi) int_0^{2 pi} f^(n-1) cos psi      dpsi
        J_rr(eps) = 1/(2 pi) int_0^{2 pi} f^(n-1) cos^2 psi    dpsi

    They are Sjovall's ``J_a``, ``J_r`` with the power ``n`` lowered to ``n - 1`` (Hernot p. 85), plus the new
    ``J_rr``. Consequently ``stiffness_integrals(eps, n + 1)`` returns Sjovall's ``J_a`` (as ``J_aa``) and
    ``J_r`` (as ``J_ra``) for the exponent ``n``, the integrals of the force law Eq. (9).

    Parameters
    ----------
    eps : float
        Load distribution factor [-], ``eps = (1 + delta_a tan(alpha) / delta_r) / 2`` (Eq. 8), ``>= 0``.
        ``eps < 1``: part of the circle loaded; ``eps >= 1``: every ball loaded; ``math.inf``: pure axial
        displacement (every ball equally loaded).
    n : float
        Load-deflection exponent [-] of the ball contact, ``>= 1``; 1.5 for Hertz point contact (Table 2).

    Returns
    -------
    dict
        ``J_aa``, ``J_ra``, ``J_rr`` [-].

    Notes
    -----
    Hernot evaluates Eq. (14) "from a basic Riemann integration using rectangles" (p. 85) without printing the
    step; r004 integrates it to about 1e-12 instead (README section 3, criterion C1 is a RECORD). The limits are
    ``eps = 0``: all zero (no ball loaded); ``eps -> inf``: ``J_aa = 1``, ``J_ra = 0``, ``J_rr = 1/2``
    (Table 2, last row).

    References
    ----------
    Hernot2000 Eqs (1)-(14) (p. 84-85), Table 2 (p. 89); the quadrature technique of r002 ``sjovall_integrals``
    (Harris2007_vol1 Eqs 7.67, 7.69).
    """
    _check_n(n)
    _check_eps(eps)
    if eps == 0.0:
        return {"J_aa": 0.0, "J_ra": 0.0, "J_rr": 0.0}
    if math.isinf(eps):
        # f = 1 all round: the mean of 1, cos psi and cos^2 psi over the circle
        return {"J_aa": 1.0, "J_ra": 0.0, "J_rr": 0.5}
    p = n - 1.0     # Eq. (14): the power of the bracket is n - 1, not n
    # Even integrands: (1/2 pi) int_0^{2 pi} = (1/pi) int_0^{psi_l}, psi_l the zone edge (pi when eps >= 1).
    # Substitution u = (1 - cos psi) / (2 eps): f = 1 - u, cos psi = 1 - 2 eps u and
    # dpsi = sqrt(eps) du / (sqrt(u) sqrt(1 - eps u)). The square-root ends (psi = 0, the zone edge, psi = pi)
    # and the power (1 - u)^p become Jacobi weights (x - a)^s (b - x)^t that QUADPACK integrates exactly
    # ('alg'), leaving a smooth function: exact rewriting, not an approximation (r002's technique).
    # far below the four printed digits; the absolute floor 1e-14 is for J_ra at large eps, a sum of positive and
    # negative cos psi lobes that cancel to ~ (n-1)/(4 eps): its relative accuracy is limited by roundoff
    opts = {"epsabs": 1e-14, "epsrel": 1e-12, "limit": 200}
    out = {}
    for key, power in (("J_aa", 0), ("J_ra", 1), ("J_rr", 2)):    # g(psi) = cos^power psi
        if eps < 1.0:     # partial zone: u in [0, 1], f vanishes at u = 1 (psi = psi_l = acos(1 - 2 eps))
            val = quad(lambda u: math.sqrt(eps / (1.0 - eps * u)) * (1.0 - 2.0 * eps * u) ** power, 0.0, 1.0,
                       weight="alg", wvar=(-0.5, p), **opts)[0]
        elif eps == 1.0:  # the zone closes at psi = pi: (1 - u)^p and (1 - u)^(-1/2) merge into one weight
            val = quad(lambda u: (1.0 - 2.0 * u) ** power, 0.0, 1.0, weight="alg", wvar=(-0.5, p - 0.5),
                       **opts)[0]
        else:             # full ring: u in [0, 1/eps], f >= 1 - 1/eps > 0; sqrt(eps)/sqrt(1 - eps u) = (1/eps - u)^(-1/2)
            val = quad(lambda u: (1.0 - u) ** p * (1.0 - 2.0 * eps * u) ** power, 0.0, 1.0 / eps,
                       weight="alg", wvar=(-0.5, -0.5), **opts)[0]
        out[key] = val / math.pi
    return out


def hernot_fits(eps: float) -> dict:
    """Hernot's closed-form approximations of ``J_aa``, ``J_ra``, ``J_rr`` for a ball bearing (n = 1.5).

    Sums of powers of ``eps`` fitted by Hernot to Eq. (14) with ``n - 1 = 0.5``, one set for
    ``0 <= eps <= 1`` and one for ``eps >= 1`` (both give the same value at ``eps = 1``: 0.6366, 0.2122,
    0.2971). Coefficients copied from Appendix 1. Hernot states the relative gap to the exact integrals is
    above 1 % "only for very small values of J_ra (J_ra < 5e-3)".

    Parameters
    ----------
    eps : float
        Load distribution factor [-], ``>= 0``; ``math.inf`` gives the limits 1, 0, 1/2.

    Returns
    -------
    dict
        ``J_aa``, ``J_ra``, ``J_rr`` [-] (approximations).

    References
    ----------
    Hernot2000 Appendix 1 (p. 88-89).
    """
    _check_eps(eps)
    if eps <= 1.0:
        return {"J_aa": (5000 * eps ** 0.5 + 793 * eps ** 1.6 + 423 * eps ** 4.7 + 150 * eps ** 25.1) / 10000,
                "J_ra": (4984 * eps ** 0.5 - 2208 * eps ** 1.6 - 510 * eps ** 5.1 - 144 * eps ** 25.9) / 10000,
                "J_rr": (5024 * eps ** 0.5 - 3594 * eps ** 1.4 + 1358 * eps ** 3.8 + 183 * eps ** 23.5) / 10000}
    # eps >= 1: 1/eps^x -> 0 as eps -> inf, which leaves the limits 1, 0, 1/2 (inf ** -x is 0.0 in Python)
    return {"J_aa": (10000 - 2564 / eps - 822 / eps ** 2.8 - 248 / eps ** 16.6) / 10000,
            "J_ra": (1271 / eps + 530 / eps ** 2.5 + 238 / eps ** 8.5 + 83 / eps ** 39.7) / 10000,
            "J_rr": (5000 - 1297 / eps - 531 / eps ** 3 - 201 / eps ** 18.5) / 10000}


def stiffness_matrix(Z: int, k: float, n: float, alpha: float, delta_a: float, delta_r: float) -> dict:
    """Secant stiffness matrix ``K`` of a single-row angular-contact ball bearing (2 DOF, Hernot Eq. 13).

    With rigid rings and a fixed contact angle, the external force on the inner ring balancing the ball loads
    is ``{F_a, F_r} = [K] {delta_a, delta_r}`` (Eq. 12), with::

        K11 = Z k A^(n-1) sin^2(alpha)            J_aa(eps)
        K12 = Z k A^(n-1) sin(alpha) cos(alpha)   J_ra(eps)
        K22 = Z k A^(n-1) cos^2(alpha)            J_rr(eps)

    ``A = delta_a sin(alpha) + delta_r cos(alpha)`` is the compression of the most loaded ball (Eq. 5) and
    ``eps`` the load distribution factor (Eq. 8). ``K`` is a *secant* matrix: it depends on the displacement
    and multiplies the whole displacement. The tangent matrix (the derivative of the force) is ``K_T = n K``
    (Eq. 16). Not AxisForge's ``K_r = F_r/delta_r``, ``K_a = F_a/delta_a`` (uncoupled secant; README section 3,
    finding AF-F8).

    Parameters
    ----------
    Z : int
        Number of balls [-], ``>= 1``.
    k : float
        Load-deflection factor of one ball, both contacts in series [N/m^n] (``Q = k delta^n``, Eq. 3), ``> 0``.
    n : float
        Load-deflection exponent [-], ``>= 1`` (1.5 for balls).
    alpha : float
        Contact angle [rad], ``0 <= alpha < pi/2``, the same for every ball and constant under load.
    delta_a : float
        Axial displacement of the inner ring [m], positive when it compresses the contacts of angle ``alpha``.
    delta_r : float
        Radial displacement of the inner ring [m], ``>= 0`` (along ``psi = 0``).

    Returns
    -------
    dict
        ``K``: 2x2 ``numpy`` array ``[[K11, K12], [K12, K22]]`` [N/m] acting on ``(delta_a, delta_r)``;
        ``eps``: the load distribution factor [-] (``math.inf`` when ``delta_r = 0``, 0 when no ball is
        compressed, ``A <= 0``, and then ``K = 0``).

    References
    ----------
    Hernot2000 Eqs (1)-(16) (p. 84-85).
    """
    _check_n(n)
    if not (isinstance(Z, (int, np.integer)) and Z >= 1):
        raise ValueError(f"Z must be an integer >= 1, got {Z}")
    if not (math.isfinite(k) and k > 0.0):
        raise ValueError(f"k must be finite and > 0, got {k}")
    if not 0.0 <= alpha < 0.5 * math.pi:
        # alpha = pi/2 is a thrust bearing: no radial stiffness and eps undefined (tan alpha infinite)
        raise ValueError(f"alpha must be in [0, pi/2) rad, got {alpha}")
    if not (math.isfinite(delta_a) and math.isfinite(delta_r) and delta_r >= 0.0):
        raise ValueError(f"delta_a must be finite and delta_r finite and >= 0, got {delta_a}, {delta_r}")
    s, c = math.sin(alpha), math.cos(alpha)
    A = delta_a * s + delta_r * c         # Eq. (5): compression of the ball at psi = 0, the most loaded one
    if A <= 0.0:                          # no ball compressed (eps <= 0): the bearing carries nothing
        return {"K": np.zeros((2, 2)), "eps": 0.0}
    # Eq. (8); delta_r = 0 with A > 0 is a pure axial displacement: every ball equally compressed
    eps = math.inf if delta_r == 0.0 else 0.5 * (1.0 + delta_a * math.tan(alpha) / delta_r)
    J = stiffness_integrals(eps, n)
    Ke = Z * k * A ** (n - 1.0)           # common factor of Eq. (13) [N/m]
    K12 = Ke * s * c * J["J_ra"]
    return {"K": np.array([[Ke * s * s * J["J_aa"], K12], [K12, Ke * c * c * J["J_rr"]]]), "eps": eps}


def _F_rho_of_kappa(kappa: float) -> float:
    """Eq. (6.30): curvature difference ``F(rho)`` of the Hertz ellipse of ellipticity ``kappa = a/b >= 1``."""
    if kappa == 1.0:
        return 0.0                         # circular contact: the 0/0 of Eq. (6.30) has the limit 0
    q = 1.0 / (kappa * kappa)              # complementary parameter 1 - m of the elliptic integrals
    K, E = ellipkm1(q), ellipe(1.0 - q)    # Eqs (6.31), (6.32): parameter m = 1 - 1/kappa^2 (SciPy convention)
    return ((kappa * kappa + 1.0) * E - 2.0 * K) / ((kappa * kappa - 1.0) * E)


def hertz_dimensionless(F_rho: float) -> dict:
    """Dimensionless semi-axes ``a*``, ``b*`` and approach ``delta*`` of a Hertz point contact (Harris Table 6.1).

    Two smooth elastic bodies pressed by ``Q`` touch on an ellipse of semi-axes ``a >= b``. Their shape enters
    only through the curvature sum ``Sum rho`` and the curvature difference ``F(rho)`` (Eq. 2.26), and
    ``F(rho)`` fixes the ellipticity ``kappa = a/b`` (Eq. 6.30)::

        F(rho) = [(kappa^2 + 1) E - 2 F] / [(kappa^2 - 1) E]

    with ``F``, ``E`` the complete elliptic integrals of the first and second kind of parameter
    ``1 - 1/kappa^2`` (Eqs 6.31-6.32). Then (Eqs 6.44-6.46)::

        a* = (2 kappa^2 E / pi)^(1/3),   b* = (2 E / (pi kappa))^(1/3),   delta* = (2 F / pi) (pi / (2 kappa^2 E))^(1/3)

    and ``a = a* [3Q/(2 Sum rho) ((1 - xi_I^2)/E_I + (1 - xi_II^2)/E_II)]^(1/3)``, ``b`` likewise,
    ``delta = delta* [...]^(2/3) Sum rho / 2`` (Eqs 6.38, 6.40, 6.42). All three equal 1 for a circular
    contact (``F(rho) = 0``, ``kappa = 1``).

    Parameters
    ----------
    F_rho : float
        Curvature difference ``F(rho)`` [-], ``0 <= F_rho < 1`` (``1`` is the line contact, ``kappa`` infinite).

    Returns
    -------
    dict
        ``kappa`` (``a/b`` [-]), ``a_star``, ``b_star``, ``delta_star`` [-].

    Notes
    -----
    ``kappa`` is the root of Eq. (6.30) found by ``brentq`` on ``ln kappa`` in ``[0, ln 1e8]`` (``F(rho)``
    rises monotonically from 0 to 1 with ``kappa``). Near ``kappa = 1`` Eq. (6.30) is a difference of nearly
    equal terms: ``F_rho`` below about 1e-6 loses relative accuracy (not used by Table 6.1, smallest 0.1075).
    AxisForge's ``_chi`` solves the same equation in the ISO/TS 16281 form (Eq. 2) for ``chi = kappa``.

    References
    ----------
    Harris2007_vol1 Eqs 6.30-6.32 (PDF p. 127-128), 6.38-6.46 and Table 6.1 (PDF p. 128-129).
    """
    if not 0.0 <= F_rho < 1.0:            # also rejects nan
        raise ValueError(f"F_rho must be in [0, 1), got {F_rho}")
    if F_rho == 0.0:
        kappa = 1.0
    else:
        hi = math.log(1e8)                # kappa = 1e8: 1 - F(rho) ~ 2 ln(4 kappa)/kappa^2 ~ 4e-15
        if _F_rho_of_kappa(math.exp(hi)) <= F_rho:
            raise ValueError(f"F_rho = {F_rho} is too close to 1 (kappa above 1e8)")
        t = brentq(lambda t: _F_rho_of_kappa(math.exp(t)) - F_rho, 0.0, hi, xtol=1e-15, rtol=4 * np.finfo(float).eps)
        kappa = math.exp(t)
    q = 1.0 / (kappa * kappa)
    K, E = ellipkm1(q), ellipe(1.0 - q)    # both pi/2 at kappa = 1 (circle)
    return {"kappa": kappa,
            "a_star": (2.0 * kappa * kappa * E / math.pi) ** (1.0 / 3.0),                         # Eq. (6.44)
            "b_star": (2.0 * E / (math.pi * kappa)) ** (1.0 / 3.0),                               # Eq. (6.45)
            "delta_star": 2.0 * K / math.pi * (math.pi / (2.0 * kappa * kappa * E)) ** (1.0 / 3.0)}  # Eq. (6.46)
