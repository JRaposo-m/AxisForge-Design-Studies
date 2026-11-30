"""Static load zone of a single-row rolling bearing with rigid rings (r03).

Harris and Kotzalas (2007, vol. 1, ch. 7): every rolling element is a nonlinear spring ``Q = K_n delta^n``
between two rigid rings; a relative ring displacement (radial ``delta_r``, axial ``delta_a``) compresses
the elements on one side, the compression falls off with the azimuth ``psi`` and the elements beyond the
limiting angle ``psi_l`` are unloaded. The sum of the element forces balances the applied load. In the
continuous limit (many elements) the sums become the Sjovall integrals ``J_r(eps)``, ``J_a(eps)``
(Harris Tables 7.1, 7.4). The element spring constant ``K_n`` is an input: the Hertz series of the two
contact constants ``K_i``, ``K_o`` (:func:`ball_deflection`), which the caller takes from Hertz (r02 in a v
case). README sections 2-4.

An independent judge (D-0036 amendment rule 13): NumPy, SciPy and the standard library only, nothing from
``studies/``; of the library functions rule 13 allows (``R_VERIFIED``: SlipPY ``hertz_full``) it needs none.

Conventions:

* SI throughout: m, N, Pa; ``K_n`` in N/m^n.
* ``psi`` [rad] is the azimuth of an element measured from the direction of the radial ring displacement
  ``delta_r`` (Harris Fig. 7.1, Fig. 7.13: ``psi = 0`` at the most heavily loaded element). How this maps on
  the azimuth of AxisForge is the v case's business (convention-dependent, R-003; OPEN R5-08).
* ``delta_r >= 0`` is the radial displacement of one ring relative to the other along ``psi = 0``;
  ``delta_a`` the axial one, positive when it loads the contacts of contact angle ``alpha > 0``.
* ``clearance_m`` is the diametral clearance ``P_d`` (Harris Eq. 7.10): positive = clearance, negative =
  interference (preload, Harris Fig. 7.3c).
* The contact angle is the same for every element and does not change under load (Harris Sec. 7.5.1: "the
  contact angle alpha is assumed identical for all loaded balls or rollers"), except in
  :func:`thrust_contact_angle`, which solves for the angle a centric thrust produces (Harris Eqs 7.30, 7.36).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import beta

__all__ = ["N_POINT", "N_LINE", "sjovall_integrals", "stribeck_constant", "two_row_integrals", "life_integrals",
           "ball_deflection", "ring_load_distribution", "solve_ring_displacement", "thrust_contact_angle",
           "K_LIGHT_ROLLER", "DELTA_P_OVER_DWE", "phi_roller", "dphi_roller", "n_eff_roller", "phi_roller_long",
           "ring_roller"]

N_POINT = 1.5   # load-deflection exponent of a point (ball) contact, Q ~ delta^(3/2) (Harris Eq. 7.2)
# OPEN R5-01: Harris Eq. 7.4 states n = 10/9 for a line contact, but Tables 7.1 and 7.4 are computed
# with n = 1.1 (every printed line value is reproduced with 1.1, several miss with 10/9; Eq. 7.62 also
# prints n = 1.11, PDF p. 170, which misses like 10/9). r03 takes 1.1 so that its line integrals are those printed.
N_LINE = 1.1


def _check_n(n: float) -> None:
    if not (math.isfinite(n) and n >= 1.0):
        # n >= 1: Hertz gives 3/2 (point) and about 10/9 (line); n < 1 would be a softening contact
        raise ValueError(f"load-deflection exponent n must be finite and >= 1, got {n}")


def sjovall_integrals(eps: float, *, n: float = N_POINT) -> dict:
    """Sjovall radial and axial load-distribution integrals of a single-row bearing.

    With the element compression ``delta_psi = delta_max [1 - (1 - cos psi) / (2 eps)]`` (Harris Eq. 7.11,
    7.60) and ``Q = K_n delta^n``, the element load relative to the most loaded one is
    ``Q_psi / Q_max = [1 - (1 - cos psi) / (2 eps)]^n`` (Eq. 7.15, 7.62). Spreading the ``Z`` elements
    evenly around the circle (continuous limit) turns the force sums into

    ``J_r(eps) = 1/(2 pi) int_{-psi_l}^{psi_l} [1 - (1 - cos psi)/(2 eps)]^n cos psi dpsi`` (Eq. 7.20, 7.67)
    ``J_a(eps) = 1/(2 pi) int_{-psi_l}^{psi_l} [1 - (1 - cos psi)/(2 eps)]^n dpsi``          (Eq. 7.69)

    so that ``F_r = Z Q_max J_r cos alpha`` (Eq. 7.66; Eq. 7.19 with alpha = 0) and
    ``F_a = Z Q_max J_a sin alpha`` (Eq. 7.68). ``eps`` is the projection of the loaded arc on the
    diameter, as a fraction of it: ``eps = 0.5`` is half the circle loaded (zero clearance, radial load),
    ``eps >= 1`` all elements loaded.

    Parameters
    ----------
    eps : float
        Load distribution factor [-], ``>= 0``; ``math.inf`` is a pure axial load (all elements equal).
    n : float
        Load-deflection exponent [-]: :data:`N_POINT` (1.5) for balls, :data:`N_LINE` (1.1) for rollers.

    Returns
    -------
    dict
        ``J_r``, ``J_a`` [-]; ``psi_l_rad``: limiting angle of the load zone, ``arccos(1 - 2 eps)`` for
        ``eps < 1``, ``pi`` above; ``Fr_tan_alpha_over_Fa``: ``J_r / J_a``, the abscissa of Harris
        Table 7.4 (the ratio of the applied loads that produces this ``eps`` at zero clearance).

    Notes
    -----
    ``eps = 0`` returns the continuous limit ``J_r = J_a = 0`` with the ratio 1 (its limit). The printed
    "1/Z" of Tables 7.1 and 7.4 is the discrete one-element limit (only the element at ``psi = 0`` is
    loaded), reached through :func:`ring_load_distribution` (OPEN R5-02).

    References
    ----------
    Harris2007_vol1 Eqs 7.11-7.20 (PDF p. 156-158), Table 7.1 (PDF p. 158); Eqs 7.58-7.69, Table 7.4
    (PDF p. 169-171); Sjovall (1933) through Harris.
    """
    _check_n(n)
    if not eps >= 0.0:                       # also rejects nan
        raise ValueError(f"eps must be >= 0, got {eps}")
    if eps == 0.0:
        return {"J_r": 0.0, "J_a": 0.0, "psi_l_rad": 0.0, "Fr_tan_alpha_over_Fa": 1.0}
    if math.isinf(eps):
        # every element carries Q_max: J_a = 1, the radial components cancel round the circle
        return {"J_r": 0.0, "J_a": 1.0, "psi_l_rad": math.pi, "Fr_tan_alpha_over_Fa": 0.0}
    # the bracket vanishes at cos psi_l = 1 - 2 eps; for eps >= 1 it is positive all round
    psi_l = math.acos(1.0 - 2.0 * eps) if eps < 1.0 else math.pi

    # The integrands are even in psi: (1/2 pi) int_{-psi_l}^{psi_l} = (1/pi) int_0^{psi_l}. Two exact rewritings
    # make them friendly to quadrature (same integrals, not an approximation):
    # 1. J_r by parts (boundary terms vanish: sin 0 = 0 and the bracket is 0 at psi_l or sin pi = 0):
    #    J_r = n/(2 pi eps) int_0^{psi_l} [.]^(n-1) sin^2 psi dpsi, a positive integrand; Eq. 7.67 as written
    #    cancels its cos psi > 0 and < 0 lobes in a wide zone (eps = 1e6 leaves J_r ~ 4e-7).
    # 2. u = (1 - cos psi)/(2 eps), so [.] = 1 - u and sin psi = 2 sqrt(eps u (1 - eps u)): the end
    #    singularities (1 - u)^(n-1) at the zone edge, u^(-1/2) at psi = 0 become Jacobi weights that QUADPACK
    #    integrates exactly ('alg'), leaving a smooth function.
    opts = {"epsabs": 0.0, "epsrel": 1e-12, "limit": 200}    # far below the four printed digits
    if eps < 1.0:     # partial zone: u in [0, 1], the bracket vanishes at u = 1 (psi = psi_l)
        J_a = quad(lambda u: math.sqrt(eps / (1.0 - eps * u)), 0.0, 1.0, weight="alg", wvar=(-0.5, n), **opts)[0]
        J_r = 2.0 * n * quad(lambda u: math.sqrt(eps * (1.0 - eps * u)), 0.0, 1.0, weight="alg",
                             wvar=(0.5, n - 1.0), **opts)[0]
    elif eps == 1.0:  # the zone closes at psi = pi: both ends coincide, a Beta function
        J_a, J_r = beta(0.5, n + 0.5), 2.0 * n * beta(1.5, n + 0.5)
    else:             # full ring: u in [0, 1/eps], the bracket stays >= 1 - 1/eps > 0
        J_a = quad(lambda u: (1.0 - u) ** n, 0.0, 1.0 / eps, weight="alg", wvar=(-0.5, -0.5), **opts)[0]
        J_r = 2.0 * n * eps * quad(lambda u: (1.0 - u) ** (n - 1.0), 0.0, 1.0 / eps, weight="alg",
                                   wvar=(0.5, 0.5), **opts)[0]
    J_a, J_r = J_a / math.pi, J_r / math.pi
    # a zone too narrow for floating point (eps ~ 1e-300) has the one-element ratio, its limit
    return {"J_r": J_r, "J_a": J_a, "psi_l_rad": psi_l, "Fr_tan_alpha_over_Fa": J_r / J_a if J_a > 0.0 else 1.0}


def stribeck_constant(*, n: float = N_POINT) -> float:
    """Stribeck's constant ``Q_max Z cos(alpha) / F_r`` for a radial load at zero clearance.

    At zero clearance a radial load loads half the circle (``eps = 0.5``, Harris Fig. 7.3a), so
    ``Q_max = F_r / (Z J_r(0.5) cos alpha)`` and the constant is ``1 / J_r(0.5)``. Harris prints 4.37 for
    balls (Eq. 7.23, after Stribeck) and 4.08 for rollers (Eq. 7.25); the value 5 of Eq. 7.24 is a
    conservative approximation for a nominal clearance, not this constant.

    Parameters
    ----------
    n : float
        Load-deflection exponent [-] (1.5 balls, 1.1 rollers).

    Returns
    -------
    float
        ``1 / J_r(0.5)`` [-] in the continuous limit (``Z -> inf``). A finite ``Z`` changes the constant
        slightly (the discrete sum of Eq. 7.17, and where the elements sit): do not compare a ``Z = 9``
        ``Q_max`` with 4.37 at 1e-4.

    References
    ----------
    Harris2007_vol1 Eqs 7.23-7.25 (PDF p. 159).
    """
    return 1.0 / sjovall_integrals(0.5, n=n)["J_r"]


def two_row_integrals(eps1: float, *, n: float = N_POINT) -> dict:
    """Load-distribution integrals of two rows that share one rigid ring displacement.

    Two cases of Harris lead to the same algebra: the two-row (double-direction) thrust bearing under an
    eccentric thrust (Eqs 7.49-7.52, Table 7.3) and the double-row radial bearing under ``F_r + F_a`` (Eqs
    7.77-7.83, Table 7.5). Written for the radial bearing (in the thrust bearing the ring tilt plays the part
    of ``delta_r`` and the axial shift that of ``delta_a``): at zero clearance the common displacement compresses row 1 by
    ``delta_max1 = delta_a sin a + delta_r cos a`` and row 2, whose contact angle points the other way, by
    ``delta_max2 = -delta_a sin a + delta_r cos a``. With ``eps_j = delta_max_j / (2 delta_r cos a)`` (Eq. 7.61
    for each row) the two load distribution factors add to one, ``eps1 + eps2 = 1`` (Eq. 7.51), and the most
    loaded elements of the rows are in the ratio ``Q_max2 / Q_max1 = (delta_max2 / delta_max1)^n = (eps2 /
    eps1)^n`` (Eq. 7.77; Eq. 7.52 prints the deflection ratio ``eps2/eps1``, the load ratio is its n-th power).
    The radial components of the two rows add and the axial ones oppose:

    ``F_r = Z Q_max1 cos a [J_r(eps1) + (Q_max2/Q_max1) J_r(eps2)]``,
    ``F_a = Z Q_max1 sin a [J_a(eps1) - (Q_max2/Q_max1) J_a(eps2)]``,

    so the combined integrals are ``J_r = J_r1 + r J_r2`` and ``J_a = J_a1 - r J_a2`` with ``r = Q_max2/Q_max1``
    (Harris writes ``J_m`` for the thrust bearing's moment integral, the same number as ``J_r``).

    Parameters
    ----------
    eps1 : float
        Load distribution factor of the more heavily loaded row [-], ``0.5 <= eps1 <= 1``. ``0.5``: both rows
        equally loaded (pure radial load, or a centric moment, ``J_a = 0``); ``1``: row 2 just unloaded
        (``eps2 = 0``) and the bearing acts as one row. Above 1 row 2 has separated and ``eps1 + eps2 = 1`` no
        longer holds: use :func:`sjovall_integrals` (Table 7.3's ``eps1 >= 1`` rows repeat Table 7.2).
    n : float
        Load-deflection exponent [-]: :data:`N_POINT` (1.5) balls, :data:`N_LINE` (1.1) rollers.

    Returns
    -------
    dict
        ``eps2`` [-]; ``Q_max2_over_Q_max1`` [-] (``r``); ``J_r``, ``J_a`` [-] (combined, per row 1's ``Q_max``);
        ``Fr_tan_alpha_over_Fa`` [-] ``= J_r / J_a``: Table 7.5's ``F_r tan a / F_a`` and Table 7.3's ``2e/d_m``
        (``inf`` at ``eps1 = 0.5``, where ``J_a = 0`` exactly); ``Fr2_over_Fr1`` [-] ``= r J_r2 / J_r1``: the share
        of the radial load carried by row 2 (Table 7.5).

    Notes
    -----
    Same assumptions as :func:`sjovall_integrals` (rigid rings, continuous limit, contact angle fixed under
    load), plus zero clearance and the same ``Z``, ``alpha``, ``K_n`` in both rows. Harris Eq. 7.82 prints the
    label ``Q_max2/Q_max2`` for ``Q_max2/Q_max1`` (AF-F3; no value affected).

    References
    ----------
    Harris2007_vol1 Eqs 7.48-7.52, Table 7.3 (PDF p. 165-168); Eqs 7.77-7.83, Table 7.5 (PDF p. 173-174).
    """
    if not 0.5 <= eps1 <= 1.0:                  # also rejects nan
        raise ValueError(f"eps1 must be in [0.5, 1] (eps1 + eps2 = 1, row 1 the more loaded), got {eps1}")
    eps2 = 1.0 - eps1                            # Eq. 7.51: both rows see the same delta_r, delta_a
    row1, row2 = sjovall_integrals(eps1, n=n), sjovall_integrals(eps2, n=n)
    r = (eps2 / eps1) ** n                       # Q_max2/Q_max1 = (delta_max2/delta_max1)^n, Eq. 7.77
    J_r = row1["J_r"] + r * row2["J_r"]          # radial components of both rows point the same way
    J_a = row1["J_a"] - r * row2["J_a"]          # row 2's contact angle is mirrored: its thrust opposes row 1's
    # eps1 = 0.5: r = 1 and the two J_a are the same number, J_a = 0 exactly (no net thrust, ratio infinite)
    return {"eps2": eps2, "Q_max2_over_Q_max1": r, "J_r": J_r, "J_a": J_a,
            "Fr_tan_alpha_over_Fa": J_r / J_a if J_a > 0.0 else math.inf,
            "Fr2_over_Fr1": r * row2["J_r"] / row1["J_r"]}


# Lundberg-Palmgren load-life exponent w of the equivalent element load Q_e = (mean Q^w)^(1/w) of a raceway
# (Harris ch. 11): rotating ring (every raceway point passes under every element load) w = 3 point, 4 line;
# stationary ring (the loaded points do not move) w = 10/3 point, 9/2 line. Times n they are the exponents
# printed in Harris Eqs 11.81/11.83 (4.5, 5) and 11.149/11.151 (4.4, 4.95); 1/w are the printed powers
# (1/3, 0.3; 1/4, 2/9).
_LIFE_W = {N_POINT: (3.0, 10.0 / 3.0), N_LINE: (4.0, 4.5)}


def life_integrals(eps: float, *, n: float = N_POINT) -> dict:
    """Life integrals ``J_1`` (rotating ring) and ``J_2`` (stationary ring) of a single-row bearing.

    The fatigue life of a raceway under a nonuniform element load is that of a uniform load ``Q_e``, the
    ``w``-mean of the element loads (Lundberg-Palmgren, Harris ch. 11). With ``Q_psi / Q_max = [1 - (1 - cos
    psi) / (2 eps)]^n`` (Eq. 7.15) and the continuous limit, ``Q_e = Q_max J`` with

    ``J(eps) = {1/(2 pi) int_{-psi_l}^{psi_l} [1 - (1 - cos psi)/(2 eps)]^(n w) dpsi}^(1/w)``,

    ``w`` = 3 (point) or 4 (line) for the rotating ring (``J_1``, Eqs 11.81, 11.149) and 10/3 or 9/2 for the
    stationary ring (``J_2``, Eqs 11.83, 11.151). The integral inside the braces is Sjovall's ``J_a`` with the
    exponent ``n w`` in place of ``n``, so it is computed by :func:`sjovall_integrals` (same Jacobi-weight
    quadrature).

    Parameters
    ----------
    eps : float
        Load distribution factor [-], ``>= 0`` (``math.inf``: all elements equal, ``J_1 = J_2 = 1``).
    n : float
        Load-deflection exponent [-]: :data:`N_POINT` (point contact, exponents 4.5 and 5, Table 11.1) or
        :data:`N_LINE` (line contact, 4.4 and 4.95, Table 11.5). Any other value raises: ``w`` belongs to the
        contact type, not to ``n``.

    Returns
    -------
    dict
        ``J_1`` [-] (rotating ring), ``J_2`` [-] (stationary ring); ``0 <= J_1 <= J_2 <= 1`` (a ``w``-mean grows
        with ``w``).

    Notes
    -----
    The bracket is that of Eq. 7.48 and Eqs 11.150/11.152, which reproduces Tables 11.1 and 11.5; Eqs 11.81 and
    11.83 (PDF p. 237) print it as ``[1 - 1/(2 eps (1 - cos psi))]`` (misprint AF-F15). The printed line
    exponents (4.4, 4.95) do not reproduce Table 11.5's ``J_1`` to the printed digit (AF-F5, OPEN R5-01).
    The rating constants of the standards are ``J_r(0.5) / J_1(0.5)`` and ``J_r(0.5) / J_2(0.5)`` (Harris Eqs
    11.85-11.88, 11.153-11.154; ISO/TR 1281-1 Formulae (7)-(8)).

    References
    ----------
    Harris2007_vol1 Eqs 11.81-11.84, Table 11.1 (PDF p. 237-238); Eqs 11.149-11.152, Table 11.5 (PDF p. 249-250).
    """
    if n not in _LIFE_W:
        raise ValueError(f"life integrals are defined for n = {N_POINT} (point) or {N_LINE} (line), got {n}")
    w_rot, w_stat = _LIFE_W[n]
    return {"J_1": sjovall_integrals(eps, n=n * w_rot)["J_a"] ** (1.0 / w_rot),
            "J_2": sjovall_integrals(eps, n=n * w_stat)["J_a"] ** (1.0 / w_stat)}


def ball_deflection(Q_N, *, K_i: float, K_o: float, n: float = N_POINT, clearance_m: float = 0.0) -> dict:
    """Total elastic approach of one rolling element between its two raceways, and the Hertz series constant.

    The element is squeezed at the inner and at the outer contact by the same normal load ``Q``; the two
    approaches add (Harris Eq. 7.5, ``delta_n = delta_i + delta_o``), so the element acts as one spring
    ``Q = K_n delta_n^n`` with ``K_n = [1 / ((1/K_i)^(1/n) + (1/K_o)^(1/n))]^n`` (Eq. 7.6, 7.7).

    Parameters
    ----------
    Q_N : float or array_like
        Normal element load [N], ``>= 0``.
    K_i, K_o : float
        Load-deflection constants of the inner and the outer contact [N/m^n], > 0, ``Q = K delta^n`` of
        each contact alone (a ball: from Hertz, r02 ``hertz(...).delta_m`` in a v case,
        ``K = Q / delta^1.5``; a roller: the caller's, OPEN R5-07).
    n : float
        Load-deflection exponent [-].
    clearance_m : float
        Diametral clearance ``P_d`` [m] (negative = interference), for ``delta_r_m`` only.

    Returns
    -------
    dict
        ``delta_i_m``, ``delta_o_m``, ``delta_n_m`` [m] (same shape as ``Q_N``); ``K_n_N_per_m_pow_n``
        [N/m^n]; ``delta_r_m`` [m]: the radial ring shift of a radial bearing (contact angle 0) for which
        ``Q_N`` is the load of the most loaded element, ``delta_r = delta_n + P_d/2`` (Eq. 7.21 inverted).
        A magnitude: the direction is that of the load. Contact angle 0 only: at ``alpha > 0`` the shift
        depends on ``delta_a`` as well; use :func:`solve_ring_displacement`.

    References
    ----------
    Harris2007_vol1 Eqs 7.4-7.7 (PDF p. 156), Eq. 7.21 (PDF p. 158).
    """
    _check_n(n)
    if not (K_i > 0.0 and K_o > 0.0):
        raise ValueError(f"contact constants must be > 0, got K_i = {K_i}, K_o = {K_o}")
    Q = np.asarray(Q_N, dtype=float)
    if np.any(~(Q >= 0.0)):
        raise ValueError("element loads must be >= 0")
    delta_i, delta_o = (Q / K_i) ** (1.0 / n), (Q / K_o) ** (1.0 / n)
    delta_n = delta_i + delta_o                                          # Eq. 7.5: approaches in series
    K_n = (1.0 / ((1.0 / K_i) ** (1.0 / n) + (1.0 / K_o) ** (1.0 / n))) ** n   # Eq. 7.6
    # psi = 0 element of a radial bearing: delta_max = delta_r - P_d/2 (Eq. 7.10 at psi = 0)
    return {"delta_i_m": delta_i, "delta_o_m": delta_o, "delta_n_m": delta_n, "K_n_N_per_m_pow_n": K_n,
            "delta_r_m": delta_n + clearance_m / 2.0}


def ring_load_distribution(delta_r_m: float, delta_a_m: float = 0.0, *, psi_rad, K_n: float,
                           n: float = N_POINT, alpha_rad: float = 0.0, clearance_m: float = 0.0,
                           law=None) -> dict:
    """Element loads of a single-row bearing for a given rigid ring displacement.

    Each element at azimuth ``psi`` is compressed by the projection of the ring displacement on its
    contact normal, less half the diametral clearance:
    ``delta_psi = delta_a sin alpha + delta_r cos alpha cos psi - P_d/2``, and carries
    ``Q_psi = K_n max(delta_psi, 0)^n``. This joins Harris Eq. 7.10 (``alpha = 0``, with clearance) and
    Eq. 7.58 (combined, zero clearance); with both ``alpha != 0`` and ``P_d != 0`` it is r03's own
    combination (fixed contact angle, clearance along the normal; OPEN R5-06). It is identically
    ``delta_psi = delta_max [1 - (1 - cos psi)/(2 eps)]`` with
    ``delta_max = delta_a sin alpha + delta_r cos alpha - P_d/2`` and ``eps = delta_max / (2 delta_r cos alpha)``,
    which is Eq. 7.12 at ``alpha = 0`` and Eq. 7.61 at ``P_d = 0``.

    Parameters
    ----------
    delta_r_m : float
        Radial ring displacement [m], ``>= 0``, along ``psi = 0``.
    delta_a_m : float
        Axial ring displacement [m]; irrelevant at ``alpha = 0``.
    psi_rad : array_like
        Azimuths of the ``Z`` elements [rad], from the direction of ``delta_r`` (OPEN R5-08, R-003). For
        ``Z`` equally spaced elements: ``psi0 + 2 pi j / Z``.
    K_n : float
        Element load-deflection constant [N/m^n] (Hertz series of both contacts, :func:`ball_deflection`).
    n : float
        Load-deflection exponent [-].
    alpha_rad : float
        Contact angle [rad], ``0 <= alpha < pi/2``, the same for every element and fixed under load.
    clearance_m : float
        Diametral clearance ``P_d`` [m]; negative = interference.
    law : callable, optional
        The element's own load-deflection law ``Q = law(delta)`` [N] of the compression ``delta >= 0`` [m]
        (array in, array out; ``law(0) = 0``, increasing), in place of ``K_n delta^n`` for ``Q_N`` and ``Q_max_N``
        (e.g. a crowned roller, whose law is not a power). The continuous quantities ``J_r``, ``J_a``,
        ``Fr_continuous_N``, ``Fa_continuous_N`` stay those of the power law ``K_n``, ``n``. None (default): the
        power law.

    Returns
    -------
    dict
        Per element (arrays in the order of ``psi_rad``): ``psi_rad``, ``delta_psi_m`` (negative = gap),
        ``Q_N``. Scalars: ``delta_max_m``, ``Q_max_N`` (at ``psi = 0``, whether an element sits there or
        not), ``epsilon`` (``inf`` for ``delta_r = 0`` with a load; ``<= 0``: no element loaded),
        ``psi_l_rad``, ``J_r``, ``J_a``; ``Fr_N``, ``Fa_N``: the sums over the elements (Eqs 7.16,
        7.63-7.64); ``Fr_continuous_N``, ``Fa_continuous_N``: ``Z Q_max J cos/sin alpha`` (Eqs 7.66, 7.68).
        Forces are those the elements exert on the displaced ring, positive against ``delta_r``, ``delta_a``.

    References
    ----------
    Harris2007_vol1 Eqs 7.10-7.22 (PDF p. 156-158), 7.58-7.69 (PDF p. 169-171).
    """
    _check_n(n)
    if not (K_n > 0.0 and math.isfinite(K_n)):
        raise ValueError(f"K_n must be finite and > 0, got {K_n}")
    if not 0.0 <= alpha_rad < math.pi / 2.0:
        raise ValueError(f"contact angle must be in [0, pi/2), got {alpha_rad}")
    if not delta_r_m >= 0.0:
        raise ValueError(f"delta_r_m must be >= 0 (psi = 0 is its direction), got {delta_r_m}")
    psi = np.atleast_1d(np.asarray(psi_rad, dtype=float))
    if psi.ndim != 1 or psi.size == 0:
        raise ValueError("psi_rad must be a non-empty 1-D sequence of azimuths")
    s, c = math.sin(alpha_rad), math.cos(alpha_rad)
    delta_psi = delta_a_m * s + delta_r_m * c * np.cos(psi) - clearance_m / 2.0
    if law is None:
        def law(d):
            return K_n * d ** n
    Q = np.asarray(law(np.clip(delta_psi, 0.0, None)), dtype=float)  # an open contact carries nothing
    delta_max = delta_a_m * s + delta_r_m * c - clearance_m / 2.0
    radial = delta_r_m * c
    if delta_max <= 0.0:
        eps = delta_max / (2.0 * radial) if radial > 0.0 else 0.0   # no element touches
    else:
        eps = delta_max / (2.0 * radial) if radial > 0.0 else math.inf
    J = sjovall_integrals(max(eps, 0.0), n=n)
    Q_max = float(np.asarray(law(np.array([max(delta_max, 0.0)])), dtype=float)[0])
    Z = psi.size
    # each normal load Q acts along the contact line at alpha: radial part Q cos(a) cos(psi), axial Q sin(a).
    # OPEN R5-05: Eq. 7.70 prints Q_max = F_r / (J_r Z sin a); Eq. 7.66 (and this) gives cos a
    return {"psi_rad": psi, "delta_psi_m": delta_psi, "Q_N": Q,
            "delta_max_m": delta_max, "Q_max_N": Q_max, "epsilon": eps, "psi_l_rad": J["psi_l_rad"],
            "J_r": J["J_r"], "J_a": J["J_a"],
            "Fr_N": float(np.sum(Q * np.cos(psi))) * c, "Fa_N": float(np.sum(Q)) * s,
            "Fr_continuous_N": Z * Q_max * J["J_r"] * c, "Fa_continuous_N": Z * Q_max * J["J_a"] * s}


def solve_ring_displacement(Fr_N: float, Fa_N: float = 0.0, *, psi_rad, K_n: float, n: float = N_POINT,
                            alpha_rad: float = 0.0, clearance_m: float = 0.0, continuous: bool = False,
                            law=None) -> dict:
    """Ring displacement ``(delta_r, delta_a)`` that balances an applied radial and axial load.

    Static equilibrium of the displaced ring: the element forces of :func:`ring_load_distribution` equal
    the applied ``F_r`` and ``F_a`` (Harris Eqs 7.16, 7.63-7.64). Harris solves it by trial and error
    (Eq. 7.22); this judge brackets and solves it with ``scipy.optimize.brentq``: at ``alpha = 0`` one
    unknown ``delta_r``; otherwise ``delta_a`` is solved for the axial balance inside each evaluation of the
    radial balance (``F_a`` grows monotonically with ``delta_a``, ``F_r`` with ``delta_r`` at fixed ``F_a``).

    Parameters
    ----------
    Fr_N : float
        Applied radial load [N], ``> 0``, along ``psi = 0``.
    Fa_N : float
        Applied axial load [N]; must be 0 at ``alpha = 0`` and ``> 0`` otherwise (a single row with
        ``alpha > 0`` carries no radial load without a thrust, Harris Sec. 7.5.1).
    psi_rad, K_n, n, alpha_rad, clearance_m
        As :func:`ring_load_distribution`.
    continuous : bool
        False: balance the sums over the elements at ``psi_rad`` (element by element, comparable with a
        discrete model). True: balance ``Z Q_max J_r cos alpha`` and ``Z Q_max J_a sin alpha``, the
        continuous form of Harris's tables (``Z = len(psi_rad)``; the azimuths then only report ``Q_N``).
    law : callable, optional
        The element's own law ``Q = law(delta)`` (:func:`ring_load_distribution`); with it ``K_n``, ``n`` only
        set the scale of the first bracket (any rough power-law fit will do: the bracket is doubled until it
        holds). Use with ``continuous=False``.

    Returns
    -------
    dict
        :func:`ring_load_distribution` at the solution plus ``delta_r_m``, ``delta_a_m`` [m],
        ``converged`` (bool), ``n_radial_evaluations``, ``n_axial_iterations`` (total inner brentq
        iterations), ``residual_Fr_N``, ``residual_Fa_N`` [N] and ``continuous``.

    Raises
    ------
    ValueError
        Bad inputs, or a load no single row can carry: ``F_r tan(alpha) / F_a`` at or beyond the
        one-element limit (about 1, Harris Table 7.4 at ``eps = 0``).

    References
    ----------
    Harris2007_vol1 Eqs 7.16-7.22 (PDF p. 158), 7.63-7.71 (PDF p. 170-171).
    """
    if not (Fr_N > 0.0 and math.isfinite(Fr_N)):
        raise ValueError(f"Fr_N must be finite and > 0, got {Fr_N}")
    if not (0.0 <= alpha_rad < math.pi / 2.0):
        raise ValueError(f"contact angle must be in [0, pi/2), got {alpha_rad}")
    if alpha_rad == 0.0 and Fa_N != 0.0:
        raise ValueError("a zero contact angle carries no axial load: Fa_N must be 0")
    if alpha_rad > 0.0 and not (Fa_N > 0.0 and math.isfinite(Fa_N)):
        raise ValueError(f"a single row with alpha > 0 needs Fa_N > 0, got {Fa_N}")
    kr, ka = ("Fr_continuous_N", "Fa_continuous_N") if continuous else ("Fr_N", "Fa_N")
    Z = len(np.atleast_1d(psi_rad))
    s, c = math.sin(alpha_rad), math.cos(alpha_rad)
    # displacement scale: the uniform compression that would carry the larger load on all Z elements
    scale = (max(Fr_N, Fa_N) / (Z * K_n)) ** (1.0 / n) + abs(clearance_m)
    counts = {"radial": 0, "axial": 0}

    def state(dr, da):
        return ring_load_distribution(dr, da, psi_rad=psi_rad, K_n=K_n, n=n, alpha_rad=alpha_rad,
                                      clearance_m=clearance_m, law=law)

    def axial_for(dr):
        """delta_a balancing Fa_N at the radial displacement dr (alpha > 0)."""
        if alpha_rad == 0.0:
            return 0.0
        # lo: every contact open (delta_max = 0, nothing carried); hi: every contact closed by at least
        # the uniform compression that alone would carry Fa_N on all Z elements
        lo = (clearance_m / 2.0 - dr * c) / s
        hi = (clearance_m / 2.0 + dr * c + (Fa_N / (Z * K_n * s)) ** (1.0 / n)) / s
        da, info = brentq(lambda x: state(dr, x)[ka] - Fa_N, lo, hi, xtol=1e-14 * scale,
                          rtol=4.0 * np.finfo(float).eps, full_output=True)
        counts["axial"] += info.iterations
        return da

    def radial_residual(dr):
        counts["radial"] += 1
        return state(dr, axial_for(dr))[kr] - Fr_N

    # lower bracket with no radial force: at alpha = 0 the last displacement with every contact still open
    # (or 0 under interference, where the preload is symmetric); at alpha > 0 the centred ring (pure thrust)
    lo = max(clearance_m / 2.0, 0.0) if alpha_rad == 0.0 else 0.0
    if radial_residual(lo) > 0.0:
        raise ValueError("the load at the lower bracket already exceeds Fr_N (azimuths not balanced?)")
    hi = lo + scale
    for _ in range(80):                          # 2^80 x scale: far past any elastic displacement
        if radial_residual(hi) > 0.0:
            break
        hi = lo + 2.0 * (hi - lo)
    else:
        raise ValueError("no displacement carries Fr_N: Fr tan(alpha)/Fa beyond the single-row limit")
    dr, info = brentq(radial_residual, lo, hi, xtol=1e-14 * scale, rtol=4.0 * np.finfo(float).eps,
                      full_output=True)
    da = axial_for(dr)
    result = state(dr, da)
    # brentq always ends on a sign change; past the single-row limit (F_r tan(a)/F_a above the one-element
    # value) F_r(delta_r) only creeps towards F_r_N from below and the "sign change" is roundoff at a huge
    # delta_r. A balance worse than 1e-6 of the load (the solve reaches ~1e-15) is that case: refuse it
    if max(abs(result[kr] - Fr_N), abs(result[ka] - Fa_N)) > 1e-6 * max(Fr_N, Fa_N):
        raise ValueError("no displacement carries Fr_N: Fr tan(alpha)/Fa beyond the single-row limit "
                         f"(residuals {result[kr] - Fr_N:.3g} N, {result[ka] - Fa_N:.3g} N)")
    result.update({"delta_r_m": dr, "delta_a_m": da, "converged": bool(info.converged),
                   "n_radial_evaluations": counts["radial"], "n_axial_iterations": counts["axial"],
                   "residual_Fr_N": result[kr] - Fr_N, "residual_Fa_N": result[ka] - Fa_N,
                   "continuous": continuous})
    return result


def thrust_contact_angle(F_a: float, *, Z: int, D: float, B: float, alpha0_rad: float, K_n: float) -> dict:
    """Loaded contact angle and axial deflection of an angular-contact ball bearing under a centric thrust.

    Unlike the rest of this module, the contact angle here follows the load (Harris Sec. 7.5.1). The groove
    curvature centres of a ball are ``A = B D`` apart (``B = f_o + f_i - 1``), along the line at the free
    contact angle ``alpha0``. A centric thrust loads every ball alike and moves the rings only axially, so the
    radial distance of the centres, ``A cos alpha0``, is kept while their distance grows to ``A + delta_n``:
    ``(A + delta_n) cos alpha = A cos alpha0``. The elastic approach of the ball is then
    ``delta_n = B D (cos alpha0 / cos alpha - 1)``, and with ``Q = K_n delta_n^1.5`` and the axial balance
    ``F_a = Z Q sin alpha`` (Harris Sec. 7.5.1, the steps to Eq. 7.30):

    ``F_a / (Z K_n (B D)^1.5) = sin alpha (cos alpha0 / cos alpha - 1)^1.5``                       (Eq. 7.30)

    solved for ``alpha`` with ``scipy.optimize.brentq`` (the right side grows monotonically from 0 at
    ``alpha0`` to infinity at 90 deg). The axial ring deflection is the growth of the axial distance of the
    centres, ``(A + delta_n) sin alpha - A sin alpha0``:

    ``delta_a = B D sin(alpha - alpha0) / cos alpha``                                               (Eq. 7.36)

    Parameters
    ----------
    F_a : float
        Applied centric thrust [N], ``>= 0`` (0 returns ``alpha0`` and no deflection).
    Z : int
        Number of balls [-], ``>= 1``.
    D : float
        Ball diameter [m], ``> 0``.
    B : float
        Total curvature ``f_o + f_i - 1`` [-], ``> 0`` (``f = r / D`` of each groove).
    alpha0_rad : float
        Free (unloaded) contact angle [rad], ``0 <= alpha0 < pi/2`` (0: a deep-groove ball bearing).
    K_n : float
        Load-deflection constant of one ball between both raceways [N/m^1.5] (Hertz series of the inner and
        outer contacts, :func:`ball_deflection`), taken as independent of ``alpha`` (Harris's assumption).

    Returns
    -------
    dict
        ``alpha_rad``: loaded contact angle [rad]; ``delta_a``: axial deflection of one ring relative to the
        other [m], positive in the direction of the thrust.

    Raises
    ------
    ValueError
        A non-finite or non-physical input (``F_a < 0``, ``Z < 1``, ``D``, ``B`` or ``K_n <= 0``, ``alpha0``
        outside ``[0, pi/2)``), or a thrust no angle below 90 deg carries.

    Notes
    -----
    Rigid rings, static (no centrifugal or gyroscopic load), zero clearance beyond what ``alpha0`` and ``B``
    describe, the same ``K_n`` at every angle. ISO/TR 1281-1 Table 9 tabulates the loaded angle of the same
    geometry at one load, ``cos alpha' = 0.972402 cos alpha`` (unnumbered text below Formula (79), "obtained from
    Formula (64)" with ``2r/D_w = 1.0475``, ``c_c = 0.00045835``, ``F_a / (Z D_w^2 sin alpha') = 4.9033`` MPa).

    References
    ----------
    Harris2007_vol1 Eqs 7.26-7.36 (PDF p. 160-163); ISO_TR_1281 Part 1 Table 9 (printed p. 34, PDF p. 40).
    """
    if not (F_a >= 0.0 and math.isfinite(F_a)):
        raise ValueError(f"F_a must be finite and >= 0, got {F_a}")
    if not Z >= 1:
        raise ValueError(f"Z must be >= 1, got {Z}")
    for name, value in (("D", D), ("B", B), ("K_n", K_n)):
        if not (value > 0.0 and math.isfinite(value)):
            raise ValueError(f"{name} must be finite and > 0, got {value}")
    if not 0.0 <= alpha0_rad < math.pi / 2.0:
        raise ValueError(f"alpha0_rad must be in [0, pi/2), got {alpha0_rad}")
    A = B * D                                   # distance of the groove curvature centres [m]
    load = F_a / (Z * K_n * A ** 1.5)           # left side of Eq. 7.30 [-]

    def eq_7_30(x):
        # x = alpha - alpha0 [rad]; cos a0/cos a - 1 = (cos a0 - cos a)/cos a written as 2 sin(a0 + x/2) sin(x/2)
        # / cos a, free of the cancellation of two nearly equal cosines at a light load
        a = alpha0_rad + x
        approach = 2.0 * math.sin(alpha0_rad + 0.5 * x) * math.sin(0.5 * x) / math.cos(a)   # delta_n / (B D)
        return math.sin(a) * approach ** 1.5 - load

    if load == 0.0:
        x = 0.0
    else:
        # upper bracket a hair below 90 deg (cos a ~ 1e-12 (pi/2 - a0)): the right side there is ~1e18, beyond any
        # elastic load; a load it does not reach is no contact angle at all
        x_hi = (math.pi / 2.0 - alpha0_rad) * (1.0 - 1e-12)
        if eq_7_30(x_hi) <= 0.0:
            raise ValueError(f"no contact angle below 90 deg carries F_a = {F_a} N (Eq. 7.30 load {load:.3g})")
        # solving for x, not alpha: rtol then bounds the relative error of the angle change itself
        x = brentq(eq_7_30, 0.0, x_hi, xtol=1e-300, rtol=4.0 * np.finfo(float).eps)
    alpha = alpha0_rad + x
    return {"alpha_rad": alpha, "delta_a": A * math.sin(x) / math.cos(alpha)}   # Eq. 7.36


# ------------------------------------------------------------------------------------------------------
# Profiled cylindrical roller, continuous lamina model (derivation s001 D5)
#
# ISO/TS 16281:2008 Eqs (36)-(37), (41)-(42) (PDF pp. 16-18): n_s laminae, q_k = c_s delta_k^(10/9),
# c_s = c_L / n_s, delta_k = <delta - 2 P(x_k)>, P(x) = 0.00035 D_we ln(1 / (1 - (2x/L_we)^2)) for
# L_we <= 2.5 D_we. With delta_p = 2 * 0.00035 D_we, u = delta / delta_p and xi = 2x / L_we the lamina sum is a
# midpoint rule on xi in (-1, 1); for n_s -> inf
#     Q = c_L delta_p^(10/9) Phi(u),  Phi(u) = int_0^sqrt(1 - e^-u) (u + ln(1 - xi^2))^(10/9) d xi.
# Everything below is dimensionless (lengths / delta_p, forces / (c_L delta_p^(10/9))); the caller converts.
# Reviewed independently in vault 80_Inbox/2026-11-26/code_s001_roller/_review_concepts.md.
# ------------------------------------------------------------------------------------------------------
_A_LINE = 10.0 / 9.0
#: ``int_0^1 (1 - t^2)^(10/9) dt = (sqrt(pi)/2) Gamma(19/9) / Gamma(47/18)`` = 0.646812: ``Phi -> K_LIGHT_ROLLER
#: u^(29/18)`` for ``u -> 0`` (only ``|xi| <= sqrt(u)`` loaded, ``ln(1 - xi^2) ~ -xi^2``; D5 Eq. light).
K_LIGHT_ROLLER = 0.5 * math.sqrt(math.pi) * math.gamma(19.0 / 9.0) / math.gamma(47.0 / 18.0)
DELTA_P_OVER_DWE = 2.0 * 0.00035   # depth scale of the ISO reference profile, delta_p / D_we (D5 Eq. delta_p)


def _roller_integral(u: float, power: float) -> float:
    """``int_0^lambda_c (u + ln(1 - xi^2))^power d xi``, ``lambda_c = sqrt(1 - e^-u)`` (edge of the loaded length).

    With ``w = -ln(1 - xi^2)`` (the profile depth ``2P / delta_p`` at ``xi``), ``d xi = e^-w / (2 xi) dw`` and the
    integral is ``int_0^u w^(-1/2) (u - w)^power f(w) dw``, ``f(w) = e^-w / (2 sqrt((1 - e^-w) / w))`` smooth: both
    end singularities go into QUADPACK's algebraic weight (``weight="alg"``), accurate at any ``u``.
    """
    if not u > 0.0:
        return 0.0

    def f(w):
        return 0.5 * math.exp(-w) / math.sqrt(-math.expm1(-w) / w) if w > 0.0 else 0.5
    return quad(f, 0.0, u, weight="alg", wvar=(-0.5, power), limit=200, epsabs=0.0, epsrel=1e-12)[0]


def phi_roller(u):
    """Dimensionless load of one profiled roller, ``Phi(u) = Q / (c_L delta_p^(10/9))`` (D5 Eq. Phi).

    Parameters
    ----------
    u : float or array_like
        Approach of the roller at mid-length over the profile depth scale, ``delta / delta_p`` [-];
        ``u <= 0`` gives 0 (roller out of contact).

    Returns
    -------
    float or ndarray
        ``Phi(u)`` [-], the continuous (``n_s -> inf``) limit of the ISO/TS 16281 lamina sum with the reference
        profile Eq. (42) (``L_we <= 2.5 D_we``). Limits: ``K_LIGHT_ROLLER u^(29/18)`` (light load) and
        ``(u - u_0)^(10/9)``, ``u_0 = 2 - 2 ln 2`` (heavy load, ISO Eq. (34) with the mean profile depth).

    Notes
    -----
    The fraction of the roller length in contact is ``lambda_c = sqrt(1 - e^-u)``; the geometry enters only
    through ``c_L(L_we)`` and ``delta_p(D_we)``. A finite ``n_s`` differs from this by a first-order midpoint
    error (``(10/9) ln 2 / (n_s u)`` at heavy load; review of D5, C7).
    """
    if np.ndim(u) == 0:
        return _roller_integral(float(u), _A_LINE)
    a = np.asarray(u, dtype=float)
    return np.array([_roller_integral(float(x), _A_LINE) for x in a.ravel()]).reshape(a.shape)


def dphi_roller(u: float) -> float:
    """``dPhi/du = (10/9) int_0^lambda_c (u + ln(1 - xi^2))^(1/9) d xi`` [-] (D5 Eq. n_eff); 0 for ``u <= 0``."""
    return _A_LINE * _roller_integral(float(u), _A_LINE - 1.0)


def n_eff_roller(u: float) -> float:
    """Local load-deflection exponent of one profiled roller, ``d ln Q / d ln delta = u Phi'(u) / Phi(u)`` [-].

    29/18 = 1.611 for ``u -> 0``, 10/9 for ``u -> inf``; 1.5, 1.3, 1.2 at ``u`` = 0.880, 3.692, 8.097 (D5). The
    exponent of the continuous law: a finite lamina count ripples around it (do not difference the lamina law).
    """
    u = float(u)
    if not u > 0.0:
        raise ValueError(f"n_eff_roller needs u > 0, got {u}")
    return u * dphi_roller(u) / phi_roller(u)


def phi_roller_long(u, L_over_D: float):
    """``Phi`` of a long roller, ISO/TS 16281 Eqs (43)-(44) (flat middle, ``0.00050 D_we`` logarithmic ends over
    ``1.25 D_we``), in the same units as :func:`phi_roller` (``delta_p = 0.0007 D_we``).

    ``Phi_long(u; Lambda) = (1 - 2.5/Lambda) u^(10/9) + (2.5/Lambda) (10/7)^(10/9) Phi(0.7 u)`` with
    ``Lambda = L_we / D_we > 2.5`` (D5 Eq. long; the end integral is ``Phi`` at ``0.7 u`` scaled, review row 19).
    ``Lambda <= 2.5`` returns :func:`phi_roller` (the standard's first branch). The standard is discontinuous at
    ``Lambda = 2.5``.
    """
    if L_over_D <= 2.5:
        return phi_roller(u)
    w = 2.5 / L_over_D
    a = np.clip(np.asarray(u, dtype=float), 0.0, None)
    out = (1.0 - w) * a ** _A_LINE + w * (10.0 / 7.0) ** _A_LINE * np.asarray(phi_roller(0.7 * a))
    return float(out) if np.ndim(u) == 0 else out


def _roller_ring_load(u_r: float, s_hat_p: float) -> float:
    """``F_hat`` of the continuous roller set at the ring displacement ``u_r``: ``(1/pi) int_0^psi_l Phi(u_r cos phi -
    s_hat_p) cos phi d phi`` (D5 Eq. ring; Harris Eq. 7.16 with the sum turned into the integral, D1 A1)."""
    if u_r <= s_hat_p:
        return 0.0
    psi_l = math.acos(s_hat_p / u_r)
    return quad(lambda p: _roller_integral(u_r * math.cos(p) - s_hat_p, _A_LINE) * math.cos(p), 0.0, psi_l,
                limit=200, epsabs=0.0, epsrel=1e-9)[0] / math.pi


def ring_roller(s_hat_p: float, F_hat: float) -> dict:
    """Continuous ring of profiled rollers under a pure radial load, the master surface of D5.

    Parameters
    ----------
    s_hat_p : float
        Half the diametral clearance over the profile depth scale, ``s / (2 delta_p)`` [-], ``>= 0``.
    F_hat : float
        Radial load over ``Z c_L delta_p^(10/9)`` [-], ``> 0``.

    Returns
    -------
    dict
        ``u_r`` (ring displacement / ``delta_p``), ``u_max = u_r - s_hat_p`` (most loaded roller), ``epsilon``
        (Harris Eq. 7.12 with ``P_d = s``: ``(1 - s_hat_p / u_r) / 2``), ``psi_l_rad`` (``arccos(s_hat_p / u_r)``),
        ``St = Z Q_max / F_r = Phi(u_max) / F_hat`` and ``J_r = 1 / St``.

    Notes
    -----
    Continuous in the azimuth (``Z -> inf``, D1 approximation A1) and in the length (``n_s -> inf``). With a law
    that is not a power the set is described by two groups, not one: ``eps = E(s_hat_p; F_hat)`` (D5 Eq. surface).
    ``s_hat_p = 0`` gives ``St`` from 4.448 (light, ``n = 29/18``) to 4.085 (heavy, ``n = 10/9``, Harris Eq. 7.25).
    """
    if not (s_hat_p >= 0.0 and math.isfinite(s_hat_p)):
        raise ValueError(f"s_hat_p must be finite and >= 0, got {s_hat_p}")
    if not (F_hat > 0.0 and math.isfinite(F_hat)):
        raise ValueError(f"F_hat must be finite and > 0, got {F_hat}")
    # bracket: the heavy limit (Phi <= u^(10/9)) with J_r >= 1/pi... grows hi until it carries F_hat
    lo, hi = s_hat_p, s_hat_p + max((F_hat * math.pi) ** 0.9, 1e-6)
    while _roller_ring_load(hi, s_hat_p) < F_hat:
        hi = s_hat_p + 2.0 * (hi - s_hat_p)
    u_r = brentq(lambda x: _roller_ring_load(x, s_hat_p) - F_hat, lo, hi, xtol=1e-13 * hi, rtol=1e-13)
    st = phi_roller(u_r - s_hat_p) / F_hat
    return {"u_r": u_r, "u_max": u_r - s_hat_p, "epsilon": 0.5 * (1.0 - s_hat_p / u_r),
            "psi_l_rad": math.acos(s_hat_p / u_r), "St": st, "J_r": 1.0 / st}
