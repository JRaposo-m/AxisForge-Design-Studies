"""EHL dimensionless groups and the Moes / CELINE film formulas, written here as an independent judge (rule 13).

The judge of the EHL cases (v301-v304) and of the film formulas of the system models. NumPy and the
standard library only; nothing from this repository, AxisForge, SlipPY or the bridge.

Conventions (each function converts to them at its entry, nowhere else):

* Every dimensional function takes the MEAN entrainment speed ``u_mean = (u1 + u2)/2`` [m/s], the speed the bridge
  records (R-075). Moes, Canzi and Nijenbanning write their groups with the SUM speed ``u_Sigma = u1 + u2``
  (Canzi2010 p. 923 "sum velocity"; Nijenbanning1994 App. A): :func:`groups` doubles the speed in one place.
* Moes M and L in the sum convention: ``U_sum = eta0 u_Sigma / (E' R_x)``; line ``M = W U_sum^(-1/2)``, point
  ``M = W U_sum^(-3/4)``, ``L = G U_sum^(1/4)`` (Canzi2010 Eqs 1-2, 12-13; Nijenbanning1994 Table 1 recomputed).
* Moes film ``H = (h/R_x) U_sum^(-1/2)`` (Canzi2010 Eq. 5).
* Reduced modulus ``E' = 2 / [(1 - nu1^2)/E1 + (1 - nu2^2)/E2]`` (Canzi2010 p. 923) and ``E* = E'/2`` (Hertz).
* Ellipticity ``D = R_x / R_y`` (Canzi2010 sec. 4, Nijenbanning1994: the inverse of the classical ratio);
  ``kappa = a_x / a_y`` from the exact Hertz relation; ``E_c`` the complete elliptic integral of the SECOND kind
  (see :func:`ellipse`).

References
----------
Canzi2010 Eqs (1)-(24), notation p. 923 (PDF 7); VennerBos1994 pp. 14-15 (groups, H scalings); Nijenbanning1994
Table 1 (groups recomputed), App. A.
"""
from __future__ import annotations

import math

__all__ = ["e_prime", "groups", "ellipse", "canzi_moes", "moes_inverse", "moes", "dowson_higginson_density",
           "celine", "film_scalings"]

DH_C1_PA = 5.9e8        # Dowson-Higginson constant [Pa] (rho/rho0 = (5.9e8 + 1.34 p)/(5.9e8 + p), p in Pa)
DH_C2 = 1.34            # Dowson-Higginson asymptote of rho/rho0 [-]


def e_prime(E1_Pa: float, nu1: float, E2_Pa: float, nu2: float) -> dict:
    """Reduced modulus of two elastic bodies in contact, in the EHL and the Hertz form.

    Each body deflects under the contact pressure in proportion to ``(1 - nu^2)/E``; the two
    compliances add, so the pair acts as one rigid body against an elastic half-space of modulus
    ``E*`` (Hertz) or, in the EHL literature, ``E' = 2 E*``.

    Parameters
    ----------
    E1_Pa, E2_Pa : float
        Young's moduli of body 1 and body 2 [Pa], > 0.
    nu1, nu2 : float
        Poisson's ratios [-], in (0, 0.5), as ``ContactCase``.

    Returns
    -------
    dict
        ``E_prime_Pa``: ``2 / [(1 - nu1^2)/E1 + (1 - nu2^2)/E2]`` [Pa] (EHL); ``E_star_Pa``: ``E'/2``
        [Pa] (Hertz, SlipPY ``e_star``).

    Raises
    ------
    ValueError
        If a modulus is not positive or a Poisson's ratio is outside (0, 0.5).

    References
    ----------
    VennerBos1994 p. 14; Hamrock-Dowson p. 2; Canzi2010 p. 7; Johnson 1985 ch. 4 (E*).
    """
    if not (E1_Pa > 0 and E2_Pa > 0):
        raise ValueError(f"moduli must be positive, got E1 = {E1_Pa}, E2 = {E2_Pa}")
    if not (0.0 < nu1 < 0.5 and 0.0 < nu2 < 0.5):
        raise ValueError(f"Poisson's ratios must be in (0, 0.5), got nu1 = {nu1}, nu2 = {nu2}")
    E_prime = 2.0 / ((1.0 - nu1**2) / E1_Pa + (1.0 - nu2**2) / E2_Pa)
    return {"E_prime_Pa": E_prime, "E_star_Pa": E_prime / 2.0}


def groups(*, u_mean_m_per_s: float, eta0_Pa_s: float, E_prime_Pa: float, R_x_m: float, alpha_per_Pa: float,
           load_N: float | None = None, w_N_per_m: float | None = None) -> dict:
    """Dimensionless groups of an EHL contact: speed, material, load, and Moes M and L.

    The film of a smooth, isothermal, Newtonian EHL contact depends on three groups only: a speed
    group ``U = eta0 u / (E' R_x)`` (viscous drag against elastic stiffness), a material group
    ``G = alpha E'`` (how much the viscosity rises over a pressure of order E') and a load group
    ``W``. Moes combined them into two, ``M`` (load) and ``L`` (lubricant), in the sum convention.

    Parameters
    ----------
    u_mean_m_per_s : float
        Mean entrainment speed (u1 + u2)/2 [m/s]; doubled here, and only here, for the sum-speed groups.
    eta0_Pa_s : float
        Viscosity at ambient pressure [Pa s].
    E_prime_Pa : float
        Reduced modulus E' [Pa] (:func:`e_prime`).
    R_x_m : float
        Reduced radius of curvature along rolling [m], ``1/R_x = 1/r1_x + 1/r2_x`` from the signed
        radii (concave < 0); for a gear the radii of the normal section, spur only (R-027).
    alpha_per_Pa : float
        Pressure-viscosity coefficient [1/Pa] (which alpha: the caller names it, R-091).
    load_N : float, optional
        Normal load of a point contact [N].
    w_N_per_m : float, optional
        Load per unit length of a line contact [N/m]. Exactly one of ``load_N`` and ``w_N_per_m``.

    Returns
    -------
    dict
        ``U_mean`` = ``eta0 u_mean/(E' R_x)``, ``U_sum`` = ``2 U_mean``, ``G`` = ``alpha E'``, ``W`` (point:
        ``load/(E' R_x^2)``; line: ``w/(E' R_x)``), ``M`` (point ``W U_sum^(-3/4)``, Canzi2010 Eq. 12; line
        ``W U_sum^(-1/2)``, Eq. 1), ``L`` = ``G U_sum^(1/4)`` (Eqs 2, 13) [-].

    Raises
    ------
    ValueError
        If not exactly one of ``load_N`` and ``w_N_per_m`` is given, or the given load, the speed,
        R_x, eta0 or alpha is not > 0 (a zero or negative value has no film).
    """
    if (load_N is None) == (w_N_per_m is None):
        raise ValueError("give exactly one of load_N (point contact) and w_N_per_m (line contact)")
    for key, value in (("load_N", load_N), ("w_N_per_m", w_N_per_m), ("u_mean_m_per_s", u_mean_m_per_s),
                       ("R_x_m", R_x_m), ("eta0_Pa_s", eta0_Pa_s), ("alpha_per_Pa", alpha_per_Pa)):
        if value is not None and not value > 0:
            raise ValueError(f"{key} must be > 0, got {value}")
    U_mean = eta0_Pa_s * u_mean_m_per_s / (E_prime_Pa * R_x_m)
    U_sum = 2.0 * U_mean                                   # Moes / Canzi / Nijenbanning: u_Sigma = u1 + u2
    G = alpha_per_Pa * E_prime_Pa
    if load_N is not None:
        W = load_N / (E_prime_Pa * R_x_m**2)
        M = W * U_sum**-0.75
    else:
        W = w_N_per_m / (E_prime_Pa * R_x_m)
        M = W * U_sum**-0.5
    return {"U_mean": U_mean, "U_sum": U_sum, "G": G, "W": W, "M": M, "L": G * U_sum**0.25}


def _agm_K_E(m: float) -> tuple[float, float]:
    """Complete elliptic integrals K(m), E(m) of parameter m = k^2 in [0, 1) by the arithmetic-geometric mean
    (Abramowitz-Stegun 17.6): K = pi/(2 a_N); E = K (1 - sum 2^(n-1) c_n^2), c_0^2 = m."""
    a, b, c2, power, s = 1.0, math.sqrt(1.0 - m), m, 0.5, 0.5 * m
    for _ in range(40):                                # quadratic convergence: 6 steps reach round-off
        if abs(a - b) <= 1e-15 * a:
            break
        a, b, c = 0.5 * (a + b), math.sqrt(a * b), 0.5 * (a - b)
        power *= 2.0
        s += power * c * c
    K = math.pi / (2.0 * a)
    return K, K * (1.0 - s)


def ellipse(D: float) -> dict:
    """Hertz contact ellipse of the curvature ratio D = R_x/R_y <= 1: axis ratio kappa and integral E_c.

    The pressure ellipse is narrower in the stiffer (more curved) direction, so for ``D < 1`` (rolling along the
    minor axis, the wide ellipses of Canzi and Nijenbanning) ``kappa = a_x/a_y < 1``. ``kappa`` solves the exact Hertz
    relation (Johnson 1985 Eq. 4.39 with the axes named here)
    ``1/D = [E(m)/kappa^2 - K(m)] / [K(m) - E(m)]``, ``m = 1 - kappa^2``, by bisection.

    Parameters
    ----------
    D : float
        Ratio of the reduced radii R_x/R_y, in (0, 1].

    Returns
    -------
    dict
        ``kappa`` [-] and ``E_c`` = E(m), the complete elliptic integral of the SECOND kind [-]. Canzi2010 p. 923 prints
        ``E_c = int_0^(2 pi) dphi / sqrt(cos^2 + kappa^2 sin^2)`` (first-kind integrand, upper limit 2 pi): with that
        reading ``a_x`` of the same notation list is not the Hertz half-width; Nijenbanning1994 App. B integrates to
        pi/2. The second kind is the Hertz one (OPEN GL-13; the CELINE check F8 is RECORD where it is used).

    Raises
    ------
    ValueError
        If D is not in (0, 1] (the formulas of Canzi and Nijenbanning are for D <= 1).
    """
    if not 0.0 < D <= 1.0:
        raise ValueError(f"D = R_x/R_y must be in (0, 1], got {D}")
    if D == 1.0:
        return {"kappa": 1.0, "E_c": math.pi / 2.0}
    lo, hi = 1e-9, 1.0 - 1e-15
    for _ in range(200):
        kappa = 0.5 * (lo + hi)
        K, E = _agm_K_E(1.0 - kappa * kappa)
        if (E / kappa**2 - K) / (K - E) > 1.0 / D:      # the ratio falls as kappa grows
            lo = kappa
        else:
            hi = kappa
        if hi - lo < 1e-15:
            break
    kappa = 0.5 * (lo + hi)
    return {"kappa": kappa, "E_c": _agm_K_E(1.0 - kappa * kappa)[1]}


def canzi_moes(*, alpha_bar: float, M_canzi: float, line: bool, D: float | None = None) -> dict:
    """Moes M and L from the parameters (alpha_bar, M) of Canzi's tables.

    Canzi2010 tabulates the film against the piezoviscous parameter ``alpha_bar = alpha p_h`` and a Moes load.
    ``alpha_bar`` is the Hertz pressure written in the Moes groups, so it gives L:

    * line, Eq. (3): ``alpha_bar = L sqrt(M1/(2 pi))``;
    * circular, Eq. (14): ``alpha_bar = (L/pi) (3 M2/2)^(1/3)``;
    * elliptic, Eqs (19)-(23): ``M_canzi`` is M2c, the load at D = 1; alpha_bar and L are held constant as D falls
      (Table 6, "L and alpha_bar held constant"), so ``L = pi alpha_bar / (1.5 M2c)^(1/3)`` and
      ``M2 = (M2c/kappa) [4 E_c/((1 + D) pi)]^2`` (Eq. 23); the equivalent line (Eqs 20-22) has ``L1 = L`` and
      ``M1 = (2/pi)(1.5 M2 kappa)^(2/3) ((1 + D) pi/(4 E_c))^(4/3)``, which with Eq. 23 is ``(2/pi)(1.5 M2c)^(2/3)``
      for every D.

    Parameters
    ----------
    alpha_bar : float
        Canzi's piezoviscous parameter alpha p_h [-], >= 0 (0: isoviscous).
    M_canzi : float
        Canzi's load parameter [-]: M1 (line), M2 (circular) or M2c (elliptic), > 0.
    line : bool
        True: line contact; False: circular (``D`` None or 1) or elliptic contact.
    D : float, optional
        Ellipticity R_x/R_y in (0, 1] of an elliptic contact (:func:`ellipse`).

    Returns
    -------
    dict
        ``M`` (M1 for a line, M2 otherwise), ``L``, and for a point contact ``M1`` and ``L1`` of the equivalent line
        (Eqs 20-21) [-], sum convention.

    Raises
    ------
    ValueError
        If ``M_canzi`` is not > 0, ``alpha_bar`` < 0, or ``D`` is given for a line contact.
    """
    if not M_canzi > 0:
        raise ValueError(f"M_canzi must be > 0, got {M_canzi}")
    if alpha_bar < 0:
        raise ValueError(f"alpha_bar must be >= 0, got {alpha_bar}")
    if line:
        if D is not None:
            raise ValueError("a line contact takes no D")
        return {"M": M_canzi, "L": alpha_bar / math.sqrt(M_canzi / (2.0 * math.pi))}
    L = math.pi * alpha_bar / (1.5 * M_canzi) ** (1.0 / 3.0)
    e = ellipse(1.0 if D is None else D)
    Dv = 1.0 if D is None else D
    M2 = (M_canzi / e["kappa"]) * (4.0 * e["E_c"] / ((1.0 + Dv) * math.pi)) ** 2
    M1 = (2.0 / math.pi) * (1.5 * M2 * e["kappa"]) ** (2.0 / 3.0) * ((1.0 + Dv) * math.pi / (4.0 * e["E_c"])) ** (4 / 3)
    return {"M": M2, "L": L, "M1": M1, "L1": L}


def moes_inverse(*, M: float, L: float, line: bool, E_prime_Pa: float, R_x_m: float, u_mean_m_per_s: float,
                 roelands_z: float, roelands_p0_Pa: float) -> dict:
    """The dimensional inputs of an EHL solve that reproduce a published (M, L) point.

    Benchmarks give only M and L. With the bodies (E', R_x), the mean speed and the Roelands constants fixed,
    ``L = alpha E' U_sum^(1/4)`` with the initial slope ``alpha = (ln eta0 + 9.67) z / p0`` (Venner and Lubrecht 2000
    Eq. 6.22) is one equation in ``eta0``: it is solved by bisection on ``ln eta0`` (the left side grows with it above
    ``ln eta0 = -9.67``, where ``alpha`` becomes positive). ``M`` then gives the load: point ``load = M U_sum^(3/4) E'
    R_x^2``, line ``w = M U_sum^(1/2) E' R_x`` (the inverse of :func:`groups`).

    Parameters
    ----------
    M, L : float
        Moes load and lubricant parameters [-], sum convention, > 0.
    line : bool
        True: line contact (load per unit length); False: point contact (load).
    E_prime_Pa : float
        Reduced modulus [Pa].
    R_x_m : float
        Reduced radius along rolling [m].
    u_mean_m_per_s : float
        Mean entrainment speed [m/s].
    roelands_z : float
        Roelands index z [-].
    roelands_p0_Pa : float
        Roelands reference pressure [Pa] (no source prints it for the Venner-Bos cases: assumed 1.96e8 Pa, OPEN GL-18).

    Returns
    -------
    dict
        ``eta0_Pa_s``, ``alpha_initial_per_Pa``, and ``load_N`` (point) or ``w_N_per_m`` (line). Feeding them to
        :func:`groups` returns ``M`` and ``L`` (to round-off).

    Raises
    ------
    ValueError
        If an input is not > 0; if no ``eta0`` up to 5e8 Pa s gives ``L``.
    """
    for key, value in (("M", M), ("L", L), ("E_prime_Pa", E_prime_Pa), ("R_x_m", R_x_m),
                       ("u_mean_m_per_s", u_mean_m_per_s), ("roelands_z", roelands_z),
                       ("roelands_p0_Pa", roelands_p0_Pa)):
        if not value > 0:
            raise ValueError(f"{key} must be > 0, got {value}")

    def U_sum(ln_eta0):
        return 2.0 * math.exp(ln_eta0) * u_mean_m_per_s / (E_prime_Pa * R_x_m)

    def L_of(ln_eta0):
        return (ln_eta0 + 9.67) * roelands_z / roelands_p0_Pa * E_prime_Pa * U_sum(ln_eta0) ** 0.25

    lo, hi = -9.67, 20.0                               # ln(eta0 / Pa s): alpha > 0 above the lower end
    if L_of(hi) < L:
        raise ValueError(f"no eta0 up to 5e8 Pa s gives L = {L} for these bodies and speed")
    for _ in range(300):                               # about 60 halvings reach round-off
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if L_of(mid) < L else (lo, mid)
        if hi - lo <= 1e-15 * max(1.0, abs(mid)):
            break
    ln_eta0 = 0.5 * (lo + hi)
    U = U_sum(ln_eta0)
    out = {"eta0_Pa_s": math.exp(ln_eta0), "alpha_initial_per_Pa": (ln_eta0 + 9.67) * roelands_z / roelands_p0_Pa}
    if line:
        return {**out, "w_N_per_m": M * U**0.5 * E_prime_Pa * R_x_m}
    return {**out, "load_N": M * U**0.75 * E_prime_Pa * R_x_m**2}


def dowson_higginson_density(p_Pa: float) -> float:
    """Relative density rho/rho0 = (5.9e8 + 1.34 p)/(5.9e8 + p) of Dowson-Higginson, p in Pa (Canzi2010 ref. [1]).

    The judge of the film correction (Canzi2010 Eq. 11) only; r302 holds the same law as a property reference.

    Parameters
    ----------
    p_Pa : float
        Gauge pressure [Pa], >= 0.

    Returns
    -------
    float
        rho/rho0 [-], 1 at p = 0, tending to 1.34.
    """
    return (DH_C1_PA + DH_C2 * p_Pa) / (DH_C1_PA + p_Pa)


def _compressible(H: float, compressible: bool, p_h_Pa: float | None) -> float:
    """Canzi2010 Eq. (11): the compressible central film is the incompressible one divided by rho(p_h)/rho0."""
    if not compressible:
        return H
    if p_h_Pa is None:
        raise ValueError("a compressible Moes film needs p_h_Pa, the dimensional Hertz pressure (Canzi2010 Eq. 11)")
    # the Dowson-Higginson constant 5.9e8 is in Pa: a p_h in MPa gives a constant density (R-077)
    if not p_h_Pa >= 1e6:
        raise ValueError(f"p_h_Pa = {p_h_Pa} is below 1e6 Pa (a value in MPa?)")
    return H / dowson_higginson_density(p_h_Pa)


def _moes_line(M: float, L: float) -> float:
    """Moes line central film, Canzi2010 Eqs (4), (6)-(10): four asymptotes blended with the exponent s."""
    H_RI = 3.0 / M                                     # rigid isoviscous (6)
    H_RP = 1.28666 * L ** (2.0 / 3.0)                  # rigid piezoviscous (7)
    H_EI = 2.62105 * M ** (-1.0 / 5.0)                 # elastic isoviscous, Herrebrugh (8)
    H_EP = 1.31106 * M ** (-1.0 / 8.0) * L ** 0.75     # elastic piezoviscous, Ertel (9)
    s = (7.0 + 8.0 * math.exp(-2.0 * H_EI / H_RI)) / 5.0
    iso = (H_RI ** (7 / 3) + H_EI ** (7 / 3)) ** (3 * s / 7)
    if L == 0.0:                                       # no piezoviscous branch: the (H_RP, H_EP) term is 0
        return iso ** (1.0 / s)
    return (iso + (H_RP ** -3.5 + H_EP ** -3.5) ** (-2 * s / 7)) ** (1.0 / s)


def _moes_circular(M: float, L: float) -> float:
    """Moes circular central film, Canzi2010 Eqs (15)-(18), outer exponent 1/s (the printed t/s is a misprint)."""
    r = math.exp(1.0 - 6.0 / (L + 8.0))                                         # (16)
    s = 12.0 - 10.0 * math.exp(-M ** -2.0)                                      # (17)
    t = 1.0 if L == 0.0 else 1.0 - math.exp(-0.9 * M ** (1 / 6) / L ** (1 / 6))  # (18); L -> 0: t -> 1
    inner = ((1.70 * t * M ** (-1 / 9) * L ** 0.75) ** r + (1.96 * M ** (-1 / 9)) ** r) ** (s / r)
    # Eq. (15) prints the outer exponent t/s; with t/s no cell of Tables 3, 6 is reproduced, with 1/s all are
    # (GL-12 / R-308 closed as a misprint, Jose 2026-11-30). 1/s is also the form of Moes' line Eq. (4).
    return (inner + (47.3 * M ** -2.0) ** s) ** (1.0 / s)


def moes(*, M: float, L: float, line: bool, compressible: bool, p_h_Pa: float | None = None) -> dict:
    """Moes' curve-fit formula for the central film, in Moes' H (Canzi2010 Eqs 4-11, 15-18).

    Moes interpolated between the asymptotes of the film (rigid-isoviscous, elastic-isoviscous,
    rigid-piezoviscous, elastic-piezoviscous) with one formula in M and L. The fit is for an incompressible
    lubricant; Canzi corrects it by the relative density at the Hertz pressure (Eq. 11), because in the flat
    central region the shear flow dominates and the mass flux ``rho h`` is what is conserved.

    Parameters
    ----------
    M, L : float
        Moes parameters [-], sum convention; M > 0, L >= 0.
    line : bool
        True: line contact (M = M1); False: circular contact (M = M2).
    compressible : bool
        True: Dowson-Higginson correction (Eq. 11).
    p_h_Pa : float, optional
        Maximum Hertz pressure [Pa], >= 1e6 (a smaller value was given in MPa, R-077); required when
        ``compressible``.

    Returns
    -------
    dict
        ``H_c``: central film in Moes' scaling ``(h/R_x) U_sum^(-1/2)`` [-]. Moes gives no minimum-film formula
        here.

    Raises
    ------
    ValueError
        If ``compressible`` and ``p_h_Pa`` is None, ``p_h_Pa`` is below 1e6 Pa, M is not > 0 or L < 0.
    """
    if compressible and p_h_Pa is None:
        raise ValueError("a compressible Moes film needs p_h_Pa, the dimensional Hertz pressure (Canzi2010 Eq. 11)")
    if p_h_Pa is not None and not p_h_Pa >= 1e6:
        raise ValueError(f"p_h_Pa = {p_h_Pa} is below 1e6 Pa (a value in MPa?)")
    if not M > 0 or L < 0:
        raise ValueError(f"need M > 0 and L >= 0, got M = {M}, L = {L}")
    H = _moes_line(M, L) if line else _moes_circular(M, L)
    return {"H_c": _compressible(H, compressible, p_h_Pa)}


def celine(*, M: float, L: float, D: float, compressible: bool = False, p_h_Pa: float | None = None) -> dict:
    """CELINE central film of an elliptic contact, Canzi2010 Eq. (24), with the atan argument of F-LU-08.

    The film of a wide ellipse lies between the circular film (D = 1) and the film of its equivalent line contact
    (D -> 0, the infinitely wide contact with the same R_x, Hertz pressure, speed and viscosity, Eqs 20-22). Canzi
    blends the two Moes predictions with ``H = H_2D + (2/pi)(H_1D - H_2D) atan(1/D - 1)``. The page prints
    ``atan(1/(D - 1))``, which is negative for D < 1 and gives the circular film at D -> 0; ``1/D - 1`` gives the
    circular film at D = 1 and the line film at D -> 0, as the text says (F-LU-08).

    Parameters
    ----------
    M : float
        Moes M2 of the elliptic contact at this D [-] (:func:`canzi_moes` with ``D``).
    L : float
        Moes L [-].
    D : float
        Ellipticity R_x/R_y in (0, 1].
    compressible : bool
        True: divide by rho(p_h)/rho0 (Canzi2010 p. 922, as Eq. 11).
    p_h_Pa : float, optional
        Hertz pressure [Pa], required when ``compressible``.

    Returns
    -------
    dict
        ``H_c`` [-] (Moes scaling), ``H_C1D`` and ``H_C2D`` (incompressible), ``weight`` = (2/pi) atan(1/D - 1),
        ``M1`` of the equivalent line.
    """
    e = ellipse(D)
    M1 = (2.0 / math.pi) * (1.5 * M * e["kappa"]) ** (2 / 3) * ((1.0 + D) * math.pi / (4.0 * e["E_c"])) ** (4 / 3)
    H1 = _moes_line(M1, L)
    H2 = _moes_circular(M, L)
    w = 2.0 / math.pi * math.atan(1.0 / D - 1.0)
    return {"H_c": _compressible(H2 + w * (H1 - H2), compressible, p_h_Pa), "H_C1D": H1, "H_C2D": H2,
            "weight": w, "M1": M1}


def film_scalings(*, h_m: float, R_x_m: float, s_x_ref_m: float, U_mean: float) -> dict:
    """A film thickness in the two published dimensionless scalings.

    Parameters
    ----------
    h_m : float
        Film thickness [m] (central or minimum).
    R_x_m : float
        Reduced radius along rolling [m].
    s_x_ref_m : float
        Hertz semi-axis along rolling, ``a`` [m].
    U_mean : float
        Speed group with the mean speed, ``eta0 u_mean / (E' R_x)`` [-].

    Returns
    -------
    dict
        ``H_venner = h R_x / a^2`` (VennerBos1994), ``H_moes = (h / R_x) U_sum^(-1/2)`` with ``U_sum = 2 U_mean``
        (Canzi2010 Eq. 5) and ``H_hd = h / R_x`` (Hamrock-Dowson) [-].
    """
    return {"H_venner": h_m * R_x_m / s_x_ref_m**2, "H_moes": h_m / R_x_m * (2.0 * U_mean) ** -0.5,
            "H_hd": h_m / R_x_m}
