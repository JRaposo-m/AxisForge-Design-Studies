"""Lubricant property laws as published, written here as an independent judge (rule 13).

Viscosity against pressure (Barus; Roelands in Houpert's form with Z and S0), the reduced pressure, density against
pressure (Dowson-Higginson), kinematic viscosity against temperature (Walther / Ubbelohde-Walther) and the
shear-thinning film factor of Bair. The judge of AxisForge ``core/lubricants`` and of SlipPY's
``contact.lubricant_models`` (v307). Standard library only; SI units except where a law is defined in other units
(Walther: mm2/s and K, said in the function).

References
----------
Houpert1985 Eqs (4), (11), (12), App. 1 (pp. 241-245); SeabraCamposSottomayor2002 Tabela 2.3 (p. 76/200);
Bair2019 Eq. (12.1) (p. 303); ISO/TR 14179-2:2001 sec. 8.2.2 (p. 28); Dowson and Higginson 1966 (through
Canzi2010 ref. [1]); Barus 1893 (through Nijenbanning1994 ref. [14]).
"""
from __future__ import annotations

import math

__all__ = ["barus", "reduced_pressure", "roelands_houpert", "houpert_Z", "houpert_S0", "dowson_higginson",
           "walther_from_two_points", "walther", "shear_thinning_factor",
           "HOUPERT_LN_ETA_P", "HOUPERT_INV_P_P", "HOUPERT_T_INF_K", "WALTHER_A_ASTM_D341", "WALTHER_A_ISO_TR_14179_2"]

HOUPERT_LN_ETA_P = 9.67      # -ln(eta_p / 1 Pa s), Houpert Eq. (4): eta_p = 6.31e-5 Pa s
HOUPERT_INV_P_P = 5.1e-9     # 1/p_p [1/Pa], Houpert Eq. (4): p_p = 1.96e8 Pa
HOUPERT_T_INF_K = 138.0      # temperature of the pole of the Roelands T term [K], Houpert Eq. (4)
WALTHER_A_ASTM_D341 = 0.7    # Walther constant [mm2/s] of ASTM D341
WALTHER_A_ISO_TR_14179_2 = 0.8   # the constant that reproduces ISO/TR 14179-2 nu(60 degC) = 103.6 mm2/s (DIN 51563)
DH_C1_PA = 5.9e8             # Dowson-Higginson [Pa]
DH_C2 = 1.34                 # Dowson-Higginson asymptote [-]


def barus(p_Pa, *, eta0_Pa_s: float, alpha_per_Pa: float):
    """Barus law ``eta = eta0 exp(alpha p)`` [Pa s]: the viscosity grows exponentially with pressure at the constant
    rate alpha. Accurate only at low pressure for most oils (Bair 2019 sec. 6)."""
    return eta0_Pa_s * math.exp(alpha_per_Pa * p_Pa)


def reduced_pressure(p_Pa: float, *, alpha_per_Pa: float) -> float:
    """Reduced (isoviscous) pressure ``q = (1 - exp(-alpha p))/alpha`` [Pa] of the Barus law.

    q is the pressure that, with the ambient viscosity, gives the same flow resistance as p with the pressure-raised
    viscosity: ``dq/dp = eta0/eta(p)`` (SeabraCamposSottomayor2002 Tabela 2.3; Bair 2019 Eq. 6.14 for any law).
    ``alpha q`` tends to 1 at high pressure: the film sees at most 1/alpha.
    """
    return -math.expm1(-alpha_per_Pa * p_Pa) / alpha_per_Pa


def roelands_houpert(p_Pa: float, T_K: float, *, eta0_Pa_s: float, T0_K: float, Z: float, S0: float) -> float:
    """Roelands viscosity in Houpert's form, Eq. (4) [Pa s].

    ``eta = eta0 exp{(ln eta0 + 9.67) [(1 + 5.1e-9 p)^Z ((T - 138)/(T0 - 138))^(-S0) - 1]}``: a pole law in pressure
    (index Z) and temperature (index S0) through one fixed point (6.31e-5 Pa s at p = -1.96e8 Pa, T = 138 K).

    Parameters
    ----------
    p_Pa : float
        Gauge pressure [Pa].
    T_K : float
        Temperature [K].
    eta0_Pa_s : float
        Viscosity at p = 0, T0 [Pa s].
    T0_K : float
        Reference temperature [K].
    Z, S0 : float
        Roelands pressure and temperature indices [-] (:func:`houpert_Z`, :func:`houpert_S0`).
    """
    G0 = math.log(eta0_Pa_s) + HOUPERT_LN_ETA_P
    return eta0_Pa_s * math.exp(G0 * ((1.0 + HOUPERT_INV_P_P * p_Pa) ** Z
                                      * ((T_K - HOUPERT_T_INF_K) / (T0_K - HOUPERT_T_INF_K)) ** (-S0) - 1.0))


def houpert_Z(*, alpha_per_Pa: float, eta0_Pa_s: float) -> float:
    """Roelands index matching an initial pressure-viscosity slope, Houpert Eq. (11):
    ``Z = alpha / [5.1e-9 (ln eta0 + 9.67)]`` [-] (alpha [1/Pa], eta0 [Pa s])."""
    return alpha_per_Pa / (HOUPERT_INV_P_P * (math.log(eta0_Pa_s) + HOUPERT_LN_ETA_P))


def houpert_S0(*, beta_per_K: float, T0_K: float, eta0_Pa_s: float) -> float:
    """Roelands temperature index matching the thermoviscous slope ``beta = -d ln eta/dT`` at T0, Houpert Eq. (12):
    ``S0 = beta (T0 - 138) / (ln eta0 + 9.67)`` [-] (beta [1/K], T0 [K], eta0 [Pa s] at T0). Houpert's delta of
    App. 1 is this beta."""
    return beta_per_K * (T0_K - HOUPERT_T_INF_K) / (math.log(eta0_Pa_s) + HOUPERT_LN_ETA_P)


def dowson_higginson(p_Pa: float) -> float:
    """Dowson-Higginson relative density ``rho/rho0 = (5.9e8 + 1.34 p)/(5.9e8 + p)``, p in Pa [-]: 1 at p = 0,
    +34 % at most (the asymptote 1.34); the constant is in Pa, a pressure in MPa leaves the oil incompressible."""
    return (DH_C1_PA + DH_C2 * p_Pa) / (DH_C1_PA + p_Pa)


def walther_from_two_points(T1_K: float, nu1_mm2_s: float, T2_K: float, nu2_mm2_s: float, *, a_mm2_s: float) -> dict:
    """Walther (Ubbelohde-Walther) line through two viscosity points: ``lg lg(nu + a) = A - B lg T``.

    Parameters
    ----------
    T1_K, T2_K : float
        Temperatures [K] (the law is written in K; ISO/TR 14179-2 and ASTM D341 use absolute temperature).
    nu1_mm2_s, nu2_mm2_s : float
        Kinematic viscosities [mm2/s = cSt] (the constant a is in these units).
    a_mm2_s : float
        Walther constant [mm2/s]: 0.7 in ASTM D341 (``WALTHER_A_ASTM_D341``), 0.8 reproduces the ISO/TR 14179-2 value
        (``WALTHER_A_ISO_TR_14179_2``). Two published conventions, not an error of either.

    Returns
    -------
    dict
        ``A``, ``B`` [-] and ``a_mm2_s``.
    """
    y1 = math.log10(math.log10(nu1_mm2_s + a_mm2_s))
    y2 = math.log10(math.log10(nu2_mm2_s + a_mm2_s))
    B = (y1 - y2) / (math.log10(T2_K) - math.log10(T1_K))
    return {"A": y1 + B * math.log10(T1_K), "B": B, "a_mm2_s": a_mm2_s}


def walther(T_K: float, line: dict) -> float:
    """Kinematic viscosity [mm2/s] at T_K on a Walther line of :func:`walther_from_two_points`:
    ``nu = 10^(10^(A - B lg T)) - a``."""
    return 10.0 ** (10.0 ** (line["A"] - line["B"] * math.log10(T_K))) - line["a_mm2_s"]


def shear_thinning_factor(*, mu0_Pa_s: float, u_mean_m_per_s: float, h_N_m: float, G_Pa: float, n: float) -> dict:
    """Bair's correction of a Newtonian film for shear-thinning, Eq. (12.1) (Bair 2019 p. 303).

    In the inlet the shear rate is of order ``u/h``; the inlet Weissenberg number ``Gamma = mu0 u/(h_N G)`` compares
    the Newtonian shear stress with the Carreau modulus G at which the viscosity starts to fall. The shear-thinned
    film is ``h_NN = h_N/kappa`` with ``kappa = {1 + 4.44 Gamma^1.69}^(1.26 (1 - n)^1.78)``; kappa = 1 for a
    Newtonian liquid (n = 1).

    Parameters
    ----------
    mu0_Pa_s : float
        Low-shear viscosity at the inlet temperature [Pa s].
    u_mean_m_per_s : float
        Mean entrainment speed [m/s].
    h_N_m : float
        Newtonian central film [m].
    G_Pa : float
        Carreau modulus [Pa].
    n : float
        Carreau power-law index [-], in (0, 1].

    Returns
    -------
    dict
        ``Gamma``, ``kappa`` [-] and ``h_NN_m`` [m].
    """
    Gamma = mu0_Pa_s * u_mean_m_per_s / (h_N_m * G_Pa)
    kappa = (1.0 + 4.44 * Gamma**1.69) ** (1.26 * (1.0 - n) ** 1.78)
    return {"Gamma": Gamma, "kappa": kappa, "h_NN_m": h_N_m / kappa}
