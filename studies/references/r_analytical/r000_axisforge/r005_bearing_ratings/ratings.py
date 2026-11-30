"""Basic dynamic load rating of a radial ball bearing, the element capacities behind it, b_m and a_ISO tables (r005).

Three pieces that AxisForge's bearing ratings rest on (README sections 1-3):

* ISO/TR 1281-1:2021, clause 6.2: the basic dynamic radial load rating of a radial ball bearing,
  ``C_r = f_c (i cos a)^0.7 Z^(2/3) D_w^1.8`` (Formula (13), ``D_w <= 25.4 mm``) or ``3.647 f_c (...) D_w^1.4``
  (Formula (14), larger balls), with the geometry factor ``f_c`` of Formula (15). Harris and Kotzalas (2007,
  vol. 1, Sec. 11.7, Eq. 11.172, Table 11.11) multiply it by the rating factor ``b_m`` of ISO 281 for
  contemporary steel and manufacturing (1.3 for a radial ball bearing).
* ISO/TS 16281:2008 with Technical Corrigendum 1:2009, Eqs (19)-(20): the rolling element loads for the basic
  dynamic load rating of the inner and the outer ring, ``Q_ci`` and ``Q_ce``, the load one ball can carry against
  each ring for a basic rating life of 10^6 revolutions, written back from ``C_r``.
* Harris and Kotzalas (2007, vol. 2, Table 8.13): the constants of the life modification factor ``a_ISO``
  (Eq. 8.50), a table lookup only.

An independent judge (D-0036 amendment rule 13): the standard library only; nothing from ``studies/``, AxisForge
or SlipPY.

Conventions:

* Units: lengths in mm and forces in N, as the standards (the constant 98.0665 = "0,089 A_1" gives ``C_r`` in N
  with ``D_w`` in mm; ISO/TR 1281-1 clause 6.2). The formulas are empirical: they hold in these units only.
* ``alpha`` [rad] is the nominal contact angle of the standards; a caller that passes another angle (AxisForge
  passes its initial contact angle ``alpha_0``) states so.
* ``gamma = D_w cos(alpha) / D_pw`` [-] is computed here from ``D_pw`` (ISO/TR 1281-1 clause 6.1, after Formula (6)).
"""
from __future__ import annotations

import math

__all__ = ["B_M", "A_ISO_CONSTANTS", "DW_THRESHOLD_MM", "basic_dynamic_radial_rating", "element_capacities",
           "a_iso_constants"]

# Rating factor b_m [-] per bearing type: Harris2007_vol1, Sec. 11.7, Table 11.11 (PDF p. 257), quoting ISO 281.
# Copied from published/harris2007_vol1_table11_11.csv (harvest row AF-019); keys are the printed row names. The
# first row prints "Radial ball (except filling slot and self-aligning types)": no value for self-aligning balls.
B_M = {
    "radial ball": 1.3,
    "angular-contact ball": 1.3,
    "filling slot ball": 1.1,
    "thrust ball": 1.1,
    "radial spherical roller": 1.15,
    "radial cylindrical roller": 1.1,
    "radial tapered roller": 1.1,
    "radial needle roller with machined rings": 1.1,
    "drawn cup needle roller": 1.0,
    "thrust tapered roller": 1.1,
    "thrust spherical roller": 1.15,
    "thrust cylindrical roller": 1.0,
    "thrust needle roller": 1.0,
}

# Constants and exponents (x1, x2, e1, e2, e3, e4) of A_ISO, Eq. 8.50: Harris2007_vol2, Sec. 8.9, Table 8.13
# (PDF p. 271). Copied from published/harris2007_vol2_table8_13.csv (harvest row AF-021). Key: (element, band);
# the band is the "Lubricant Film Adequacy" Lambda column as printed: 0.1 <= L < 0.4, 0.4 <= L < 1, 1 <= L <= 4.
# The thrust rows of the table print the same numbers as the radial rows of the same element (catalogue AF-021);
# a_iso_constants maps them.
A_ISO_CONSTANTS = {
    ("ball", 0): (2.5671, 2.2649, 0.054381, 0.83, 1.0 / 3.0, -9.3),
    ("ball", 1): (2.5671, 1.9987, 0.19087, 0.83, 1.0 / 3.0, -9.3),
    ("ball", 2): (2.5671, 1.9987, 0.071739, 0.83, 1.0 / 3.0, -9.3),
    ("roller", 0): (1.5859, 1.3993, 0.054381, 1.0, 0.4, -9.185),
    ("roller", 1): (1.5859, 1.2348, 0.19087, 1.0, 0.4, -9.185),
    ("roller", 2): (1.5859, 1.2348, 0.071739, 1.0, 0.4, -9.185),
}
_A_ISO_KEYS = ("x1", "x2", "e1", "e2", "e3", "e4")

# Ball-size limit [mm] of Formulae (13)/(14): tests cover balls up to 1 inch only; above it the rating grows as
# D_w^1.4 instead of D_w^1.8 (ISO/TR 1281-1 clause 6.2; Harris Eq. 11.172 footnote, ANSI). 3.647 is the factor that
# joins the two branches at 25.4 mm (25.4^0.4 = 3.64698, README section 3).
DW_THRESHOLD_MM = 25.4
_A1_0089_N = 98.0665        # "0,089 A_1" [N, D_w in mm]: ISO/TR 1281-1, sentence after Formula (15)
_LARGE_BALL_FACTOR = 3.647  # ISO/TR 1281-1, Formula (14)
# J_r/J_1 and J_r/J_2 at zero clearance (eps = 0.5): rotating and stationary ring, ISO/TR 1281-1 Formulae (7)-(8)
# (judged in r002 C15)
_C1_CONSTANT = 0.407
_C2_CONSTANT = 0.389
# 1,044 multiplies the brace of ISO/TS 16281 Eqs (19)-(20); ISO/TR 1281-1 Formula (15) prints 1,04 in f_c (README 3)
_TS_BRACE_FACTOR = 1.044
_TR_BRACE_FACTOR = 1.04


def _check_geometry(Z, D_w, D_pw, alpha, r_i, r_e, i) -> float:
    """Validate the bearing geometry and return gamma = D_w cos(alpha) / D_pw [-]."""
    if not (Z >= 1 and int(Z) == Z):        # a count: NumPy integers accepted
        raise ValueError(f"Z (balls per row) must be an integer >= 1, got {Z!r}")
    if not (i >= 1 and int(i) == i):
        raise ValueError(f"i (rows of balls) must be an integer >= 1, got {i!r}")
    if not (D_w > 0.0 and math.isfinite(D_w)):
        raise ValueError(f"D_w must be finite and > 0 mm, got {D_w}")
    if not (0.0 <= alpha < 0.5 * math.pi):
        # alpha = 90 deg is a thrust bearing: (i cos a)^0.7 = 0, the radial rating does not apply
        raise ValueError(f"alpha must be in [0, pi/2) rad for a radial rating, got {alpha}")
    if not (2.0 * r_i > D_w and 2.0 * r_e > D_w):
        # a groove radius at or below the ball radius is no groove: 2r/(2r - D_w) would be infinite or negative
        raise ValueError(f"groove radii must exceed D_w/2: r_i={r_i}, r_e={r_e}, D_w={D_w}")
    gamma = D_w * math.cos(alpha) / D_pw
    if not (0.0 < gamma < 1.0):
        raise ValueError(f"gamma = D_w cos(alpha)/D_pw must be in (0, 1), got {gamma} (D_pw={D_pw})")
    return gamma


def _groove_ratio(D_w, r_i, r_e) -> float:
    """``(r_i / r_e) (2 r_e - D_w) / (2 r_i - D_w)`` [-]: the conformity term of the inner/outer capacity ratio."""
    return (r_i / r_e) * (2.0 * r_e - D_w) / (2.0 * r_i - D_w)


def basic_dynamic_radial_rating(Z: int, D_w: float, D_pw: float, alpha: float, r_i: float, r_e: float,
                                lam: float, *, b_m: float, i: int = 1) -> dict:
    """Basic dynamic radial load rating ``C_r`` of a radial ball bearing, ISO/TR 1281-1 times ``b_m``.

    ``C_r`` is the constant radial load under which 90 % of a large group of identical bearings reach 10^6
    revolutions of the inner ring (rotating) before the first sign of rolling contact fatigue (Lundberg-Palmgren).
    ISO/TR 1281-1:2021, clause 6.2::

        f_c = 98.0665 * 0.41 lam (2 r_i/(2 r_i - D_w))^0.41 gamma^0.3 (1 - gamma)^1.39 / (1 + gamma)^(1/3)
              * [1 + {1.04 [(r_i/r_e)(2 r_e - D_w)/(2 r_i - D_w)]^0.41 ((1 - gamma)/(1 + gamma))^1.72}^(10/3)]^(-3/10)
        C_r = b_m f_c (i cos a)^0.7 Z^(2/3) D_w^1.8           D_w <= 25.4 mm      (Formula (13))
        C_r = 3.647 b_m f_c (i cos a)^0.7 Z^(2/3) D_w^1.4     D_w >  25.4 mm      (Formula (14))

    The ISO/TR prints Formulae (13)-(14) without ``b_m`` (``b_m = 1``); Harris and Kotzalas (2007, vol. 1, Eq. 11.172,
    Table 11.11) quote ISO 281 with ``b_m``. The brace is the inner/outer ring combination by the product law of
    probability (Formula (9)); ``lam`` is the reduction factor for manufacturing deviations (ISO/TR 1281-1 Table 1).

    Parameters
    ----------
    Z : int
        Number of balls per row [-].
    D_w : float
        Ball diameter [mm].
    D_pw : float
        Pitch diameter of the ball set [mm].
    alpha : float
        Nominal contact angle [rad], ``0 <= alpha < pi/2``.
    r_i, r_e : float
        Cross-sectional raceway groove radii of the inner and outer ring [mm], each ``> D_w/2``.
    lam : float
        Reduction factor lambda [-] (ISO/TR 1281-1 Table 1).
    b_m : float
        Rating factor for contemporary material and manufacturing quality [-], required (``B_M``; 1 gives the
        ISO/TR form).
    i : int, optional
        Number of rows of balls [-].

    Returns
    -------
    dict
        ``f_c`` [N/mm^1.8 for ``D_w <= 25.4 mm``; the 3.647 of Formula (14) is not folded into it], ``gamma`` [-],
        ``C_r_N`` [N].

    Raises
    ------
    ValueError
        Outside the domain of ``_check_geometry``, ``lam <= 0`` or ``b_m`` not a positive number (None included).
    """
    gamma = _check_geometry(Z, D_w, D_pw, alpha, r_i, r_e, i)
    if not (lam > 0.0):
        raise ValueError(f"lam must be > 0, got {lam}")
    if b_m is None or not (b_m > 0.0 and math.isfinite(b_m)):
        raise ValueError(f"b_m (rating factor, Harris Table 11.11) is required and must be > 0, got {b_m!r}")
    conformity = (2.0 * r_i / (2.0 * r_i - D_w)) ** 0.41            # inner groove osculation, Formula (15)
    size = gamma ** 0.3 * (1.0 - gamma) ** 1.39 / (1.0 + gamma) ** (1.0 / 3.0)
    # ratio of the inner to the outer ring rating C_1/C_2, Formula (9) combined by the product law (Weibull e = 10/9)
    ratio = _TR_BRACE_FACTOR * _groove_ratio(D_w, r_i, r_e) ** 0.41 * ((1.0 - gamma) / (1.0 + gamma)) ** 1.72
    f_c = _A1_0089_N * 0.41 * lam * conformity * size * (1.0 + ratio ** (10.0 / 3.0)) ** (-0.3)
    rows_angle = (i * math.cos(alpha)) ** 0.7                       # i rows act as one ring of i Z balls, (11)
    if D_w <= DW_THRESHOLD_MM:
        C_r = b_m * f_c * rows_angle * Z ** (2.0 / 3.0) * D_w ** 1.8
    else:
        # large balls: the rating grows more slowly with D_w (test data up to 1 inch only), Formula (14)
        C_r = b_m * _LARGE_BALL_FACTOR * f_c * rows_angle * Z ** (2.0 / 3.0) * D_w ** 1.4
    return {"f_c": f_c, "gamma": gamma, "C_r_N": C_r}


def element_capacities(C_r: float, Z: int, D_w: float, D_pw: float, alpha: float, r_i: float, r_e: float,
                       *, i: int = 1) -> dict:
    """Rolling element loads for the basic dynamic load rating, ``Q_ci``, ``Q_ce``, of one ball (ISO/TS 16281 Cor. 1).

    ``Q_ci`` (``Q_ce``) is the load that one ball can carry against the inner (outer) ring for a basic rating
    life of 10^6 revolutions with 90 % reliability; ISO/TS 16281 compares each ball's equivalent load with it
    (Eq. (29)). ISO/TS 16281:2008, 4.3.1.2, Eqs (19)-(20), in the form of Technical Corrigendum 1:2009 (``(cos a) i^0.7``
    in the denominator; PDF 13 prints ``(cos a)_i^0.7``, the uncorrected form, criterion R3)::

        B    = 1.044 [(r_i/r_e)(2 r_e - D_w)/(2 r_i - D_w)]^0.41 ((1 - gamma)/(1 + gamma))^1.72
        Q_ci = C_r / (0.407 Z cos(a) i^0.7) (1 + B^(10/3))^(3/10)
        Q_ce = C_r / (0.389 Z cos(a) i^0.7) (1 + B^(-10/3))^(3/10)

    They invert ISO/TR 1281-1 Formulae (7)-(9): with ``C_1 = 0.407 Q_ci Z cos(a) i^0.7`` (rotating inner ring) and
    ``C_2 = 0.389 Q_ce Z cos(a) i^0.7`` (stationary outer ring), ``C_1/C_2 = B`` and
    ``C_1 [1 + (C_1/C_2)^(10/3)]^(-3/10) = C_r``. Because ``C_r`` grows as ``i^0.7`` (Formula (13)), a ball's
    capacity does not depend on the number of rows.

    Parameters
    ----------
    C_r : float
        Basic dynamic radial load rating [N] of the bearing. Which ``C_r`` (with or without ``b_m``) is the
        caller's choice (README section 3, BM-02).
    Z, D_w, D_pw, alpha, r_i, r_e, i
        As :func:`basic_dynamic_radial_rating` (balls per row, mm, rad, rows).

    Returns
    -------
    dict
        ``Q_ci_N``, ``Q_ce_N`` [N] and the brace ``B`` [-] (``C_1/C_2``).

    Raises
    ------
    ValueError
        ``C_r <= 0`` or outside the geometry domain.
    """
    gamma = _check_geometry(Z, D_w, D_pw, alpha, r_i, r_e, i)
    if not (C_r > 0.0 and math.isfinite(C_r)):
        raise ValueError(f"C_r must be finite and > 0 N, got {C_r}")
    B = _TS_BRACE_FACTOR * _groove_ratio(D_w, r_i, r_e) ** 0.41 * ((1.0 - gamma) / (1.0 + gamma)) ** 1.72
    ring = Z * math.cos(alpha) * i ** 0.7                            # Cor. 1:2009 denominator, without the constant
    return {"Q_ci_N": C_r / (_C1_CONSTANT * ring) * (1.0 + B ** (10.0 / 3.0)) ** 0.3,
            "Q_ce_N": C_r / (_C2_CONSTANT * ring) * (1.0 + B ** (-10.0 / 3.0)) ** 0.3,
            "B": B}


def a_iso_constants(bearing_type: str, Lambda: float) -> dict:
    """Constants ``x1``, ``x2`` and exponents ``e1``-``e4`` of the life modification factor ``A_ISO`` (Table 8.13).

    Harris and Kotzalas (2007, vol. 2, Sec. 8.9, Eq. 8.50, Table 8.13, PDF p. 271), as printed::

        A_ISO = 0.1 [1 - (x1 - x2 / kappa^e1)^e2 (C_L F_lim / F_e)^e3]^e4

    with ``kappa`` the viscosity ratio, ``C_L`` the contamination factor, ``F_lim`` the fatigue limit load and
    ``F_e`` the equivalent load; the constants depend on the bearing type and on the band of the lubricant film
    adequacy ``Lambda`` (the table's column). A lookup only: ``A_ISO`` itself is not computed (no AxisForge code to
    judge yet, README section 3).

    Parameters
    ----------
    bearing_type : str
        "radial ball", "radial roller", "thrust ball" or "thrust roller" (the printed thrust rows equal the radial
        rows of the same element).
    Lambda : float
        Lubricant film adequacy [-], ``0.1 <= Lambda <= 4`` (the printed bands).

    Returns
    -------
    dict
        ``x1``, ``x2``, ``e1``, ``e2``, ``e3``, ``e4`` [-].

    Raises
    ------
    ValueError
        Unknown ``bearing_type`` or ``Lambda`` outside ``[0.1, 4]``.
    """
    kinds = {"radial ball": "ball", "thrust ball": "ball", "radial roller": "roller", "thrust roller": "roller"}
    if bearing_type not in kinds:
        raise ValueError(f"bearing_type must be one of {sorted(kinds)}, got {bearing_type!r}")
    if not (0.1 <= Lambda <= 4.0):
        raise ValueError(f"Lambda must be in [0.1, 4] (Table 8.13 bands), got {Lambda}")
    band = 0 if Lambda < 0.4 else 1 if Lambda < 1.0 else 2           # 0.1 <= L < 0.4, 0.4 <= L < 1, 1 <= L <= 4
    return dict(zip(_A_ISO_KEYS, A_ISO_CONSTANTS[(kinds[bearing_type], band)]))
