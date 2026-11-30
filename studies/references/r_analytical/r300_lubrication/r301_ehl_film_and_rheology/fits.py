"""Published curve fits of the EHL film thickness, written here as an independent judge (rule 13).

Point contact: Hamrock and Dowson 1977 (Eqs 28, 29, 33); elliptic contact: Nijenbanning, Venner and Moes 1994
(Eqs 4-10); line contact: Pan and Hamrock 1989 (Eqs 19-20) and Masjedi and Khonsari 2012 (Eqs 19-21, smooth when
sbar = 0). Each formula takes the dimensionless groups of its own paper: the speed in U is the one that paper uses,
named in the docstring; :func:`ehl.groups` gives both ``U_mean`` and ``U_sum``. Standard library only.

References
----------
HamrockDowson1977 pp. 272-273 (PDF 9-10); Nijenbanning1994 pp. 226-227 (PDF 10-11); PanHamrock1989 pp. 250-251;
MasjediKhonsari2012 p. 011503-7 (PDF 7).
"""
from __future__ import annotations

import math

__all__ = ["hamrock_dowson", "hamrock_dowson_k", "nijenbanning", "pan_hamrock", "masjedi_khonsari",
           "PAN_HAMROCK_C_MIN_PRINTED"]

PAN_HAMROCK_C_MIN_PRINTED = 1.174   # Eq. (19) as printed on pp. 250 and 251 (L5A-PanHamrock1989-2)
PAN_HAMROCK_C_MIN = 1.714           # the coefficient that reproduces the Table 3 curve-fit column (1.174 x 1.4602)


def hamrock_dowson(*, U: float, G: float, W: float, k: float) -> dict:
    """Hamrock-Dowson minimum and central film of an isothermal point contact, Eqs (28) and (33).

    Least-square fits to 34 numerical solutions (Tables 5, 6) over k 1-8, U 0.17e-11..3.4e-11, W 0.11e-6..1.3e-6,
    G 3491-4522; the authors give D1 within +-5 % (minimum) and D2 within +-10 % (central) of their numerics.

    Parameters
    ----------
    U : float
        Speed group ``eta0 u/(E' R_x)`` [-]; Part III does not say whether u is the mean or the sum speed (R-092,
        Q-11: the definition is in Part I, not held).
    G : float
        Material group ``alpha E'`` [-].
    W : float
        Load group ``F/(E' R_x^2)`` [-].
    k : float
        Ellipticity parameter ``a_y/a_x`` of Hamrock and Dowson (> 1 for rolling along the minor axis) [-].

    Returns
    -------
    dict
        ``H_min`` = ``3.63 U^0.68 G^0.49 W^-0.073 (1 - e^(-0.68 k))`` (Eq. 28) and ``H_c`` =
        ``2.69 U^0.67 G^0.53 W^-0.067 (1 - 0.61 e^(-0.73 k))`` (Eq. 33), both ``h/R_x`` [-].
    """
    H_min = 3.63 * U**0.68 * G**0.49 * W**-0.073 * (1.0 - math.exp(-0.68 * k))
    H_c = 2.69 * U**0.67 * G**0.53 * W**-0.067 * (1.0 - 0.61 * math.exp(-0.73 * k))
    return {"H_min": H_min, "H_c": H_c}


def hamrock_dowson_k(*, Ry_over_Rx: float) -> float:
    """Hamrock-Dowson approximation of the ellipticity parameter, Eq. (29): ``k = 1.03 (R_y/R_x)^0.64`` [-]."""
    return 1.03 * Ry_over_Rx**0.64


def nijenbanning(*, M: float, L: float, D: float) -> dict:
    """Nijenbanning-Venner-Moes central film of an elliptic contact, Eqs (4)-(10).

    Four asymptotes, each a power law in M or L whose coefficient depends on the curvature ratio D, blended into one
    formula (Eq. 9) that generalises the circular formula of Venner and ten Napel (D = 1). The paper finds it very
    accurate for D <= 1.

    Parameters
    ----------
    M, L : float
        Moes parameters [-] with the SUM velocity u_s = u1 + u2 (App. A); M > 0, L >= 0.
    D : float
        R_x/R_y [-], > 0 (the paper studies D <= 1).

    Returns
    -------
    dict
        ``H_cen`` (Eq. 9), the asymptotes ``h_RI`` (Eq. 5), ``h_min_RI`` (Eq. 4, C_min = (3/4) C_c, the printed
        "(3/4)_c^RI" read as (3/4) C_c^RI, F-LU-05), ``h_EI`` (6), ``h_RP`` (7), ``h_EP`` (8), ``h_00`` and ``s`` (10)
        [-], film scaled as ``(h/R_x) U_s^(-1/2)``.
    """
    C_RI = 145.0 * (1.0 + 0.796 * D ** (14 / 15)) ** (-15 / 7) / D
    C_EI = 3.18 * (1.0 + 0.006 * math.log(D) + 0.63 * D ** (4 / 7)) ** (-14 / 25) * D ** (-1 / 15)
    C_RP = 1.29 * (1.0 + 0.691 * D) ** (-2 / 3)
    C_EP = 1.48 * (1.0 + 0.006 * math.log(D) + 0.63 * D ** (4 / 7)) ** (-7 / 20) * D ** (-1 / 24)
    h_RI = C_RI * M**-2.0
    h_EI = C_EI * M ** (-2 / 15)
    h_RP = C_RP * L ** (2 / 3)
    h_EP = C_EP * M ** (-1 / 12) * L**0.75
    h_00 = 1.8 / D
    s = 1.5 * (1.0 + math.exp(-1.2 * h_EI / h_RI))
    iso = (h_RI**1.5 + (h_EI**-4 + h_00**-4) ** (-3 / 8)) ** (2 * s / 3)
    piezo = 0.0 if L == 0.0 else (h_RP**-8 + h_EP**-8) ** (-s / 8)
    return {"H_cen": (iso + piezo) ** (1.0 / s), "h_RI": h_RI, "h_min_RI": 0.75 * h_RI, "h_EI": h_EI,
            "h_RP": h_RP, "h_EP": h_EP, "h_00": h_00, "s": s}


def pan_hamrock(*, W: float, U: float, G: float, C_min: float = PAN_HAMROCK_C_MIN) -> dict:
    """Pan-Hamrock minimum and central film of an isothermal line contact, Eqs (19) and (20).

    Fits to 14 numerical solutions (Roelands, Dowson-Higginson) over W 2.045e-5..5e-4, U 1e-12..5e-11, G 2503.6,
    5007.2, 7510.8; Eq. (19) within -7.72 to +6.69 % of the numerics (p. 250).

    Parameters
    ----------
    W : float
        Load ``w/(E' R)`` [-], w in N/m.
    U : float
        Speed ``eta0 u/(E' R)`` with the MEAN speed ``u = (u_a + u_b)/2`` (Eq. 1, p. 247) [-].
    G : float
        ``alpha E'`` [-].
    C_min : float
        Coefficient of Eq. (19). Default 1.714, the value that reproduces the Table 3 curve-fit column; the page prints
        1.174 (``PAN_HAMROCK_C_MIN_PRINTED``, finding L5A-PanHamrock1989-2: a digit transposition, inferred).

    Returns
    -------
    dict
        ``H_min`` = ``C_min W^-0.128 U^0.694 G^0.568`` (Eq. 19) and ``H_c`` = ``2.922 W^-0.166 U^0.692 G^0.470``
        (Eq. 20), both ``h/R`` [-]. No table prints H_c: Eq. (20) is not tested numerically by the paper.
    """
    return {"H_min": C_min * W**-0.128 * U**0.694 * G**0.568, "H_c": 2.922 * W**-0.166 * U**0.692 * G**0.470}


def masjedi_khonsari(*, W: float, U: float, G: float, sbar: float = 0.0, V: float = 0.01) -> dict:
    """Masjedi-Khonsari line-contact central film, minimum film and asperity load ratio, Eqs (19)-(21).

    Fits to mixed-EHL line solutions with the Zhao-Maietta-Chang asperity model; with ``sbar = 0`` (smooth) the
    roughness factors are 1 and L_a is 0, the smooth part used by this case. Valid for Lambda >= 0.5 and W 2e-5..5e-4,
    U 1e-12..1e-10, G 2500..7500 (Table 1, p. 6).

    Parameters
    ----------
    W : float
        Load ``w/(E' R)`` [-], w in N/m (the worked example prints N, F-LU-02).
    U : float
        Speed ``eta0 u/(E' R)`` with the MEAN rolling speed (Eq. 8; the example takes u = (1.5 + 0.5)/2) [-].
    G : float
        ``alpha E'`` [-].
    sbar : float
        Combined roughness ``sigma/R`` [-], >= 0.
    V : float
        Hardness ``H/E'`` [-] (the tables fix 0.01; ignored when sbar = 0).

    Returns
    -------
    dict
        ``H_c`` (Eq. 19), ``H_min`` (Eq. 20), both ``h/R`` [-], and ``L_a`` (Eq. 21), the asperity share of the
        load [%] (the prefactor 0.005 already gives per cent: Table 4 is reproduced with it).
    """
    H_c = 2.691 * W**-0.135 * U**0.705 * G**0.556
    H_min = 1.652 * W**-0.077 * U**0.716 * G**0.695
    if sbar == 0.0:
        return {"H_c": H_c, "H_min": H_min, "L_a": 0.0}
    H_c *= 1.0 + 0.2 * sbar**1.222 * V**0.223 * W**-0.229 * U**-0.748 * G**-0.842
    H_min *= 1.0 + 0.026 * sbar**1.120 * V**0.185 * W**-0.312 * U**-0.809 * G**-0.977
    L_a = 0.005 * W**-0.408 * U**-0.088 * G**0.103 * math.log(
        1.0 + 4470.0 * sbar**6.015 * V**1.168 * W**0.485 * U**-3.741 * G**-2.898)
    return {"H_c": H_c, "H_min": H_min, "L_a": L_a}
