"""r005 criteria R1-R4 (README section 6): Harris (2007) Tables 11.11 and 8.13, ISO/TR 1281-1 Formulae (7)-(15),
ISO/TS 16281 Eqs (19)-(20) with Cor. 1:2009. R5 (0.407, 0.389) is judged in r002 C15."""
import csv
import math
from fractions import Fraction
from pathlib import Path

import pytest

from studies.references.r_analytical.r000_axisforge.r005_bearing_ratings import (
    B_M, DW_THRESHOLD_MM, a_iso_constants, basic_dynamic_radial_rating, element_capacities)

PUBLISHED = Path(__file__).resolve().parents[1] / "published"
REL = 1e-12                                     # identities (plan item 6: R2, R3)


def _rows(name):
    with (PUBLISHED / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _bearing(D_w=12.7, alpha_deg=0.0, i=1):
    """A 6210-like geometry (9 balls on 70 mm, grooves 0.52 D_w, lambda 0.95), or larger balls on a larger pitch."""
    D_pw = 70.0 if D_w <= DW_THRESHOLD_MM else 160.0
    return dict(Z=9, D_w=D_w, D_pw=D_pw, alpha=math.radians(alpha_deg), r_i=0.52 * D_w, r_e=0.52 * D_w, i=i)


def _rating(geo, b_m=1.0, lam=0.95):
    return basic_dynamic_radial_rating(geo["Z"], geo["D_w"], geo["D_pw"], geo["alpha"], geo["r_i"], geo["r_e"], lam,
                                       b_m=b_m, i=geo["i"])


def _capacities(C_r, geo):
    return element_capacities(C_r, geo["Z"], geo["D_w"], geo["D_pw"], geo["alpha"], geo["r_i"], geo["r_e"],
                              i=geo["i"])


# ---- R1: Table 11.11 b_m, exact ----------------------------------------------------------------------------------

def test_R1_b_m_table_exact():
    printed = {r["case"].removeprefix("Table 11.11 "): float(r["value"]) for r in _rows("harris2007_vol1_table11_11.csv")}
    assert len(printed) == 13 and B_M == printed


# ---- R2: C_r identities ------------------------------------------------------------------------------------------

R2_GEOMETRIES = [(12.7, 0.0, 1), (12.7, 40.0, 2), (25.4, 15.0, 1), (30.0, 0.0, 1), (30.0, 40.0, 3)]


@pytest.mark.parametrize("D_w, alpha_deg, i", R2_GEOMETRIES)
def test_R2a_tr_form_with_b_m_1(D_w, alpha_deg, i):
    """ISO/TR 1281-1 Formula (13) (D_w <= 25.4 mm) or (14) (above) with the r's f_c, b_m = 1."""
    geo = _bearing(D_w, alpha_deg, i)
    r = _rating(geo, b_m=1.0)
    exponent, factor = (1.8, 1.0) if D_w <= 25.4 else (1.4, 3.647)
    tr = factor * r["f_c"] * (i * math.cos(geo["alpha"])) ** 0.7 * 9 ** (2.0 / 3.0) * D_w ** exponent
    assert r["C_r_N"] == pytest.approx(tr, rel=REL)


@pytest.mark.parametrize("bearing_type", ["radial ball", "angular-contact ball", "filling slot ball"])
@pytest.mark.parametrize("D_w, alpha_deg, i", R2_GEOMETRIES)
def test_R2b_harris_11_172_b_m_times_tr(bearing_type, D_w, alpha_deg, i):
    """Harris Eq. 11.172: C = b_m f_c (i cos a)^0.7 Z^(2/3) D^1.8, i.e. b_m times the ISO/TR rating."""
    geo = _bearing(D_w, alpha_deg, i)
    b_m = B_M[bearing_type]
    assert _rating(geo, b_m=b_m)["C_r_N"] == pytest.approx(b_m * _rating(geo, b_m=1.0)["C_r_N"], rel=REL)


def test_R2c_exponents_of_13_and_15_from_11_and_12():
    """With e = 10/9, c = 31/3, h = 7/3 the general exponents of Formulae (11)-(12) are the printed ones of (13), (15)."""
    e, c, h = 10.0 / 9.0, 31.0 / 3.0, 7.0 / 3.0
    k = c - h + 2.0                                               # 10
    derived = {"(i cos a)": (c - h - 1.0) / k, "Z": (c - h - 3.0 * e + 2.0) / k, "D_w": (2.0 * c + h - 5.0) / k,
               "gamma": 3.0 / k, "(1 - gamma)": (1.59 * c + 1.41 * h - 5.82) / k, "(1 + gamma)": 3.0 * e / k,
               "brace power": k / 3.0, "outer power": -3.0 / k}
    printed = {"(i cos a)": 0.7, "Z": 2.0 / 3.0, "D_w": 1.8, "gamma": 0.3, "(1 - gamma)": 1.39, "(1 + gamma)": 1.0 / 3.0,
               "brace power": 10.0 / 3.0, "outer power": -0.3}
    for key, value in printed.items():
        assert derived[key] == pytest.approx(value, rel=REL), key


def test_R2_record_rounded_constants(record_property):
    """RECORD: 1.72, 0.089 and 3.647 are roundings of (1.59c + 1.41h + 3e - 5.82)/10, 1.3/(4^2.1 0.5^(1/3)) and
    25.4^0.4. Certain: the r's two branches at D_w = 25.4 mm differ by exactly 3.647/25.4^0.4."""
    e, c, h = 10.0 / 9.0, 31.0 / 3.0, 7.0 / 3.0
    for name, printed, derived in (("brace exponent", 1.72, (1.59 * c + 1.41 * h + 3.0 * e - 5.82) / 10.0),
                                   ("0.089", 0.089, 1.3 / (4.0 ** 2.1 * 0.5 ** (1.0 / 3.0))),
                                   ("3.647", 3.647, 25.4 ** 0.4)):
        record_property(f"{name} printed", printed)
        record_property(f"{name} derived", derived)
    record_property("98.0665 / 9.80665", 98.0665 / 9.80665)
    geo = _bearing(25.4)
    at = _rating(geo)["C_r_N"]                                    # D_w = 25.4 mm: Formula (13)
    f_c = _rating(geo)["f_c"]
    above = 3.647 * f_c * 9 ** (2.0 / 3.0) * 25.4 ** 1.4         # Formula (14) evaluated at the same ball
    record_property("jump of C_r at 25.4 mm (14)/(13) - 1", above / at - 1.0)
    assert above / at == pytest.approx(3.647 / 25.4 ** 0.4, rel=REL)


# ---- R3: Q_ci, Q_ce in the Cor. 1 form ---------------------------------------------------------------------------

R3_GEOMETRIES = [(D_w, a, i) for D_w in (12.7, 30.0) for a in (0.0, 15.0, 40.0) for i in (1, 2, 3)]


def _tr_rebuild(Q, geo, denominator):
    """ISO/TR 1281-1 Formulae (7)-(9): C_1, C_2 from Q_ci, Q_ce; C_r by the product law (Weibull e = 10/9)."""
    C_1 = 0.407 * Q["Q_ci_N"] * denominator
    C_2 = 0.389 * Q["Q_ce_N"] * denominator
    return C_1 * (1.0 + (C_1 / C_2) ** (10.0 / 3.0)) ** (-0.3)


@pytest.mark.parametrize("D_w, alpha_deg, i", R3_GEOMETRIES)
def test_R3a_capacities_rebuild_C_r(D_w, alpha_deg, i):
    geo = _bearing(D_w, alpha_deg, i)
    C_r = _rating(geo)["C_r_N"]
    Q = _capacities(C_r, geo)
    assert _tr_rebuild(Q, geo, 9 * math.cos(geo["alpha"]) * i ** 0.7) == pytest.approx(C_r, rel=REL)


@pytest.mark.parametrize("D_w, alpha_deg, i", [g for g in R3_GEOMETRIES if g[2] > 1])
def test_R3b_capacity_of_a_ball_does_not_depend_on_rows(D_w, alpha_deg, i):
    """C_r grows as i^0.7 (Formula (13)); Cor. 1 divides by i^0.7: one ball's capacity is the same for any i."""
    geo, one_row = _bearing(D_w, alpha_deg, i), _bearing(D_w, alpha_deg, 1)
    Q = _capacities(_rating(geo)["C_r_N"], geo)
    Q_1 = _capacities(_rating(one_row)["C_r_N"], one_row)
    for key in ("Q_ci_N", "Q_ce_N"):
        assert Q[key] == pytest.approx(Q_1[key], rel=REL), key


@pytest.mark.xfail(strict=True, reason="AF-027: ISO/TS 16281 PDF 13 prints the denominator 0,407 Z (cos a)_i^0,7; "
                                       "Cor. 1:2009 replaces it with (cos a) i^0,7 (proven misprint)")
def test_R3_printed_uncorrected_denominator():
    """The printed form, Q = C_r / (0.407 Z (cos a)^0.7) (...), at alpha 40 deg and i = 2: fails R3a and R3b."""
    geo, one_row = _bearing(12.7, 40.0, 2), _bearing(12.7, 40.0, 1)

    def printed(g):
        C_r = _rating(g)["C_r_N"]
        corrected = _capacities(C_r, g)
        # undo the Cor. 1 denominator cos(a) i^0.7, apply the printed (cos a)^0.7
        scale = (math.cos(g["alpha"]) * g["i"] ** 0.7) / math.cos(g["alpha"]) ** 0.7
        return C_r, {k: corrected[k] * scale for k in ("Q_ci_N", "Q_ce_N")}

    C_r, Q = printed(geo)
    _, Q_1 = printed(one_row)
    assert _tr_rebuild(Q, geo, 9 * math.cos(geo["alpha"]) * 2 ** 0.7) == pytest.approx(C_r, rel=REL)
    assert Q["Q_ci_N"] == pytest.approx(Q_1["Q_ci_N"], rel=REL)


# ---- R4: Table 8.13 a_ISO constants, exact -----------------------------------------------------------------------

BAND_LAMBDA = {"0.1<=Lambda<0.4": 0.2, "0.4<=Lambda<1": 0.7, "1<=Lambda<=4": 2.0}   # a Lambda inside each band
T813 = [(r["case"].removeprefix("Table 8.13 "), r["quantity"], r["value"]) for r in _rows("harris2007_vol2_table8_13.csv")]


@pytest.mark.parametrize("case, key, printed", T813, ids=[f"{c}-{k}" for c, k, _ in T813])
def test_R4_a_iso_constants_exact(case, key, printed):
    band = next(b for b in BAND_LAMBDA if case.endswith(b))
    bearing_type = case.removesuffix(" " + band)
    value = float(Fraction(printed))                              # e3 of the balls is printed 1/3
    got = a_iso_constants(bearing_type, BAND_LAMBDA[band])[key]
    assert got == value
    # the printed thrust rows equal the radial rows of the same element (catalogue AF-021)
    assert a_iso_constants(bearing_type.replace("radial", "thrust"), BAND_LAMBDA[band])[key] == value


def test_R4_band_edges():
    e1 = {L: a_iso_constants("radial ball", L)["e1"] for L in (0.1, 0.4, 1.0, 4.0)}
    assert e1 == {0.1: 0.054381, 0.4: 0.19087, 1.0: 0.071739, 4.0: 0.071739}


# ---- domain errors (validity, not a criterion) -------------------------------------------------------------------

def test_domain_errors():
    g = _bearing()
    good = dict(Z=9, D_w=12.7, D_pw=70.0, alpha=0.0, r_i=g["r_i"], r_e=g["r_e"], lam=0.95)
    for bad in (dict(Z=0), dict(Z=9.5), dict(D_w=0.0), dict(alpha=math.pi / 2), dict(alpha=-0.1),
                dict(r_i=6.35), dict(r_e=6.0), dict(D_pw=12.0), dict(lam=0.0)):
        with pytest.raises(ValueError):
            basic_dynamic_radial_rating(**{**good, **bad}, b_m=1.3)
    for b_m in (None, 0.0, -1.3, math.nan):
        with pytest.raises(ValueError):
            basic_dynamic_radial_rating(**good, b_m=b_m)
    with pytest.raises(TypeError):
        basic_dynamic_radial_rating(**good)                       # b_m is required (ruling 1)
    with pytest.raises(ValueError):
        basic_dynamic_radial_rating(**good, b_m=1.3, i=0)
    geo = {k: v for k, v in good.items() if k != "lam"}
    for C_r in (0.0, -1.0, math.inf):
        with pytest.raises(ValueError):
            element_capacities(C_r, **geo)
    for args in (("radial needle", 1.0), ("radial ball", 0.05), ("radial ball", 4.5), ("thrust roller", math.nan)):
        with pytest.raises(ValueError):
            a_iso_constants(*args)
