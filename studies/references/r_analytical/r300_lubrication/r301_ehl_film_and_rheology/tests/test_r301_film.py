"""r301 criteria F1-F10 (README section 6): the published film formulas against their printed columns.

Every printed number is read from ``published/`` (copies of the vault harvest, unchanged). A printed value is matched
within half a unit of its last printed digit PLUS the change of the formula when each printed input moves by half a
unit of its own last digit (the tables print rounded inputs; README section 6, "half unit").
"""
import csv
import math
import re
from pathlib import Path

import pytest

from studies.references.r_analytical.r300_lubrication.r301_ehl_film_and_rheology import (
    PAN_HAMROCK_C_MIN_PRINTED, canzi_moes, celine, dowson_higginson_density, e_prime, ellipse, groups,
    hamrock_dowson, hamrock_dowson_k, masjedi_khonsari, moes, moes_inverse, nijenbanning, pan_hamrock)

PUBLISHED = Path(__file__).resolve().parents[1] / "published"


def _rows(key):
    with (PUBLISHED / f"{key}_test_data.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def half_unit(text: str) -> float:
    """Half a unit of the last printed digit of a number printed as ``text`` ('17.59e-06' -> 0.005e-6)."""
    m = re.fullmatch(r"[-+]?(\d*)\.?(\d*)(?:[eE]([-+]?\d+))?", text.strip())
    return 0.5 * 10.0 ** (int(m.group(3) or 0) - len(m.group(2)))


def tolerance(f, printed: str, inputs: dict, exact=()) -> float:
    """Half unit of ``printed`` plus |f(x + half unit of x_i) - f(x)| summed over the printed inputs not in ``exact``."""
    x = {k: float(v) for k, v in inputs.items()}
    y = f(**x)
    tol = half_unit(printed)
    for k, v in inputs.items():
        if k not in exact and x[k] != 0.0:
            tol += abs(f(**{**x, k: x[k] + half_unit(v)}) - y)
    return tol


# ---- F1, F2: Hamrock-Dowson 1977 Tables 5-6, Eqs (28), (33) ---------------------------------------------------------

def _hd_cases():
    cases = {}
    for r in _rows("HamrockDowson1977"):
        m = re.search(r"case=(\d+)", r["case"])
        if not m or not r["case"].startswith(("Table 5", "Table 6")):
            continue
        d, q = cases.setdefault(int(m.group(1)), {}), r["quantity"]
        both = r["case"].startswith("Table 5; Table 6")
        tab = "5" if r["case"].startswith("Table 5") else "6"
        for start, key in (("ellipticity parameter", "k"), ("dimensionless load", "W"),
                           ("dimensionless speed", "U"), ("dimensionless material", "G" if both else "G" + tab)):
            if q.startswith(start):
                d[key] = r["value"]
        if "least-square fit Eq. (28)" in q:
            d["H_min"] = r["value"]
        if "least-square fit Eq. (33)" in q:
            d["H_c"] = r["value"]
    return cases


HD = _hd_cases()


def test_hd_34_cases_read():
    assert sorted(HD) == list(range(1, 35))
    assert all({"k", "W", "U", "H_min", "H_c"} <= set(d) for d in HD.values())


def _hd_check(n, out, G_key):
    d = HD[n]
    G = d.get(G_key, d.get("G"))
    inputs = {"U": d["U"], "G": G, "W": d["W"], "k": d["k"]}
    f = lambda **x: hamrock_dowson(**x)[out]                                          # noqa: E731
    value = f(**{k: float(v) for k, v in inputs.items()})
    # k is a chosen value (1, 1.5, ... 8), not a rounded one
    return value, float(d[out]), tolerance(f, d[out], inputs, exact=("k",))


@pytest.mark.parametrize("n", [n for n in range(1, 35) if n != 33])
def test_F1_hd_eq28_min_film(n):
    value, printed, tol = _hd_check(n, "H_min", "G5")
    assert abs(value - printed) <= tol


@pytest.mark.xfail(strict=True, reason="F-LU-09: Table 5 case 33 prints G 3491; 3591 (Table 6) reproduces Eq. 28")
def test_F1_hd_case33_printed_G():
    value, printed, tol = _hd_check(33, "H_min", "G5")
    assert abs(value - printed) <= tol


def test_F1_hd_case33_with_G_of_table6():
    d = HD[33]
    assert d["G5"] == "3491" and d["G6"] == "3591"
    value = hamrock_dowson(U=float(d["U"]), G=3591.0, W=float(d["W"]), k=float(d["k"]))["H_min"]
    assert abs(value - float(d["H_min"])) <= half_unit(d["H_min"])


@pytest.mark.parametrize("n", [n for n in range(1, 35) if n != 23])
def test_F2_hd_eq33_central_film(n):
    value, printed, tol = _hd_check(n, "H_c", "G6")
    assert abs(value - printed) <= tol


@pytest.mark.xfail(strict=True, reason="F-LU-14: Table 6 case 23 prints 22.61e-6; Eq. 33 at the printed inputs "
                                       "gives 22.617e-6, 1.01 x the half-unit tolerance (last digit truncated?)")
def test_F2_hd_case23():
    value, printed, tol = _hd_check(23, "H_c", "G6")
    assert abs(value - printed) <= tol


def test_F3_hd_eq29_ellipticity():
    """Eq. (29) as printed: k = 1.03 (R_y/R_x)^0.64 (no table prints R_y/R_x, so this is the formula only)."""
    assert hamrock_dowson_k(Ry_over_Rx=1.0) == pytest.approx(1.03, rel=1e-15)
    assert hamrock_dowson_k(Ry_over_Rx=10.0) == pytest.approx(1.03 * 10**0.64, rel=1e-15)


# ---- F4, F5: Nijenbanning 1994 Table 1, Eqs (4)-(10) ----------------------------------------------------------------

NIJ = {"A": {"eta0": "17.9e-3", "alpha": "1.48e-8", "M": "221.56", "L": "12.74", "alpha_bar": "15.686",
             "h_cen_level8_um": "1.430"},
       "B": {"eta0": "2.4e-3", "alpha": "0.96e-8", "M": "1000", "L": "5", "alpha_bar": "10.174",
             "h_cen_level8_um": "0.285"}}
NIJ_INPUTS = {"Rx": "0.01905", "F": "992.4", "us": "49.74", "E": "2.068e11", "nu": "0.3", "D": "0.125"}


def test_nijenbanning_rows_are_the_published_ones():
    rows = _rows("Nijenbanning1994")
    for case, d in NIJ.items():
        got = {r["quantity"]: r["value"] for r in rows if r["case"].startswith(f"Table 1 case {case}")}
        assert got["eta0"] == d["eta0"] and got["alpha"] == d["alpha"] and got["L"] == d["L"]
        assert got["M (Moes, sum velocity)"] == d["M"] and got["alpha_bar"] == d["alpha_bar"]
        h = [r["value"] for r in rows if r["case"].startswith(f"Table 2 case {case} level 8") and r["quantity"] == "h_cen"]
        assert h == [d["h_cen_level8_um"]]


def _nij_groups(eta0, alpha, Rx, F, us, E, nu):
    Ep = e_prime(E, nu, E, nu)["E_prime_Pa"]
    return groups(u_mean_m_per_s=us / 2.0, eta0_Pa_s=eta0, E_prime_Pa=Ep, R_x_m=Rx, alpha_per_Pa=alpha, load_N=F)


@pytest.mark.parametrize("case", ["A", "B"])
@pytest.mark.parametrize("out", ["M", "L"])
def test_F4_nijenbanning_table1_groups(case, out):
    """M and L recomputed from the dimensional inputs (sum velocity 49.74 m/s, E' = E/(1 - nu^2))."""
    d = NIJ[case]
    inputs = {"eta0": d["eta0"], "alpha": d["alpha"], **{k: NIJ_INPUTS[k] for k in ("Rx", "F", "us", "E")}}
    f = lambda **x: _nij_groups(nu=0.3, **x)[out]                                     # noqa: E731
    assert abs(f(**{k: float(v) for k, v in inputs.items()}) - float(d[out])) <= tolerance(f, d[out], inputs)


@pytest.mark.parametrize("D", [0.05, 0.2, 0.5, 1.0])
def test_F5_nijenbanning_asymptotes(D):
    """Eq. (9) tends to the rigid-isoviscous asymptote (5) at small M, L = 0, and to the elastic-isoviscous one (6) at
    large M, L = 0 (where h_EI << h_00 = 1.8/D)."""
    small = nijenbanning(M=1e-3, L=0.0, D=D)
    assert small["H_cen"] == pytest.approx(small["h_RI"], rel=1e-6)
    large = nijenbanning(M=1e8, L=0.0, D=D)
    assert large["H_cen"] == pytest.approx(large["h_EI"], rel=1e-3)
    assert small["h_min_RI"] == pytest.approx(0.75 * small["h_RI"], rel=1e-15)        # C_min^RI = (3/4) C_c^RI


@pytest.mark.parametrize("case", ["A", "B"])
def test_F5_record_nijenbanning_alpha_bar_and_eq9(case, record_property):
    """RECORD: alpha_bar from the exact Hertz ellipse (Eq. 19 form) vs Table 1, and Eq. (9) with the Dowson-Higginson
    correction at p_h = alpha_bar/alpha vs the level-8 numerical h_cen of Table 2 (Barus + D-H)."""
    d = NIJ[case]
    g = _nij_groups(float(d["eta0"]), float(d["alpha"]), 0.01905, 992.4, 49.74, 2.068e11, 0.3)
    e = ellipse(0.125)
    alpha_bar = g["L"] / math.pi * (1.5 * g["M"] * e["kappa"]) ** (1 / 3) * (1.125 * math.pi / (4 * e["E_c"])) ** (2 / 3)
    rel_alpha_bar = alpha_bar / float(d["alpha_bar"]) - 1.0
    p_h = float(d["alpha_bar"]) / float(d["alpha"])
    h = nijenbanning(M=g["M"], L=g["L"], D=0.125)["H_cen"] * 0.01905 * g["U_sum"] ** 0.5
    rel_h = h / dowson_higginson_density(p_h) / (float(d["h_cen_level8_um"]) * 1e-6) - 1.0
    record_property("alpha_bar_rel", rel_alpha_bar)
    record_property("eq9_compressible_vs_level8_rel", rel_h)
    assert abs(rel_alpha_bar) < 0.01 and abs(rel_h) < 0.10                           # recorded, sanity bounds only


# ---- F6: Masjedi-Khonsari 2012 Tables 2-4, Eqs (19)-(21) ------------------------------------------------------------

MK_COLUMNS = {"H_c curve fit Eq. 19": "H_c", "H_min curve fit Eq. 20": "H_min", "L_a curve fit Eq. 21 %": "L_a"}
MK = [(m.groups(), r["quantity"], r["value"]) for r in _rows("MasjediKhonsari2012")
      if (m := re.fullmatch(r"Tables 2-4 row (\d+) W=(\S+) U=(\S+) G=(\S+) sbar=(\S+) V=(\S+)", r["case"]))
      and r["quantity"] in MK_COLUMNS]


def test_mk_69_cells_read():
    assert len(MK) == 69


@pytest.mark.parametrize("groups_, quantity, printed", MK, ids=[f"{g[0]}-{MK_COLUMNS[q]}" for g, q, _ in MK])
def test_F6_masjedi_fit_columns(groups_, quantity, printed):
    inputs = dict(zip(("W", "U", "G", "sbar", "V"), groups_[1:]))
    f = lambda **x: masjedi_khonsari(**x)[MK_COLUMNS[quantity]]                       # noqa: E731
    assert abs(f(**{k: float(v) for k, v in inputs.items()}) - float(printed)) <= tolerance(f, printed, inputs)


def test_F6_record_masjedi_worked_example(record_property):
    """RECORD (F-LU-01): the worked example prints H_c 3.14e-5, H_min 2.98e-5, L_a 26.02 %; Eqs 19-21 at its printed
    inputs give about 3.00e-5, 2.83e-5, 22.1 %. The example is not a criterion; w is printed in N (F-LU-02)."""
    out = masjedi_khonsari(W=1.09e-4, U=1.66e-11, G=4628.0, sbar=3.34e-5, V=0.0103)
    for k, printed in (("H_c", 3.14e-5), ("H_min", 2.98e-5), ("L_a", 26.02)):
        record_property(f"{k}_rel", out[k] / printed - 1.0)
    assert out["H_c"] == pytest.approx(3.00e-5, abs=0.01e-5)
    assert out["H_min"] == pytest.approx(2.83e-5, abs=0.01e-5)


# ---- F7, F8, F10: Canzi 2010 Tables 2, 3, 6 -------------------------------------------------------------------------

CANZI = {}
for _r in _rows("Canzi2010"):
    _m = re.fullmatch(r"Table (\d); alpha_bar=([\d.]+);(?:M1|M2|M2c)=([\d.]+);(?:D=([\d.]+);)?"
                      r"(?:col=Moes formula|row=H_c \(CELINE\))", _r["case"])
    if _m:
        CANZI[(int(_m.group(1)), float(_m.group(2)), float(_m.group(3)), float(_m.group(4) or 1.0))] = _r["value"]

# calibration cell of each (table, M) block: alpha_bar = 20 (README section 6, F7); Table 6 takes the Table 3 p_h
CALIBRATION = {(2, 17.97): 20.0, (2, 52.55): 20.0, (3, 100.0): 20.0, (3, 500.0): 20.0}


def _incompressible(table, alpha_bar, M):
    pt = canzi_moes(alpha_bar=alpha_bar, M_canzi=M, line=(table == 2))
    return moes(M=pt["M"], L=pt["L"], line=(table == 2), compressible=False)["H_c"]


def p_h_calibrated(table, M):
    """The Hertz pressure [Pa] at which the Dowson-Higginson correction maps the incompressible Moes film of the
    calibration cell onto its printed value: rho = H_inc/H_printed, p_h = 5.9e8 (rho - 1)/(1.34 - rho)."""
    ab = CALIBRATION[(table, M)]
    rho = _incompressible(table, ab, M) / float(CANZI[(table, ab, M, 1.0)])
    return 5.9e8 * (rho - 1.0) / (1.34 - rho)


def test_canzi_42_cells_read():
    assert len(CANZI) == 42
    assert sum(k[0] == 6 for k in CANZI) == 30


@pytest.mark.parametrize("table, M", list(CALIBRATION))
def test_F7_record_p_h_inferred(table, M, record_property):
    """RECORD: the inferred p_h of each block and its range (the p_h that keeps the calibration cell within half a
    unit). Plausible when 0.5-2 GPa (steel EHL) and when the blocks of one (E', R_x, U) follow p_h ~ M^(1/2) (line)
    and M^(1/3) (circular) within the range."""
    p = p_h_calibrated(table, M)
    record_property("p_h_GPa", p / 1e9)
    printed = CANZI[(table, CALIBRATION[(table, M)], M, 1.0)]
    inc = _incompressible(table, CALIBRATION[(table, M)], M)
    lo, hi = (5.9e8 * (r - 1.0) / (1.34 - r) for r in (inc / (float(printed) + half_unit(printed)),
                                                         inc / (float(printed) - half_unit(printed))))
    record_property("p_h_range_GPa", (lo / 1e9, hi / 1e9))
    assert 0.5e9 < p < 2.0e9


@pytest.mark.parametrize("table, alpha_bar, M", [k[:3] for k in CANZI if k[0] in (2, 3) and k[1] != 20.0])
def test_F7_canzi_moes_formula_column(table, alpha_bar, M):
    """Tables 2-3 "Moes formula" (compressible-corrected): every non-calibration cell at half a unit with the p_h of
    its block. The circular formula uses the outer exponent 1/s (Eq. 15 prints t/s: misprint, GL-12 / R-308)."""
    printed = CANZI[(table, alpha_bar, M, 1.0)]
    pt = canzi_moes(alpha_bar=alpha_bar, M_canzi=M, line=(table == 2))
    H = moes(M=pt["M"], L=pt["L"], line=(table == 2), compressible=True, p_h_Pa=p_h_calibrated(table, M))["H_c"]
    assert abs(H - float(printed)) <= half_unit(printed)


def test_F7_eq15_printed_exponent_t_over_s_misprint():
    """The printed outer exponent t/s of Eq. (15): the incompressible film at (alpha_bar 10, M2 100) would be 2.47,
    below the compressible printed 2.73 (impossible: compressibility lowers the film). With 1/s: 3.27."""
    pt = canzi_moes(alpha_bar=10.0, M_canzi=100.0, line=False)
    H_1s = moes(M=pt["M"], L=pt["L"], line=False, compressible=False)["H_c"]
    t = 1.0 - math.exp(-0.9 * pt["M"] ** (1 / 6) / pt["L"] ** (1 / 6))
    s = 12.0 - 10.0 * math.exp(-pt["M"] ** -2.0)
    H_ts = (H_1s**s) ** (t / s)
    assert H_ts < float(CANZI[(3, 10.0, 100.0, 1.0)]) < H_1s


@pytest.mark.parametrize("alpha_bar, M2c, D", [k[1:] for k in CANZI if k[0] == 6 and k[3] in (1.0, 0.01)])
def test_F8_celine_limits(alpha_bar, M2c, D):
    """Table 6 CELINE at D = 1 (the circular film; equal to Table 3) and D = 0.01 (near the equivalent line), with
    Eq. (24) read as atan(1/D - 1) (F-LU-08) and the p_h of the Table 3 block of the same M2c."""
    printed = CANZI[(6, alpha_bar, M2c, D)]
    pt = canzi_moes(alpha_bar=alpha_bar, M_canzi=M2c, line=False, D=D)
    H = celine(M=pt["M"], L=pt["L"], D=D, compressible=True, p_h_Pa=p_h_calibrated(3, M2c))["H_c"]
    assert abs(H - float(printed)) <= half_unit(printed)


@pytest.mark.parametrize("alpha_bar, M2c, D", [k[1:] for k in CANZI if k[0] == 6 and k[3] not in (1.0, 0.01)])
def test_F8_record_celine_intermediate_D(alpha_bar, M2c, D, record_property):
    """RECORD (F-LU-13): at D = 0.5-0.05 Eq. (24) with the printed definitions falls below Table 6 (up to 0.05 at
    D = 0.5); cause unknown (CELINE program [17] may use another kappa or E_c). Recorded, not judged."""
    printed = float(CANZI[(6, alpha_bar, M2c, D)])
    pt = canzi_moes(alpha_bar=alpha_bar, M_canzi=M2c, line=False, D=D)
    out = celine(M=pt["M"], L=pt["L"], D=D, compressible=True, p_h_Pa=p_h_calibrated(3, M2c))
    record_property("H_c_minus_printed", out["H_c"] - printed)
    record_property("weight", out["weight"])
    assert out["H_c"] < printed                                                       # the observed sign, recorded


def test_F8_atan_argument_reading():
    """F-LU-08: atan(1/D - 1) gives the circular film at D = 1 and the line film as D -> 0; the printed atan(1/(D - 1))
    is negative for D < 1 and would push the film below the circular one, against Table 6 (the film rises as D
    falls in every block)."""
    assert celine(M=100.0, L=5.0, D=1.0)["weight"] == 0.0
    assert celine(M=100.0, L=5.0, D=1e-6)["weight"] == pytest.approx(1.0, abs=1e-5)
    for alpha_bar, M2c in {(k[1], k[2]) for k in CANZI if k[0] == 6}:
        col = [float(CANZI[(6, alpha_bar, M2c, D)]) for D in (1.0, 0.5, 0.2, 0.1, 0.05, 0.01)]
        assert col == sorted(col)
    assert 2.0 / math.pi * math.atan(1.0 / (0.5 - 1.0)) < 0.0


@pytest.mark.parametrize("line, alpha_bar, M", [(True, 10.0, 17.97), (False, 10.0, 100.0), (True, 5.0, 52.55)])
def test_F10_canzi_groups_identity(line, alpha_bar, M):
    """alpha_bar = L sqrt(M1/(2 pi)) (Eq. 3) and (L/pi)(1.5 M2)^(1/3) (Eq. 14); M1 17.97 is the equivalent line of
    M2 100 (Eq. 21 at D = 1: (2/pi)(150)^(2/3) = 17.97)."""
    pt = canzi_moes(alpha_bar=alpha_bar, M_canzi=M, line=line)
    back = pt["L"] * math.sqrt(pt["M"] / (2 * math.pi)) if line else pt["L"] / math.pi * (1.5 * pt["M"]) ** (1 / 3)
    assert back == pytest.approx(alpha_bar, rel=1e-12)
    if not line:
        assert pt["M1"] == pytest.approx(17.97, abs=0.005) and pt["L1"] == pt["L"]


def test_F10_equivalent_line_load_is_independent_of_D():
    """With alpha_bar and L fixed, Eq. (21) with Eq. (23) gives the same M1 = (2/pi)(1.5 M2c)^(2/3) for every D."""
    M1 = [canzi_moes(alpha_bar=10.0, M_canzi=500.0, line=False, D=D)["M1"] for D in (1.0, 0.5, 0.1, 0.01)]
    assert M1 == pytest.approx([2 / math.pi * 750.0 ** (2 / 3)] * 4, rel=1e-12)


def test_ellipse_limits():
    """kappa = 1 at D = 1; for D < 1 kappa follows the Hamrock-Brewe 1983 fit k = 1.0339 (R_y/R_x)^0.636 within 1.5 %
    over its range (k up to about 10, D >= 0.05)."""
    assert ellipse(1.0)["kappa"] == 1.0
    for D in (0.5, 0.2, 0.05):
        assert ellipse(D)["kappa"] == pytest.approx(D**0.636 / 1.0339, rel=0.015)


# ---- F9: Pan-Hamrock 1989 Table 3 (numerical H_m) ------------------------------------------------------------------

PH = sorted({(m.groups(), r["value"]) for r in _rows("PanHamrock1989")
             if (m := re.search(r"W=(\S+) U=(\S+) G=(\S+)", r["case"])) and r["quantity"].startswith("H_m")})


def test_ph_14_cases_read():
    assert len(PH) == 14


@pytest.mark.parametrize("wug, printed", PH, ids=[f"W{w}-U{u}-G{g}" for (w, u, g), _ in PH])
def test_F9_pan_hamrock_eq19_within_its_band(wug, printed):
    """Eq. (19) with 1.714 vs the numerical H_m of Table 3, within the paper's own band -7.72 to +6.69 % (p. 250) of
    the error (numerical - fit)/numerical (the sign the band needs: the extremes are -7.70 % and +6.71 %), widened by
    0.05 points for the rounded coefficient 1.714 (1.174 x 1.4602 = 1.71427)."""
    W, U, G = map(float, wug)
    err = 1.0 - pan_hamrock(W=W, U=U, G=G)["H_min"] / float(printed)
    assert -0.0777 <= err <= 0.0674


@pytest.mark.xfail(strict=True, reason="L5A-PanHamrock1989-2: Eq. (19) prints 1.174; Table 3 needs 1.714")
def test_F9_pan_hamrock_printed_coefficient():
    (W, U, G), printed = PH[0]
    err = 1.0 - pan_hamrock(W=float(W), U=float(U), G=float(G), C_min=PAN_HAMROCK_C_MIN_PRINTED)["H_min"] / float(printed)
    assert -0.0777 <= err <= 0.0674


@pytest.mark.parametrize("M, L, line", [(50, 10, False), (1000, 10, False), (20, 10, True), (200, 10, True),
                                        (3.0, 2.5, False), (80.0, 17.0, True)])
def test_moes_inverse_round_trip(M, L, line):
    """(M, L) -> dimensional inputs -> ``groups`` -> (M, L) to 1e-12 (the identity of the plan, t3 section 6)."""
    E_prime, R_x, u = 2.782e11, 0.01, 3.53                     # Venner-Bos 1994 conversion (alpha 1.7e-8, G 4730)
    out = moes_inverse(M=M, L=L, line=line, E_prime_Pa=E_prime, R_x_m=R_x, u_mean_m_per_s=u, roelands_z=0.69,
                       roelands_p0_Pa=1.96e8)
    load = {"w_N_per_m": out["w_N_per_m"]} if line else {"load_N": out["load_N"]}
    g = groups(u_mean_m_per_s=u, eta0_Pa_s=out["eta0_Pa_s"], E_prime_Pa=E_prime, R_x_m=R_x,
               alpha_per_Pa=out["alpha_initial_per_Pa"], **load)
    assert g["M"] == pytest.approx(M, rel=1e-12) and g["L"] == pytest.approx(L, rel=1e-12)


def test_moes_inverse_venner_bos_inputs():
    """The derived inputs of the Venner-Bos case M 50, L 10 (t3 section 6): eta0 7.89e-3 Pa s, alpha 1.7e-8, G 4730."""
    out = moes_inverse(M=50, L=10, line=False, E_prime_Pa=2.782e11, R_x_m=0.01, u_mean_m_per_s=3.53, roelands_z=0.69,
                       roelands_p0_Pa=1.96e8)
    assert out["eta0_Pa_s"] == pytest.approx(7.89e-3, rel=1e-3)
    assert out["alpha_initial_per_Pa"] == pytest.approx(1.7e-8, rel=1e-3)
    assert out["load_N"] == pytest.approx(13.2, rel=5e-3)


@pytest.mark.parametrize("bad", [{"M": 0.0}, {"L": -1.0}, {"E_prime_Pa": 0.0}, {"u_mean_m_per_s": 0.0}, {"L": 1e12}])
def test_moes_inverse_refuses(bad):
    args = dict(M=50, L=10, line=False, E_prime_Pa=2.782e11, R_x_m=0.01, u_mean_m_per_s=3.53, roelands_z=0.69,
                roelands_p0_Pa=1.96e8)
    with pytest.raises(ValueError):
        moes_inverse(**{**args, **bad})
