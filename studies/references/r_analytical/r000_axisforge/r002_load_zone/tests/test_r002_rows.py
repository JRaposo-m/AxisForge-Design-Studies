"""r03_load_zone C10-C16: Harris (2007) Tables 7.2, 7.3, 7.5, 11.1, 11.5, the rating constants, ISO/TR 1281 Table 9 and
the loaded contact angle under thrust (README section 6; criteria from refs_p1_plan items 1 and 7, fixed before the run).

Verdicts: a judged row is an assert (PASS or MISS); a proven misprint is a strict xfail; a row of unknown cause is a
RECORD test (``record_property`` of the computed and printed values; it asserts only what is certain)."""
import csv
import math
from pathlib import Path

import pytest

from studies.references.r_analytical.r000_axisforge.r002_load_zone import (N_LINE, N_POINT, life_integrals,
                                                                           sjovall_integrals, thrust_contact_angle,
                                                                           two_row_integrals)

PUBLISHED = Path(__file__).resolve().parents[1] / "published"
N_OF = {"point": N_POINT, "line": N_LINE}


def _half_unit(printed: str) -> float:
    """Half a unit of the last printed digit of a decimal string."""
    return 0.5 * 10.0 ** -(len(printed.split(".")[1]) if "." in printed else 0)


def _eps(printed: str) -> float:
    """The eps of a printed row: '1.67' is 5/3 (OPEN R5-03)."""
    return 5.0 / 3.0 if printed == "1.67" else float(printed)


def _rows(name: str) -> list[dict]:
    with open(PUBLISHED / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _judge(computed: float, printed: str) -> None:
    """Printed 'inf' and the integers 0, 1 (eps1 = 0.5, 1.0 rows) are exact values of identities; any other printed
    value is judged to half a unit of its last digit."""
    if printed == "inf":
        assert math.isinf(computed)
    elif "." not in printed:
        assert computed == float(printed)
    else:
        assert abs(computed - float(printed)) <= _half_unit(printed)


def _record(record_property, computed: float, printed: str) -> None:
    record_property("computed", computed)
    record_property("printed", printed)
    record_property("gap", computed - float(printed))


def _params(name, contact, columns, eps_col, *, keep=lambda row, col: True, marks=None):
    """One pytest.param per (row, column) of a wide published table; ``columns`` maps the CSV column to the key of
    the r's result; ``marks`` maps (eps_printed, column) to an xfail mark."""
    marks = marks or {}
    return [pytest.param(row[eps_col], col, key, row[col], id=f"{contact}-{row[eps_col]}-{col}",
                         marks=marks.get((row[eps_col], col), []))
            for row in _rows(name) if row["contact"] == contact
            for col, key in columns.items() if keep(row, col)]


# ---- C10, C10b: Table 7.2, thrust bearing under an eccentric load (= the single-row Sjovall integrals) ---------------
T72 = "harris2007_vol1_table7_2.csv"
T72_COLS = {"2e_over_dm": "Fr_tan_alpha_over_Fa", "J_m": "J_r", "J_a": "J_a"}   # Eq. 7.48: J_m has the J_r form
AF_F1 = pytest.mark.xfail(strict=True, reason="AF-F1: printed 0.4338, the row's own J_m/J_a = 0.2289/0.5044 = 0.4538 "
                                              "(integral 0.45378)")
# MISS rows of a judged criterion (ruling of the lead, 2026-11-30): kept MISS, shown as strict xfail so the suite stays
# green and the MISS is visible; not misprints
_MISS = "MISS of C{c} (half unit, plan refs_p1 item 1): printed {p}, computed {v} ({u} units)"
C10_MISS = pytest.mark.xfail(strict=True, reason=_MISS.format(c=10, p="0.8964", v="0.896470", u="0.70")
                             + "; same printed value and cause as r002 C1 KNOWN _TRUNC (OPEN R5-04)")


@pytest.mark.parametrize("eps, column, key, printed",
                         _params(T72, "point", T72_COLS, "eps_printed", marks={("1.25", "2e_over_dm"): AF_F1, ("0.3", "2e_over_dm"): C10_MISS}))
def test_C10_table7_2_point(eps, column, key, printed):
    """C10: every printed point value to half a unit (eps = 0.2 J_m printed with three digits: 5e-4)."""
    _judge(sjovall_integrals(_eps(eps), n=N_POINT)[key], printed)


@pytest.mark.parametrize("eps, column, key, printed", _params(T72, "line", T72_COLS, "eps_printed"))
def test_C10b_record_table7_2_line(eps, column, key, printed, record_property):
    """C10b RECORD (AF-F12, R5-01): the line columns at n = 1.1 differ by up to 7e-4; cause not proven."""
    J = sjovall_integrals(_eps(eps), n=N_LINE)
    _record(record_property, J[key], printed)
    assert J["Fr_tan_alpha_over_Fa"] == J["J_r"] / J["J_a"]


# ---- C11, C11b: Table 7.3, two-row thrust bearing -----------------------------------------------------------------
T73 = "harris2007_vol1_table7_3.csv"
T73_COLS = {"2e_over_dm": "Fr_tan_alpha_over_Fa", "J_m": "J_r", "J_a": "J_a", "Q_max2_over_Q_max1": "Q_max2_over_Q_max1"}


@pytest.mark.parametrize("eps1, column, key, printed",
                         _params(T73, "point", T73_COLS, "eps1_printed", keep=lambda r, c: r["eps1_printed"] != "0.51"))
def test_C11_table7_3_point(eps1, column, key, printed):
    """C11: point columns, eps1 0.50-0.90 to half a unit; eps1 = 0.50: 2e/dm infinite, J_a = 0 exactly."""
    _judge(two_row_integrals(float(eps1), n=N_POINT)[key], printed)


@pytest.mark.parametrize("eps1, column, key, printed",
                         _params(T73, "point", T73_COLS, "eps1_printed", keep=lambda r, c: r["eps1_printed"] == "0.51"))
def test_C11_record_table7_3_point_eps1_051(eps1, column, key, printed, record_property):
    """C11 RECORD (AF-F2): the eps1 = 0.51 row does not follow Eqs 7.49-7.52 (computed 20.00 / 0.4444 / 0.0222 /
    0.9418); cause unknown. Certain: a two-row value near eps1 = 0.5 lies between the eps1 = 0.5 and 0.6 rows."""
    out = two_row_integrals(float(eps1), n=N_POINT)
    _record(record_property, out[key], printed)
    lo, hi = two_row_integrals(0.5, n=N_POINT)[key], two_row_integrals(0.6, n=N_POINT)[key]
    assert min(lo, hi) <= out[key] <= max(lo, hi)


@pytest.mark.parametrize("eps1, column, key, printed", _params(T73, "line", T73_COLS, "eps1_printed"))
def test_C11b_record_table7_3_line(eps1, column, key, printed, record_property):
    """C11b RECORD (AF-F12, R5-01; eps1 = 0.51 also AF-F2): line columns at n = 1.1."""
    out = two_row_integrals(float(eps1), n=N_LINE)
    if printed == "inf":
        assert math.isinf(out[key])
        return
    _record(record_property, out[key], printed)
    assert out["Q_max2_over_Q_max1"] == (out["eps2"] / float(eps1)) ** N_LINE


# ---- C12, C12b: Table 7.5, double-row radial bearing --------------------------------------------------------------
T75 = "harris2007_vol1_table7_5.csv"
T75_COLS = {"Fr_tan_alpha_over_Fa": "Fr_tan_alpha_over_Fa", "J_r": "J_r", "J_a": "J_a",
            "Q_max2_over_Q_max1": "Q_max2_over_Q_max1", "Fr2_over_Fr1": "Fr2_over_Fr1"}


@pytest.mark.parametrize("eps1, column, key, printed", _params(T75, "point", T75_COLS, "eps1_printed"))
def test_C12_table7_5_point(eps1, column, key, printed):
    """C12: every point value to half a unit; inf, 0, 1 (eps1 = 0.5, 1.0) exactly. Eq. 7.82's label Q_max2/Q_max2
    (AF-F3) affects no value."""
    _judge(two_row_integrals(float(eps1), n=N_POINT)[key], printed)


@pytest.mark.parametrize("eps1, column, key, printed", _params(T75, "line", T75_COLS, "eps1_printed"))
def test_C12b_record_table7_5_line(eps1, column, key, printed, record_property):
    """C12b RECORD (AF-F12, R5-01): line columns at n = 1.1; the exact rows (inf, 0, 1) are certain."""
    out = two_row_integrals(float(eps1), n=N_LINE)
    if printed == "inf" or "." not in printed:
        _judge(out[key], printed)
        return
    _record(record_property, out[key], printed)


# ---- C13: Table 11.1, life integrals, single row, point contact ---------------------------------------------------
T111 = "harris2007_vol1_table11_1.csv"
T11_COLS = {"J_1": "J_1", "J_2": "J_2"}
C13_RECORD = {("0.8", "J_1"): "cause unknown: printed 0.6104, quadrature 0.6115",
              ("0.1", "J_2"): "cause unknown: printed 0.4608, quadrature 0.4591"}
AF_F4_LABEL = "AF-F4: the row labelled 1.24 carries J(1.25); at 1.24 the values miss"
C13_MISS = {(e, c): pytest.mark.xfail(strict=True, reason=_MISS.format(c=13, p=p, v=v, u=u))
            for e, c, p, v, u in (("0.5", "J_2", "0.5875", "0.587428", "0.72"), ("5", "J_2", "0.8693", "0.869366", "0.73"),
                                  ("1.67", "J_1", "0.7064", "0.706343 (eps read as 5/3, R5-03)", "0.57"))}


def _eps_111(printed: str) -> float:
    """Table 11.1's row labelled 1.24 is eps = 1.25 (AF-F4, the values are J(1.25)); 1.67 is 5/3."""
    return 1.25 if printed == "1.24" else _eps(printed)


@pytest.mark.parametrize("eps, column, key, printed",
                         _params(T111, "point", T11_COLS, "eps_printed",
                                 keep=lambda r, c: (r["eps_printed"], c) not in C13_RECORD, marks=C13_MISS))
def test_C13_table11_1(eps, column, key, printed):
    """C13: J_1, J_2 (exponents 4.5 with 1/3, 5 with 0.3) to half a unit; the 1.24 row at eps = 1.25."""
    _judge(life_integrals(_eps_111(eps), n=N_POINT)[key], printed)


@pytest.mark.parametrize("column", ["J_1", "J_2"])
@pytest.mark.xfail(strict=True, reason=AF_F4_LABEL)
def test_C13_table11_1_label_1_24(column):
    """C13 label (AF-F4): read as printed, eps = 1.24 does not give the row's values."""
    row = next(r for r in _rows(T111) if r["eps_printed"] == "1.24")
    _judge(life_integrals(1.24, n=N_POINT)[column], row[column])


@pytest.mark.parametrize("eps, column, key, printed",
                         _params(T111, "point", T11_COLS, "eps_printed",
                                 keep=lambda r, c: (r["eps_printed"], c) in C13_RECORD))
def test_C13_record_table11_1(eps, column, key, printed, record_property):
    """C13 RECORD (cause unknown): J_1(0.8), J_2(0.1). Certain: J_1 <= J_2 (a w-mean grows with w)."""
    out = life_integrals(_eps(eps), n=N_POINT)
    _record(record_property, out[key], printed)
    assert out["J_1"] <= out["J_2"]


# ---- C14: Table 11.5, life integrals, line contact (RECORD) -------------------------------------------------------
@pytest.mark.parametrize("eps, column, key, printed",
                         _params("harris2007_vol1_table11_5.csv", "line", T11_COLS, "eps_printed"))
def test_C14_record_table11_5(eps, column, key, printed, record_property):
    """C14 RECORD (AF-F5, R5-01): exponents 4.4 with 1/4 and 4.95 with 2/9 do not reproduce J_1. Certain:
    0 < J_1 <= J_2 < 1."""
    out = life_integrals(_eps(eps), n=N_LINE)
    _record(record_property, out[key], printed)
    assert 0.0 < out["J_1"] <= out["J_2"] < 1.0


# ---- C15: rating constants J_r(0.5)/J_1(0.5), J_r(0.5)/J_2(0.5) ---------------------------------------------------
# printed constants: Harris Eqs 11.87-11.88 / ISO/TR 1281-1 Formulae (7)-(8) (point, catalogue AF-008) and Harris
# Eqs 11.153-11.154 (line, catalogue AF-009)
RATING = [pytest.param("point", "J_1", "0.407", id="point-J_1-0.407"),
          pytest.param("line", "J_1", "0.377", id="line-J_1-0.377"),
          pytest.param("line", "J_2", "0.363", id="line-J_2-0.363")]


def _rating(contact: str, column: str) -> float:
    n = N_OF[contact]
    return sjovall_integrals(0.5, n=n)["J_r"] / life_integrals(0.5, n=n)[column]


@pytest.mark.parametrize("contact, column, printed", RATING)
def test_C15_rating_constants(contact, column, printed):
    """C15: the r's own integrals give the printed constants to half a unit of the third digit."""
    assert abs(_rating(contact, column) - float(printed)) <= 0.5e-3


def test_C15_record_point_0_389(record_property):
    """C15 RECORD (AF-F6): J_r/J_2 = 0.38954 rounds to 0.390; 0.389 is the ratio of the rounded table values
    0.2288/0.5875 = 0.38945. Certain: within one unit of the third digit."""
    value = _rating("point", "J_2")
    _record(record_property, value, "0.389")
    assert abs(value - 0.389) <= 1e-3


def test_C15_information_table_ratios(record_property):
    """C15 information (AF-F6, AF-F7): the constants as ratios of the printed table values, and ISO/TS 16281's line
    constants 0.378, 0.364 (catalogue AF-009). Not a criterion: recorded."""
    t72 = {(r["contact"], r["eps_printed"]): r for r in _rows(T72)}
    t111 = {r["eps_printed"]: r for r in _rows(T111)}
    t115 = {r["eps_printed"]: r for r in _rows("harris2007_vol1_table11_5.csv")}
    ratios = {"point_J1": float(t72["point", "0.5"]["J_m"]) / float(t111["0.5"]["J_1"]),
              "point_J2": float(t72["point", "0.5"]["J_m"]) / float(t111["0.5"]["J_2"]),
              "line_J1": float(t72["line", "0.5"]["J_m"]) / float(t115["0.5"]["J_1"]),
              "line_J2": float(t72["line", "0.5"]["J_m"]) / float(t115["0.5"]["J_2"])}
    for k, v in ratios.items():
        record_property(f"table_ratio_{k}", v)
    record_property("iso_ts_16281_line", "0.378, 0.364")
    record_property("r_line_J1_J2", (_rating("line", "J_1"), _rating("line", "J_2")))
    assert all(0.3 < v < 0.45 for v in ratios.values())


# ---- C16: loaded contact angle under a centric thrust (Harris Eqs 7.30, 7.36; ISO/TR 1281 Table 9) ---------------
# A 12.7 mm ball, f_i = f_o = 0.52 (B = 0.04), 12 balls, K_n of the order of a steel ball between two grooves
D, B, Z, K_N = 12.7e-3, 0.04, 12, 1.1e10


@pytest.mark.parametrize("alpha0_deg", [0.0, 15.0, 25.0, 40.0])
@pytest.mark.parametrize("F_a", [100.0, 5000.0, 50000.0])
def test_C16_eq7_30_and_7_36(alpha0_deg, F_a):
    """C16: the solved angle satisfies Eq. 7.30 and delta_a of Eq. 7.36 equals the growth of the axial distance of
    the curvature centres, (A + delta_n) sin a - A sin a0, with delta_n = (F_a / (Z K_n sin a))^(2/3) from the ball
    load (rel 1e-12)."""
    a0 = math.radians(alpha0_deg)
    out = thrust_contact_angle(F_a, Z=Z, D=D, B=B, alpha0_rad=a0, K_n=K_N)
    a, A = out["alpha_rad"], B * D
    assert a > a0
    lhs = F_a / (Z * K_N * A ** 1.5)
    assert math.sin(a) * (math.cos(a0) / math.cos(a) - 1.0) ** 1.5 == pytest.approx(lhs, rel=1e-12)
    delta_n = (F_a / (Z * K_N * math.sin(a))) ** (2.0 / 3.0)
    assert out["delta_a"] == pytest.approx((A + delta_n) * math.sin(a) - A * math.sin(a0), rel=1e-12)


def test_C16_zero_and_growing_thrust():
    """No thrust: the free angle and no deflection; the angle and the deflection grow with the thrust."""
    a0 = math.radians(25.0)
    assert thrust_contact_angle(0.0, Z=Z, D=D, B=B, alpha0_rad=a0, K_n=K_N) == {"alpha_rad": a0, "delta_a": 0.0}
    outs = [thrust_contact_angle(F, Z=Z, D=D, B=B, alpha0_rad=a0, K_n=K_N) for F in (10.0, 1e3, 1e5)]
    assert outs[0]["alpha_rad"] < outs[1]["alpha_rad"] < outs[2]["alpha_rad"] < math.pi / 2.0
    assert 0.0 < outs[0]["delta_a"] < outs[1]["delta_a"] < outs[2]["delta_a"]


# ISO/TR 1281-1 Table 9: cos a' = 0.972402 cos a, unnumbered text below Formula (79) (PDF p. 40), "obtained from
# Formula (64)" with 2r/D_w = 1.0475, c_c = 0.00045835, F_a/(Z D_w^2 sin a') = 4.9033 MPa (catalogue AF-023). C16
# judges the cos arithmetic of the table and the inversion of Eq. 7.30 at this module's B = 0.04 and arbitrary
# K_n; it does not judge Harris against ISO
COS_RATIO_T9 = 0.972402


@pytest.mark.parametrize("row", _rows("iso_tr_1281_table9.csv"), ids=lambda r: f"a{r['alpha_deg_printed']}")
def test_C16_iso_tr_1281_table9(row):
    """C16: a' = arccos(0.972402 cos a) to half a unit (0.005 deg); at the thrust that Eq. 7.30 needs for that ratio
    (cos a0 / cos a' = 1 / 0.972402), thrust_contact_angle returns a' (rel 1e-12)."""
    a0 = math.radians(float(row["alpha_deg_printed"]))
    a_loaded = math.acos(COS_RATIO_T9 * math.cos(a0))
    assert abs(math.degrees(a_loaded) - float(row["alpha_loaded_deg"])) <= _half_unit(row["alpha_loaded_deg"])
    F_a = Z * K_N * (B * D) ** 1.5 * math.sin(a_loaded) * (1.0 / COS_RATIO_T9 - 1.0) ** 1.5
    out = thrust_contact_angle(F_a, Z=Z, D=D, B=B, alpha0_rad=a0, K_n=K_N)
    assert out["alpha_rad"] == pytest.approx(a_loaded, rel=1e-12)


# ---- identities and domain errors of the new functions -------------------------------------------------------------
@pytest.mark.parametrize("n", [N_POINT, N_LINE])
def test_two_row_limits(n):
    """eps1 = 1: row 2 unloaded, the single row (Table 7.2 = 7.5's last row); eps1 = 0.5: both rows equal, r = 1,
    J_a = 0, J_r twice the single row's, row forces equal."""
    one, single = two_row_integrals(1.0, n=n), sjovall_integrals(1.0, n=n)
    assert one["Q_max2_over_Q_max1"] == 0.0 and one["Fr2_over_Fr1"] == 0.0
    for k in ("J_r", "J_a", "Fr_tan_alpha_over_Fa"):
        assert one[k] == pytest.approx(single[k], rel=1e-12)
    half = two_row_integrals(0.5, n=n)
    assert half["Q_max2_over_Q_max1"] == 1.0 and half["J_a"] == 0.0 and math.isinf(half["Fr_tan_alpha_over_Fa"])
    assert half["Fr2_over_Fr1"] == 1.0
    assert half["J_r"] == pytest.approx(2.0 * sjovall_integrals(0.5, n=n)["J_r"], rel=1e-12)


@pytest.mark.parametrize("n", [N_POINT, N_LINE])
def test_life_integral_limits(n):
    """J_1 <= J_2 <= 1 everywhere; all elements equal (eps = inf) gives J_1 = J_2 = 1; both grow with eps."""
    prev = (0.0, 0.0)
    for eps in (0.05, 0.3, 0.5, 1.0, 2.0, 10.0):
        out = life_integrals(eps, n=n)
        assert prev[0] < out["J_1"] <= out["J_2"] < 1.0 and out["J_2"] > prev[1]
        prev = (out["J_1"], out["J_2"])
    assert life_integrals(math.inf, n=n) == {"J_1": 1.0, "J_2": 1.0}


def test_new_functions_bad_inputs():
    for eps1 in (0.49, 1.01, math.nan):
        with pytest.raises(ValueError):
            two_row_integrals(eps1)
    with pytest.raises(ValueError):
        life_integrals(0.5, n=10.0 / 9.0)              # w belongs to point (1.5) or line (1.1) contact only
    with pytest.raises(ValueError):
        life_integrals(-0.1)
    good = {"Z": Z, "D": D, "B": B, "alpha0_rad": 0.4, "K_n": K_N}
    for F_a, bad in ((-1.0, {}), (math.nan, {}), (1.0, {"Z": 0}), (1.0, {"D": 0.0}), (1.0, {"B": -0.01}),
                     (1.0, {"K_n": math.inf}), (1.0, {"alpha0_rad": math.pi / 2.0}), (1.0, {"alpha0_rad": -0.1})):
        with pytest.raises(ValueError):
            thrust_contact_angle(F_a, **{**good, **bad})
    with pytest.raises(ValueError, match="no contact angle"):
        thrust_contact_angle(1e30, **good)
