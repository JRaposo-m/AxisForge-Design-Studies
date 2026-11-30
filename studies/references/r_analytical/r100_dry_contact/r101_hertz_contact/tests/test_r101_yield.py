"""r101 first yield and shakedown criteria (README section 6, Y1-Y5, K1-K2) against Johnson 1985 ch. 6 and Sec. 9.2(b).

Printed values are judged to half a unit of their last digit (D13 for the circle). Johnson's numbers are
dimensionless: any steel line or circle gives them; nu = 0.3 as Johnson takes it. The sliding rows (DC-010, DC-011)
are priority 2, with r103 (decision D4).
"""
import csv
import math
from pathlib import Path

import pytest

from studies.references.r_analytical.r100_dry_contact.r101_hertz_contact import (first_yield, hertz,
                                                                                load_at_first_yield,
                                                                                shakedown_limit)

PUBLISHED = Path(__file__).parents[1] / "published" / "johnson1985_first_yield.csv"
E, NU = 210e9, 0.3
LINE_RADII = ((10e-3, math.inf), (20e-3, math.inf))
LINE = hertz(*LINE_RADII, E, NU, 1e5, line=True)        # r101's line test case (C7)
BALL = hertz(6.35e-3, math.inf, E, NU, 500.0)           # 12.7 mm ball on a flat

with PUBLISHED.open(encoding="utf-8") as f:
    PRINTED = {(r["case_id"], r["quantity"], r["symbol"]): r["value"] for r in csv.DictReader(f)}

FY = {("line", c): first_yield(LINE, c, nu=NU) for c in ("tresca", "von_mises", "reduced")}
FY |= {("circle", c): first_yield(BALL, c) for c in ("tresca", "von_mises")}
SD = shakedown_limit(LINE)


def _half_unit(text: str) -> float:
    return 0.5 * 10.0 ** -(len(text.split(".")[1]) if "." in text else 0)


def test_published_rows():
    assert len(PRINTED) == 23 and {k[0] for k in PRINTED} == {f"DC-00{i}" for i in (1, 2, 3, 4, 5, 7)}


# (criterion ID, row, quantity, symbol, computed value)
JUDGED = [
    ("Y1", "DC-001", "line first yield, Tresca", "(p0)Y/k", FY["line", "tresca"]["p0_Y_over_k"]),
    ("Y1", "DC-001", "line first yield, Tresca", "(p0)Y/Y", FY["line", "tresca"]["p0_Y_over_Y"]),
    ("Y2", "DC-002", "line first yield, von Mises", "J2max/p0^2", FY["line", "von_mises"]["peak_over_p0"] ** 2),
    ("Y2", "DC-002", "line first yield, von Mises", "z/a", FY["line", "von_mises"]["z_Y_over_a"]),
    ("Y2", "DC-002", "line first yield, von Mises", "(p0)Y/k", FY["line", "von_mises"]["p0_Y_over_k"]),
    ("Y2", "DC-002", "line first yield, von Mises", "(p0)Y/Y", FY["line", "von_mises"]["p0_Y_over_Y"]),
    ("Y3", "DC-003", "line first yield, reduced stress", "max|s_i-s_m|/p0", FY["line", "reduced"]["peak_over_p0"]),
    ("Y3", "DC-003", "line first yield, reduced stress", "z/a", FY["line", "reduced"]["z_Y_over_a"]),
    ("Y3", "DC-003", "line first yield, reduced stress", "(p0)Y/k", FY["line", "reduced"]["p0_Y_over_k"]),
    ("Y3", "DC-003", "line first yield, reduced stress", "(p0)Y/Y", FY["line", "reduced"]["p0_Y_over_Y"]),
    # Tresca on the axis: tau_max = abs(s_z - s_r)/2
    ("Y4a", "DC-004", "circle first yield, Tresca", "|sz-sr|max/p0", 2.0 * FY["circle", "tresca"]["peak_over_p0"]),
    ("Y4a", "DC-004", "circle first yield, Tresca", "z/a", FY["circle", "tresca"]["z_Y_over_a"]),
    ("K1", "DC-007", "line shakedown, rolling", "(p0)S/k", SD["p0_S_over_k"]),
]


# MISS kept as MISS (tolerance fixed before the run); not a proven misprint. Hypothesis only: Johnson's 1.80Y is
# 2.7k / 1.5 from the already rounded 2.7k (the unrounded 2.716k / 1.5 = 1.8105Y).
MISSES = {("Y3", "(p0)Y/Y"): "MISS of Y3 (half unit, plan refs_p1 item 9): printed 1.80Y, computed 1.8105Y (2.1 half "
                             "units); hypothesis, not a finding: rounding chain 2.7k / 1.5 = 1.80Y"}


@pytest.mark.parametrize("cid, row, quantity, symbol, computed",
                         [pytest.param(*j, marks=pytest.mark.xfail(strict=True, reason=MISSES[j[0], j[3]]))
                          if (j[0], j[3]) in MISSES else j for j in JUDGED],
                         ids=[f"{c}_{q.split(',')[-1].strip().replace(' ', '_')}_{s}" for c, _, q, s, _ in JUDGED])
def test_judged_at_half_a_unit(cid, row, quantity, symbol, computed, record_property):
    """Y1-Y3 Johnson (6.4)-(6.6), PDF p. 164; Y4a (6.8), p. 165 (D13); K1 (9.7), p. 299."""
    printed = PRINTED[row, quantity, symbol]
    record_property("computed", computed)
    record_property("printed", printed)
    assert abs(computed - float(printed)) <= _half_unit(printed) + 1e-12


RECORDED = [
    ("circle first yield, Tresca", "(p0)Y/k", FY["circle", "tresca"]["p0_Y_over_k"]),
    ("circle first yield, Tresca", "(p0)Y/Y", FY["circle", "tresca"]["p0_Y_over_Y"]),
    ("circle first yield, von Mises", "(p0)Y/k", FY["circle", "von_mises"]["p0_Y_over_k"]),
    ("circle first yield, von Mises", "(p0)Y/Y", FY["circle", "von_mises"]["p0_Y_over_Y"]),
]


@pytest.mark.parametrize("quantity, symbol, computed", RECORDED, ids=[f"{q[20:]}_{s}" for q, s, _ in RECORDED])
def test_Y4b_record_circle_yield_pressure(quantity, symbol, computed, record_property):
    """RECORD (D13, finding F4): Johnson (6.8), (6.9) print 1.60Y (and 3.2k, 2.8k); 1/0.62 = 1.613Y and the rounding
    chain is not proven. Certain: on the axis s_r = s_theta, so Tresca and von Mises reach Y together
    (abs(s_z - s_r) = Y in both), and k = Y/2 resp. Y/sqrt(3)."""
    record_property("computed", computed)
    record_property("printed", PRINTED["DC-004", quantity, symbol])
    tresca, mises = FY["circle", "tresca"], FY["circle", "von_mises"]
    assert mises["p0_Y_over_Y"] == pytest.approx(tresca["p0_Y_over_Y"], rel=1e-9)
    assert tresca["p0_Y_over_k"] == pytest.approx(2.0 * tresca["p0_Y_over_Y"], rel=1e-15)
    assert mises["p0_Y_over_k"] == pytest.approx(math.sqrt(3.0) * mises["p0_Y_over_Y"], rel=1e-15)


def test_Y5_load_at_first_yield_closed_forms():
    """Johnson (6.7), PDF p. 164, and (6.10), p. 165: hertz at P_Y gives back p0 = (p0)_Y (rel 1e-12)."""
    Y = 1.2e9                                                       # any tensile yield stress [Pa]
    p0_line = FY["line", "tresca"]["p0_Y_over_Y"] * Y
    w = load_at_first_yield(p0_line, LINE.Rx_rel_m, LINE.E_star_Pa, line=True)          # [N/m]
    assert hertz(*LINE_RADII, E, NU, w, line=True).p0_Pa == pytest.approx(p0_line, rel=1e-12)
    p0_ball = FY["circle", "tresca"]["p0_Y_over_Y"] * Y
    P = load_at_first_yield(p0_ball, BALL.R_e_m, BALL.E_star_Pa, line=False)           # [N]
    assert hertz(6.35e-3, math.inf, E, NU, P).p0_Pa == pytest.approx(p0_ball, rel=1e-12)


def test_K2_record_residual_stresses(record_property):
    """RECORD: Johnson (9.8), PDF p. 299, (s_x)r = -0.134 p0, (s_y)r = -0.213 p0 at z = 0.50a (printed only,
    nu-dependent). Computed beside it: (s_x)r = s_z - s_x of (9.6) at the point of max tau_zx; (s_y)r has no
    formula on the page (only 'chosen to keep s_y intermediate')."""
    record_property("sx_r_computed", SD["sx_r_over_p0"])
    record_property("sx_r_printed", PRINTED["DC-007", "line shakedown residual stress", "(sx)r/p0"])
    record_property("sy_r_printed", PRINTED["DC-007", "line shakedown residual stress", "(sy)r/p0"])
    assert math.isfinite(SD["sx_r_over_p0"])


def test_shakedown_point_is_the_S3_point():
    """The maximum (9.7) is at Johnson's (0.87a, 0.50a) with tau_zx = 0.25 p0 (S3), now from the optimiser."""
    assert abs(SD["x_over_a"] - 0.87) <= 0.005 and abs(SD["z_over_a"] - 0.50) <= 0.005
    assert SD["tau_zx_max_over_p0"] * SD["p0_S_over_k"] == pytest.approx(1.0, rel=1e-15)


def test_dimensionless_answer_does_not_depend_on_the_load():
    """Elastic stresses scale with p0: a tenfold load leaves (p0)_Y / k and the depth unchanged."""
    heavy = hertz(*LINE_RADII, E, NU, 1e6, line=True)
    a, b = FY["line", "von_mises"], first_yield(heavy, "von_mises", nu=NU)
    assert b["p0_Y_over_k"] == pytest.approx(a["p0_Y_over_k"], rel=1e-8)
    assert b["z_Y_over_a"] == pytest.approx(a["z_Y_over_a"], abs=1e-7)


def test_bad_inputs_raise():
    ellipse = hertz((10e-3, 20e-3), math.inf, E, NU, 100.0)
    with pytest.raises(ValueError):
        first_yield(LINE, "rankine", nu=NU)
    with pytest.raises(ValueError):
        first_yield(LINE, "tresca")                         # a line needs nu
    with pytest.raises(ValueError):
        first_yield(BALL, "tresca", nu=NU)                  # a circle takes nu from its body
    with pytest.raises(ValueError):
        first_yield(BALL, "tresca", body=3)
    with pytest.raises(ValueError):
        first_yield(ellipse, "tresca")
    with pytest.raises(ValueError):
        shakedown_limit(BALL)
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            load_at_first_yield(bad, 1e-2, 1e11, line=True)
        with pytest.raises(ValueError):
            load_at_first_yield(1e9, bad, 1e11, line=False)
