"""Fast tests of v102: the systems, the half-unit rule, one elliptical solve through check."""
import math

import pytest

from studies.methods.l100_dry_contact import Grid, hertz, solve
from studies.references.v_numerical.v100_dry_contact.v102_hertz_ellipses import check, crossed_cylinders, literature, table5
from studies.references.v_numerical.v100_dry_contact.v102_hertz_ellipses.check import half_unit
from studies.references.v_numerical.v100_dry_contact.v101_hertz_point import reference
from studies.references.v_numerical.v100_dry_contact.v102_hertz_ellipses.construction import (ALPHAS, CM, N_PER_CM2,
                                                                                            published_rows)


def test_crossed_cylinders_give_the_asked_alpha():
    for alpha in (1.0, 5.0, 100.0):
        c = crossed_cylinders(alpha)
        assert math.isclose(c.geometry.kappa_max / c.geometry.kappa_min, alpha, rel_tol=1e-12)


def test_table5_systems_from_the_print():
    t5 = table5()
    assert set(t5) == {"wheel on rail", "ball on plane", "ball-outer-ring contact"}
    ring = t5["ball-outer-ring contact"]
    assert all(map(math.isclose, ring.geometry.body2.r, (-38.9, -6.6))) and math.isclose(ring.load, 222.4111)   # r in mm
    assert math.isclose(ring.geometry.kappa_min / ring.geometry.kappa_max, 1 / 22.0905, rel_tol=1e-4)    # printed alpha


def test_half_unit_of_the_printed_digit():
    assert math.isclose(half_unit("0.0250"), 0.00005 / 0.025)
    assert math.isclose(half_unit("3.56e-04"), 0.005e-4 / 3.56e-4)


def test_check_of_one_ellipse_passes(tmp_path):
    c = crossed_cylinders(10.0)
    hz = hertz(c.geometry, c.load, c.materials)
    grid = Grid.around(c.geometry, hz, h=hz.b_m / 16.0, span_x=2.0, span_y=2.0, angle="principal")
    r = solve(c, grid, tmp_path, hertz_result=hz, use_frequency_domain=False)
    rows = {row["id"] + row["quantity"]: row for row in check(r)}
    for key in ("C1delta", "C3p0", "C4b", "E1k = a/b", "E2orientation of a"):
        assert rows[key]["verdict"] == "PASS", rows[key]


def test_literature_cases_have_pages():
    cases = literature.cases()
    assert len(cases) == 10 and all(row["pdf_page"] for case in cases for row in case.published)


# --- version 2 (README section 6): Hamrock 1983 Table 13, T5 wheel on rail RECORD (R-839) ---

def test_table13_inputs_are_the_table5_inputs():
    """Table 13 prints the inputs of Table 5 (F1, F2): same bodies, modulus and load, so one solve serves both."""
    t5, t13 = table5(), table5(source="Hamrock1983")
    assert set(t13) == set(t5)
    for app, c in t5.items():
        d = t13[app]
        assert (d.geometry.body1.r, d.geometry.body2.r, d.materials[0], d.load) == (
            c.geometry.body1.r, c.geometry.body2.r, c.materials[0], c.load), app


def test_table5_unknown_source_raises():
    with pytest.raises(ValueError, match="source"):
        table5(source="HamrockBrewe1985")


def test_table5_cases_carry_their_table13_rows():
    """Each Table 5 case holds its 11 Table 5 rows then its 11 Table 13 rows (exact columns only)."""
    for case in literature.cases()[len(ALPHAS):]:
        t13 = [r for r in case.published if r["location"] == "Table 13"]
        assert len(t13) == 11 and all(r["source_key"] == "Hamrock1983" and r["pdf_page"] == 59 for r in t13)
        assert case.published[0]["location"] == "Table 5"
        assert not any(r["symbol"].endswith("bar") for r in t13)


def test_r02_reproduces_table13_wheel_on_rail():
    """Finding F1: r02 Hertz of the printed radii (R = 18.78 cm) gives the Table 13 print within half a unit
    of every printed digit (DC-039), where Table 5 is 16-41 % away."""
    rows = {r["symbol"]: r["value"] for r in published_rows("Hamrock1983")
            if r["condition"].startswith("application=wheel on rail;")}
    c = table5(source="Hamrock1983")["wheel on rail"]
    ref = reference(c, c.load)
    (_, s0), (_, s1) = sorted((float(rows[k]), rows[k]) for k in ("D_x", "D_y"))
    for value, printed, scale in ((2 * ref.b_m, s0, CM), (2 * ref.a_m, s1, CM), (ref.delta_m, rows["delta"], CM),
                                  (ref.p0_Pa, rows["sigma_max"], N_PER_CM2)):
        assert abs(value / (float(printed) * scale) - 1.0) <= half_unit(printed), (value, printed)
    k = float(rows["k"])                                     # HB's k = D_y/D_x < 1 here: compare a/b with 1/k
    assert abs(ref.a_m / ref.b_m * k - 1.0) <= half_unit(rows["k"])


def _solve_case(name, tmp_path):
    """One literature case solved as study.run does (b/h 16, principal grid, interference at r02's approach)."""
    case = next(c for c in literature.cases() if c.name == name)
    c = case.build()
    hz = hertz(c.geometry, c.load, c.materials)
    grid = Grid.around(c.geometry, hz, h=hz.b_m / 16.0, span_x=2.0, span_y=2.0, angle="principal")
    r = solve(c, grid, tmp_path, hertz_result=hz, use_frequency_domain=False,
              interference=reference(c, c.load).delta_m)
    return check(r, published=case.published)


def test_v2_wheel_on_rail_t5_record_t13_judged(tmp_path):
    """Version 2: the five T5 wheel-on-rail BEM rows RECORD (F1 / R-839); the five T13 rows judged, PASS."""
    rows = _solve_case("hamrock_brewe_t5_wheel_on_rail", tmp_path)
    t5 = [r for r in rows if r["id"] == "T5" and r["quantity"].endswith("BEM")]
    t13 = [r for r in rows if r["id"] == "T13" and r["quantity"].endswith("BEM")]
    assert len(t5) == len(t13) == 5
    assert all(r["verdict"] == "RECORD" and r["reason"].startswith("F1 / R-839") for r in t5)
    assert all(r["verdict"] == "PASS" and "reason" not in r for r in t13), t13
    assert all(r["source"] == "Hamrock1983 Table 13, PDF p. 59" for r in t13)


def test_v2_ball_on_plane_t5_judged_t13_second_source(tmp_path):
    """Version 2: the ball-on-plane T5 rows keep their criteria (PASS in version 1); T13 repeats the print: RECORD (F2)."""
    rows = _solve_case("hamrock_brewe_t5_ball_on_plane", tmp_path)
    t5 = [r for r in rows if r["id"] == "T5" and r["quantity"].endswith("BEM")]
    t13 = [r for r in rows if r["id"] == "T13" and r["quantity"].endswith("BEM")]
    assert all(r["verdict"] == "PASS" and "reason" not in r for r in t5), t5
    assert len(t13) == 5 and all(r["verdict"] == "RECORD" and r["reason"].startswith("F2") for r in t13)

