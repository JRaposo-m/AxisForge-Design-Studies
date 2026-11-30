"""Fast tests of v003: the systems, the comparator on single bearings, the literature, the sign check."""
import math

import numpy as np
import pytest

from studies.references.v_numerical.v000_axisforge.v003_iso16281_load_zone import (angular_contact_7210, check, cylindrical_nu210,
                                                            deep_groove_6210, elements, hertz_series_cp, literature,
                                                            r03_inputs, sign_check_shaft)
from studies.references.v_numerical.v000_axisforge.v003_iso16281_load_zone.study import (hamrock_crb_series,
                                                                                       literature_series, sign_check,
                                                                                       solve_bearing, thrust_sweep)
from studies.references.v_numerical.v000_axisforge.v003_iso16281_load_zone.check import (HALF_UNIT_HAMROCK_CRB,
                                                                                       check_hamrock_crb,
                                                                                       check_ratings,
                                                                                       check_thrust)
from studies.references.v_numerical.v000_axisforge.v003_iso16281_load_zone.construction import hamrock_crb


def test_the_systems_are_returned_unsolved():
    b = deep_groove_6210(0.02)
    assert (b.Z, b.Dw, b.Dpw, b.s) == (9, 12.7, 70.0, 0.02)
    # diametral clearance: alpha_0 = arccos(1 - s/(2A)), A = (0.52 + 0.52 - 1) Dw (ISO/TS 16281 4.2.2)
    assert b.alpha_0 == pytest.approx(math.acos(1.0 - 0.02 / (2.0 * 0.04 * 12.7)), rel=1e-12)
    system = sign_check_shaft(270.0)
    assert [x.label for x in system.bearings] == ["6210_A", "6210_B"] and len(system.radial_loads) == 1


def test_r03_inputs_convert_once():
    b = deep_groove_6210(0.03)
    inp = r03_inputs(b)
    assert inp["K_n"] == pytest.approx(b.cp * 1e3**1.5) and inp["clearance_m"] == pytest.approx(3e-5)
    assert inp["alpha_rad"] == 0.0 and inp["n"] == 1.5
    assert r03_inputs(angular_contact_7210())["clearance_m"] == 0.0           # its s is derived, not a clearance
    assert r03_inputs(cylindrical_nu210())["n"] == pytest.approx(10.0 / 9.0)


@pytest.mark.parametrize("s_mm, Fr", [(0.0, 5000.0), (0.02, 1000.0), (0.06, 10000.0)])
def test_check_passes_on_the_deep_groove_bearing(s_mm, Fr):
    b = deep_groove_6210(s_mm)
    rows = check(b, solve_bearing(b, Fr))
    assert [r["id"] for r in rows] == ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]
    assert all(r["verdict"] == "PASS" for r in rows), rows


def test_zero_clearance_loads_half_the_ring():
    """s = 0: the discrete Stribeck number of 9 balls, 9 / sum(cos^2.5 psi_j), about 4.38 (eps = 0.5 holds by
    construction at s = 0, C5 restates C4: not asserted)."""
    b = deep_groove_6210(0.0)
    r = solve_bearing(b, 5000.0)
    psi = 2.0 * math.pi * np.arange(9) / 9
    stribeck_9 = 9.0 / np.sum(np.clip(np.cos(psi), 0.0, None) ** 2.5)
    assert max(r.rows[0].Q_j) * 9 / 5000.0 == pytest.approx(stribeck_9, rel=1e-5)


def test_elements_carry_both_judges():
    b = deep_groove_6210(0.02)
    rows = elements(b, solve_bearing(b, 5000.0))
    assert len(rows) == 9 and rows[0]["phi_j_rad"] == 0.0
    for r in rows:
        assert r["Q_r03_solve_N"] == pytest.approx(r["Q_axisforge_N"], rel=1e-5, abs=1e-6)


def test_record_families_are_records():
    for b, Fa in ((angular_contact_7210(), 4000.0), (cylindrical_nu210(), 0.0)):
        rows = check(b, solve_bearing(b, 3000.0, Fa))
        assert {r["verdict"] for r in rows if r["id"] != "C7"} == {"RECORD"}


def test_cp_against_the_hertz_series():
    b = deep_groove_6210(0.0)
    assert hertz_series_cp(b) == pytest.approx(b.cp, rel=5e-3)


def test_literature():
    """Hamrock within 1 % / 2 % (L1, L2); Hernot reproduced by r03 to the printed digits (L4-L7)."""
    assert [c.name for c in literature.cases()] == ["hamrock1983_sec14_2_dgbb", "hernot2000_218_acbb"]
    rows, _ = literature_series()
    assert {r["id"]: r["verdict"] for r in rows} == {"L1": "PASS", "L2": "PASS", "L3": "RECORD", "L4": "PASS",
                                                     "L5": "PASS", "L6": "PASS", "L7": "PASS"}


def test_sign_check_records_r003():
    """RECORD (R-003): the result is recorded, not judged. Today the offset is 180 deg and |r| = 2 F_r (evidence on
    R-003 / R-396); if AxisForge changes its convention this test fails and the README must be updated."""
    rows = sign_check()
    assert len(rows) == 4 and all(r["verdict"] == "RECORD" and r["solver_ok"] for r in rows)
    for r in rows:
        assert abs(abs(r["offset_deg"]) - 180.0) < 1e-6 and r["residual_over_Fr"] == pytest.approx(2.0, rel=1e-9)


# ---- L8, L11 (plan item 7; criteria in README section 6, fixed before the first run) ---------------------------------


def test_hamrock_crb_is_returned_unsolved():
    """Hamrock 1983 sec. 14.1 in AxisForge units: d_e = (64 + 96)/2 = 80 mm (his Eq. (1), printed 0.08 m), zero
    clearance (96 - 64 - 2 x 16), nu 0.3 (printed 0.03, AF-F11), E 207500 MPa."""
    b = hamrock_crb()
    assert (b.Z, b.Dwe, b.Lwe, b.Dpw, b.s) == (9, 16.0, 16.0, 80.0, 0.0)
    assert (b.nu1, b.nu2, b.e1) == (0.3, 0.3, pytest.approx(207500.0, rel=1e-12))
    assert hamrock_crb(0.03).nu1 == 0.03


def test_L8_pure_thrust_7210_records(record_property):
    """L8 RECORD: the 7210 under F_a 4000 N alone; AxisForge alpha and delta_a against r002 (Harris Eqs 7.30, 7.36).
    Certain: every ball at one angle (centric thrust), the angle grows above alpha_0, the rings move apart."""
    b = angular_contact_7210()
    r = solve_bearing(b, 0.0, 4000.0)
    rows = check_thrust(b, r)
    assert [x["id"] for x in rows] == ["L8", "L8"] and {x["verdict"] for x in rows} == {"RECORD"}
    alpha, da = rows
    for x in rows:
        record_property(f"{x['quantity']} [{x['unit']}] AxisForge", x["measured"])
        record_property(f"{x['quantity']} [{x['unit']}] r002", x["reference"])
    assert np.ptp(r.rows[0].alpha_j) < 1e-9
    assert alpha["measured"] > 40.0 and alpha["reference"] > 40.0
    assert da["measured"] > 0.0 and da["reference"] > 0.0


def test_L8_thrust_sweep_records():
    rows = thrust_sweep()
    assert len(rows) == 10 and all(x["verdict"] == "RECORD" and x["solver_ok"] for x in rows)


def test_L11_hamrock_crb(record_property):
    """L11a R_x,i 0.0064 m, R_x,o 0.0096 m and L11b E' 2.28e11 Pa from the bridge contacts, half a unit; L11c Q_max
    against 4800 N RECORD (Stribeck's 4 is approximate; AxisForge has the profile in laminae)."""
    rows = hamrock_crb_series()
    assert [(x["id"], x["verdict"]) for x in rows] == [("L11a", "PASS"), ("L11a", "PASS"), ("L11b", "PASS"),
                                                       ("L11c", "RECORD")]
    q = rows[-1]
    record_property("Q_max AxisForge [N]", q["measured"])
    record_property("F_max printed [N]", q["reference"])
    assert q["solver_ok"] and q["measured"] > 0.0


@pytest.mark.xfail(strict=True, reason="AF-F11: Hamrock prints nu 0.03; his E' 2.28e11 Pa needs 0.3 (misprint)")
def test_L11b_with_the_printed_nu():
    """L11b with the printed nu 0.03: the bridge E' is about 2.077e11 Pa, outside half a unit of 2.28e11."""
    b = hamrock_crb(0.03)
    e = next(x for x in check_hamrock_crb(b, solve_bearing(b, 10800.0)) if x["id"] == "L11b")
    assert abs(e["measured"] - e["reference"]) <= HALF_UNIT_HAMROCK_CRB["E_prime"]


# ---- V1-V2 (plan item 6, decision D7; criteria in README section 6, fixed before the first run) -----------------------


@pytest.mark.parametrize("bearing", [deep_groove_6210(0.0), deep_groove_6210(0.02), angular_contact_7210()],
                         ids=["6210-s0", "6210-s0.02", "7210"])
def test_V1_V2_ball_ratings_against_r005(bearing, record_property):
    """V1 b_m exact and C_r (with b_m) rel 1e-12; V2 Q_ci, Q_ce (decision A: from C_r without b_m) rel 1e-12."""
    rows = check_ratings(bearing)
    assert [r["id"] for r in rows] == ["V1", "V1", "V2", "V2"]
    for r in rows:
        record_property(f"{r['id']} {r['quantity']} rel_err", r["rel_err"])
    assert all(r["verdict"] == "PASS" for r in rows), rows


def test_V1_roller_b_m_applied_once():
    """NU210: b_m 1.1 (radial cylindrical roller) and Bearing.C = b_m x the rating without b_m; no V2 (no r005 formula)."""
    rows = check_ratings(cylindrical_nu210())
    assert [(r["id"], r["verdict"]) for r in rows] == [("V1", "PASS"), ("V1", "PASS")], rows
