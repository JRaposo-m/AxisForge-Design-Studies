"""Fast tests of s001 (single solves and the case lists; the runs are study.run)."""
import numpy as np
import pytest

from studies.s000_axisforge.s001_radial_load_distribution.inputs import FAMILIES, cylindrical_roller, deep_groove
from studies.s000_axisforge.s001_radial_load_distribution.study import (eps_master, j_r_discrete, judge, records,
                                                                        s_hat_master, solve_bearing)

BALL, ROLLER = FAMILIES["deep_groove"], FAMILIES["cylindrical_roller"]


def _ball(s_mm, Fr):
    b = deep_groove.bearing(s_mm, envelope="6210", Dw=12.7, Z=9, label="6210-like")
    result = solve_bearing("ball", b, Fr)
    case, elements = records(BALL, b, result, Fr, {"level": "N0"})
    return b, case, elements


def test_base_case_matches_old_s001_and_r03():
    """s = 20 um, F_r = 5 kN: Q_max 2629.7 N (old s001 run 2026-10-28; r03 discrete 2629.72 N), eps 0.3927."""
    b, case, elements = _ball(0.020, 5000.0)
    assert case["balanced"]
    assert case["Q_max_N"] == pytest.approx(2629.72, rel=1e-4)
    assert case["epsilon"] == pytest.approx(0.39269, abs=1e-4)
    assert case["C5_delta_a_err_mm"] <= 1e-6
    assert case["level"] == "N0" and elements[0]["level"] == "N0"
    k = judge(BALL, b, case, elements)
    assert k["C0_spacing_err_rad"] <= 1e-9 and abs(k["C0_phi0_rad"]) <= 1e-9
    assert k["C1_dQ_over_Qmax"] <= 1e-4 and k["C3_rel"] <= 1e-4


def test_zero_clearance_is_half_ring():
    _, case, _ = _ball(0.0, 5000.0)
    assert case["epsilon"] == pytest.approx(0.5, abs=1e-12)
    assert case["s_hat"] == 0.0


def test_j_r_depends_on_eps_only():
    """Harris Eq. 7.17 through r03: J_r is a function of eps and the azimuths, not of the load; one ball -> 1/Z."""
    phi = 2 * np.pi * np.arange(9) / 9
    assert j_r_discrete(0.5, phi) == pytest.approx(0.2288, rel=2e-2)       # Table 7.1 point (A1 aside)
    assert j_r_discrete(0.05, phi) == pytest.approx(1.0 / 9, rel=1e-12)     # only the ball on the load line


def test_master_curve_inverse():
    for eps in (0.05, 0.2, 0.4, 0.49):
        assert eps_master(s_hat_master(eps)) == pytest.approx(eps, abs=1e-10)


def test_roller_solves():
    b = cylindrical_roller.bearing(0.020)
    result = solve_bearing("roller", b, 10_000.0)
    case, elements = records(ROLLER, b, result, 10_000.0)
    assert case["balanced"] and len(elements) == b.Z
    assert np.isnan(case["s_hat"])


def test_conrad_Z():
    assert deep_groove.conrad_Z(12.7, 70, 180) == 9


@pytest.mark.parametrize("family, level, count", [("deep_groove", "N0", 39), ("deep_groove", "N1", 2520),
                                                  ("cylindrical_roller", "N0", 39)])
def test_case_counts(family, level, count):
    assert len(FAMILIES[family].levels[level].cases()) == count
