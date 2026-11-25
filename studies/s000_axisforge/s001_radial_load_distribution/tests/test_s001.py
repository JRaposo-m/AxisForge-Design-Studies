"""Fast tests of s001 (single solves; the sweeps are study.run)."""
import numpy as np
import pytest

from studies.s000_axisforge.s001_radial_load_distribution import SWEEPS, deep_groove
from studies.s000_axisforge.s001_radial_load_distribution.study import j_r_discrete, judge, records, solve_bearing


def _ball(s_mm, Fr):
    b = deep_groove(s_mm)
    result = solve_bearing("ball", b, Fr)
    case, elements = records("deep_groove", "ball", b, result, Fr)
    return b, case, elements


def test_base_case_matches_old_s001_and_r03():
    """s = 20 um, F_r = 5 kN: Q_max 2629.7 N (old s001 run 2026-10-28; r03 discrete 2629.72 N), eps 0.3927."""
    b, case, elements = _ball(0.020, 5000.0)
    assert case["balanced"]
    assert case["Q_max_N"] == pytest.approx(2629.72, rel=1e-4)
    assert case["epsilon"] == pytest.approx(0.39269, abs=1e-4)
    assert case["C5_delta_a_err_mm"] <= 1e-6
    k = judge(SWEEPS["deep_groove"], b, case, elements)
    assert k["C0_spacing_err_rad"] <= 1e-9 and abs(k["C0_phi0_rad"]) <= 1e-9
    assert k["C1_dQ_over_Qmax"] <= 1e-4 and k["C3_rel"] <= 1e-4


def test_zero_clearance_is_half_ring():
    _, case, _ = _ball(0.0, 5000.0)
    assert case["epsilon"] == pytest.approx(0.5, abs=1e-12)


def test_j_r_depends_on_eps_only():
    """Harris Eq. 7.17 through r03: J_r is a function of eps and the azimuths, not of the load; one ball -> 1/Z."""
    phi = 2 * np.pi * np.arange(9) / 9
    assert j_r_discrete(0.5, phi) == pytest.approx(0.2288, rel=2e-2)       # Table 7.1 point (A1 aside)
    assert j_r_discrete(0.05, phi) == pytest.approx(1.0 / 9, rel=1e-12)     # only the ball on the load line


def test_roller_solves():
    spec = SWEEPS["cylindrical_roller"]
    b = spec["bearing"](0.020)
    result = solve_bearing("roller", b, spec["Fr_N"][1])
    case, elements = records("cylindrical_roller", "roller", b, result, spec["Fr_N"][1])
    assert case["balanced"] and len(elements) == b.Z
