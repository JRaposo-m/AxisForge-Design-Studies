"""Tests of s001: single solves, the case lists, ratings, application rules, report, results architecture.

The full N1 run is not here (``python -m ...s001_radial_load_distribution.study``); N0 of both families is run
once into a temporary folder (about 4 s).
"""
import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pytest
from axisforge.outputs._format import read_records_csv

from studies.r00_analytical_references.r02_hertz_contact.hertz import hertz
from studies.s000_axisforge.s001_radial_load_distribution.study import FAMILIES, Level
from studies.s000_axisforge.s001_radial_load_distribution.study.cylindrical_roller import figures as roller_figures
from studies.s000_axisforge.s001_radial_load_distribution.study.deep_groove import figures as ball_figures
from studies.s000_axisforge.s001_radial_load_distribution.study.application import RULES, apply_rules
from studies.s000_axisforge.s001_radial_load_distribution.study.cylindrical_roller.inputs import bearing as roller
from studies.s000_axisforge.s001_radial_load_distribution.study.deep_groove.inputs import bearing as ball_bearing
from studies.s000_axisforge.s001_radial_load_distribution.study.deep_groove.inputs import conrad_Z
from studies.s000_axisforge.s001_radial_load_distribution.study.master import (eps_master, j_r_discrete, judge,
                                                                               s_hat_master)
from studies.s000_axisforge.s001_radial_load_distribution.study.ratings import (P_LIMIT_MPA, c0_study, c_study,
                                                                                q_limit_ball, rating, ratings)
from studies.s000_axisforge.s001_radial_load_distribution.study.results import (records, run_level, solve_bearing,
                                                                                write_summary)

BALL, ROLLER = FAMILIES["deep_groove"], FAMILIES["cylindrical_roller"]
README = Path(__file__).resolve().parents[1] / "README.md"


def _ball(s_mm, Fr):
    b = ball_bearing(s_mm, envelope="6210", Dw=12.7, Z=9, label="6210-like")
    result = solve_bearing("ball", b, Fr)
    case, elements = records(BALL, b, result, Fr, {"level": "N0"})
    return b, case, elements


# ------------------------------------------------------------------------------------------- physics (kept)
def test_base_case_matches_old_s001_and_r03():
    """s = 20 um, F_r = 5 kN: Q_max 2629.7 N (old s001 run 2026-10-28; r03 discrete 2629.72 N), eps 0.3927."""
    b, case, elements = _ball(0.020, 5000.0)
    assert case["balanced"]
    assert case["Q_max_N"] == pytest.approx(2629.719, abs=1e-3)
    assert case["epsilon"] == pytest.approx(0.392686, abs=1e-6)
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
    b = roller(0.020)
    result = solve_bearing("roller", b, 10_000.0)
    case, elements = records(ROLLER, b, result, 10_000.0)
    assert case["balanced"] and len(elements) == b.Z
    assert np.isnan(case["s_hat"])


def test_conrad_Z():
    assert conrad_Z(12.7, 70, 180) == 9


@pytest.mark.parametrize("family, level, count", [("deep_groove", "N0", 39), ("deep_groove", "N1", 5040),
                                                  ("cylindrical_roller", "N0", 39)])
def test_case_counts(family, level, count):
    assert len(FAMILIES[family].levels[level].cases()) == count


# ------------------------------------------------------------------------------------------- ratings
def test_ball_limit_load_is_4200_mpa_by_r02():
    """Q_lim of the 6210-like gives p_max = 4200 MPa at the inner contact by r02 (exact Hertz), inner governs."""
    b = ball_bearing(0.0, envelope="6210", Dw=12.7, Z=9)
    Qi, Qe = q_limit_ball(b)
    assert Qi < Qe
    r_ball, r_roll = 0.5 * b.Dw * 1e-3, 0.5 * (b.Dpw - b.Dw) * 1e-3
    h = hertz((r_ball, r_ball), (r_roll, -b.ri * 1e-3), 210e9, 0.3, Qi)
    assert h.p0_Pa / 1e6 == pytest.approx(P_LIMIT_MPA["ball"], rel=1e-6)
    assert c0_study("ball", b) == pytest.approx(0.2 * 9 * Qi)


def test_declared_source_is_the_one_used():
    b = ball_bearing(0.040, envelope="6210", Dw=12.7, Z=9)
    lv = Level("X", "", list, C_source="axisforge", C0_source="input")
    out = ratings(lv, "ball", b, {"C0_N": 12345.0}, "x")
    assert out["C_N"] == b.C and out["C_source"] == "axisforge"
    assert out["C0_N"] == 12345.0 and out["C0_source"] == "input"
    assert out["C_study_N"] == pytest.approx(c_study("ball", b))        # cross-check recorded, not used
    assert out["C0_study_N"] == pytest.approx(c0_study("ball", b))


def test_missing_declared_source_raises():
    b = ball_bearing(0.0, envelope="6210", Dw=12.7, Z=9)
    with pytest.raises(ValueError, match="case 7.*C_N"):
        rating("C", "input", "ball", b, {}, "case 7")


def test_c0_from_axisforge_raises():
    b = ball_bearing(0.0, envelope="6210", Dw=12.7, Z=9)
    with pytest.raises(NotImplementedError, match="R5-40"):
        rating("C0", "axisforge", "ball", b, {}, "x")


def test_c_study_is_b_m_times_axisforge_at_zero_clearance():
    b = ball_bearing(0.0, envelope="6210", Dw=12.7, Z=9)
    assert c_study("ball", b) / b.C == pytest.approx(1.3, rel=1e-12)
    assert c_study("roller", roller(0.0)) / roller(0.0).C == pytest.approx(1.1, rel=1e-12)


# ------------------------------------------------------------------------------------------- rules
NOMINAL = {"stribeck": 4.4, "Fr_N": 5000.0, "C_N": 30000.0, "C0_N": 20000.0, "n_loaded": 5, "Q_max_N": 2400.0,
           "Z": 9, "s_um": 10.0, "k": 0.25}


def test_nominal_case_fires_no_rule():
    case = dict(NOMINAL)
    assert apply_rules(case, "ball") == [] and case["correct"] and case["rules_failed"] == ""


@pytest.mark.parametrize("rule, change", [("A1", {"stribeck": 5.2}), ("A2", {"Fr_N": 250.0}),
                                          ("A3", {"n_loaded": 2}), ("A4", {"Q_max_N": 12000.0})])
def test_each_rule_fires_on_a_synthetic_case(rule, change):
    case = {**NOMINAL, **change}
    found = apply_rules(case, "ball")
    assert [f["rule"] for f in found] == [rule]
    assert case["first_rule"] == rule and not case["correct"]


def test_a2_limit_by_kind():
    case = {**NOMINAL, "Fr_N": 450.0}                       # 0.015 C: above the ball limit, below the roller one
    assert apply_rules(dict(case), "ball") == []
    assert [f["rule"] for f in apply_rules(dict(case), "roller")] == ["A2"]
    assert {r.id for r in RULES} == {"A1", "A2", "A3", "A4"}


# ------------------------------------------------------------------------------------------- results
@pytest.fixture(scope="module")
def n0_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("s001")
    stale = root / "deep_groove" / "N0" / "stale.csv"
    stale.parent.mkdir(parents=True)
    stale.write_text("old")
    outs = {f: run_level(FAMILIES[f], "N0", root) for f in FAMILIES}
    return root, outs, stale


def test_n0_reproduces_previous_numbers(n0_runs):
    """The criteria of N0 deep groove as in the run of f63d1f1 (before the restructure)."""
    _, outs, _ = n0_runs
    crit = {r["id"]: r for r in outs["deep_groove"]["criteria"]}
    assert all(crit[i]["verdict"] == "PASS" for i in ("S0", "C0", "C1", "C2", "C3", "C4", "C5"))
    judged = [k for k in outs["deep_groove"]["judge"] if k["judged"]]
    assert max(k["C1_dQ_over_Qmax"] for k in judged) == pytest.approx(2.85e-8, rel=0.05)
    assert max(k["C3_rel"] for k in judged) == pytest.approx(2.97e-8, rel=0.05)
    assert max(c["C5_delta_a_err_mm"] for c in outs["deep_groove"]["cases"]) == pytest.approx(6.8e-9, rel=0.05)


def test_level_folder_written_and_cleared(n0_runs):
    root, outs, stale = n0_runs
    d = root / "deep_groove" / "N0"
    assert not stale.exists()
    for name in ("_run.json", "s001_cases.csv", "s001_elements.csv", "s001_judge.csv", "s001_criteria.csv",
                 "findings.csv", "s001_application_report.txt"):
        assert (d / name).exists(), name
    run = json.loads((d / "_run.json").read_text())
    assert run["C_source"] == "study" and run["n_cases"] == 39 and run["repo_commit"]
    found = read_records_csv(d / "findings.csv")
    assert len(found) == sum(run["n_rule"].values())
    text = (d / "s001_application_report.txt").read_text(encoding="ascii")
    assert "BEARING  6210" in text and "A1" in text
    cases = read_records_csv(d / "s001_cases.csv")
    assert {"C_N", "C_source", "C0_N", "C0_source", "rules_failed", "first_rule", "k"} <= set(cases[0])
    summary = write_summary(root).read_text()
    assert "| deep_groove | N0 | 39 |" in summary and (root / "_criteria_all.csv").exists()


def test_readme_figure_index(n0_runs):
    """README section 7 lists exactly the figure ids each family declares; the N0 files start with them."""
    root, _, _ = n0_runs
    text = README.read_text(encoding="utf-8")
    sec7 = text[text.index("## 7."):text.index("## 8.")]
    listed = set(re.findall(r"^- (F\d+[a-z]?) ", sec7, flags=re.M))
    mods = {"deep_groove": ball_figures, "cylindrical_roller": roller_figures}
    assert listed == {i for m in mods.values() for ids in m.FIGURES.values() for i in ids}
    for fam, m in mods.items():
        made = {p.name.split("_")[0] for p in (root / fam / "N0" / "figures").glob("*.png")}
        assert made == set(m.FIGURES["N0"])


def test_level_rejects_unknown_source():
    with pytest.raises(ValueError):
        dataclasses.replace(BALL.levels["N0"], C_source="catalogue")
