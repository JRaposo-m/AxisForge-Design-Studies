"""Tests of s001: single solves, the case lists, ratings, application rules, report, results architecture.

The full N1 run is not here (``python -m ...s001_radial_load_distribution.study``); N0 of both families and a
reduced N1 (one envelope, one D_w) are run into temporary folders (a few seconds).
"""
import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pytest
from axisforge.core.machine_elements.bearings.families.capacity import PointContactCapacityRadial
from axisforge.outputs._format import read_records_csv

from studies.r00_analytical_references.r02_hertz_contact.hertz import hertz
from studies.s000_axisforge.s001_radial_load_distribution.study import FAMILIES, Level
from studies.s000_axisforge.s001_radial_load_distribution.study.application import (A3_N_ZONE_LIMIT, RULES,
                                                                                    apply_rules, st_band)
from studies.s000_axisforge.s001_radial_load_distribution.study.cylindrical_roller import figures as roller_figures
from studies.s000_axisforge.s001_radial_load_distribution.study.cylindrical_roller.inputs import bearing as roller
from studies.s000_axisforge.s001_radial_load_distribution.study.deep_groove import figures as ball_figures
from studies.s000_axisforge.s001_radial_load_distribution.study.deep_groove import n2
from studies.s000_axisforge.s001_radial_load_distribution.study.deep_groove.inputs import bearing as ball_bearing
from studies.s000_axisforge.s001_radial_load_distribution.study.deep_groove.inputs import conrad_Z
from studies.s000_axisforge.s001_radial_load_distribution.study.deep_groove.levels import cases_n1
from studies.s000_axisforge.s001_radial_load_distribution.study.master import (TOL_C1, TOL_C3, TOL_C5, TOL_C6,
                                                                               TOL_C7A, eps_master, j_r_discrete,
                                                                               judge, law_check, n_eff,
                                                                               roller_groups, roller_lamina_sum,
                                                                               roller_law, s_hat_master)
from studies.s000_axisforge.s001_radial_load_distribution.study.ratings import (P_LIMIT_MPA, RATING_STEEL, c0_study,
                                                                                c_study, q_limit_ball, rating,
                                                                                ratings)
from studies.s000_axisforge.s001_radial_load_distribution.study.results import (export, records, run_level,
                                                                                solve_bearing, write_summary)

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
    assert case["Q_line_N"] == pytest.approx(case["Q_max_N"], rel=1e-6)      # phase 0: a ball on the load line
    assert case["epsilon"] == pytest.approx(0.392686, abs=1e-6)
    assert case["N_zone"] == pytest.approx(9 * np.arccos(1 - 2 * case["epsilon"]) / np.pi, rel=1e-12)
    assert case["C5_delta_a_err_mm"] <= TOL_C5
    assert case["level"] == "N0" and elements[0]["level"] == "N0"
    k = judge(BALL, b, {**case, "family": "deep_groove"}, elements)
    assert k["C0_spacing_err_rad"] <= 1e-9 and abs(k["C0_phi0_rad"]) <= 1e-9
    assert k["C1_dQ_over_Qmax"] <= TOL_C1 and k["C3_rel"] <= TOL_C3 and abs(k["C6_cp_rel"]) <= TOL_C6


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
    assert eps_master(1e-6) == pytest.approx(0.5, abs=1e-5)                 # bracket ends
    assert 0.0 < eps_master(1e4) < 0.002


def test_roller_solves():
    b = roller(0.020)
    result = solve_bearing("roller", b, 10_000.0)
    case, elements = records(ROLLER, b, result, 10_000.0)
    assert case["balanced"] and len(elements) == b.Z
    assert np.isnan(case["s_hat"]) and np.isnan(case["Q_line_N"])


def test_conrad_Z():
    assert conrad_Z(12.7, 70, 180) == 9


@pytest.mark.parametrize("family, level, count", [("deep_groove", "N0", 39), ("deep_groove", "N1", 3402),
                                                  ("deep_groove", "N2", 280), ("cylindrical_roller", "N0", 39),
                                                  ("cylindrical_roller", "N1", 3024),
                                                  ("cylindrical_roller", "N2", 280)])
def test_case_counts(family, level, count):
    lv = FAMILIES[family].levels[level]
    assert len(lv.cases(lv)) == count


def test_n1_cases_are_distinct_and_keep_their_origins():
    """Review F4.1: one case per (envelope, D_w, Z, s, k); the repeated origins are joined in the tags."""
    lv = BALL.levels["N1"]
    cases = lv.cases(lv)
    keys = [(c["tags"]["envelope"], c["tags"]["Dw_mm"], c["tags"]["Z"], c["tags"]["s_um"], c["tags"]["k"])
            for c in cases]
    assert len(set(keys)) == len(keys)
    assert any(";" in c["tags"]["phi_max_deg"] for c in cases) and any(";" in c["tags"]["clearance"] for c in cases)
    c = cases[0]
    assert c["Fr_N"] == pytest.approx(c["tags"]["k"] * c["C0_declared_N"], rel=1e-15)
    assert c["C0_declared_N"] == pytest.approx(c0_study("ball", c["bearing"]), rel=1e-12)   # one C0, declared source


# ------------------------------------------------------------------------------------------- ratings
def test_ball_limit_load_is_4200_mpa_by_r02():
    """Q_lim of the 6210-like gives p_max = 4200 MPa at the inner contact by r02 (exact Hertz, rating steel)."""
    b = ball_bearing(0.0, envelope="6210", Dw=12.7, Z=9)
    Qi, Qe = q_limit_ball(b)
    assert Qi < Qe
    r_ball, r_roll = 0.5 * b.Dw * 1e-3, 0.5 * (b.Dpw - b.Dw) * 1e-3
    h = hertz((r_ball, r_ball), (r_roll, -b.ri * 1e-3), 1e6 * RATING_STEEL["E_MPA"], RATING_STEEL["nu"], Qi)
    assert h.p0_Pa / 1e6 == pytest.approx(P_LIMIT_MPA["ball"], rel=1e-6)
    assert c0_study("ball", b) == pytest.approx(0.2 * 9 * Qi)


def test_c_study_of_the_real_6210():
    """Review F2.6: 6210, Z 10, D_w 12.7 mm: C = 35.1 kN (ISO 281 with b_m; reviewer's recomputation) within 0.5 %."""
    b = ball_bearing(0.0, envelope="6210", Dw=12.7, Z=10)
    assert c_study("ball", b) == pytest.approx(35_100.0, rel=5e-3)
    assert c0_study("ball", b) == pytest.approx(23_200.0, rel=5e-3)     # SKF catalogue 23.2 kN (CATALOGUE_C_C0_KN)


def test_c_study_above_25_4_mm_uses_the_d_1_4_branch():
    b = ball_bearing(0.0, envelope="6220", Dw=26.0, Z=10)
    calc = PointContactCapacityRadial(Z=10, Dw=26.0, alpha_0=0.0, ri=b.ri, re=b.re, gamma=b.Dw / b.Dpw,
                                      reduction_factor=b.reduction_factor, i=1)
    assert c_study("ball", b) == pytest.approx(1.3 * 3.647 * calc._fc * 10 ** (2 / 3) * 26.0 ** 1.4, rel=1e-12)


def test_c0_study_roller_is_eq_9_9():
    g = roller(0.0)
    assert c0_study("roller", g) == pytest.approx(44.0 * (1 - 11.0 / 70.0) * 12.0 * 14 * 11.0, rel=1e-12)


def test_declared_source_is_the_one_used():
    b = ball_bearing(0.040, envelope="6210", Dw=12.7, Z=9)
    lv = Level("X", "", list, C_source="axisforge", C0_source="input")
    out = ratings(lv, "ball", b, {"C0_N": 12345.0}, "x")
    assert out["C_N"] == b.C and out["C_source"].startswith("axisforge")
    assert out["C0_N"] == 12345.0 and out["C0_source"].startswith("input")
    assert out["C_study_N"] == pytest.approx(c_study("ball", b))        # cross-check recorded, not used
    assert out["C0_study_N"] == pytest.approx(c0_study("ball", b))
    assert out["C_iso281_N"] == pytest.approx(c_study("ball", b))       # rule A2 reads it whatever the source
    lv = Level("Y", "", list)
    out = ratings(lv, "ball", b, {"C0_declared_N": 999.0}, "y")
    assert out["C0_N"] == 999.0 and out["C0_source"] == "study (Harris 9.5, Hertz 4200 MPa, 207 GPa)"
    assert out["C_source"] == "study (ISO 281, Harris 11.172)"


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
NOMINAL = {"stribeck": 4.4, "Fr_N": 5000.0, "C_iso281_N": 30000.0, "C0_N": 20000.0, "N_zone": A3_N_ZONE_LIMIT + 0.5,
           "Q_max_N": 2400.0, "Q_lim_N": 11000.0, "Z": 9, "s_um": 10.0, "k": 0.25}


def test_nominal_case_fires_no_rule():
    case = dict(NOMINAL)
    assert apply_rules(case, "ball") == [] and case["correct"] and case["rules_failed"] == ""
    assert case["St_over_5"] == pytest.approx(0.88) and case["St_band"] == "<= 1"


@pytest.mark.parametrize("rule, change", [("A1", {"stribeck": 5.2}), ("A2", {"Fr_N": 250.0}),
                                          ("A3", {"N_zone": A3_N_ZONE_LIMIT - 0.01}),
                                          ("A4", {"Q_max_N": 12000.0})])
def test_each_rule_fires_on_a_synthetic_case(rule, change):
    case = {**NOMINAL, **change}
    found = apply_rules(case, "ball")
    assert [f["rule"] for f in found] == [rule]
    assert case["rules_failed"] == rule and not case["correct"]


def test_all_fired_rules_are_recorded():
    case = {**NOMINAL, "stribeck": 6.0, "N_zone": 2.9, "Fr_N": 250.0}
    apply_rules(case, "ball")
    assert case["rules_failed"] == "A1;A2;A3" and case["St_band"] == "1.1-1.25"


def test_a3_is_on_n_zone_not_on_the_loaded_count():
    """N_zone at the limit does not fire (strict <); the number of loaded balls is not read."""
    case = {**NOMINAL, "N_zone": A3_N_ZONE_LIMIT, "n_loaded": 1}
    assert apply_rules(case, "ball") == []


def test_a3_is_for_balls_only():
    case = {**NOMINAL, "N_zone": 2.0}
    assert [f["rule"] for f in apply_rules(dict(case), "ball")] == ["A3"]
    assert apply_rules({**case, "Fr_N": 900.0}, "roller") == []          # 0.03 C: above the roller A2 limit


def test_a2_limit_by_kind():
    case = {**NOMINAL, "Fr_N": 450.0}                       # 0.015 C: above the ball limit, below the roller one
    assert apply_rules(dict(case), "ball") == []
    assert [f["rule"] for f in apply_rules(dict(case), "roller")] == ["A2"]
    assert {r.id for r in RULES} == {"A1", "A2", "A3", "A4"}


def test_st_bands():
    assert [st_band(v) for v in (0.9, 1.0, 1.05, 1.2, 1.3)] == ["<= 1", "<= 1", "1-1.1", "1.1-1.25", "> 1.25"]


# ------------------------------------------------------------------------------------------- results
@pytest.fixture(scope="module")
def n0_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("s001")
    stale = root / "deep_groove" / "N0" / "stale.csv"
    stale.parent.mkdir(parents=True)
    stale.write_text("old")
    outs = {f: run_level(FAMILIES[f], "N0", root) for f in FAMILIES}
    return root, outs, stale


def test_n0_criteria_within_tolerances(n0_runs):
    """The criteria of N0 deep groove pass, and the residuals are within the tolerances (not pinned strings)."""
    _, outs, _ = n0_runs
    crit = {r["id"]: r for r in outs["deep_groove"]["criteria"]}
    assert all(crit[i]["verdict"] == "PASS" for i in ("S0", "C0", "C1", "C2", "C3", "C4", "C5", "C6"))
    judged = [k for k in outs["deep_groove"]["judge"] if k["judged"]]
    assert max(k["C1_dQ_over_Qmax"] for k in judged) <= TOL_C1
    assert max(k["C3_rel"] for k in judged) <= TOL_C3
    assert max(abs(k["C6_cp_rel"]) for k in judged) <= TOL_C6
    assert max(c["C5_delta_a_err_mm"] for c in outs["deep_groove"]["cases"]) <= TOL_C5


def test_level_folder_written_and_cleared(n0_runs):
    root, outs, stale = n0_runs
    d = root / "deep_groove" / "N0"
    assert not stale.exists()
    for name in ("_run.json", "s001_cases.csv", "s001_elements.csv", "s001_judge.csv", "s001_criteria.csv",
                 "findings.csv", "s001_application_report.txt"):
        assert (d / name).exists(), name
    run = json.loads((d / "_run.json").read_text())
    assert run["C_source"] == "study" and run["n_cases"] == 39 and run["repo_commit"]
    assert {"python", "numpy", "scipy"} <= set(run["versions"]) and "C6" in run["criteria_tolerances"]
    assert {"B_M", "P_LIMIT_MPA", "RATING_STEEL"} <= set(run["constants"]["ratings"])
    assert "N0_FR_N" in run["constants"]["inputs"] and run["date"][-6] in "+-"      # time zone recorded
    roller_run = json.loads((root / "cylindrical_roller" / "N0" / "_run.json").read_text())
    assert roller_run["constants"]["inputs"]["NU210"]["Z"] == 14
    found = read_records_csv(d / "findings.csv")
    assert len(found) == sum(run["n_rule"].values())
    text = (d / "s001_application_report.txt").read_text(encoding="ascii")
    assert "BEARING  6210" in text and "A1" in text and "St / 5" in text
    cases = read_records_csv(d / "s001_cases.csv")
    assert {"C_N", "C_source", "C0_N", "C0_source", "rules_failed", "k", "Q_line_N", "N_zone",
            "St_over_5"} <= set(cases[0])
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


def test_reduced_n1_end_to_end_and_export(tmp_path, monkeypatch):
    """One envelope, one D_w: solves, judges, draws the N1 figures, writes the report; export refuses a dirty
    run, writes a clean one and refuses a non-empty target."""
    lv = dataclasses.replace(BALL.levels["N1"], cases=lambda level: cases_n1(level, envelopes=("6210",),
                                                                             dw_over_section=(0.60,)))
    fam = dataclasses.replace(BALL, levels={**BALL.levels, "N1": lv})
    out = run_level(fam, "N1", tmp_path / "results")
    crit = {r["id"]: r["verdict"] for r in out["criteria"]}
    assert all(crit[i] == "PASS" for i in ("S0", "C0", "C1", "C2", "C3", "C5", "C6"))
    made = {p.name.split("_")[0] for p in (out["dir"] / "figures").glob("*.png")}
    assert made == set(ball_figures.FIGURES["N1"])
    inside = n2.axisforge_in_band(out["dir"])                  # criterion B1 of N2 on these points
    assert inside and max(a["outside"] for a in inside) <= n2.TOL_BAND
    assert max(a["phase0_err"] for a in inside) <= n2.TOL_BAND
    monkeypatch.delenv("TESE_VAULT", raising=False)
    with pytest.raises(RuntimeError, match="TESE_VAULT"):
        export("deep_groove", "N1", tmp_path / "results")
    vault = tmp_path / "vault"
    run_path = out["dir"] / "_run.json"
    run = json.loads(run_path.read_text())
    run_path.write_text(json.dumps({**run, "repo_dirty": False, "axisforge_dirty": True}))
    with pytest.raises(RuntimeError, match="committed"):
        export("deep_groove", "N1", tmp_path / "results", vault)
    run_path.write_text(json.dumps({**run, "repo_dirty": False, "axisforge_dirty": False}))
    dst = export("deep_groove", "N1", tmp_path / "results", vault)
    assert (dst / "s001_cases.csv").exists() and dst.is_relative_to(vault / "07_Data" / "studies" / "s001")
    with pytest.raises(RuntimeError, match="not empty"):
        export("deep_groove", "N1", tmp_path / "results", vault)


# ------------------------------------------------------------------------------------------- roller law (phase C)
def test_roller_law_is_the_lamina_sum_and_n_eff_of_a_power_is_n():
    b = roller(0.040)
    law = roller_law(b)
    d_mm = 0.02
    expected = b.cs * np.sum(np.clip(d_mm - 2.0 * np.asarray(b.P_xk), 0.0, None) ** (10.0 / 9.0))   # Eqs (36), (41)
    assert law(np.array([1e-3 * d_mm]))[0] == pytest.approx(expected, rel=1e-12)
    assert n_eff(lambda d: 3.0 * np.asarray(d) ** 1.37, 1e-5) == pytest.approx(1.37, rel=1e-8)


def test_roller_n0_judged_with_its_own_law(n0_runs):
    _, outs, _ = n0_runs
    crit = {r["id"]: r for r in outs["cylindrical_roller"]["criteria"]}
    assert crit["C1"]["verdict"] == "PASS" and crit["C3"]["verdict"] == "PASS"
    judged = [k for k in outs["cylindrical_roller"]["judge"] if k["judged"]]
    assert max(k["C1_dQ_over_Qmax"] for k in judged) <= TOL_C1
    ne = {k["Fr_N"]: k["n_eff"] for k in judged if k["s_um"] == 0.0}
    assert ne[2_000.0] > ne[10_000.0] > ne[40_000.0] > 10.0 / 9.0      # point-like at light load, toward line


def test_roller_lamina_sum_c7a_c7_and_groups():
    """C7a: AxisForge's roller law = the lamina sum written from ISO alone; C7 within the midpoint bound; F_hat of
    k = F_r / C0 (C0 Harris Eq. 9.9) is D5 Eq. F_hat(k), 44 / (35 948 0.0007^(10/9)) = 3.9194 (review row 24)."""
    b = roller(0.0)
    law = roller_law(b)
    for d_mm in (0.002, 0.02, 0.08):
        assert law(np.array([1e-3 * d_mm]))[0] == pytest.approx(roller_lamina_sum(11.0, 12.0, 40, d_mm), rel=1e-12)
    chk = law_check(b)
    assert chk["C7a_rel"] <= TOL_C7A and chk["C7_ratio"] <= 1.0
    with pytest.raises(ValueError, match="2.5 D_we"):
        roller_lamina_sum(10.0, 26.0, 40, 0.01)
    g, k = 11.0 / 70.0, 0.3
    F_hat = roller_groups(b, k * c0_study("roller", b))["F_hat"]
    coef = 44.0 / (35948.0 * 0.0007 ** (10 / 9))
    assert coef == pytest.approx(3.9194, abs=1e-4)
    assert F_hat == pytest.approx(coef * k * (1 - g) * (12.0 / 11.0) ** (1 / 9), rel=1e-12)


def test_roller_n0_phase_a_criteria(n0_runs):
    """N0 rollers: C7a, C7, C10 pass; the most loaded roller sits at the u of the review (0.829, 2.496, 7.200)."""
    _, outs, _ = n0_runs
    crit = {r["id"]: r["verdict"] for r in outs["cylindrical_roller"]["criteria"]}
    assert crit["C7a"] == crit["C7"] == crit["C10"] == "PASS" and crit["C9"] == "RECORD"
    u = sorted(round(c["u_max"], 3) for c in outs["cylindrical_roller"]["cases"] if c["s_um"] == 0.0)
    assert u == [0.829, 2.496, 7.2]
    st = outs["cylindrical_roller"]["tables"]["s001_N0_St_zero_k"]
    assert max(abs(r["St_AF"] / r["St_cont"] - 1) for r in st) <= 2.5e-3      # lamina and finite Z at phase 0


def test_roller_n1_geometries_fit_and_are_short():
    """Every N1 roller geometry fits on its pitch circle with the assumed gap and has L_we <= 2.5 D_we; Z is the
    largest count that fits (one more does not)."""
    import math
    from studies.s000_axisforge.s001_radial_load_distribution.study.cylindrical_roller.inputs import roller_Z
    from studies.s000_axisforge.s001_radial_load_distribution.study.cylindrical_roller.levels import n1_geometries
    geos = n1_geometries()
    assert len(geos) == 42 and len({(g["envelope"], g["Dwe"], g["Z"]) for g in geos}) == 42
    for g in geos:
        gap = min(float(x) for x in g["gap_over_dwe"].split(";"))
        assert g["Dpw"] * math.sin(math.pi / g["Z"]) >= (1 + gap) * g["Dwe"]
        assert g["Dpw"] * math.sin(math.pi / (g["Z"] + 1)) < (1 + gap) * g["Dwe"]
        assert g["Lwe"] <= 2.5 * g["Dwe"]
    assert roller_Z(11.0, 70.0, 0.41) == 14                       # the NU210-like of N0
    with pytest.raises(ValueError, match="do not fit"):
        roller(0.0, Z=21)


def test_reduced_roller_n1_end_to_end(tmp_path):
    """One envelope, one D_we: solves, judges (C7a, C7, C8, C10 pass), draws the N1 figures."""
    from studies.s000_axisforge.s001_radial_load_distribution.study.cylindrical_roller.levels import cases_n1 as rc
    lv = dataclasses.replace(ROLLER.levels["N1"], cases=lambda level: rc(level, envelopes=("NU210",),
                                                                         dwe_over_section=(0.55,)))
    fam = dataclasses.replace(ROLLER, levels={**ROLLER.levels, "N1": lv})
    out = run_level(fam, "N1", tmp_path / "results")
    crit = {r["id"]: r["verdict"] for r in out["criteria"]}
    assert all(crit[i] == "PASS" for i in ("S0", "C0", "C1", "C2", "C3", "C4", "C7a", "C7", "C8", "C10"))
    made = {p.name.split("_")[0] for p in (out["dir"] / "figures").glob("*.png")}
    assert made == set(roller_figures.FIGURES["N1"])
    b = out["tables"]["s001_N1_boundaries"]
    assert all(x["s_hat_p_A1"] > 0 for x in b) and [x["s_hat_p_A1"] for x in b] == sorted(x["s_hat_p_A1"] for x in b)


# ------------------------------------------------------------------------------------------- N2 (r03)
def test_2dof_ring_balances_and_equals_1dof_at_symmetric_phases():
    from studies.r00_analytical_references.r03_load_zone import solve_ring_displacement
    for frac in (0.0, 1.0, 0.37):
        psi = n2.azimuths(9, frac)
        one = solve_ring_displacement(9.0, psi_rad=psi, K_n=1.0, n=1.5, clearance_m=2.0)
        two = n2.solve_2dof(9.0, psi, n=1.5, clearance=2.0, guess=one["delta_r_m"])
        Q = two["Q_N"]
        assert two["converged"] and abs(np.sum(Q * np.cos(psi)) - 9.0) <= 1e-9 and abs(np.sum(Q * np.sin(psi))) <= 1e-9
        if frac in (0.0, 1.0):                       # symmetric set: no transverse force, same solution
            assert np.max(np.abs(Q - one["Q_N"])) <= 1e-8 * Q.max()


def test_band_phase0_is_the_discrete_sum():
    """At phase 0 the band member is Eq. 7.17 (j_r_discrete) over the continuous J_r: AxisForge's R1."""
    from studies.r00_analytical_references.r03_load_zone import sjovall_integrals
    eps = 0.3
    assert n2._dev_at(eps, 9, 0.0, 1.5) == pytest.approx(
        j_r_discrete(eps, 2 * np.pi * np.arange(9) / 9) / sjovall_integrals(eps)["J_r"] - 1.0, abs=1e-12)


def test_n_zone_limits_take_the_tail():
    recs = [{"N": 1.0, "d": 0.3}, {"N": 2.0, "d": 0.01}, {"N": 3.0, "d": -0.06}, {"N": 4.0, "d": 0.04},
            {"N": 5.0, "d": 0.01}]
    assert n2.n_zone_limits(recs, "N", "d") == {0.02: 5.0, 0.05: 4.0, 0.10: 2.0}


def test_n3_conformity_table():
    """N3: AxisForge Eq. (11) = r02 over f; cp falls as the grooves open; 0.52 / 0.52 is the reference."""
    tables, rows = BALL.levels["N3"].extra(BALL, BALL.levels["N3"], {"cases": []}, None)
    t = tables["s001_N3_conformity"]
    assert {r["id"]: r["verdict"] for r in rows}["C6f"] == "PASS"
    for g in {r["gamma"] for r in t}:
        diag = sorted((r for r in t if r["gamma"] == g and r["f_i"] == r["f_e"]), key=lambda r: r["f_i"])
        assert all(a["cp_tilde_r02"] > b["cp_tilde_r02"] for a, b in zip(diag, diag[1:]))
        assert next(r for r in diag if r["f_i"] == 0.52)["r02_over_f052_minus_1"] == 0.0


def test_level_rejects_unknown_source():
    with pytest.raises(ValueError):
        dataclasses.replace(BALL.levels["N0"], C_source="catalogue")


# ------------------------------------------------------------------------------------------- roller N2 (r03)
def test_roller_n2_laws_and_energy():
    """phi_fast = r03 phi_roller (1e-7); its energy is the integral of it; lamina_phi = AxisForge's law over
    c_L delta_p^(10/9) (C7a in the units of D5)."""
    from studies.r00_analytical_references.r03_load_zone import phi_roller
    from studies.s000_axisforge.s001_radial_load_distribution.study.cylindrical_roller import n2 as rn2
    u = np.geomspace(1e-8, 1e5, 300)
    assert np.max(np.abs(rn2.phi_fast(u) / phi_roller(u) - 1.0)) <= 1e-7
    h = 1e-5
    d = (rn2.energy_fast(u * (1 + h)) - rn2.energy_fast(u * (1 - h))) / (2 * h * u)
    assert np.max(np.abs(d[(u > 1e-6) & (u < 1e4)] / rn2.phi_fast(u[(u > 1e-6) & (u < 1e4)]) - 1.0)) <= 1e-5
    b = roller(0.0)
    dp = roller_groups(b, 1.0)["delta_p_mm"]
    for x in (0.4, 3.0, 12.0):
        q = roller_law(b)(np.array([1e-3 * dp * x]))[0]
        assert q / (float(b.cL) * dp ** (10 / 9)) == pytest.approx(float(rn2.lamina_phi(x)), rel=1e-12)


def test_roller_2dof_with_energy_converges_and_matches_1dof_at_symmetric_phases():
    from studies.s000_axisforge.s001_radial_load_distribution.study.cylindrical_roller import n2 as rn2
    for frac in (0.0, 1.0, 0.3):
        one = rn2._one(9, frac, 20.0, 0.1, rn2.phi_fast)          # one or two rollers loaded, light load
        two = n2.solve_2dof(0.9, one["psi"], n=10 / 9, clearance=40.0, guess=one["u_r"], law=rn2.phi_fast,
                            energy=rn2.energy_fast)
        assert two["converged"]
        if frac in (0.0, 1.0):
            assert float(np.max(two["Q_N"])) / 0.1 == pytest.approx(one["St"], rel=1e-9)


def test_roller_n2_limits_of_the_union_are_the_largest():
    from studies.s000_axisforge.s001_radial_load_distribution.study.cylindrical_roller import n2 as rn2
    bnd = [{"F_hat": f, "N_zone": nz, "dev_abs_max": d} for f, nz, d in
           ((0.1, 9.5, 0.03), (0.1, 9.7, 0.01), (0.5, 9.5, 0.01), (2.0, 9.5, 0.01), (0.5, 9.7, 0.0), (2.0, 9.7, 0.0))]
    lim = {r["F_hat"]: r for r in rn2.limits(bnd)}
    assert lim[0.1]["N_zone_0.02"] == 9.7 and lim[0.5]["N_zone_0.02"] == 9.5 and lim["all"]["N_zone_0.02"] == 9.7
