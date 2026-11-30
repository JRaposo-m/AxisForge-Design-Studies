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

from studies.references.r_analytical.r100_dry_contact.r101_hertz_contact.hertz import hertz
from studies.s000_axisforge.s001_radial_load_distribution import (CylindricalRollerInputs,
                                                                   CylindricalRollerStudy, DeepGrooveInputs,
                                                                   DeepGrooveStudy, outputs)
from studies.s000_axisforge.s001_radial_load_distribution.deep_groove import ConformityN3
from studies.s000_axisforge.s001_radial_load_distribution.evaluation import (TOL_B1, TOL_C1, TOL_C3, TOL_C5,
                                                                             TOL_C6, TOL_C7A, Ratings, Rules,
                                                                             eps_master, j_r_discrete, judge,
                                                                             s_hat_master)
from studies.s000_axisforge.s001_radial_load_distribution.outputs import export, write_summary
from studies.s000_axisforge.s001_radial_load_distribution.study_levels import N0, N1, N2

BALL_R, ROLLER_R = Ratings("ball"), Ratings("roller")
c_study = {"ball": BALL_R.c_study, "roller": ROLLER_R.c_study}
c0_study = {"ball": BALL_R.c0_study, "roller": ROLLER_R.c0_study}
RULES, P_LIMIT_MPA, RATING_STEEL = Rules.RULES, Ratings.P_LIMIT_MPA, Ratings.RATING_STEEL

BALL, ROLLER = DeepGrooveStudy(), CylindricalRollerStudy()
STUDY = {"deep_groove": BALL, "cylindrical_roller": ROLLER}
LEVEL = {"N0": N0, "N1": N1, "N2": N2, "N3": ConformityN3}
README = Path(__file__).resolve().parents[1] / "README.md"
roller_law, roller_lamina_sum, roller_groups = (CylindricalRollerStudy.roller_law,
                                                CylindricalRollerStudy.roller_lamina_sum,
                                                CylindricalRollerStudy.roller_groups)
n_eff = CylindricalRollerStudy.n_eff_lamina


def ball_bearing(s_mm, *, envelope, Dw, Z, label=""):
    return BALL.bearing({"envelope": envelope, "Dw": Dw, "Z": Z, "label": label}, s_mm)


def roller(s_mm, **geometry):
    """The NU210-like of N0 with ``geometry`` overridden."""
    return ROLLER.bearing({**ROLLER.n0_geometry(), **geometry}, s_mm)


def _run(cls, level, root, draw=True, **changes):
    """One level of a family study run into ``root`` (``changes``: fields of the inputs)."""
    return cls(dataclasses.replace(cls.INPUTS(), levels=(level,), **changes)).run(root, draw=draw)[level]


def _ball(s_mm, Fr):
    b = ball_bearing(s_mm, envelope="6210", Dw=12.7, Z=9, label="6210-like")
    result = BALL.solve(b, Fr)
    case, elements = BALL.record(b, result, Fr, {"level": "N0"})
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
    result = ROLLER.solve(b, 10_000.0)
    case, elements = ROLLER.record(b, result, 10_000.0)
    assert case["balanced"] and len(elements) == b.Z
    assert np.isnan(case["s_hat"]) and np.isnan(case["Q_line_N"])


def test_conrad_Z():
    assert DeepGrooveStudy.z_rule(12.7, 70, 180) == 9


@pytest.mark.parametrize("family, level, count", [("deep_groove", "N0", 39), ("deep_groove", "N1", 3402),
                                                  ("deep_groove", "N2", 280), ("cylindrical_roller", "N0", 39),
                                                  ("cylindrical_roller", "N1", 3024),
                                                  ("cylindrical_roller", "N2", 280)])
def test_case_counts(family, level, count):
    assert len(LEVEL[level]().cases(STUDY[family])) == count


def test_n1_cases_are_distinct_and_keep_their_origins():
    """Review F4.1: one case per (envelope, D_w, Z, s, k); the repeated origins are joined in the tags."""
    cases = N1().cases(BALL)
    keys = [(c["tags"]["envelope"], c["tags"]["Dw_mm"], c["tags"]["Z"], c["tags"]["s_um"], c["tags"]["k"])
            for c in cases]
    assert len(set(keys)) == len(keys)
    assert any(";" in c["tags"]["phi_max_deg"] for c in cases) and any(";" in c["tags"]["clearance"] for c in cases)
    c = cases[0]
    assert c["Fr_N"] == pytest.approx(c["tags"]["k"] * c["C0_declared_N"], rel=1e-15)
    assert c["C0_declared_N"] == pytest.approx(c0_study["ball"](c["bearing"]), rel=1e-12)   # one C0, declared source


# ------------------------------------------------------------------------------------------- ratings
def test_ball_limit_load_is_4200_mpa_by_r02():
    """Q_lim of the 6210-like gives p_max = 4200 MPa at the inner contact by r02 (exact Hertz, rating steel)."""
    b = ball_bearing(0.0, envelope="6210", Dw=12.7, Z=9)
    Qi, Qe = BALL_R.q_limit_ball(b)
    assert Qi < Qe
    r_ball, r_roll = 0.5 * b.Dw * 1e-3, 0.5 * (b.Dpw - b.Dw) * 1e-3
    h = hertz((r_ball, r_ball), (r_roll, -b.ri * 1e-3), 1e6 * RATING_STEEL["E_MPA"], RATING_STEEL["nu"], Qi)
    assert h.p0_Pa / 1e6 == pytest.approx(P_LIMIT_MPA["ball"], rel=1e-6)
    assert c0_study["ball"](b) == pytest.approx(0.2 * 9 * Qi)


def test_c_study_of_the_real_6210():
    """Review F2.6: 6210, Z 10, D_w 12.7 mm: C = 35.1 kN (ISO 281 with b_m; reviewer's recomputation) within 0.5 %."""
    b = ball_bearing(0.0, envelope="6210", Dw=12.7, Z=10)
    assert c_study["ball"](b) == pytest.approx(35_100.0, rel=5e-3)
    assert c0_study["ball"](b) == pytest.approx(23_200.0, rel=5e-3)     # SKF catalogue 23.2 kN (CATALOGUE_C_C0_KN)


def test_c_study_above_25_4_mm_uses_the_d_1_4_branch():
    b = ball_bearing(0.0, envelope="6220", Dw=26.0, Z=10)
    calc = PointContactCapacityRadial(Z=10, Dw=26.0, alpha_0=0.0, ri=b.ri, re=b.re, gamma=b.Dw / b.Dpw,
                                      reduction_factor=b.reduction_factor, i=1, b_m=1.3)
    assert c_study["ball"](b) == pytest.approx(1.3 * 3.647 * calc._fc * 10 ** (2 / 3) * 26.0 ** 1.4, rel=1e-12)


def test_c0_study_roller_is_eq_9_9():
    g = roller(0.0)
    assert c0_study["roller"](g) == pytest.approx(44.0 * (1 - 11.0 / 70.0) * 12.0 * 14 * 11.0, rel=1e-12)


def test_declared_source_is_the_one_used():
    b = ball_bearing(0.040, envelope="6210", Dw=12.7, Z=9)
    out = Ratings("ball", "axisforge", "input").case_fields(b, {"C0_N": 12345.0}, "x")
    assert out["C_N"] == b.C and out["C_source"].startswith("axisforge")
    assert out["C0_N"] == 12345.0 and out["C0_source"].startswith("input")
    assert out["C_study_N"] == pytest.approx(c_study["ball"](b))        # cross-check recorded, not used
    assert out["C0_study_N"] == pytest.approx(c0_study["ball"](b))
    assert out["C_iso281_N"] == pytest.approx(c_study["ball"](b))       # rule A2 reads it whatever the source
    out = Ratings("ball").case_fields(b, {"C0_declared_N": 999.0}, "y")
    assert out["C0_N"] == 999.0 and out["C0_source"] == "study (Harris 9.5, Hertz 4200 MPa, 207 GPa)"
    assert out["C_source"] == "study (ISO 281, Harris 11.172)"


def test_missing_declared_source_raises():
    b = ball_bearing(0.0, envelope="6210", Dw=12.7, Z=9)
    with pytest.raises(ValueError, match="case 7.*C_N"):
        BALL_R.rating("C", "input", b, {}, "case 7")


def test_c0_from_axisforge_raises():
    b = ball_bearing(0.0, envelope="6210", Dw=12.7, Z=9)
    with pytest.raises(NotImplementedError, match="R5-40"):
        BALL_R.rating("C0", "axisforge", b, {}, "x")


def test_c_study_is_axisforge_c_at_zero_clearance():
    """Since AxisForge a04284e C carries b_m (1.3 balls, 1.1 rollers): C_study = Bearing.C at zero clearance."""
    b = ball_bearing(0.0, envelope="6210", Dw=12.7, Z=9)
    assert c_study["ball"](b) / b.C == pytest.approx(1.0, rel=1e-12)
    assert c_study["roller"](roller(0.0)) / roller(0.0).C == pytest.approx(1.0, rel=1e-12)


# ------------------------------------------------------------------------------------------- rules
NOMINAL = {"stribeck": 4.4, "Fr_N": 5000.0, "C_iso281_N": 30000.0, "C0_N": 20000.0, "N_zone": 6.55,
           "Q_max_N": 2400.0, "Q_lim_N": 11000.0, "Z": 9, "s_um": 10.0, "k": 0.25}


def test_nominal_case_fires_no_rule():
    case = dict(NOMINAL)
    assert Rules("ball").apply(case) == [] and case["correct"] and case["rules_failed"] == ""
    assert case["St_over_5"] == pytest.approx(0.88) and case["St_band"] == "<= 1"


@pytest.mark.parametrize("rule, change", [("A1", {"stribeck": 5.2}), ("A2", {"Fr_N": 250.0}),
                                          ("A4", {"Q_max_N": 12000.0})])
def test_each_rule_fires_on_a_synthetic_case(rule, change):
    case = {**NOMINAL, **change}
    found = Rules("ball").apply(case)
    assert [f["rule"] for f in found] == [rule]
    assert case["rules_failed"] == rule and not case["correct"]


def test_all_fired_rules_are_recorded():
    case = {**NOMINAL, "stribeck": 6.0, "N_zone": 2.9, "Fr_N": 250.0}
    Rules("ball").apply(case)
    assert case["rules_failed"] == "A1;A2" and case["St_band"] == "1.1-1.25"


def test_n_zone_is_an_indicator_not_a_rule():
    """Decision 7 (2026-11-27): A3 left the rules; a case with few elements in the zone fires nothing."""
    assert [r.id for r in RULES] == ["A1", "A2", "A4"]
    case = {**NOMINAL, "N_zone": 2.0}
    assert Rules("ball").apply(dict(case)) == [] and Rules("roller").apply({**case, "Fr_N": 900.0}) == []


def test_indicators_on_the_6210_like_against_the_closed_form():
    """phi_zone = psi_l / pi, N_zone = Z phi_zone; Q_j/Q_max of the solver (phase 0) = the closed form of the
    power law [1 - sin^2(pi j/Z)/sin^2(pi N_zone/(2Z))]^n within 1e-9 (balls)."""
    for s_mm, Fr in ((0.0, 5000.0), (0.020, 5000.0), (0.120, 1000.0)):
        b, case, elements = _ball(s_mm, Fr)
        ind = Rules("ball").indicators(case, elements, 1.5)
        assert ind["phi_zone"] == pytest.approx(np.arccos(1 - 2 * case["epsilon"]) / np.pi, rel=1e-12)
        assert case["N_zone"] == pytest.approx(9 * ind["phi_zone"], rel=1e-12)
        for j in (1, 2):
            assert ind[f"Q{j}_over_Qmax"] == pytest.approx(ind[f"Q{j}_over_Qmax_cf"], abs=1e-9)
        assert ind["N_zone_lo"] <= case["n_load"] <= ind["N_zone_hi"]


def test_a1_boundary_on_the_continuous_curve_as_phi_zone():
    """St = 5 on the continuous ball curve (r03 Eq. 7.20) is phi_zone = 0.3994 (eps 0.34459), computed, not typed."""
    from studies.s000_axisforge.s001_radial_load_distribution.evaluation import phi_zone_at_st
    phi = phi_zone_at_st(5.0, 1.5)
    assert phi == pytest.approx(0.3994, abs=5e-5)
    assert (1 - np.cos(np.pi * phi)) / 2 == pytest.approx(0.34459, abs=5e-6)


def test_n_load_between_the_integers_around_n_zone(n0_runs, tmp_path):
    """n_load in {ceil(N_zone) - 1, ceil(N_zone)} on every case, integer N_zone included (an element on the zone
    edge carries Q = 0, review finding 7): N0 of both families (the roller N0 at s = 0 has N_zone = 7.0) and a
    reduced deep groove N1."""
    _, outs, _ = n0_runs
    n1 = _run(DeepGrooveStudy, "N1", tmp_path, draw=False, envelopes=(("6208", (40, 80, 18)),),
              dw_over_section=(0.60,), k_classes=(0.03, 0.4))
    cases = [c for run in (*outs.values(), n1) for c in run.cases]
    assert any(float(c["N_zone"]).is_integer() for c in cases)
    for c in cases:
        assert c["N_zone_lo"] == np.ceil(c["N_zone"]) - 1 and c["N_zone_hi"] == np.ceil(c["N_zone"])
        assert c["n_load"] in (c["N_zone_lo"], c["N_zone_hi"]), (c["case_id"], c["N_zone"], c["n_load"])
    assert all("band_half_width" in c for c in outs["deep_groove"].cases)
    assert not any("band_half_width" in c for c in outs["cylindrical_roller"].cases)   # rollers: N2 only


def test_a2_limit_by_kind():
    case = {**NOMINAL, "Fr_N": 450.0}                       # 0.015 C: above the ball limit, below the roller one
    assert Rules("ball").apply(dict(case)) == []
    assert [f["rule"] for f in Rules("roller").apply(dict(case))] == ["A2"]
    assert {r.id for r in RULES} == {"A1", "A2", "A4"}


def test_st_bands():
    assert [Rules.st_band(v) for v in (0.9, 1.0, 1.05, 1.2, 1.3)] == ["<= 1", "<= 1", "1-1.1", "1.1-1.25", "> 1.25"]


# ------------------------------------------------------------------------------------------- results
@pytest.fixture(scope="module")
def n0_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("s001")
    stale = root / "deep_groove" / "N0" / "stale.csv"
    stale.parent.mkdir(parents=True)
    stale.write_text("old")
    outs = {f: _run(type(st), "N0", root) for f, st in STUDY.items()}
    return root, outs, stale


def test_n0_criteria_within_tolerances(n0_runs):
    """The criteria of N0 deep groove pass, and the residuals are within the tolerances (not pinned strings)."""
    _, outs, _ = n0_runs
    crit = {r["id"]: r for r in outs["deep_groove"].criteria}
    assert all(crit[i]["verdict"] == "PASS" for i in ("S0", "C0", "C1", "C2", "C3", "C4", "C5", "C6"))
    judged = [k for k in outs["deep_groove"].judge if k["judged"]]
    assert max(k["C1_dQ_over_Qmax"] for k in judged) <= TOL_C1
    assert max(k["C3_rel"] for k in judged) <= TOL_C3
    assert max(abs(k["C6_cp_rel"]) for k in judged) <= TOL_C6
    assert max(c["C5_delta_a_err_mm"] for c in outs["deep_groove"].cases) <= TOL_C5


def test_level_folder_written_and_cleared(n0_runs):
    root, outs, stale = n0_runs
    d = root / "deep_groove" / "N0"
    assert not stale.exists()
    for name in ("s001_provenance.json", "s001_cases.csv", "s001_elements.csv", "s001_judge.csv", "s001_criteria.csv",
                 "s001_findings.csv", "s001_report.txt", "figures.csv"):
        assert (d / name).exists(), name
    run = json.loads((d / "s001_provenance.json").read_text())
    assert run["C_source"] == "study" and run["repo_commit"] and run["slippy_commit"] and "n_cases" not in run
    assert {"python", "numpy", "scipy"} <= set(run["versions"]) and "C6" in run["criteria_tolerances"]
    assert {"B_M", "P_LIMIT_MPA", "RATING_STEEL"} <= set(run["constants"]["ratings"])
    assert "n0_Fr_N" in run["inputs"] and run["date"][-6] in "+-"      # time zone recorded
    roller_run = json.loads((root / "cylindrical_roller" / "N0" / "s001_provenance.json").read_text())
    assert dict(roller_run["inputs"]["n0_geometry"])["Z"] == 14
    found = read_records_csv(d / "s001_findings.csv")
    assert len(found) == sum(len(c["rules_failed"].split(";")) for c in outs["deep_groove"].cases if c["rules_failed"])
    text = (d / "s001_report.txt").read_text(encoding="ascii")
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
    assert listed == {i for st in STUDY.values() for ids in st.FIGURES.values() for i in ids}
    for fam, st in STUDY.items():
        made = {p.name.split("_")[0] for p in (root / fam / "N0" / "figures").glob("*.png")}
        assert made == set(st.FIGURES["N0"])


def test_reduced_n1_end_to_end_and_export(tmp_path, monkeypatch):
    """One envelope, one D_w: solves, judges, draws the N1 figures, writes the report; export refuses a dirty
    run, writes a clean one and refuses a non-empty target."""
    out = _run(DeepGrooveStudy, "N1", tmp_path / "results", envelopes=(("6210", (50, 90, 20)),),
               dw_over_section=(0.60,))
    crit = {r["id"]: r["verdict"] for r in out.criteria}
    assert all(crit[i] == "PASS" for i in ("S0", "C0", "C1", "C2", "C3", "C5", "C6"))
    made = {p.name.split("_")[0] for p in (out.dir / "figures").glob("*.png")}
    assert made == set(BALL.FIGURES["N1"])
    inside = BALL.n2_axisforge_band(out)                      # criterion B1 of N2 on these points
    assert inside and max(a["outside"] for a in inside) <= TOL_B1
    assert max(a["phase0_err"] for a in inside) <= TOL_B1
    monkeypatch.delenv("TESE_VAULT", raising=False)
    with pytest.raises(RuntimeError, match="TESE_VAULT"):
        export("deep_groove", "N1", tmp_path / "results")
    vault = tmp_path / "vault"
    run_path = out.dir / "s001_provenance.json"
    run = json.loads(run_path.read_text())
    run_path.write_text(json.dumps({**run, "repo_dirty": False, "axisforge_dirty": True}))
    with pytest.raises(RuntimeError, match="committed"):
        export("deep_groove", "N1", tmp_path / "results", vault)
    run_path.write_text(json.dumps({**run, "repo_dirty": False, "axisforge_dirty": False, "slippy_dirty": False}))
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
    crit = {r["id"]: r for r in outs["cylindrical_roller"].criteria}
    assert crit["C1"]["verdict"] == "PASS" and crit["C3"]["verdict"] == "PASS"
    judged = [k for k in outs["cylindrical_roller"].judge if k["judged"]]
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
    chk = ROLLER.law_check(b)
    assert chk["C7a_rel"] <= TOL_C7A and chk["C7_ratio"] <= 1.0
    with pytest.raises(ValueError, match="2.5 D_we"):
        roller_lamina_sum(10.0, 26.0, 40, 0.01)
    g, k = 11.0 / 70.0, 0.3
    F_hat = roller_groups(b, k * c0_study["roller"](b))["F_hat"]
    coef = 44.0 / (35948.0 * 0.0007 ** (10 / 9))
    assert coef == pytest.approx(3.9194, abs=1e-4)
    assert F_hat == pytest.approx(coef * k * (1 - g) * (12.0 / 11.0) ** (1 / 9), rel=1e-12)


def test_roller_n0_phase_a_criteria(n0_runs):
    """N0 rollers: C7a, C7, C10 pass; the most loaded roller sits at the u of the review (0.829, 2.496, 7.200)."""
    _, outs, _ = n0_runs
    crit = {r["id"]: r["verdict"] for r in outs["cylindrical_roller"].criteria}
    assert crit["C7a"] == crit["C7"] == crit["C10"] == "PASS" and crit["C9"] == "RECORD"
    u = sorted(round(c["u_max"], 3) for c in outs["cylindrical_roller"].cases if c["s_um"] == 0.0)
    assert u == [0.829, 2.496, 7.2]
    st = outs["cylindrical_roller"].tables["s001_N0_St_zero_k"]
    assert max(abs(r["St_AF"] / r["St_cont"] - 1) for r in st) <= 2.5e-3      # lamina and finite Z at phase 0


def test_roller_n1_geometries_fit_and_are_short():
    """Every N1 roller geometry fits on its pitch circle with the assumed gap and has L_we <= 2.5 D_we; Z is the
    largest count that fits (one more does not)."""
    import math
    geos = ROLLER.geometries()
    assert len(geos) == 42 and len({(g["envelope"], g["Dw"], g["Z"]) for g in geos}) == 42
    for g in geos:
        gap = min(float(x) for x in g["gap_over_dwe"].split(";"))
        assert g["Dpw"] * math.sin(math.pi / g["Z"]) >= (1 + gap) * g["Dw"]
        assert g["Dpw"] * math.sin(math.pi / (g["Z"] + 1)) < (1 + gap) * g["Dw"]
        assert g["Lwe"] <= 2.5 * g["Dw"]
    assert CylindricalRollerStudy.z_rule(11.0, 70.0, 0.41) == 14                       # the NU210-like of N0
    with pytest.raises(ValueError, match="do not fit"):
        roller(0.0, Z=21)


def test_reduced_roller_n1_end_to_end(tmp_path):
    """One envelope, one D_we: solves, judges (C7a, C7, C8, C10 pass), draws the N1 figures."""
    out = _run(CylindricalRollerStudy, "N1", tmp_path / "results", envelopes=(("NU210", (50, 90, 20)),),
               dwe_over_section=(0.55,))
    crit = {r["id"]: r["verdict"] for r in out.criteria}
    assert all(crit[i] == "PASS" for i in ("S0", "C0", "C1", "C2", "C3", "C4", "C7a", "C7", "C8", "C10"))
    made = {p.name.split("_")[0] for p in (out.dir / "figures").glob("*.png")}
    assert made == set(ROLLER.FIGURES["N1"])
    b = out.tables["s001_N1_boundaries"]
    assert all(x["s_hat_p_A1"] > 0 for x in b) and [x["s_hat_p_A1"] for x in b] == sorted(x["s_hat_p_A1"] for x in b)


# ------------------------------------------------------------------------------------------- N2 (r03)
def test_2dof_ring_balances_and_equals_1dof_at_symmetric_phases():
    from studies.references.r_analytical.r000_axisforge.r002_load_zone import solve_ring_displacement
    for frac in (0.0, 1.0, 0.37):
        psi = N2.azimuths(9, frac)
        one = solve_ring_displacement(9.0, psi_rad=psi, K_n=1.0, n=1.5, clearance_m=2.0)
        two = N2.solve_2dof(9.0, psi, n=1.5, clearance=2.0, guess=one["delta_r_m"])
        Q = two["Q_N"]
        assert two["converged"] and abs(np.sum(Q * np.cos(psi)) - 9.0) <= 1e-9 and abs(np.sum(Q * np.sin(psi))) <= 1e-9
        if frac in (0.0, 1.0):                       # symmetric set: no transverse force, same solution
            assert np.max(np.abs(Q - one["Q_N"])) <= 1e-8 * Q.max()


def test_band_phase0_is_the_discrete_sum():
    """At phase 0 the band member is Eq. 7.17 (j_r_discrete) over the continuous J_r: AxisForge's R1."""
    from studies.references.r_analytical.r000_axisforge.r002_load_zone import sjovall_integrals
    eps = 0.3
    assert BALL.dev_at(eps, 9, 0.0) == pytest.approx(
        j_r_discrete(eps, 2 * np.pi * np.arange(9) / 9) / sjovall_integrals(eps)["J_r"] - 1.0, abs=1e-12)


def test_n_zone_limits_take_the_tail():
    recs = [{"N": 1.0, "d": 0.3}, {"N": 2.0, "d": 0.01}, {"N": 3.0, "d": -0.06}, {"N": 4.0, "d": 0.04},
            {"N": 5.0, "d": 0.01}]
    assert N2.n_zone_limits(recs, "N", "d", (0.02, 0.05, 0.10)) == {0.02: 5.0, 0.05: 4.0, 0.10: 2.0}


def test_n3_conformity_table():
    """N3: AxisForge Eq. (11) = r02 over f; cp falls as the grooves open; 0.52 / 0.52 is the reference."""
    tables, rows = ConformityN3().analyses(BALL, None, {})
    t = tables["s001_N3_conformity"]
    assert {r["id"]: r["verdict"] for r in rows}["C6f"] == "PASS"
    for g in {r["gamma"] for r in t}:
        diag = sorted((r for r in t if r["gamma"] == g and r["f_i"] == r["f_e"]), key=lambda r: r["f_i"])
        assert all(a["cp_tilde_r02"] > b["cp_tilde_r02"] for a, b in zip(diag, diag[1:]))
        assert next(r for r in diag if r["f_i"] == 0.52)["r02_over_f052_minus_1"] == 0.0


def test_level_rejects_unknown_source():
    with pytest.raises(ValueError):
        dataclasses.replace(DeepGrooveInputs(), C_source="catalogue")


# ------------------------------------------------------------------------------------------- roller N2 (r03)
def test_roller_n2_laws_and_energy():
    """phi_fast = r03 phi_roller (1e-7); its energy is the integral of it; lamina_phi = AxisForge's law over
    c_L delta_p^(10/9) (C7a in the units of D5)."""
    from studies.references.r_analytical.r000_axisforge.r002_load_zone import phi_roller
    u = np.geomspace(1e-8, 1e5, 300)
    assert np.max(np.abs(CylindricalRollerStudy.phi_fast(u) / phi_roller(u) - 1.0)) <= 1e-7
    h = 1e-5
    d = (CylindricalRollerStudy.energy_fast(u * (1 + h)) - CylindricalRollerStudy.energy_fast(u * (1 - h))) / (2 * h * u)
    assert np.max(np.abs(d[(u > 1e-6) & (u < 1e4)] / CylindricalRollerStudy.phi_fast(u[(u > 1e-6) & (u < 1e4)]) - 1.0)) <= 1e-5
    b = roller(0.0)
    dp = roller_groups(b, 1.0)["delta_p_mm"]
    for x in (0.4, 3.0, 12.0):
        q = roller_law(b)(np.array([1e-3 * dp * x]))[0]
        assert q / (float(b.cL) * dp ** (10 / 9)) == pytest.approx(float(CylindricalRollerStudy.lamina_phi(x)), rel=1e-12)


def test_roller_2dof_with_energy_converges_and_matches_1dof_at_symmetric_phases():
    for frac in (0.0, 1.0, 0.3):
        one = N2.ring_1dof(9, frac, 20.0, 0.1, CylindricalRollerStudy.phi_fast)          # one or two rollers loaded, light load
        two = N2.solve_2dof(0.9, one["psi"], n=10 / 9, clearance=40.0, guess=one["u_r"], law=CylindricalRollerStudy.phi_fast,
                            energy=CylindricalRollerStudy.energy_fast)
        assert two["converged"]
        if frac in (0.0, 1.0):
            assert float(np.max(two["Q_N"])) / 0.1 == pytest.approx(one["St"], rel=1e-9)


def test_roller_n2_limits_of_the_union_are_the_largest():
    bnd = [{"F_hat": f, "N_zone": nz, "dev_abs_max": d} for f, nz, d in
           ((0.1, 9.5, 0.03), (0.1, 9.7, 0.01), (0.5, 9.5, 0.01), (2.0, 9.5, 0.01), (0.5, 9.7, 0.0), (2.0, 9.7, 0.0))]
    lim = {r["F_hat"]: r for r in ROLLER.n2_limits(bnd, [])}
    assert lim[0.1]["N_zone_0.02"] == 9.7 and lim[0.5]["N_zone_0.02"] == 9.5 and lim["all"]["N_zone_0.02"] == 9.7


# ------------------------------------------------------------------------------------------- restructure (G1)
def test_provenance_commit_is_head_and_results_next_to_the_case():
    """Review finding 1 of the restructure plan: the repository commit is HEAD of this repository and the default
    results folder sits in the case folder (the path constants follow the move of the package)."""
    import subprocess
    head = subprocess.run(["git", "-C", str(README.parent), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    assert outputs.provenance()["repo_commit"] == head
    assert outputs.RESULTS.parent == README.parent


def test_solver_error_is_recorded_not_judged(tmp_path, monkeypatch):
    """A solver error is recorded in the case (``error``), the case is not judged and S0 fails (review finding 16)."""
    real = DeepGrooveStudy.solve
    calls = []

    def failing(self, bearing, Fr, *, tol=None):
        calls.append(Fr)
        if len(calls) == 1:
            raise RuntimeError("no convergence")
        return real(self, bearing, Fr, tol=tol)
    monkeypatch.setattr(DeepGrooveStudy, "solve", failing)
    out = _run(DeepGrooveStudy, "N0", tmp_path, draw=False)
    assert out.cases[0]["error"] == "RuntimeError: no convergence" and out.judge[0]["judged"] is False
    assert all("error" not in c for c in out.cases[1:]) and all(k["judged"] for k in out.judge[1:])
    crit = {r["id"]: r for r in out.criteria}
    assert crit["S0"]["verdict"] == "FAIL" and crit["S0"]["detail"] == "38/39"
    assert crit["C1"]["verdict"] == "PASS"
# ------------------------------------------------------------------------------------------- inputs (restructure)
DG_LITERAL = {   # today's constants of study/deep_groove/inputs.py and study/common.py at fc17302, copied
    "envelopes": {"6204": (20, 47, 14), "6206": (30, 62, 16), "6208": (40, 80, 18), "6210": (50, 90, 20),
                  "6212": (60, 110, 22), "6216": (80, 140, 26), "6220": (100, 180, 34)},
    "clearance": [
        (18, 24, {"C2": (0, 10), "CN": (5, 20), "C3": (13, 28), "C4": (20, 36), "C5": (28, 48)}),
        (24, 30, {"C2": (1, 11), "CN": (5, 20), "C3": (13, 28), "C4": (23, 41), "C5": (30, 53)}),
        (30, 40, {"C2": (1, 11), "CN": (6, 20), "C3": (15, 33), "C4": (28, 46), "C5": (40, 64)}),
        (40, 50, {"C2": (1, 11), "CN": (6, 23), "C3": (18, 36), "C4": (30, 51), "C5": (45, 73)}),
        (50, 65, {"C2": (1, 15), "CN": (8, 28), "C3": (23, 43), "C4": (38, 61), "C5": (55, 90)}),
        (65, 80, {"C2": (1, 15), "CN": (10, 30), "C3": (25, 51), "C4": (46, 71), "C5": (65, 105)}),
        (80, 100, {"C2": (1, 18), "CN": (12, 36), "C3": (30, 58), "C4": (53, 84), "C5": (75, 120)})],
    "catalogue_C_C0_kN": {"6204": (13.5, 6.55), "6206": (20.3, 11.2), "6208": (32.5, 19.0), "6210": (37.1, 23.2),
                          "6212": (55.3, 36.0), "6216": (72.8, 55.0), "6220": (127.0, 93.0)},
    "n0_geometry": {"envelope": "6210", "Dw": 12.7, "Z": 9}, "n0_Fr_N": (1_000.0, 5_000.0, 20_000.0),
    "n0_figure_Fr_N": 5_000.0, "n0_figure_s_um": (0.0, 40.0, 120.0), "dw_over_section": (0.55, 0.60, 0.65),
    "phi_max_deg": (165.0, 180.0, 195.0), "k_classes": (0.005, 0.03, 0.06, 0.1, 0.2, 0.4, 1.5),
    "n2_Z": tuple(range(6, 13)), "n2_Z_band": tuple(range(6, 13)) + (14, 16, 20, 24, 30), "n2_phases": 11,
    "n2_s_hat": tuple(float(x) for x in np.geomspace(0.005, 50.0, 41)),
    "n2_psi_l_deg": tuple(float(x) for x in np.linspace(0.5, 90.0, 180)), "n2_tolerances": (0.02, 0.05, 0.10),
    "n2_dw_over_section": 0.60, "n2_phi_max_deg": 180.0, "n2_P_over_C": (0.02, 0.05, 0.1, 0.2),
    "n3_f": (0.51, 0.515, 0.52, 0.525, 0.53, 0.535, 0.54), "n3_gamma": (0.15, 12.7 / 70.0, 0.25),
    "E_MPa": 210_000.0, "nu": 0.3, "s_um": tuple(10 * k for k in range(13)), "C_source": "study",
    "C0_source": "study", "tol": {"N1": 1e-8, "N2": 1e-8}, "levels": ("N0", "N1", "N2", "N3"),
}
CR_LITERAL = {   # today's constants of study/cylindrical_roller/inputs.py and levels.py at fc17302, copied
    "envelopes": {"NU204": (20, 47, 14), "NU206": (30, 62, 16), "NU208": (40, 80, 18), "NU210": (50, 90, 20),
                  "NU212": (60, 110, 22), "NU216": (80, 140, 26), "NU220": (100, 180, 34)},
    "catalogue_C_C0_kN": {"NU204": (25.1, 22.0), "NU206": (44.0, 36.5), "NU208": (62.0, 53.0),
                          "NU210": (73.5, 69.5), "NU212": (108.0, 102.0), "NU216": (160.0, 166.0),
                          "NU220": (285.0, 305.0)},
    "clearance": [
        (0, 24, {"C2": (0, 25), "CN": (20, 45), "C3": (35, 60), "C4": (50, 75), "C5": (65, 90)}),
        (24, 30, {"C2": (0, 25), "CN": (20, 45), "C3": (35, 60), "C4": (50, 75), "C5": (70, 95)}),
        (30, 40, {"C2": (5, 30), "CN": (25, 50), "C3": (45, 70), "C4": (60, 85), "C5": (80, 105)}),
        (40, 50, {"C2": (5, 35), "CN": (30, 60), "C3": (50, 80), "C4": (70, 100), "C5": (95, 125)}),
        (50, 65, {"C2": (10, 40), "CN": (40, 70), "C3": (60, 90), "C4": (80, 110), "C5": (110, 140)}),
        (65, 80, {"C2": (10, 45), "CN": (40, 75), "C3": (65, 100), "C4": (90, 125), "C5": (130, 165)}),
        (80, 100, {"C2": (15, 50), "CN": (50, 85), "C3": (75, 110), "C4": (105, 140), "C5": (155, 190)})],
    "n0_geometry": {"envelope": "NU210", "Z": 14, "Dw": 11.0, "Lwe": 12.0, "Dpw": 70.0, "n_s": 40},
    "n0_Fr_N": (2_000.0, 10_000.0, 40_000.0), "n0_st_k": tuple(float(k) for k in np.geomspace(0.01, 3.0, 13)),
    "n0_law_delta_um": tuple(float(d) for d in np.geomspace(0.1, 200.0, 60)), "st_zero_k_tol": 1e-10,
    "dwe_over_section": (0.50, 0.55, 0.60), "gap_over_dwe": (0.15, 0.30), "lwe_over_B": 0.60, "n_s": 40,
    "c8_Z": 12, "c8_states": ((0.0, 0.3), (2.0, 0.5), (5.0, 2.0)), "c8_tol": 1e-12,
    "n1_surface_s_hat_p": tuple(float(x) for x in np.geomspace(0.05, 50.0, 30)),
    "n1_boundary_F_hat": tuple(float(x) for x in np.geomspace(0.01, 10.0, 16)),
    "n2_Z": tuple(range(9, 20)), "n2_Z_band": tuple(range(9, 20)) + (24, 30), "n2_F_hat": (0.1, 0.5, 2.0),
    "n2_phases": 11, "n2_s_hat_p": (0.0,) + tuple(float(x) for x in np.geomspace(0.02, 50.0, 30)),
    "n2_tolerances": (0.02, 0.05, 0.10), "n2_dwe_over_section": 0.55, "n2_gap_over_dwe": 0.30,
    "n2_P_over_C": (0.02, 0.05, 0.1, 0.2), "k_classes": (0.005, 0.03, 0.06, 0.1, 0.2, 0.4, 1.5),
    "E_MPa": 210_000.0, "nu": 0.3, "s_um": tuple(10 * k for k in range(13)), "C_source": "study",
    "C0_source": "study", "tol": {"N1": 1e-8, "N2": 1e-8}, "levels": ("N0", "N1", "N2"),
}
_AS_DICT = ("envelopes", "catalogue_C_C0_kN", "n0_geometry", "tol")


def _literal_view(inputs):
    out = {}
    for f in dataclasses.fields(inputs):
        v = getattr(inputs, f.name)
        if f.name in _AS_DICT:
            v = dict(v)
        elif f.name == "clearance":
            v = [(lo, hi, dict(g)) for lo, hi, g in v]
        out[f.name] = v
    return out


@pytest.mark.parametrize("cls, literal", [(DeepGrooveInputs, DG_LITERAL), (CylindricalRollerInputs, CR_LITERAL)])
def test_inputs_defaults_are_todays_constants(cls, literal):
    """Every field default equals the literal of fc17302 (the constants hidden in functions included)."""
    assert _literal_view(cls()) == literal
    assert cls().E_STAR == 1.0 / (2.0 * (1.0 - 0.3**2) / 210_000.0)


def test_inputs_validation_raises():
    with pytest.raises(ValueError, match="levels"):
        CylindricalRollerInputs(levels=("N3",))
    with pytest.raises(ValueError, match="rating source"):
        DeepGrooveInputs(C_source="catalogue")
    with pytest.raises(ValueError, match="R5-40"):
        DeepGrooveInputs(C0_source="axisforge")


def test_inputs_rebuilt_from_json():
    for cls in (DeepGrooveInputs, CylindricalRollerInputs):
        inputs = dataclasses.replace(cls(), k_classes=(0.1, 0.2), levels=("N1",))
        assert cls.from_json(json.loads(json.dumps(dataclasses.asdict(inputs)))) == inputs
        assert cls.from_json({"inputs": dataclasses.asdict(inputs)}) == inputs


# ------------------------------------------------------------------------------------------- restructure (G3)
SMALL_N2 = dict(envelopes=(("6210", (50, 90, 20)),), dw_over_section=(0.60,), n2_Z=(9,), n2_Z_band=(9,),
                n2_s_hat=(0.5, 2.0), n2_psi_l_deg=(30.0, 70.0), n2_P_over_C=(0.1,), k_classes=(0.1, 0.4))


def test_n2_alone_runs_n1_in_memory_and_records_it(tmp_path):
    """Asking for N2 only runs N1 in memory (needs), writes no N1 folder and records the dependency."""
    run = _run(DeepGrooveStudy, "N2", tmp_path, draw=False, **SMALL_N2)
    assert not (tmp_path / "deep_groove" / "N1").exists() and (tmp_path / "deep_groove" / "N2").is_dir()
    dep = json.loads((tmp_path / "deep_groove" / "N2" / "s001_provenance.json").read_text())["dependencies"]
    assert dep["N1"]["written"] is False and len(dep["N1"]["inputs_hash"]) == 16
    crit = {r["id"]: r for r in run.criteria}
    assert crit["B1"]["verdict"] == "PASS" and crit["R14"]["verdict"] == "RECORD"
    report = (tmp_path / "deep_groove" / "N2" / "s001_report.txt").read_text(encoding="ascii")
    assert "needs    N1: computed in this run, in memory only" in report


def test_provenance_file_rebuilds_the_inputs(n0_runs):
    root, _, _ = n0_runs
    for fam, cls in (("deep_groove", DeepGrooveInputs), ("cylindrical_roller", CylindricalRollerInputs)):
        assert cls.from_json(root / fam / "N0" / "s001_provenance.json") == dataclasses.replace(cls(), levels=("N0",))


def test_family_entry_point_runs_the_levels_into_a_folder(tmp_path, capsys):
    runs = DeepGrooveStudy.main(["--levels", "N3", "--results", str(tmp_path)])
    assert list(runs) == ["N3"] and (tmp_path / "deep_groove" / "N3" / "s001_provenance.json").exists()
    assert (tmp_path / "_summary.md").exists() and "C6f" in capsys.readouterr().out
    assert not (tmp_path / "deep_groove" / "N3" / "s001_cases.csv").exists()         # analytical: no case CSV
    assert "S0" not in {r["id"] for r in runs["N3"].criteria}


def test_report_states_the_n0_status(tmp_path):
    """N1 reads the verdict of N0 at the same commits from its folder (validated_by), never runs it."""
    st = DeepGrooveStudy(dataclasses.replace(DeepGrooveInputs(), levels=("N0", "N1"), envelopes=(("6210", (50, 90, 20)),),
                                             dw_over_section=(0.60,), k_classes=(0.1,)))
    st.run(tmp_path, draw=False)
    report = (tmp_path / "deep_groove" / "N1" / "s001_report.txt").read_text(encoding="ascii")
    assert "validated by N0: PASS" in report
    prov = json.loads((tmp_path / "deep_groove" / "N1" / "s001_provenance.json").read_text())
    assert prov["validated_by"] == {"N0": "PASS"}


def test_figures_index_of_a_level(n0_runs):
    """figures.csv lists every figure of the level with its plot model; the files exist (structural)."""
    root, _, _ = n0_runs
    for fam, st in STUDY.items():
        rows = read_records_csv(root / fam / "N0" / "figures.csv")
        assert [r["id"] for r in rows] == list(st.FIGURES["N0"])
        assert all((root / fam / "N0" / r["file"]).exists() for r in rows)
        assert all(r["plot_model"].startswith("l000_axisforge.plots.bearing_loads.") for r in rows)
        assert all(r["file"] == f"figures/{r['id']}_s001_{st.ABBR}_N0_{st.FIGURES['N0'][r['id']]}.png" for r in rows)


# ------------------------------------------------------------------------------------------- README contract (P9)
def _documented_ids(text):
    sec6 = text[text.index("## 6."):text.index("### 6.1")]
    first = " ".join(line.split("|")[1] for line in sec6.splitlines() if line.startswith("| ") and "---" not in line)
    ids = set(re.findall(r"\b([SCBR]\d+[a-z]?)\b", first))
    for a, b in re.findall(r"\bR(\d+)-R(\d+)\b", first):
        ids |= {f"R{i}" for i in range(int(a), int(b) + 1)}
    return ids


def test_readme_results_block():
    """README section 9.2 sits between the markers; once generated it names one clean commit and uses only the
    criterion ids of section 6; with a local results/ of that commit (not in CI) it equals the generated text."""
    text = README.read_text(encoding="utf-8")
    i, j = text.index(outputs.README_START), text.index(outputs.README_END)
    assert text.index("### 9.2") < i < j
    block = text[i + len(outputs.README_START):j]
    if "Not generated yet" in block:
        pytest.skip("README 9.2 not generated (run the study with --readme from a clean tree)")
    commit = re.search(r"design-studies `([0-9a-f]{7})`", block).group(1)
    used = set(re.findall(r"^\| ([SCBR]\d+[a-z]?) \|", block, flags=re.M))
    assert used and used <= _documented_ids(text), used - _documented_ids(text)
    prov = next(outputs.RESULTS.glob(f"*/*/{outputs.PROVENANCE}"), None)
    if prov is not None and json.loads(prov.read_text())["repo_commit"].startswith(commit):
        assert block.strip() == outputs.readme_results().strip()
