"""Fast tests of v304: Richardson, the verdict logic on fake sequences, the node counts of the sequences, one small solve."""
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from studies.methods.l100_dry_contact import Grid, hertz
from studies.references.v_numerical.v300_lubrication.v304_ehl_grid_convergence import (
    LINE, POINT, check, grid_convergence, literature, richardson, system)
from studies.references.v_numerical.v300_lubrication.v304_ehl_grid_convergence.check import (
    _JUDGED_INLETS, _JUDGED_RTOLS, INLETS, JUDGED_TRIPLE, LOAD_TOL, ORDER_BAND, TOL_DOMAIN, TOL_RICHARDSON, TOL_RTOL, domain_effect,
    tolerance_effect)
from studies.references.v_numerical.v300_lubrication.v304_ehl_grid_convergence.study import N_X_INLETS, N_Y, solve_case


def fake(n_x, H_c, H_m, *, converged=True, err_load=1e-7):
    return SimpleNamespace(grid=SimpleNamespace(X=SimpleNamespace(shape=(n_x, 16))), H_c=H_c, H_m=H_m, converged=converged,
                           err_load=err_load, iterations=100, solve_time=1.0)


def test_richardson_recovers_order_and_limit():
    f = lambda h, p: 2.0 + 3.0 * h**p                      # noqa: E731
    for p in (1.0, 1.7, 2.0):
        order, limit = richardson(f(4, p), f(2, p), f(1, p))
        assert order == pytest.approx(p) and limit == pytest.approx(2.0)
    assert all(math.isnan(v) for v in richardson(1.0, 2.0, 1.5))          # not monotone: no order
    assert all(math.isnan(v) for v in richardson(1.0, 1.0, 1.0))


@pytest.mark.parametrize("case", [POINT, LINE])
def test_the_judged_triples_have_the_published_node_counts_and_a_dX_halving(case):
    """Each grid of the judged triple has its n_x exactly; dX halves from one to the next (to 1 %: the node count fixes it only up to the last node)."""
    dx = []
    for n_x in JUDGED_TRIPLE[case.line]:
        ct, _, grid_args = system(case, n_x)
        hz = hertz(ct.geometry, ct.load, ct.materials)
        grid = Grid.around(ct.geometry, hz, **grid_args)
        assert grid.X.shape[0] == n_x
        dx.append(grid.h / hz.b_m)
    assert dx[0] / dx[1] == pytest.approx(2.0, rel=1e-2) and dx[1] / dx[2] == pytest.approx(2.0, rel=1e-2)


def test_the_inlet_sweep_keeps_dX():
    """3.5, 4.5 and 6 half-widths with the node counts study derives (55, 65, 81) share one dX."""
    base = system(POINT, N_X_INLETS)
    hz = hertz(base.contact.geometry, base.contact.load, base.contact.materials)
    per_node = hz.b_m / base.grid_args["h"]
    dx = []
    for inlet in INLETS:
        n_x = math.ceil(inlet * per_node) + math.ceil(POINT.span_x[1] * per_node) + 1
        ct, _, grid_args = system(POINT, n_x, span_x=(inlet, POINT.span_x[1]))
        hz = hertz(ct.geometry, ct.load, ct.materials)
        assert Grid.around(ct.geometry, hz, **grid_args).X.shape[0] == n_x
        dx.append(grid_args["h"] / hz.b_m)
    assert (55, 65, 81) == tuple(math.ceil(i * per_node) + 16 + 1 for i in INLETS)
    assert max(dx) / min(dx) - 1 < 1e-3


def test_verdicts_of_the_grid_sequence():
    """A converging sequence of order 1.5 and limit 1 % from the book passes G1 and G2; a diverging one misses; a judged triple with
    an unconverged solve misses; other triples are RECORD."""
    ref = literature.films(POINT.published, case=POINT.published_case, density="D-H")
    Hc, Hm = ref[513, "H_c"], ref[513, "H_m"]
    seq = lambda lim, p: [lim * (1 - 0.5 * (h / 4) ** p) for h in (4, 2, 1)]       # noqa: E731
    good = [fake(n, c, m) for n, c, m in zip(JUDGED_TRIPLE[False], seq(Hc * 1.005, 1.5), seq(Hm * 0.995, 1.5))]
    rows = {(r["id"], r["quantity"]): r for r in grid_convergence(good, POINT) if r["id"] != "G6"}
    assert all(r["verdict"] == "PASS" for r in rows.values()) and rows["G1", "H_c"]["measured"] == pytest.approx(1.5)
    off = [fake(n, c, m) for n, c, m in zip(JUDGED_TRIPLE[False], seq(Hc * (1 + 2 * TOL_RICHARDSON), 1.5), seq(Hm, 3.0))]
    rows = {(r["id"], r["quantity"]): r["verdict"] for r in grid_convergence(off, POINT) if r["id"] != "G6"}
    assert rows == {("G1", "H_c"): "PASS", ("G2", "H_c"): "MISS", ("G1", "H_m"): "MISS", ("G2", "H_m"): "PASS"}
    unconverged = [fake(n, c, m, converged=(i != 1)) for i, (n, c, m) in enumerate(zip(JUDGED_TRIPLE[False], seq(Hc, 1.5), seq(Hm, 1.5)))]
    assert {r["verdict"] for r in grid_convergence(unconverged, POINT) if r["id"] != "G6"} == {"MISS"}
    other = [fake(n, c, m) for n, c, m in zip((65, 129, 257), seq(Hc, 1.5), seq(Hm, 1.5))]
    assert {r["verdict"] for r in grid_convergence(other, POINT)} == {"RECORD"}          # not the judged triple
    assert sum(r["id"] == "G6" for r in grid_convergence(good, POINT)) == 3


def test_verdicts_of_the_domain_and_tolerance_sweeps():
    base = fake(65, 0.40, 0.28)
    near = fake(81, 0.40 * (1 + 0.5 * TOL_DOMAIN), 0.28 * (1 - 0.5 * TOL_DOMAIN))
    far = fake(81, 0.40 * (1 + 2 * TOL_DOMAIN), 0.28)
    short = fake(55, 0.39, 0.27)
    rows = domain_effect({3.5: short, 4.5: base, 6.0: near}, POINT)
    assert {(r["inlet_from"], r["verdict"]) for r in rows} == {(4.5, "PASS"), (3.5, "RECORD")}
    assert {r["verdict"] for r in domain_effect({3.5: short, 4.5: base, 6.0: far}, POINT) if r["inlet_from"] == 4.5} == {"PASS", "MISS"}
    t = {1e-5: fake(65, 0.41, 0.28), 1e-6: base, 1e-7: fake(65, 0.40 * (1 + 0.5 * TOL_RTOL), 0.28)}
    assert {(r["rtol_from"], r["verdict"]) for r in tolerance_effect(t, POINT, judged=True)} == {(1e-6, "PASS"), (1e-5, "RECORD")}
    assert {(r["rtol_from"], r["verdict"]) for r in tolerance_effect(t, POINT, judged=False)} == {(1e-6, "RECORD"), (1e-5, "RECORD")}
    assert {r["rtol_from"] for r in tolerance_effect({1e-6: base, 1e-7: t[1e-7]}, POINT, judged=True)} == {1e-6}        # no 1e-5 run: no such row
    t[1e-7] = fake(65, 0.40, 0.28, converged=False)
    assert {r["verdict"] for r in tolerance_effect(t, POINT, judged=True) if r["rtol_from"] == 1e-6} == {"MISS"}      # not converged at 1e-7
    loose = fake(81, 0.40, 0.28, err_load=10 * LOAD_TOL)                                              # load error above C0
    assert {r["verdict"] for r in domain_effect({3.5: short, 4.5: base, 6.0: loose}, POINT)
            if r["inlet_from"] == 4.5} == {"MISS"}


def test_one_C0_row_per_distinct_solve():
    """C0 per solve, a shared solve once; judged for the judged triples and pairs, RECORD for the rest; a failed one is a MISS."""
    point = [fake(n, 0.40, 0.28) for n in JUDGED_TRIPLE[False] + (257,)]
    line = [fake(n, 0.08, 0.07, converged=(n != 225)) for n in JUDGED_TRIPLE[True]]
    runs = {"point_grids": point, "line_grids": line,
            "point_inlets": {3.5: fake(55, 0.39, 0.27), 4.5: point[1], 6.0: fake(81, 0.40, 0.28)},
            "point_rtols": {65: {1e-5: fake(65, 0.41, 0.28), 1e-6: point[1], 1e-7: fake(65, 0.40, 0.28)},
                            129: {1e-6: point[2], 1e-7: fake(129, 0.40, 0.28)}},
            "line_rtols": {225: {1e-5: fake(225, 0.081, 0.07), 1e-6: line[1], 1e-7: fake(225, 0.08, 0.07)},
                           449: {1e-6: line[2], 1e-7: fake(449, 0.08, 0.07)}}}
    c0 = [r for r in check(runs) if r["id"] == "C0"]
    assert len(c0) == 4 + 3 + 2 + 3 + 3         # point and line grids, inlets 3.5 and 6, the 1e-5 and 1e-7 solves of 65 / 225, the 1e-7 of 129 / 449
    assert [r["verdict"] for r in c0].count("RECORD") == 6        # point 257, inlet 3.5, the 65 / 225 sweeps: 1e-5 and 1e-7 (x2 cases)
    judged_n = {(r["system"], r["n_x"]) for r in c0 if "rtol 1e-07" in r["sequence"] and r["verdict"] != "RECORD"}
    assert judged_n == {(POINT.name, 129), (LINE.name, 449)}      # G4 judged on the finest judged grids only (LC2-R1)
    assert [(r["n_x"], r["verdict"]) for r in c0 if r["verdict"] == "MISS"] == [(225, "MISS")]     # the unconverged line grid
    del runs["line_rtols"][449]
    with pytest.raises(ValueError, match="judged grid"):                                         # G4 never silently unjudged
        check(runs)


def test_one_small_solve_with_a_tolerance(tmp_path):
    """solve_case on the coarse point grid with rtol 1e-4 records that tolerance (no judgement on this grid)."""
    r = solve_case(POINT, 33, tmp_path, rtol=1e-4)
    assert r.converged and r.settings["rtol_pressure"] == r.settings["rtol_interference"] == 1e-4
    assert r.grid.X.shape[0] == 33


README = Path(__file__).resolve().parents[1] / "README.md"


def _criteria() -> tuple[str, dict]:
    """README section 6 as text and its table rows by id, each as its cells (the first is the id, the last the tolerance; a cell
    holding ``|...|`` in backticks is split, which moves neither)."""
    section = README.read_text(encoding="utf-8").split("## 6.")[1].split("## 7.")[0]
    rows = ([c.strip() for c in line.strip().strip("|").split("|")] for line in section.splitlines() if line.startswith("| "))
    return section, {cells[0]: cells for cells in rows}


def _e(x: float) -> str:
    """``1e-05`` as ``1e-5`` (how the README writes a tolerance)."""
    return f"{x:.0e}".replace("e-0", "e-")


def test_the_criteria_constants_are_the_readme_table():
    """LC2-R7: the tolerances, bands, grids and settings of ``check`` are the ones section 6 states (criteria fixed before the run)."""
    section, rows = _criteria()
    assert rows["C0"][-1].startswith(f"{_e(LOAD_TOL)} ")
    assert rows["G1"][-1] == f"{ORDER_BAND[0]} .. {ORDER_BAND[1]}"
    assert rows["G2"][-1].startswith(f"{100 * TOL_RICHARDSON:g} % ") and rows["G3"][-1].startswith(f"{100 * TOL_DOMAIN:g} % ")
    assert rows["G4"][-1].startswith(f"{100 * TOL_RTOL:g} % ")
    assert f"inlet {_JUDGED_INLETS[0]:g} to {_JUDGED_INLETS[1]:g}" in rows["G3"][1] and f"{INLETS[0]:g} -> {INLETS[1]:g} RECORD" in rows["G3"][-1]
    for n in JUDGED_TRIPLE.values():
        assert "-".join(map(str, n)) in section
    assert f"`rtol` {_e(_JUDGED_RTOLS[0])} to {_e(_JUDGED_RTOLS[1])}" in rows["G4"][1]
    assert f"point `n_x` {JUDGED_TRIPLE[False][-1]}, line {JUDGED_TRIPLE[True][-1]} x {N_Y}" in rows["G4"][1]


def test_the_figures_are_drawn_from_stored_records(tmp_path):
    """E4-E6 from synthetic run files (the sequences of ``run`` with fake films): drawn and indexed, nothing is solved."""
    from axisforge.outputs._format import write_records_csv
    from studies.references.v_numerical.v300_lubrication.v304_ehl_grid_convergence.study import N_X_RTOL, figures
    fix = lambda f, n: dict(sequence=f, system=(LINE if n > 100 else POINT).name, n_x=n, n_y=16, dX=6 / (n - 1), H_c=0.43 + 0.1 / n,
                            H_m=0.29 + 0.1 / n, set_rtol_pressure=1e-6, commit_design_studies="a" * 40, inlet_over_a=4.5)   # noqa: E731
    point = {n: fake(n, 0.43 + 0.1 / n, 0.29 + 0.1 / n) for n in (33, 65, 129)}
    line = {n: fake(n, 0.08 + 0.1 / n, 0.07) for n in (113, 225, 449)}
    runs = {"point_grids": list(point.values()), "line_grids": list(line.values()),
            "point_inlets": {3.5: fake(55, 0.42, 0.28), 4.5: point[65], 6.0: fake(81, 0.43, 0.29)},
            "point_rtols": {65: {1e-6: point[65], 1e-5: fake(65, 0.44, 0.29), 1e-7: fake(65, 0.43, 0.29)},
                            129: {1e-6: point[129], 1e-7: fake(129, 0.43, 0.29)}},
            "line_rtols": {225: {1e-6: line[225], 1e-5: fake(225, 0.09, 0.07), 1e-7: fake(225, 0.08, 0.07)},
                           449: {1e-6: line[449], 1e-7: fake(449, 0.08, 0.07)}}}
    solves = [fix("point_grid", n) for n in point] + [fix("line_grid", n) for n in line]
    solves += [dict(fix("point_inlet", n), inlet_over_a=i) for n, i in ((55, 3.56), (81, 6.0))]
    for key, by in (("point", runs["point_rtols"]), ("line", runs["line_rtols"])):
        for n, rs in by.items():
            solves += [dict(fix(f"{key}_rtol", n), set_rtol_pressure=t) for t in rs if t != 1e-6]
    write_records_csv(tmp_path / "v304_ehl.csv", solves)
    write_records_csv(tmp_path / "v304_check.csv", check(runs))
    assert N_X_RTOL == {False: (65, 129), True: (225, 449)}
    index = figures(tmp_path)
    assert [r["id"] for r in index] == ["E4", "E5", "E6"]
    assert all((tmp_path / r["file"]).exists() and r["caption"] for r in index)
