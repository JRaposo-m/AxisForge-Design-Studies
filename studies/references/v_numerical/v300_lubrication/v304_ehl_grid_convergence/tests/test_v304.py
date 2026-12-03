"""Fast tests of v304: Richardson, the verdict logic on fake sequences, the node counts of the sequences, one small solve."""
import math
from types import SimpleNamespace

import pytest

from studies.methods.l100_dry_contact import Grid, hertz
from studies.references.v_numerical.v300_lubrication.v304_ehl_grid_convergence import (
    LINE, POINT, check, grid_convergence, literature, richardson, system)
from studies.references.v_numerical.v300_lubrication.v304_ehl_grid_convergence.check import (
    INLETS, JUDGED_TRIPLE, LOAD_TOL, TOL_DOMAIN, TOL_RICHARDSON, TOL_RTOL, domain_effect, tolerance_effect)
from studies.references.v_numerical.v300_lubrication.v304_ehl_grid_convergence.study import N_X_INLETS, solve_case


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
    """3, 4.5 and 6 half-widths with the node counts study derives (49, 65, 81) share one dX."""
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
    assert (49, 65, 81) == tuple(math.ceil(i * per_node) + 16 + 1 for i in INLETS)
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
    rows = domain_effect({3.0: fake(49, 0.39, 0.27), 4.5: base, 6.0: near}, POINT)
    assert {(r["inlet_from"], r["verdict"]) for r in rows} == {(4.5, "PASS"), (3.0, "RECORD")}
    assert {r["verdict"] for r in domain_effect({3.0: fake(49, 0.39, 0.27), 4.5: base, 6.0: far}, POINT) if r["inlet_from"] == 4.5} == {"PASS", "MISS"}
    t = {1e-5: fake(65, 0.41, 0.28), 1e-6: base, 1e-7: fake(65, 0.40 * (1 + 0.5 * TOL_RTOL), 0.28)}
    assert {(r["rtol_from"], r["verdict"]) for r in tolerance_effect(t, POINT)} == {(1e-6, "PASS"), (1e-5, "RECORD")}
    t[1e-7] = fake(65, 0.40, 0.28, converged=False)
    assert {r["verdict"] for r in tolerance_effect(t, POINT) if r["rtol_from"] == 1e-6} == {"MISS"}      # not converged at 1e-7
    loose = fake(81, 0.40, 0.28, err_load=10 * LOAD_TOL)                                              # load error above C0
    assert {r["verdict"] for r in domain_effect({3.0: fake(49, 0.39, 0.27), 4.5: base, 6.0: loose}, POINT)
            if r["inlet_from"] == 4.5} == {"MISS"}


def test_one_C0_row_per_distinct_solve():
    """C0 per solve, a shared solve once; judged for the judged triples and pairs, RECORD for the rest; a failed one is a MISS."""
    point = [fake(n, 0.40, 0.28) for n in JUDGED_TRIPLE[False] + (257,)]
    line = [fake(n, 0.08, 0.07, converged=(n != 225)) for n in JUDGED_TRIPLE[True]]
    runs = {"point_grids": point, "line_grids": line,
            "point_inlets": {3.0: fake(49, 0.39, 0.27), 4.5: point[1], 6.0: fake(81, 0.40, 0.28)},
            "point_rtols": {1e-5: fake(65, 0.41, 0.28), 1e-6: point[1], 1e-7: fake(65, 0.40, 0.28)},
            "line_rtols": {1e-5: fake(225, 0.081, 0.07), 1e-6: line[1], 1e-7: fake(225, 0.08, 0.07)}}
    c0 = [r for r in check(runs) if r["id"] == "C0"]
    assert len(c0) == 4 + 3 + 2 + 2 + 2           # point and line grids, inlets 3 and 6, the 1e-5 and 1e-7 solves of each case
    assert [r["verdict"] for r in c0].count("RECORD") == 4        # point 257, inlet 3, rtol 1e-5 of the point and of the line
    assert [(r["n_x"], r["verdict"]) for r in c0 if r["verdict"] == "MISS"] == [(225, "MISS")]     # the unconverged line grid


def test_one_small_solve_with_a_tolerance(tmp_path):
    """solve_case on the coarse point grid with rtol 1e-4 records that tolerance (no judgement on this grid)."""
    r = solve_case(POINT, 33, tmp_path, rtol=1e-4)
    assert r.converged and r.settings["rtol_pressure"] == r.settings["rtol_interference"] == 1e-4
    assert r.grid.X.shape[0] == 33
