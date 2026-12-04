"""Fast tests of v303: the systems reproduce the printed groups, one small strip solve through check, the verdict logic, the rows."""
import dataclasses
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from studies.methods.l100_dry_contact import Grid, hertz
from studies.references.r_analytical.r300_lubrication.r301_ehl_film_and_rheology import groups
from studies.references.v_numerical.v300_lubrication.v303_ehl_smooth_line import CASES, check, literature, system
from studies.references.v_numerical.v300_lubrication.v303_ehl_smooth_line.check import (
    JUDGED_N_X, JUDGED_N_Y, LOAD_TOL, REFERENCE_N_X, TOL_HC, TOL_HM, TOL_UNIFORM)
from studies.references.v_numerical.v300_lubrication.v303_ehl_smooth_line.study import solve_case

LOOSE = {"rtol_pressure": 1e-4, "rtol_interference": 1e-4}          # speed, not accuracy


@pytest.mark.parametrize("name", list(CASES))
def test_the_system_has_the_printed_groups_and_the_published_node_count(name):
    """M, L, p_h 1.05 GPa of the book; the book's level 6 spacing (449 nodes over -4..1.5); the strip has n_y nodes."""
    case = CASES[name]
    ct, fluid, grid_args = system(case, JUDGED_N_X, JUDGED_N_Y)
    hz = hertz(ct.geometry, ct.load, ct.materials)
    R_x = 1.0 / (ct.geometry.kappa_max / 1e-3)
    g = groups(u_mean_m_per_s=fluid["u_mean_m_per_s"], eta0_Pa_s=case.eta0, E_prime_Pa=2.0 * hz.E_star_Pa, R_x_m=R_x,
               alpha_per_Pa=case.alpha, w_N_per_m=ct.load)
    assert g["M"] == pytest.approx(20.0, rel=1e-9) and g["L"] == pytest.approx(10.0, rel=1e-9)
    assert g["G"] == pytest.approx(4730, rel=2e-3) and g["U_mean"] == pytest.approx(1e-11, rel=1e-9)
    assert hz.p0_Pa == pytest.approx(literature.printed(case.published, case=case.published_case, quantity="p_h"), abs=5e6)
    assert ct.geometry.line and ct.kind == "LineContact"
    grid = Grid.around(ct.geometry, hz, **grid_args)
    assert grid.X.shape == (JUDGED_N_X, JUDGED_N_Y) and grid.h / hz.b_m == pytest.approx(5.5 / 448, rel=2e-3)


def test_the_published_rows_have_the_converged_reference_and_the_judged_level():
    for density in ("D-H", "incompressible"):
        book = literature.films("VennerBos1994_line", case="line_M20", density=density)
        assert {(REFERENCE_N_X, "H_c"), (REFERENCE_N_X, "H_m"), (JUDGED_N_X, "H_c")} <= set(book)
    dh = literature.films("VennerBos1994_line", case="line_M20", density="D-H")
    assert book[REFERENCE_N_X, "H_c"] == 9.923e-2 and dh[REFERENCE_N_X, "H_c"] == 8.401e-2 and dh[REFERENCE_N_X, "H_m"] == 7.364e-2
    assert (JUDGED_N_X, "H_m") not in dh                          # D-H H_m level 6 is a misprint (LP-05)
    assert all(r["printed_page"] for r in literature.rows("VennerBos1994_line"))


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """The D-H line on the book's level 4 (113 nodes along rolling, 8 along the strip): a few seconds."""
    return solve_case(CASES["VB1994_line_M20_dh"], 113, 8, tmp_path_factory.mktemp("v303"), settings=LOOSE)


def test_check_of_a_small_solve_is_record_off_the_judged_grid(small):
    rows = {r["id"]: r for r in check(small, CASES["VB1994_line_M20_dh"])}
    assert {"C0", "C1", "C2", "C3", "I2", "F1", "F2"} <= set(rows) and "S1" not in rows     # the book has no 113-node level
    assert all(r["verdict"] == "RECORD" for r in rows.values()) and rows["C0"]["converged"]
    assert rows["C1"]["reference"] == 8.401e-2 and rows["C3"]["measured"] < TOL_UNIFORM and rows["I2"]["rel_err"] == pytest.approx(0.0, abs=1e-3)
    assert rows["F1"]["reference"] > 0 and rows["F2"]["reference"] > 0


def test_verdicts_on_the_judged_grid(small):
    """0.5 % from the book passes, 2.5 % misses C1; H_m 2.5 % passes; a nonuniform strip or a load error fails."""
    case = CASES["VB1994_line_M20_dh"]
    book = literature.films("VennerBos1994_line", case="line_M20", density="D-H")
    grid = SimpleNamespace(X=np.zeros((JUDGED_N_X, JUDGED_N_Y)), h=small.grid.h, length_y_m=small.grid.length_y_m)

    def verdicts(**kw):
        fake = dataclasses.replace(small, grid=grid, **{"err_load": 1e-7, "converged": True, **kw})
        return {r["id"]: r["verdict"] for r in check(fake, case)}

    good = verdicts(H_c=book[REFERENCE_N_X, "H_c"] * 1.005, H_m=book[REFERENCE_N_X, "H_m"] * (1 + 0.9 * TOL_HM))
    assert (good["C0"], good["C1"], good["C2"], good["C3"]) == ("PASS", "PASS", "PASS", "PASS")
    bad = verdicts(H_c=book[REFERENCE_N_X, "H_c"] * (1 + 1.25 * TOL_HC), H_m=book[REFERENCE_N_X, "H_m"], err_load=2 * LOAD_TOL,
                   p=small.p * (1 + 0.0) + np.tile(np.linspace(0, 3 * TOL_UNIFORM * small.hertz.p0_Pa, small.p.shape[1]), (small.p.shape[0], 1)))
    assert (bad["C0"], bad["C1"], bad["C2"], bad["C3"]) == ("MISS", "MISS", "PASS", "MISS")


def test_a_point_contact_is_refused(small):
    point = dataclasses.replace(small, contact=SimpleNamespace(geometry=SimpleNamespace(line=False)))
    with pytest.raises(ValueError):
        check(point, CASES["VB1994_line_M20_dh"])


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
    """LC2-R7: the tolerances and the judged grid of ``check`` are the ones section 6 states (criteria fixed before the run)."""
    section, rows = _criteria()
    assert rows["C0"][-1].startswith(f"{_e(LOAD_TOL)} ") and rows["C3"][-1].startswith(f"{_e(TOL_UNIFORM)} ")
    assert rows["C1"][-1] == f"{100 * TOL_HC:g} %" and rows["C2"][-1] == f"{100 * TOL_HM:g} %"
    assert rows["C4"][-1] == f"{100 * TOL_HC:g} %, {100 * TOL_HM:g} %"
    assert f"{JUDGED_N_X} x {JUDGED_N_Y}" in section and f"{REFERENCE_N_X} nodes" in section


def test_the_run_stores_fields_and_draws_its_figures(tmp_path):
    """LC2-R10 on a small grid (33 x 8 nodes, no judged run): fields stored, E1L per case and E4 drawn from the stored results."""
    from studies.references.v_numerical.v300_lubrication.v303_ehl_smooth_line.study import figures, run
    run(tmp_path, grids=((33, 8),))
    assert len(list((tmp_path / "fields").iterdir())) == len(CASES)
    index = figures(tmp_path, grid=(33, 8))
    assert [r["id"] for r in index] == ["E1L"] * len(CASES) + ["E4"]
    assert all((tmp_path / r["file"]).exists() and r["caption"] for r in index)
