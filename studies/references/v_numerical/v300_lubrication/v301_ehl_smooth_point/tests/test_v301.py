"""Fast tests of v301: the systems reproduce the printed groups, one small solve through check, the verdict logic, the rows."""
import dataclasses
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from studies.methods.l100_dry_contact import Grid, hertz
from studies.references.r_analytical.r300_lubrication.r301_ehl_film_and_rheology import groups
from studies.references.v_numerical.v300_lubrication.v301_ehl_smooth_point import CASES, check, literature, system
from studies.references.v_numerical.v300_lubrication.v301_ehl_smooth_point.check import JUDGED_N_X, LOAD_TOL, TOL_FILM
from studies.references.v_numerical.v300_lubrication.v301_ehl_smooth_point.study import solve_case

LOOSE = {"rtol_pressure": 1e-4, "rtol_interference": 1e-4}          # speed, not accuracy


@pytest.mark.parametrize("name", list(CASES))
def test_the_system_has_the_printed_groups_and_the_published_node_count(name):
    """M, L of the dimensional inputs; alpha_bar and p_h of the book; exactly the book's dX, the contact centre on a node."""
    case = CASES[name]
    ct, fluid, grid_args = system(case, 129)
    hz = hertz(ct.geometry, ct.load, ct.materials)
    R_x = 1.0 / (ct.geometry.kappa_max / 1e-3)
    g = groups(u_mean_m_per_s=fluid["u_mean_m_per_s"], eta0_Pa_s=case.eta0, E_prime_Pa=2.0 * hz.E_star_Pa, R_x_m=R_x,
               alpha_per_Pa=case.alpha, load_N=ct.load)
    assert g["M"] == pytest.approx(case.M, rel=1e-9) and g["L"] == pytest.approx(case.L, rel=1e-9)
    assert case.alpha * hz.p0_Pa == pytest.approx(case.L / math.pi * (1.5 * case.M) ** (1 / 3), rel=1e-9)
    grid = Grid.around(ct.geometry, hz, **grid_args)
    assert grid.X.shape[0] == 129 and grid.h / hz.b_m == pytest.approx((6.0 if case.span_x[0] == 4.5 else 4.0) / 128, rel=1e-3)
    assert fluid["viscosity"](pressure=np.array([0.0]))[0] == pytest.approx(case.eta0, rel=1e-9)


def test_the_printed_inputs_of_the_judged_cases_are_reproduced():
    for name in ("VL2000_M20_roelands", "VL2000_M200_barus"):
        case = CASES[name]
        ct, _, _ = system(case, 129)
        p_h = hertz(ct.geometry, ct.load, ct.materials).p0_Pa
        assert case.alpha * p_h == pytest.approx(literature.printed(case.published, case=case.published_case, quantity="alpha_bar"), abs=0.005)
        assert p_h == pytest.approx(literature.printed(case.published, case=case.published_case, quantity="p_h"), abs=5e6)


def test_the_published_rows_have_the_judged_grid_and_pages():
    for name, case in CASES.items():
        book = literature.films(case.published, case=case.published_case, density="D-H" if case.compressible else "incompressible")
        assert {(JUDGED_N_X, "H_c"), (JUDGED_N_X, "H_m")} <= set(book), name
    assert all(r["printed_page"] for r in literature.rows("VennerLubrecht2000_circular"))
    # the Venner-Bos Table 3 level 3 incompressible H_c is a printed misprint: not offered
    assert (33, "H_c") not in literature.films("VennerBos1994_circular_M50", case="M50", density="incompressible")


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """VL2000 case 1, Roelands + D-H, on the coarse book grid n_x 33 (a few seconds)."""
    return solve_case(CASES["VL2000_M20_roelands"], 33, tmp_path_factory.mktemp("v301"), settings=LOOSE)


def test_check_of_a_small_solve_is_record_off_the_judged_grid(small):
    rows = {r["id"]: r for r in check(small, CASES["VL2000_M20_roelands"])}
    assert {"C0", "C1", "C2", "I1", "I2", "F1", "F2", "F3", "F4"} <= set(rows)
    assert all(r["verdict"] == "RECORD" for r in rows.values()) and rows["C0"]["converged"]
    assert rows["C1"]["reference"] == 0.38174 and rows["C2"]["reference"] == 0.26291     # book 32 x 32, Table 6.14
    assert rows["I1"]["rel_err"] == pytest.approx(0.0, abs=1e-3) and min(rows[i]["reference"] for i in ("F1", "F2", "F3", "F4")) > 0


def test_verdicts_on_the_judged_grid(small):
    """A film 0.5 % from the book passes, 1.5 % misses; a load error above 1e-5 fails C0; a VB case is never judged."""
    case = CASES["VL2000_M20_roelands"]
    book = literature.films(case.published, case=case.published_case, density="D-H")
    grid = SimpleNamespace(X=np.zeros((JUDGED_N_X, 130)), h=small.grid.h)

    def verdicts(case_, **kw):
        fake = dataclasses.replace(small, grid=grid, **kw)
        return {r["id"]: r["verdict"] for r in check(fake, case_)}

    good = verdicts(case, H_c=book[129, "H_c"] * 1.005, H_m=book[129, "H_m"] * 0.995, err_load=1e-7, converged=True)
    assert (good["C0"], good["C1"], good["C2"]) == ("PASS", "PASS", "PASS")
    bad = verdicts(case, H_c=book[129, "H_c"] * (1 + 1.5 * TOL_FILM), H_m=book[129, "H_m"], err_load=2 * LOAD_TOL, converged=True)
    assert (bad["C0"], bad["C1"], bad["C2"]) == ("MISS", "MISS", "PASS")
    vb = CASES["VB1994_M50_roelands_dh"]
    assert set(verdicts(vb, H_c=0.2, H_m=0.1, err_load=0.0).values()) == {"RECORD"}


def test_a_line_contact_is_refused(small):
    line = dataclasses.replace(small, contact=SimpleNamespace(geometry=SimpleNamespace(line=True)))
    with pytest.raises(ValueError):
        check(line, CASES["VL2000_M20_roelands"])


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
    assert rows["C0"][-1].startswith(f"{_e(LOAD_TOL)} ")
    assert rows["C1"][-1].startswith(f"{100 * TOL_FILM:g} % ") and rows["C2"][-1] == f"{100 * TOL_FILM:g} %"
    assert f"`n_x` {JUDGED_N_X}" in section


def test_the_run_stores_fields_and_draws_its_figures(tmp_path):
    """LC2-R10 on a small grid (33 nodes, no judged run): ``run`` stores the P and H field of every solve, ``figures`` draws E1-E4 from
    the stored results and indexes them."""
    from studies.references.v_numerical.v300_lubrication.v301_ehl_smooth_point.study import figures, run
    names = ["VL2000_M20_barus", "VL2000_M20_roelands"]
    run(tmp_path, grids=(33,), cases=names)
    assert {p.name for p in (tmp_path / "fields").iterdir()} == {f"{n}_n33.npz" for n in names}
    index = figures(tmp_path, n_x=33)
    assert [r["id"] for r in index] == ["E1", "E2", "E3", "E2", "E3", "E4"]
    assert all((tmp_path / r["file"]).exists() and r["caption"] for r in index) and (tmp_path / "figures.csv").exists()
