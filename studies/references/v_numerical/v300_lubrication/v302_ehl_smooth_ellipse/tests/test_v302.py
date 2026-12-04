"""Fast tests of v302: the printed groups, the ellipse scale, the verdict logic, one small solve through check, the rows."""
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from studies.methods.l100_dry_contact import Grid, hertz
from studies.methods.l100_dry_contact.hertz_tools import half_extents
from studies.references.r_analytical.r300_lubrication.r301_ehl_film_and_rheology import ellipse, groups
from studies.references.v_numerical.v300_lubrication.v302_ehl_smooth_ellipse import CASES, check, literature, printed_scales, system
from studies.references.v_numerical.v300_lubrication.v302_ehl_smooth_ellipse.check import JUDGED_N_X, LOAD_TOL, REFERENCE_LEVEL, TOL_HC, TOL_HM
from studies.references.v_numerical.v300_lubrication.v302_ehl_smooth_ellipse.study import solve_case

LOOSE = {"rtol_pressure": 1e-4, "rtol_interference": 1e-4}          # speed, not accuracy


@pytest.mark.parametrize("key", list(CASES))
def test_the_printed_inputs_give_the_printed_groups(key):
    """M and L of Table 1 (printed from the inputs, 4 digits); alpha_bar within the paper's own Hertz fit (0.3 %)."""
    case = CASES[key]
    ct = system(case, JUDGED_N_X).contact
    g = groups(u_mean_m_per_s=case.u_mean, eta0_Pa_s=case.eta0, E_prime_Pa=case.E / (1 - case.nu**2), R_x_m=case.R_x,
               alpha_per_Pa=case.alpha, load_N=case.F)
    assert g["M"] == pytest.approx(literature.printed(key, "M"), rel=1e-4) and g["L"] == pytest.approx(literature.printed(key, "L"), rel=1e-3)
    assert ct.geometry.psi == 0.0
    hz = hertz(ct.geometry, ct.load, ct.materials)
    assert case.alpha * hz.p0_Pa == pytest.approx(literature.printed(key, "alpha_bar"), rel=5e-3)


@pytest.mark.parametrize("key", list(CASES))
def test_the_ellipse_scale_and_the_published_grid(key):
    """Rolling along the short axis: a_x / a_y is Nijenbanning's kappa(D); the domain is X -2.5..1.5, Y -8..8 in a_x at dX 1/32."""
    case = CASES[key]
    ct, fluid, grid_args = system(case, JUDGED_N_X)
    hz = hertz(ct.geometry, ct.load, ct.materials)
    a_x, a_y = half_extents(hz, hz.psi, 0.0)
    assert a_x / a_y == pytest.approx(ellipse(case.D)["kappa"], rel=1e-6)
    grid = Grid.around(ct.geometry, hz, **grid_args)
    assert grid.X.shape[0] == JUDGED_N_X and grid.h / a_x == pytest.approx(4.0 / 128, rel=1e-3)
    assert grid.Y.max() >= 8 * a_x - grid.h and grid.Y.min() <= -8 * a_x + grid.h and grid.Y.max() < 8 * a_x + 2 * grid.h
    assert -grid.X.min() / a_x >= 2.5 and grid.X.max() / a_x >= 1.5
    # similarity: p_h of the scaled contact is the printed contact's
    R_p, a_p = printed_scales(case)
    assert R_p == case.R_x and a_p > a_x
    printed_ct = system(case, 33).contact
    assert hertz(printed_ct.geometry, printed_ct.load, printed_ct.materials).p0_Pa == pytest.approx(hz.p0_Pa, rel=1e-9)
    assert fluid["u_mean_m_per_s"] > 0


def test_the_published_rows():
    assert literature.films("A", REFERENCE_LEVEL) == {"h_min": 1.257, "h_cen": 1.430} == {k: v for k, v in literature.films("A", "8").items()}
    assert literature.level_of(129) == "7" and literature.level_of(257) == "8" and literature.level_of(113) is None
    assert literature.printed("B", "M") == 1000 and all(r["printed_page"] for r in literature.rows())


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """Case A on the coarse level-5 grid n_x 33 (a few seconds)."""
    return solve_case(CASES["A"], 33, tmp_path_factory.mktemp("v302"), settings=LOOSE)


def test_check_of_a_small_solve_is_record_off_the_judged_grid(small):
    rows = {r["id"]: r for r in check(small, CASES["A"])}
    assert {"C0", "C1", "C2", "I1", "S1", "S2", "K1", "K2", "F1"} <= set(rows)
    assert all(r["verdict"] == "RECORD" for r in rows.values()) and rows["C0"]["converged"]
    R_x, a_x = printed_scales(CASES["A"])
    assert rows["C1"]["reference"] == pytest.approx(1.430e-6 * R_x / a_x**2) and rows["S1"]["reference"] == pytest.approx(1.364e-6 * R_x / a_x**2)


def test_verdicts_on_the_judged_grid(small):
    """A film 1 % from level 8 passes, 4 % misses C1 (3 %), 4 % passes C2 (5 %), a load error fails C0."""
    case = CASES["A"]
    R_x, a_x = printed_scales(case)
    Hc, Hm = 1.430e-6 * R_x / a_x**2, 1.257e-6 * R_x / a_x**2
    grid = SimpleNamespace(X=np.zeros((JUDGED_N_X, 514)), h=small.grid.h)

    def verdicts(**kw):
        return {r["id"]: r["verdict"] for r in check(dataclasses.replace(small, grid=grid, **{"err_load": 1e-7, "converged": True, **kw}), case)}

    assert [verdicts(H_c=Hc * 1.01, H_m=Hm * 0.99)[i] for i in ("C0", "C1", "C2")] == ["PASS"] * 3
    bad = verdicts(H_c=Hc * (1 + 4 / 3 * TOL_HC), H_m=Hm * (1 - 0.8 * TOL_HM), err_load=2 * LOAD_TOL)
    assert [bad[i] for i in ("C0", "C1", "C2")] == ["MISS", "MISS", "PASS"]


def test_a_line_contact_is_refused(small):
    line = dataclasses.replace(small, contact=SimpleNamespace(geometry=SimpleNamespace(line=True)))
    with pytest.raises(ValueError):
        check(line, CASES["A"])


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
    assert rows["C1"][-1] == f"{100 * TOL_HC:g} %" and rows["C2"][-1] == f"{100 * TOL_HM:g} %"
    assert f"`n_x` {JUDGED_N_X}" in section and f"level {REFERENCE_LEVEL}" in rows["C1"][2]


def test_the_run_stores_fields_and_draws_its_figures(tmp_path):
    """LC2-R10 on a small grid (33 nodes, no judged run): fields stored, E1-E4 drawn from the stored results and indexed."""
    from studies.references.v_numerical.v300_lubrication.v302_ehl_smooth_ellipse.study import figures, run
    run(tmp_path, grids=(33,))
    assert len(list((tmp_path / "fields").iterdir())) == len(CASES)
    index = figures(tmp_path, n_x=33)
    assert [r["id"] for r in index] == ["E1", "E2", "E3", "E2", "E3", "E4"]
    assert all((tmp_path / r["file"]).exists() and r["caption"] for r in index)
