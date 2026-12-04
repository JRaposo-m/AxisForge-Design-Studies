"""The EHL figure functions and the README writer of ``studies/outputs/l300_lubrication``, on one small solve (a 34 x 50 grid, a few
seconds) and on synthetic records: they run, write PNG and PDF, and read only stored fields and records (never the solver)."""
import math

import numpy as np
import pytest
import slippy.contact as c
from axisforge.outputs._format import write_records_csv

from studies.methods.l100_dry_contact import Grid, contact_of, hertz
from studies.methods.l300_lubrication import SPAN_EHL, read_field, solve_ehl, write_field
from studies.outputs.l300_lubrication.plots import ehl as plots
from studies.outputs.l300_lubrication.reports.readme import END, START, readme_results, write_readme_results

R, LOAD, U_MEAN, E, NU = 0.01905, 800.0, 4.0, 200e9, 0.3        # SlipPY's mixed-lubrication example
ETA0, P0, Z, RHO0 = 0.096, 1 / 5.1e-9, 0.68, 872.0


@pytest.fixture(scope="module")
def field(tmp_path_factory):
    ct = contact_of(R, math.inf, LOAD, E=E, nu=NU, label="fig_ball")
    hz = hertz(ct.geometry, ct.load, ct.materials)
    grid = Grid.around(ct.geometry, hz, h=2.0**-14, span_x=SPAN_EHL, span_y=3.0)
    r = solve_ehl(ct, grid, c.lubricant_models.roelands(ETA0, P0, Z), c.lubricant_models.dowson_higginson(RHO0), eta_ref=ETA0,
                  rho_ref=RHO0, u_mean_m_per_s=U_MEAN, output_dir=tmp_path_factory.mktemp("slippy"), hertz_result=hz,
                  settings={"rtol_pressure": 1e-4, "rtol_interference": 1e-4})
    return read_field(write_field(r, tmp_path_factory.mktemp("fields") / "f.npz"))


def _written(path):
    assert path.suffix == ".png" and path.stat().st_size > 5000 and path.with_suffix(".pdf").exists()


def test_the_field_figures_draw_a_stored_field(field, tmp_path):
    """E1, E2, E3 from a stored field; two variants (line styles) in E1."""
    other = {**field, "P": 0.9 * field["P"]}
    _written(plots.profiles({"a": field, "b": other}, tmp_path, "t", variant="x"))
    _written(plots.film_map(field, tmp_path, "t", delta_H=0.05))
    _written(plots.surfaces(field, tmp_path, "t"))
    assert (tmp_path / "t_ehl_profiles_x.png").exists() and (tmp_path / "t_ehl_film_map.png").exists()


def test_the_line_profile_draws_a_line_field(tmp_path):
    """E1L on a synthetic line field (P = Hertz, a flat film with an exit constriction)."""
    X = np.linspace(-4.5, 1.5, 97)[:, None] * np.ones((1, 4))
    Y = np.linspace(-1, 1, 4)[None, :] * np.ones((97, 1))
    H = 0.1 + 0.05 * X**2 - 0.02 * np.exp(-(X - 0.9) ** 2 / 0.02)
    f = {"X": X, "Y": Y, "P": np.sqrt(np.clip(1 - X**2, 0, None)), "H": H, "a_y_over_a_x": math.nan}
    _written(plots.line_profile(f, tmp_path, "t"))


def test_the_record_figures_draw_records(tmp_path):
    """E4, E5, E6 on synthetic check and solve records: filled and open markers, the convergence table, the two settings panels."""
    rows = [{"system": "s", "id": "C1", "quantity": "H_c", "rel_err": 0.004, "tol": 0.01, "verdict": "PASS"},
            {"system": "s", "id": "C2", "quantity": "H_m", "rel_err": -0.02, "tol": 0.01, "verdict": "MISS"},
            {"system": "s", "id": "F1", "quantity": "H_c", "rel_err": -0.09, "tol": math.nan, "verdict": "RECORD"},
            {"system": "s", "id": "C0", "quantity": "err_load", "rel_err": 1e-7, "tol": 1e-5, "verdict": "PASS"}]
    _written(plots.against_reference(rows, tmp_path, "t"))
    no_limit = {"system": "s", "id": "G2", "quantity": "H_c", "rel_err": math.nan, "tol": 0.01, "verdict": "MISS"}
    _written(plots.against_reference([no_limit], tmp_path, "t", variant="nolimit"))        # a judged MISS without a value is kept
    with pytest.raises(ValueError):
        plots.against_reference(rows[3:], tmp_path, "t", ids=("G2",))
    levels = [{"n_x": n, "dX": 6 / (n - 1), "H_c": 0.43 + 0.1 / n, "H_m": 0.29 + 0.1 / n} for n in (33, 65, 129)]
    _written(plots.grid_convergence({"point": levels, "line": levels}, tmp_path, "t", tol=0.01))
    rtol = [{"rtol": t, "H_c": 0.43 * (1 + 0.01 * t / 1e-5), "H_m": 0.29} for t in (1e-5, 1e-6, 1e-7)]
    inlet = [{"inlet": i, "H_c": 0.43 * (1 - 0.002 * (4.5 - i)), "H_m": 0.29} for i in (3.5, 4.5, 6.0)]
    _written(plots.settings({"point 65": rtol, "point 129": rtol[1:]}, inlet, tmp_path, "t", judged_rtol=1e-6, judged_inlet=4.5))
    _written(plots.settings({"point 65": rtol}, [], tmp_path, "t", judged_rtol=1e-6, judged_inlet=4.5, variant="one"))


def _run_files(folder, commit):
    solves = [{"system": "s", "n_x": 33, "n_y": 50, "converged": True, "set_rtol_pressure": 1e-6, "set_rtol_interference": 1e-6,
               "set_max_it_pressure": 30000, "commit_design_studies": commit, "commit_axisforge": "b" * 40, "commit_slippy": "c" * 40}]
    checks = [{"system": "s", "id": "C1", "quantity": "H_c", "n_x": 33, "n_y": 50, "measured": 0.5, "reference": 0.49,
               "rel_err": 0.0204, "tol": 0.01, "verdict": "MISS"},
              {"system": "s", "id": "F1", "quantity": "H_c", "n_x": 33, "n_y": 50, "measured": 0.5, "reference": 0.55, "rel_err": -0.09,
               "tol": math.nan, "verdict": "RECORD"},
              {"system": "s", "id": "G4", "quantity": "H_c", "n_x": 129, "rtol_from": 1e-5, "rtol_to": 1e-6, "measured": 0.5,
               "reference": 0.5, "rel_err": 0.0, "tol": 0.001, "verdict": "RECORD"},
              {"system": "s", "id": "G1", "quantity": "H_c", "n_x": 129, "grids": "33-65-129", "measured": 1.5, "reference": 1.0,
               "rel_err": 0.5, "tol": math.nan, "verdict": "RECORD"}]
    write_records_csv(folder / "t_ehl.csv", solves)
    write_records_csv(folder / "t_check.csv", checks)
    write_records_csv(folder / "figures.csv", [{"id": "E4", "file": "t_ehl_against_reference.png", "caption": "A caption."}])


def test_section_9_is_generated_from_a_clean_run_only(tmp_path):
    """The writer fills the marked block from the run's CSVs and refuses a dirty commit or a missing run."""
    readme = tmp_path / "README.md"
    readme.write_text(f"## 9. Result\n{START}\nNot run.\n{END}\n", encoding="utf-8")
    _run_files(tmp_path, "a" * 40 + "+dirty")
    with pytest.raises(RuntimeError, match="clean commit"):
        write_readme_results(tmp_path, readme, "t")
    assert "Not run." in readme.read_text(encoding="utf-8")
    _run_files(tmp_path, "a" * 40)
    write_readme_results(tmp_path, readme, "t")
    text = readme.read_text(encoding="utf-8")
    assert "Not run." not in text and text.startswith("## 9. Result") and text.rstrip().endswith(END)
    assert "design-studies `aaaaaaa`" in text and "1 PASS" not in text and "1 MISS of 1 judged; 3 RECORD" in text
    assert "| s | C1 | H_c | 33 x 50 |  | 0.5 | 0.49 | +2.040 | 1 | MISS |" in text
    assert "| s | G4 | H_c | 129 | rtol 1e-05 -> 1e-06 |" in text and "| s | G1 | H_c | 129 | 33-65-129 |" in text    # sweep rows told apart and "**E4** `t_ehl_against_reference.png`: A caption." in text
    assert readme_results(tmp_path, "t") == text[text.index(START) + len(START) + 1:text.index(END)]
    with pytest.raises(RuntimeError, match="run the study first"):
        readme_results(tmp_path / "none", "t")
