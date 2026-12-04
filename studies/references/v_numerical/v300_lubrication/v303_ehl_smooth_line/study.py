"""Run of v303: each line case solved on the judged strip grid (and, with options, finer grids and strip widths) and checked.

``python -m studies.references.v_numerical.v300_lubrication.v303_ehl_smooth_line.study [--fine] [--widths] [--figures | --readme]`` writes into
``results/`` (git-ignored): ``v303_ehl.csv`` (one ``EhlResult.record()`` per solve) and ``v303_check.csv``. The judged grid is 449
nodes along rolling by 16 along the strip (about 2 minutes per case); ``--fine`` adds 897 x 16 and ``--widths`` the strip widths
8 and 32 at 449 nodes (RECORD). A solve that does not converge is recorded, not raised (C0 then fails).
"""
from __future__ import annotations

import sys
from pathlib import Path

import slippy
from axisforge.outputs._format import format_table, read_records_csv, write_records_csv

from studies.methods.l100_dry_contact import Grid, hertz
from studies.methods.l300_lubrication import read_field, solve_ehl, write_field
from studies.outputs.l300_lubrication.plots import ehl as plots
from studies.outputs.l300_lubrication.reports.readme import TEXT_FIELDS, write_readme_results

from .check import JUDGED_N_X, JUDGED_N_Y, check
from .construction import CASES, LineCase, system

RESULTS = Path(__file__).resolve().parent / "results"
README = Path(__file__).resolve().parent / "README.md"
GRIDS = ((JUDGED_N_X, JUDGED_N_Y),)               # (n_x, n_y): judged
FINE_GRIDS = ((897, 16),)                          # RECORD (C5 level)
WIDTH_GRIDS = ((JUDGED_N_X, 8), (JUDGED_N_X, 32))  # RECORD (C7: the strip width)
COLUMNS = (("system", "system", "s"), ("n_x", "n_x", ".0f"), ("n_y", "n_y", ".0f"), ("id", "id", "s"), ("quantity", "q", "s"),
           ("measured", "SlipPY", ".5g"), ("reference", "reference", ".5g"), ("rel_err", "err [%]", "+.3f", 100.0),
           ("tol", "tol [%]", ".2f", 100.0), ("verdict", "verdict", "s"))


def solve_case(case: LineCase, n_x: int, n_y: int, output_dir, **kwargs):
    """One EHL solve of ``case`` on ``n_x`` x ``n_y`` nodes (``solve_ehl``; ``on_fail="record"`` unless given)."""
    contact, fluid, grid_args = system(case, n_x, n_y)
    hz = hertz(contact.geometry, contact.load, contact.materials)
    grid = Grid.around(contact.geometry, hz, **grid_args)
    return solve_ehl(contact, grid, output_dir=output_dir, hertz_result=hz, **fluid, **{"on_fail": "record", **kwargs})


def run(results=RESULTS, *, grids=GRIDS, cases=None) -> dict:
    """Solve and check every case on every grid; write and return the records."""
    slippy.FFTW_FLAGS = ("FFTW_ESTIMATE",)          # a fixed planner: the run is reproducible (SlipPY CA-03)
    results = Path(results)
    solves, checks = [], []
    for name in cases or CASES:
        for n_x, n_y in grids:
            result = solve_case(CASES[name], n_x, n_y, results / "slippy")
            solves.append({"system": name, **result.record()})
            write_field(result, results / "fields" / f"{name}_n{n_x}x{n_y}.npz")
            checks += check(result, CASES[name])
    results.mkdir(parents=True, exist_ok=True)
    write_records_csv(results / "v303_ehl.csv", solves)
    write_records_csv(results / "v303_check.csv", checks)
    return {"ehl": solves, "check": checks}


def _tail(s: dict) -> str:
    """The caption end shared by every figure: grid, tolerance and commit of the solve record ``s``."""
    return (f"Grid {s['n_x']:.0f} x {s['n_y']:.0f} nodes, rtol {s['set_rtol_pressure']:g}, "
            f"design-studies {s['commit_design_studies'][:7]}.")


def figures(results=RESULTS, grid: tuple[int, int] = (JUDGED_N_X, JUDGED_N_Y)) -> list[dict]:
    """Draw E1L and E4 of the stored results (``studies.outputs.l300_lubrication.plots.ehl``; no solve) and index them in ``figures.csv``.

    E1L the line profile of each case on the judged grid (P and H against X, H zoomed on the centre and the exit constriction);
    E4 relative errors against the book. Returns the index rows (``id``, ``file``, ``caption``). Refuses a field whose commits are
    not those of its solve record (a field of another run).
    """
    results = Path(results)
    solves = read_records_csv(results / "v303_ehl.csv", TEXT_FIELDS)
    checks = read_records_csv(results / "v303_check.csv", TEXT_FIELDS)
    index = []
    for s in (s for s in solves if (s["n_x"], s["n_y"]) == grid):
        case = CASES[s["system"]]
        f = read_field(results / "fields" / f"{case.name}_n{grid[0]}x{grid[1]}.npz")
        if any(f[f"commit_{k}"] != s[f"commit_{k}"] for k in ("design_studies", "axisforge", "slippy")):
            raise RuntimeError(f"{results}: the field of {case.name} does not come from the run of v303_ehl.csv; run the study again")
        path = plots.line_profile(f, results, "v303", variant=case.name)
        index.append({"id": "E1L", "file": path.name, "caption": f"Line contact, M {case.M:g}, L {case.L:g}, Roelands, "
                      f"{'Dowson-Higginson' if case.compressible else 'incompressible'}: (a) P (left axis) and H (right axis) against X, "
                      f"dotted: Hertz pressure; (b) H zoomed on the central region and the exit constriction. " + _tail(s)})
    path = plots.against_reference(checks, results, "v303")
    index.append({"id": "E4", "file": path.name, "caption": "Relative error of each compared quantity against its reference; shaded: "
                  "tolerance, filled: judged, open: RECORD. " + _tail(solves[0])})
    write_records_csv(results / "figures.csv", index)
    return index


def summary(rows: list[dict]) -> str:
    judged = [r for r in rows if r["verdict"] != "RECORD"]
    return (f"v303: {sum(r['verdict'] == 'PASS' for r in judged)} PASS, {sum(r['verdict'] == 'MISS' for r in judged)} "
            f"MISS of {len(judged)} judged; {len(rows) - len(judged)} RECORD")


if __name__ == "__main__":
    if "--readme" in sys.argv:                      # README section 9 from the stored run (a clean committed run only)
        print(write_readme_results(RESULTS, README, "v303"))
    elif "--figures" in sys.argv:                   # the figures again from the stored results
        figures()
    else:
        out = run(grids=GRIDS + (FINE_GRIDS if "--fine" in sys.argv else ()) + (WIDTH_GRIDS if "--widths" in sys.argv else ()))
        print(format_table(COLUMNS, out["check"]))
        print(summary(out["check"]))
        figures()
