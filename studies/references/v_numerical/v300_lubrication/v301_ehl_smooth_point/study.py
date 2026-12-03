"""Run of v301: each circular case solved on the judged grid (and, with ``--fine``, on the next grid) and checked.

``python -m studies.references.v_numerical.v300_lubrication.v301_ehl_smooth_point.study [--fine]`` writes into
``results/`` (git-ignored): ``v301_ehl.csv`` (one ``EhlResult.record()`` per solve, with the SlipPY settings and the three
commits) and ``v301_check.csv``. The judged grid is ``n_x`` 129 (about a minute per case); ``--fine`` adds ``n_x`` 257
(RECORD, tens of minutes per case). A solve that does not converge is recorded, not raised (C0 then fails).
"""
from __future__ import annotations

import sys
from pathlib import Path

import slippy
from axisforge.outputs._format import format_table, write_records_csv

from studies.methods.l100_dry_contact import Grid, hertz
from studies.methods.l300_lubrication import solve_ehl

from .check import JUDGED_N_X, check
from .construction import CASES, CircularCase, system

RESULTS = Path(__file__).resolve().parent / "results"
GRIDS, FINE_GRIDS = (JUDGED_N_X,), (257,)      # n_x: judged; RECORD
COLUMNS = (("system", "system", "s"), ("n_x", "n_x", ".0f"), ("id", "id", "s"), ("quantity", "q", "s"),
           ("measured", "SlipPY", ".5g"), ("reference", "reference", ".5g"), ("rel_err", "err [%]", "+.3f", 100.0),
           ("tol", "tol [%]", ".2f", 100.0), ("verdict", "verdict", "s"))


def solve_case(case: CircularCase, n_x: int, output_dir, **kwargs):
    """One EHL solve of ``case`` on ``n_x`` nodes (``solve_ehl``; ``on_fail="record"`` unless given)."""
    contact, fluid, grid_args = system(case, n_x)
    hz = hertz(contact.geometry, contact.load, contact.materials)
    grid = Grid.around(contact.geometry, hz, **grid_args)
    return solve_ehl(contact, grid, output_dir=output_dir, hertz_result=hz, **fluid, **{"on_fail": "record", **kwargs})


def run(results=RESULTS, *, grids=GRIDS, cases=None) -> dict:
    """Solve and check every case on every grid; write and return the records."""
    slippy.FFTW_FLAGS = ("FFTW_ESTIMATE",)          # a fixed planner: the run is reproducible (SlipPY CA-03)
    results = Path(results)
    solves, checks = [], []
    for name in cases or CASES:
        for n_x in grids:
            result = solve_case(CASES[name], n_x, results / "slippy")
            solves.append({"system": name, **result.record()})
            checks += check(result, CASES[name])
    results.mkdir(parents=True, exist_ok=True)
    write_records_csv(results / "v301_ehl.csv", solves)
    write_records_csv(results / "v301_check.csv", checks)
    return {"ehl": solves, "check": checks}


def summary(rows: list[dict]) -> str:
    judged = [r for r in rows if r["verdict"] != "RECORD"]
    return (f"v301: {sum(r['verdict'] == 'PASS' for r in judged)} PASS, {sum(r['verdict'] == 'MISS' for r in judged)} "
            f"MISS of {len(judged)} judged; {len(rows) - len(judged)} RECORD")


if __name__ == "__main__":
    out = run(grids=GRIDS + (FINE_GRIDS if "--fine" in sys.argv else ()))
    print(format_table(COLUMNS, out["check"]))
    print(summary(out["check"]))
