"""Run of v302: the two Kweh elliptical cases solved on the judged grid (and, with ``--fine``, on the paper's finest) and checked.

``python -m studies.references.v_numerical.v300_lubrication.v302_ehl_smooth_ellipse.study [--fine]`` writes into ``results/``
(git-ignored): ``v302_ehl.csv`` (one ``EhlResult.record()`` per solve, with the SlipPY settings and the three commits) and
``v302_check.csv``. The judged grid is ``n_x`` 129 (the paper's level 7, 129 x 514 nodes); ``--fine`` adds ``n_x`` 257 (level 8, RECORD, long).
A solve that does not converge is recorded, not raised (C0 then fails).
"""
from __future__ import annotations

import sys
from pathlib import Path

import slippy
from axisforge.outputs._format import format_table, write_records_csv

from studies.methods.l100_dry_contact import Grid, hertz
from studies.methods.l300_lubrication import solve_ehl

from .check import JUDGED_N_X, check
from .construction import CASES, KwehCase, system

RESULTS = Path(__file__).resolve().parent / "results"
GRIDS, FINE_GRIDS = (JUDGED_N_X,), (257,)      # n_x: judged; RECORD
COLUMNS = (("system", "system", "s"), ("n_x", "n_x", ".0f"), ("id", "id", "s"), ("quantity", "q", "s"),
           ("measured", "SlipPY", ".5g"), ("reference", "reference", ".5g"), ("rel_err", "err [%]", "+.3f", 100.0),
           ("tol", "tol [%]", ".2f", 100.0), ("verdict", "verdict", "s"))


def solve_case(case: KwehCase, n_x: int, output_dir, **kwargs):
    """One EHL solve of ``case`` on ``n_x`` nodes along rolling (``solve_ehl``; ``on_fail="record"`` unless given)."""
    contact, fluid, grid_args = system(case, n_x)
    hz = hertz(contact.geometry, contact.load, contact.materials)
    grid = Grid.around(contact.geometry, hz, **grid_args)
    return solve_ehl(contact, grid, output_dir=output_dir, hertz_result=hz, **fluid, **{"on_fail": "record", **kwargs})


def run(results=RESULTS, *, grids=GRIDS, cases=None) -> dict:
    """Solve and check every case on every grid; write and return the records."""
    slippy.FFTW_FLAGS = ("FFTW_ESTIMATE",)          # a fixed planner: the run is reproducible (SlipPY CA-03)
    results = Path(results)
    solves, checks = [], []
    for key in cases or CASES:
        for n_x in grids:
            result = solve_case(CASES[key], n_x, results / "slippy")
            solves.append({"system": CASES[key].name, **result.record()})
            checks += check(result, CASES[key])
    results.mkdir(parents=True, exist_ok=True)
    write_records_csv(results / "v302_ehl.csv", solves)
    write_records_csv(results / "v302_check.csv", checks)
    return {"ehl": solves, "check": checks}


def summary(rows: list[dict]) -> str:
    judged = [r for r in rows if r["verdict"] != "RECORD"]
    return (f"v302: {sum(r['verdict'] == 'PASS' for r in judged)} PASS, {sum(r['verdict'] == 'MISS' for r in judged)} "
            f"MISS of {len(judged)} judged; {len(rows) - len(judged)} RECORD")


if __name__ == "__main__":
    out = run(grids=GRIDS + (FINE_GRIDS if "--fine" in sys.argv else ()))
    print(format_table(COLUMNS, out["check"]))
    print(summary(out["check"]))
