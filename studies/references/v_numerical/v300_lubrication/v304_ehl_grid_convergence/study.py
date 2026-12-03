"""Run of v304: the grid, domain and tolerance sequences of the smooth point and line EHL cases, and their checks.

``python -m studies.references.v_numerical.v300_lubrication.v304_ehl_grid_convergence.study [--fine]`` writes into ``results/``
(git-ignored): ``v304_ehl.csv`` (one ``EhlResult.record()`` per solve, tagged with its sequence) and ``v304_check.csv``.
Sequences: point ``n_x`` 33, 65, 129 (judged triple; ``--fine`` adds 257), line 113 x 16, 225 x 16, 449 x 16 (judged; ``--fine`` adds
897 x 16), the inlet sweep 3 / 4.5 / 6 half-widths of the point at the ``dX`` of ``n_x`` 65, and the tolerance sweep 1e-5 / 1e-6 /
1e-7 of the point at ``n_x`` 65 and of the line at 225 x 16. A solve that does not converge is recorded, not raised.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import slippy
from axisforge.outputs._format import format_table, write_records_csv

from studies.methods.l100_dry_contact import Grid, hertz
from studies.methods.l300_lubrication import solve_ehl

from .check import INLETS, JUDGED_TRIPLE, check
from .construction import LINE, POINT, EhlCase, system

RESULTS = Path(__file__).resolve().parent / "results"
N_Y = 16                                           # nodes along the strip period of the line
FINE = {False: 257, True: 897}                     # the next grid of each sequence (RECORD)
N_X_INLETS, N_X_RTOL = 65, {False: 65, True: 225}  # the grid of the inlet sweep and of the tolerance sweep
COLUMNS = (("system", "system", "s"), ("grids", "grids", "s"), ("id", "id", "s"), ("quantity", "q", "s"),
           ("measured", "measured", ".5g"), ("reference", "reference", ".5g"), ("rel_err", "err [%]", "+.3f", 100.0),
           ("tol", "tol [%]", ".2f", 100.0), ("verdict", "verdict", "s"))


def solve_case(case: EhlCase, n_x: int, output_dir, *, span_x=None, rtol: float | None = None):
    """One EHL solve of ``case`` on ``n_x`` nodes (``solve_ehl``, ``on_fail="record"``); ``rtol`` sets both tolerances."""
    contact, fluid, grid_args = system(case, n_x, N_Y, span_x=span_x)
    hz = hertz(contact.geometry, contact.load, contact.materials)
    grid = Grid.around(contact.geometry, hz, **grid_args)
    settings = None if rtol is None else {"rtol_pressure": rtol, "rtol_interference": rtol}
    return solve_ehl(contact, grid, output_dir=output_dir, hertz_result=hz, settings=settings, on_fail="record", **fluid)


def run(results=RESULTS, *, fine: bool = False) -> dict:
    """Solve every sequence, check and write; return the solves (tagged) and the check rows."""
    slippy.FFTW_FLAGS = ("FFTW_ESTIMATE",)          # a fixed planner: the run is reproducible (SlipPY CA-03)
    results = Path(results)
    solves, runs = [], {}

    def go(tag, case, n_x, **kw):
        r = solve_case(case, n_x, results / "slippy", **kw)
        solves.append({"sequence": tag, "system": case.name, **r.record()})
        return r

    for key, case in (("point", POINT), ("line", LINE)):
        grids = JUDGED_TRIPLE[case.line] + ((FINE[case.line],) if fine else ())
        runs[f"{key}_grids"] = [go(f"{key}_grid", case, n) for n in grids]
    # inlet sweep at one dX: the half-width in nodes of the n_x 65 grid fixes the node count of each inlet
    base = next(r for r in runs["point_grids"] if r.grid.X.shape[0] == N_X_INLETS)
    per_node = base.a_x / base.grid.h
    outlet = POINT.span_x[1]
    runs["point_inlets"] = {inlet: base if inlet == POINT.span_x[0] else
                            go("point_inlet", POINT, math.ceil(inlet * per_node) + math.ceil(outlet * per_node) + 1,
                               span_x=(inlet, outlet)) for inlet in INLETS}
    for key, case in (("point", POINT), ("line", LINE)):
        n = N_X_RTOL[case.line]
        same = next(r for r in runs[f"{key}_grids"] if r.grid.X.shape[0] == n)          # rtol 1e-6 is the grid solve itself
        runs[f"{key}_rtols"] = {1e-6: same, **{t: go(f"{key}_rtol", case, n, rtol=t) for t in (1e-5, 1e-7)}}
    rows = check(runs)
    results.mkdir(parents=True, exist_ok=True)
    write_records_csv(results / "v304_ehl.csv", solves)
    write_records_csv(results / "v304_check.csv", rows)
    return {"ehl": solves, "check": rows}


def summary(rows: list[dict]) -> str:
    judged = [r for r in rows if r["verdict"] != "RECORD"]
    return (f"v304: {sum(r['verdict'] == 'PASS' for r in judged)} PASS, {sum(r['verdict'] == 'MISS' for r in judged)} "
            f"MISS of {len(judged)} judged; {len(rows) - len(judged)} RECORD")


if __name__ == "__main__":
    out = run(fine="--fine" in sys.argv)
    print(format_table(COLUMNS, out["check"]))
    print(summary(out["check"]))
