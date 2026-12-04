"""Run of v304: the grid, domain and tolerance sequences of the smooth point and line EHL cases, and their checks.

``python -m studies.references.v_numerical.v300_lubrication.v304_ehl_grid_convergence.study [--fine | --figures | --readme]`` writes
into ``results/`` (git-ignored): ``v304_ehl.csv`` (one ``EhlResult.record()`` per solve, tagged with its sequence), ``v304_check.csv``,
``fields/<tag>.npz`` (P and H of each solve) and the figures E4-E6 with ``figures.csv``; ``--figures`` redraws them from the stored
results, ``--readme`` writes README section 9 from them (clean commit only).
Sequences: point ``n_x`` 33, 65, 129 (judged triple; ``--fine`` adds 257), line 113 x 16, 225 x 16, 449 x 16 (judged; ``--fine`` adds
897 x 16), the inlet sweep 3.5 / 4.5 / 6 half-widths of the point at the ``dX`` of ``n_x`` 65, and the tolerance sweeps: 1e-6 / 1e-7 of
the point at ``n_x`` 129 and of the line at 449 x 16 (judged), and 1e-5 / 1e-6 / 1e-7 of the point at ``n_x`` 65 and of the line at
225 x 16 (RECORD). A solve that does not converge is recorded, not raised.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import slippy
from axisforge.outputs._format import format_table, read_records_csv, write_records_csv

from studies.methods.l100_dry_contact import Grid, hertz
from studies.methods.l300_lubrication import REYNOLDS, solve_ehl, write_field
from studies.outputs.l300_lubrication.plots import ehl as plots
from studies.outputs.l300_lubrication.reports.readme import TEXT_FIELDS, write_readme_results

from .check import _JUDGED_INLETS, _JUDGED_RTOLS, INLETS, JUDGED_TRIPLE, TOL_RICHARDSON, check
from .construction import LINE, POINT, EhlCase, system

RESULTS = Path(__file__).resolve().parent / "results"
README = Path(__file__).resolve().parent / "README.md"
N_Y = 16                                           # nodes along the strip period of the line
FINE = {False: 257, True: 897}                     # the next grid of each sequence (RECORD)
N_X_INLETS, N_X_RTOL = 65, {False: (65, 129), True: (225, 449)}   # the grid of the inlet sweep; the grids of the tolerance sweeps (the last is judged)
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
        solves.append({"sequence": tag, "system": case.name, "inlet_over_a": -float(r.grid.X.min()) / r.a_x, **r.record()})
        write_field(r, results / "fields" / f"{tag}_n{n_x}{'_rtol' + format(kw['rtol'], 'g') if 'rtol' in kw else ''}.npz")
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
        runs[f"{key}_rtols"] = {}
        for n in N_X_RTOL[case.line]:
            same = next(r for r in runs[f"{key}_grids"] if r.grid.X.shape[0] == n)      # rtol 1e-6 is the grid solve itself
            extra = (1e-7,) if n == N_X_RTOL[case.line][-1] else (1e-5, 1e-7)           # 1e-5 only on the RECORD grid
            runs[f"{key}_rtols"][n] = {1e-6: same, **{t: go(f"{key}_rtol", case, n, rtol=t) for t in extra}}
    rows = check(runs)
    results.mkdir(parents=True, exist_ok=True)
    write_records_csv(results / "v304_ehl.csv", solves)
    write_records_csv(results / "v304_check.csv", rows)
    return {"ehl": solves, "check": rows}


def figures(results=RESULTS) -> list[dict]:
    """Draw E4-E6 of the stored results (``studies.outputs.l300_lubrication.plots.ehl``; no solve) and index them in ``figures.csv``.

    E4 relative errors of G2, G3 and G4 against their references; E5 grid convergence of the point and the line (the judged triples
    and any finer grid run); E6 the effect of the tolerance (each swept grid) and of the inlet length. Returns the index rows
    (``id``, ``file``, ``caption``).
    """
    results = Path(results)
    solves = read_records_csv(results / "v304_ehl.csv", TEXT_FIELDS)
    checks = read_records_csv(results / "v304_check.csv", TEXT_FIELDS)
    rtol, inlet = REYNOLDS["rtol_pressure"], POINT.span_x[0]                     # the judged setting: what every other solve uses
    tail = (f"rtol {rtol:g} unless swept, Roelands with Dowson-Higginson, "
            f"design-studies {solves[0]['commit_design_studies'][:7]}.")

    def label(r):
        where = next((f"{k.split('_')[0]} {r[k]:g}" for k in ("inlet_from", "rtol_from") if k in r and r[k] == r[k]), "")
        return f"{'line' if r['system'] == LINE.name else 'point'} {r['id']} {r['quantity']} {where} (n_x {r['n_x']:.0f})"

    index = []

    def add(fid, path, caption):
        index.append({"id": fid, "file": path.name, "caption": caption})

    judged = [dict(r, label=label(r)) for r in checks if r["id"] in ("G2", "G3", "G4")]
    add("E4", plots.against_reference(judged, results, "v304"),
        f"Relative error of G2 (Richardson limit against the book), G3 (inlet {_JUDGED_INLETS[0]:g} -> {_JUDGED_INLETS[1]:g}, "
        f"{INLETS[0]:g} -> {INLETS[1]:g} RECORD) and G4 (rtol {_JUDGED_RTOLS[0]:g} -> {_JUDGED_RTOLS[1]:g} on point n_x "
        f"{JUDGED_TRIPLE[False][-1]} and line {JUDGED_TRIPLE[True][-1]} x {N_Y}, RECORD elsewhere; 1e-05 -> 1e-06 RECORD); shaded: "
        "tolerance, filled: judged, open: RECORD. " + tail)
    seq = {k: [s for s in solves if s["sequence"] == f"{k}_grid"] for k in ("point", "line")}
    add("E5", plots.grid_convergence({"point (VL2000, M 20)": seq["point"], "line (VB1994, M 20)": seq["line"]}, results, "v304",
                                     tol=TOL_RICHARDSON),
        "Difference of H_c (solid, filled circles) and H_m (dashed, open squares) from the finest grid run against dX = spacing / "
        f"half-width, log-log; dotted and dash-dotted: dX^1 and dX^2; shaded: differences below {100 * TOL_RICHARDSON:g} % (the G2 "
        "tolerance, for scale; G2 judges the Richardson limit against the book); table: the levels. " + tail)
    by_rtol = {}
    for key in ("point", "line"):
        for n in N_X_RTOL[key == "line"]:
            rows = [s for s in solves if s["n_x"] == n and (s["sequence"] == f"{key}_rtol" or s["sequence"] == f"{key}_grid")]
            by_rtol[f"{key} {n}"] = [dict(s, rtol=s["set_rtol_pressure"]) for s in rows]
    inlets = [dict(s, inlet=s["inlet_over_a"]) for s in solves if s["sequence"] == "point_inlet" or (
        s["sequence"] == "point_grid" and s["n_x"] == N_X_INLETS)]
    add("E6", plots.settings(by_rtol, inlets, results, "v304", judged_rtol=rtol, judged_inlet=inlet),
        "Change of H_c (filled circles) and H_m (open squares) with rtol (a) and with the inlet length (b), relative to the judged "
        f"setting (rtol {rtol:g}, inlet {inlet:g} half-widths); (a) one line style per grid ({', '.join(by_rtol)}: solid, dashed, "
        "dotted, dash-dotted), (b) H_c solid, H_m dashed. " + tail)
    write_records_csv(results / "figures.csv", index)
    return index


def summary(rows: list[dict]) -> str:
    judged = [r for r in rows if r["verdict"] != "RECORD"]
    return (f"v304: {sum(r['verdict'] == 'PASS' for r in judged)} PASS, {sum(r['verdict'] == 'MISS' for r in judged)} "
            f"MISS of {len(judged)} judged; {len(rows) - len(judged)} RECORD")


if __name__ == "__main__":
    if "--readme" in sys.argv:                      # README section 9 from the stored run (a clean committed run only)
        print(write_readme_results(RESULTS, README, "v304"))
    elif "--figures" in sys.argv:                   # the figures again from the stored results
        figures()
    else:
        out = run(fine="--fine" in sys.argv)
        print(format_table(COLUMNS, out["check"]))
        print(summary(out["check"]))
        figures()
