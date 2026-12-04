"""Run of v302: the two Kweh elliptical cases solved on the judged grid (and, with ``--fine``, on the paper's finest) and checked.

``python -m studies.references.v_numerical.v300_lubrication.v302_ehl_smooth_ellipse.study [--fine | --figures | --readme]`` writes into ``results/``
(git-ignored): ``v302_ehl.csv`` (one ``EhlResult.record()`` per solve, with the SlipPY settings and the three commits) and
``v302_check.csv``. The judged grid is ``n_x`` 129 (the paper's level 7, 129 x 514 nodes); ``--fine`` adds ``n_x`` 257 (level 8, RECORD, long).
A solve that does not converge is recorded, not raised (C0 then fails).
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

from .check import JUDGED_N_X, check
from .construction import CASES, KwehCase, system

RESULTS = Path(__file__).resolve().parent / "results"
README = Path(__file__).resolve().parent / "README.md"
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
            write_field(result, results / "fields" / f"{CASES[key].name}_n{n_x}.npz")
            checks += check(result, CASES[key])
    results.mkdir(parents=True, exist_ok=True)
    write_records_csv(results / "v302_ehl.csv", solves)
    write_records_csv(results / "v302_check.csv", checks)
    return {"ehl": solves, "check": checks}


def _tail(s: dict) -> str:
    """The caption end shared by every figure: grid, tolerance and commit of the solve record ``s``."""
    return (f"Grid {s['n_x']:.0f} x {s['n_y']:.0f} nodes, rtol {s['set_rtol_pressure']:g}, "
            f"design-studies {s['commit_design_studies'][:7]}.")


def figures(results=RESULTS, n_x: int = JUDGED_N_X) -> list[dict]:
    """Draw E1-E4 of the stored results (``studies.outputs.l300_lubrication.plots.ehl``; no solve) and index them in ``figures.csv``.

    E1 profiles of P and H along X and Y of the two cases (A solid, B dashed; the Y panel matters most for D < 1); E2 film map (the
    horseshoe and the side lobes; contour spacing Delta H = H_c / 10 to one figure, stated in the caption) and E3 surfaces of each case on the judged grid; E4 relative errors against the paper. Returns the
    index rows (``id``, ``file``, ``caption``). Refuses fields whose commits are not those of the solve records (a field of another run).
    """
    results = Path(results)
    solves = read_records_csv(results / "v302_ehl.csv", TEXT_FIELDS)
    checks = read_records_csv(results / "v302_check.csv", TEXT_FIELDS)
    judged = {s["system"]: s for s in solves if s["n_x"] == n_x}
    fields = {k: read_field(results / "fields" / f"{c.name}_n{n_x}.npz") for k, c in CASES.items() if c.name in judged}
    stale = sorted(n for n, f in fields.items()
                   if any(f[f"commit_{k}"] != judged[CASES[n].name][f"commit_{k}"] for k in ("design_studies", "axisforge", "slippy")))
    if stale:
        raise RuntimeError(f"{results}: the fields of {stale} do not come from the run of v302_ehl.csv; run the study again")
    index = []

    def add(fid, path, caption):
        index.append({"id": fid, "file": path.name, "caption": caption})

    cap = {k: f"case {k}, D {CASES[k].D:g}, Barus, Dowson-Higginson" for k in fields}
    s0 = judged[CASES[next(iter(fields))].name]
    add("E1", plots.profiles({f"case {k}": f for k, f in fields.items()}, results, "v302"),
        "P and H against X at Y = 0 (a) and against Y at X = 0 (b), Nijenbanning 1994 contacts " +
        ", ".join(f"{k} ({st})" for k, st in zip(fields, ("solid", "dashed"))) + f", D {CASES['A'].D:g}; dotted: Hertz pressure. " + _tail(s0))
    for k, f in fields.items():
        tail = _tail(judged[CASES[k].name])
        dH = float(f"{f['H_c'] / 10:.1g}")
        add("E2", plots.film_map(f, results, "v302", variant=k, delta_H=dH),
            f"Contours of H at Delta H = {dH:g} (+: h_c, x: h_min, dotted: Hertz ellipse) and pseudo-interferometry picture of H "
            f"(fringe period Delta H), {cap[k]}. {tail}")
        add("E3", plots.surfaces(f, results, "v302", variant=k), f"P (left) and H (right) over (X, Y), {cap[k]}. {tail}")
    add("E4", plots.against_reference(checks, results, "v302"),
        "Relative error of each compared quantity against its reference; shaded: tolerance, filled: judged, open: RECORD. " + _tail(solves[0]))
    write_records_csv(results / "figures.csv", index)
    return index


def summary(rows: list[dict]) -> str:
    judged = [r for r in rows if r["verdict"] != "RECORD"]
    return (f"v302: {sum(r['verdict'] == 'PASS' for r in judged)} PASS, {sum(r['verdict'] == 'MISS' for r in judged)} "
            f"MISS of {len(judged)} judged; {len(rows) - len(judged)} RECORD")


if __name__ == "__main__":
    if "--readme" in sys.argv:                      # README section 9 from the stored run (a clean committed run only)
        print(write_readme_results(RESULTS, README, "v302"))
    elif "--figures" in sys.argv:                   # the figures again from the stored results
        figures()
    else:
        out = run(grids=GRIDS + (FINE_GRIDS if "--fine" in sys.argv else ()))
        print(format_table(COLUMNS, out["check"]))
        print(summary(out["check"]))
        figures()
