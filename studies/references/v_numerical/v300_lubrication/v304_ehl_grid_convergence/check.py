"""Comparator of v304: how the smooth EHL film changes with grid, domain and solver tolerance (README section 6).

Takes the solved results of the sequences ``study`` runs, not one result: ``H_c`` and ``H_m`` (Hertz scaling ``h R_x / a^2``) of
three grids of doubling spacing give the observed order and the Richardson limit (G1, G2); the domain sweep at fixed ``dX`` gives
G3, the tolerance sweep G4; iterations and seconds are recorded (G6). Every solve has one C0 row (converged, load error within
``LOAD_TOL``, as v301 and v303), judged for the solves of the judged triples and pairs. G1-G4 are judged on the node counts, inlets
and tolerances alone; a judged triple or pair with a solve that fails C0 is a MISS. Everything else RECORD.
"""
from __future__ import annotations

import math

from . import literature
from .construction import LINE, POINT, EhlCase

__all__ = ["check", "grid_convergence", "domain_effect", "tolerance_effect", "richardson", "ORDER_BAND", "TOL_RICHARDSON",
           "TOL_DOMAIN", "TOL_RTOL", "JUDGED_TRIPLE", "INLETS", "LOAD_TOL"]

ORDER_BAND = (0.7, 2.3)      # [-] G1: the second-order wedge (F6) with first-order terms elsewhere gives an order between 1 and 2
TOL_RICHARDSON = 0.01        # [-] G2: the limit against the book's converged film (LC1-R4)
TOL_DOMAIN = 0.005           # [-] G3: change of H_c, H_m from inlet 4.5 to 6 half-widths at fixed dX
TOL_RTOL = 1e-3              # [-] G4: change of H_c, H_m from rtol 1e-6 to 1e-7
LOAD_TOL = 1e-5              # [-] load balance of a judged solve (as v301, v303)
JUDGED_TRIPLE = {False: (33, 65, 129), True: (113, 225, 449)}      # n_x of the judged grids of the point and the line
INLETS = (3.5, 4.5, 6.0)     # [half-widths] G3 (LC2-R2); each is a whole number of nodes at one dX, so the inlet actually reached is 3.5625 for 3.5
_JUDGED_INLETS = (4.5, 6.0)  # [half-widths] the judged pair of G3; 3.5 -> 4.5 is RECORD
_JUDGED_RTOLS = (1e-6, 1e-7)  # [-] the judged pair of G4, on the finest judged grid of each case (LC2-R1); 1e-5 -> 1e-6 is RECORD
_FINEST = {False: 513, True: 28673}   # n_x of the book's converged reference: VL2000 512 x 512, VB level 12


def richardson(f1: float, f2: float, f3: float) -> tuple[float, float]:
    """Observed order and limit of three values on grids of spacing ratio 2 (coarse, medium, fine).

    ``p = log2((f2 - f1) / (f3 - f2))``, limit ``f3 + (f3 - f2) / (2^p - 1)``. Both are NaN when the differences are not
    monotone (a sign change or a zero), which G1 and G2 then count as a MISS (no convergence to an order).
    """
    d12, d23 = f2 - f1, f3 - f2
    if d12 * d23 <= 0.0:
        return math.nan, math.nan
    p = math.log2(d12 / d23)
    return p, f3 + d23 / (2.0**p - 1.0)


def _ok(r) -> bool:
    """C0 of one solve: converged (SlipPY's flag) and ``|load error| <= LOAD_TOL``."""
    return r.converged and abs(r.err_load) <= LOAD_TOL


def _row(common, cid, quantity, measured, reference, rel_err, tol, verdict, source, **extra):
    return {**common, "id": cid, "quantity": quantity, "measured": measured, "reference": reference, "rel_err": rel_err,
            "tol": math.nan if tol is None else tol, "verdict": verdict, "source": source, **extra}


def grid_convergence(results: list, case: EhlCase) -> list[dict]:
    """G1, G2 and G6 rows of a sequence of results on grids of doubling spacing (coarse first).

    Every three consecutive grids give G1 (observed order of ``H_c`` and ``H_m`` within 0.7..2.3) and G2 (the Richardson limit within
    1 % of the book's converged film: VL2000 512 x 512 for the point, VB level 12 for the line); judged for the judged triple
    (``JUDGED_TRIPLE``, by node counts), RECORD for the others. A judged triple with a solve that fails C0 (not converged or a load
    error above ``LOAD_TOL``) is a MISS. G6 records the iterations and the seconds of each solve.
    """
    book = literature.films(case.published, case=case.published_case, density="D-H")
    ref = {q: book[_FINEST[case.line], q] for q in ("H_c", "H_m")}
    rows = []
    for r in results:
        rows.append(_row({"case": "v304", "system": case.name, "n_x": r.grid.X.shape[0]}, "G6", "iterations", r.iterations, None,
                         math.nan, None, "RECORD", "README section 6", solve_time_s=r.solve_time, converged=r.converged))
    for i in range(len(results) - 2):
        triple = results[i:i + 3]
        n = tuple(r.grid.X.shape[0] for r in triple)
        judged = n == JUDGED_TRIPLE[case.line]
        ok = all(_ok(r) for r in triple)
        common = {"case": "v304", "system": case.name, "n_x": n[-1], "grids": "-".join(map(str, n)), "judged_triple": judged}
        for q, get in (("H_c", lambda r: r.H_c), ("H_m", lambda r: r.H_m)):
            p, limit = richardson(*(get(r) for r in triple))
            ok_p = ORDER_BAND[0] <= p <= ORDER_BAND[1]
            rows.append(_row(common, "G1", q, p, 1.0, p - 1.0, None, ("PASS" if ok and ok_p else "MISS") if judged else "RECORD",
                             f"README section 6 (band {ORDER_BAND[0]}..{ORDER_BAND[1]})"))
            err = limit / ref[q] - 1.0 if not math.isnan(limit) else math.nan
            ok_l = abs(err) <= TOL_RICHARDSON                          # False for NaN: no limit is a MISS
            rows.append(_row(common, "G2", q, limit, ref[q], err, TOL_RICHARDSON,
                             ("PASS" if ok and ok_l else "MISS") if judged else "RECORD",
                             f"{case.published} {case.published_case}, finest grid n_x {_FINEST[case.line]}"))
    return rows


def domain_effect(results: dict, case: EhlCase) -> list[dict]:
    """G3 rows: the change of ``H_c`` and ``H_m`` of the point case with the inlet span at one ``dX`` (``{inlet: result}``).

    Judged: 4.5 -> 6 half-widths within 0.5 % (the span ``SPAN_EHL`` is enough); a solve of that pair that fails C0 is a MISS. The
    3.5 -> 4.5 change is RECORD (what a shorter inlet costs). Needs the inlets of ``INLETS``.
    """
    rows = []
    for (a, b), judged in ((_JUDGED_INLETS, True), ((INLETS[0], INLETS[1]), False)):
        ra, rb = results[a], results[b]
        ok = _ok(ra) and _ok(rb)
        for q, fa, fb in (("H_c", ra.H_c, rb.H_c), ("H_m", ra.H_m, rb.H_m)):
            err = fb / fa - 1.0
            rows.append(_row({"case": "v304", "system": case.name, "n_x": ra.grid.X.shape[0], "inlet_from": a, "inlet_to": b},
                             "G3", q, fb, fa, err, TOL_DOMAIN,
                             ("PASS" if ok and abs(err) <= TOL_DOMAIN else "MISS") if judged else "RECORD",
                             f"README section 6 (inlet {a} -> {b} half-widths)"))
    return rows


def tolerance_effect(results: dict, case: EhlCase, *, judged: bool) -> list[dict]:
    """G4 rows: the change of ``H_c`` and ``H_m`` with the pressure and interference tolerance (``{rtol: result}``, one grid).

    Judged when ``judged`` (the finest judged grid of the case, LC2-R1): 1e-6 -> 1e-7 within 0.1 % (1e-6 is converged: it is what
    ``REYNOLDS`` sets); otherwise RECORD. The 1e-5 -> 1e-6 change, when 1e-5 was run, is RECORD (what the looser tolerance hides,
    LP-13). A run that did not converge is a MISS for the judged pair.
    """
    rows = []
    pairs = ((_JUDGED_RTOLS, judged),) + ((((1e-5, 1e-6), False),) if 1e-5 in results else ())     # 1e-5 is run on the RECORD grids only
    for (a, b), is_judged in pairs:
        ra, rb = results[a], results[b]
        ok = _ok(ra) and _ok(rb)
        for q, fa, fb in (("H_c", ra.H_c, rb.H_c), ("H_m", ra.H_m, rb.H_m)):
            err = fb / fa - 1.0
            verdict = ("PASS" if ok and abs(err) <= TOL_RTOL else "MISS") if is_judged else "RECORD"
            rows.append(_row({"case": "v304", "system": case.name, "n_x": ra.grid.X.shape[0], "rtol_from": a, "rtol_to": b},
                             "G4", q, fb, fa, err, TOL_RTOL, verdict, f"README section 6 (rtol {a:g} -> {b:g})"))
    return rows


def check(runs: dict) -> list[dict]:
    """Every row of the runs ``study`` makes: ``{"point_grids", "line_grids"}`` (lists, coarse first), ``"point_inlets"`` (a dict, see
    :func:`domain_effect`) and ``"point_rtols"``, ``"line_rtols"`` (``{n_x: {rtol: result}}``, see :func:`tolerance_effect`; judged
    at the last grid of ``JUDGED_TRIPLE``), the last three optional; a tolerance sweep given without its judged grid raises.

    First one C0 row per distinct solve (a solve shared by two sequences, such as the ``n_x`` 65 grid that is also inlet 4.5 and
    rtol 1e-6, is counted once): PASS / MISS for the solves of the judged triples and pairs, RECORD for the others.
    """
    solves = {}                     # id(result) -> [result, case, judged, sequence]
    tagged = [(r, case, r.grid.X.shape[0] in JUDGED_TRIPLE[case.line], f"{key}_grids")
              for key, case in (("point", POINT), ("line", LINE)) for r in runs[f"{key}_grids"]]
    tagged += [(r, POINT, inlet in _JUDGED_INLETS, f"point_inlet {inlet:g}") for inlet, r in runs.get("point_inlets", {}).items()]
    tagged += [(r, case, n == JUDGED_TRIPLE[case.line][-1] and t in _JUDGED_RTOLS, f"{key}_rtol {t:g} (n_x {n})")
               for key, case in (("point", POINT), ("line", LINE)) for n, by in runs.get(f"{key}_rtols", {}).items()
               for t, r in by.items()]
    for r, case, judged, sequence in tagged:
        solves.setdefault(id(r), [r, case, False, sequence])[2] |= judged
    rows = [_row({"case": "v304", "system": case.name, "n_x": r.grid.X.shape[0], "sequence": sequence}, "C0", "err_load",
                 r.err_load, 0.0, r.err_load, LOAD_TOL, ("PASS" if _ok(r) else "MISS") if judged else "RECORD", "README section 6")
            for r, case, judged, sequence in solves.values()]
    rows += grid_convergence(runs["point_grids"], POINT) + grid_convergence(runs["line_grids"], LINE)
    if "point_inlets" in runs:
        rows += domain_effect(runs["point_inlets"], POINT)
    for key, case in (("point_rtols", POINT), ("line_rtols", LINE)):
        if key in runs and JUDGED_TRIPLE[case.line][-1] not in runs[key]:
            raise ValueError(f"check: {key} has no sweep on the judged grid n_x {JUDGED_TRIPLE[case.line][-1]} (LC2-R1)")
        for n, by in runs.get(key, {}).items():
            rows += tolerance_effect(by, case, judged=n == JUDGED_TRIPLE[case.line][-1])
    return rows
