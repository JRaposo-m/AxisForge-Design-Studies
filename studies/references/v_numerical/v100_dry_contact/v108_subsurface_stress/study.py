"""Run of v108: kernels (K1, K2), Hertz circle (H1, S1, G1), Hertz line (H2), uniform circle (U1).

``python -m studies.references.v_numerical.v100_dry_contact.v108_subsurface_stress.study`` writes into ``results/``
(git-ignored): ``v108_check.csv``, ``v108_convergence.csv`` (observed order of the circle axis, RECORD) and the
figures of ``studies/outputs`` (errors against a/d; the line section, closed form vs numerical).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from axisforge.outputs._format import write_records_csv
from numerical_solvers import richardson_triple
from slippy_bridge.contact import subsurface_stress
from studies.outputs.l100_dry_contact.plots import contact as plots
from studies.references.r_analytical.r100_dry_contact.r101_hertz_contact import line_stresses

from .check import A_OVER_D_JUDGED, check
from .construction import hertz_circle, hertz_line, one_cell, uniform_circle

RESULTS = Path(__file__).resolve().parent / "results"
CELLS = ((1e-6, 1e-6), (2e-6, 1e-6), (0.5e-6, 1e-6))   # K1 (d0 = d1), K2 (d0/d1 = 2, 0.5) [m]
A_OVER_D = (8.0, 16.0, 32.0, 64.0)                     # circle axis sweep (H1) [-]
B_OVER_D = (8.0, 16.0, 32.0)                           # line sweep (H2) [-]
U_OVER_D = (16.0, 32.0, 64.0)                          # uniform circle sweep (U1) [-]


def section_records(b_over_d: float = A_OVER_D_JUDGED) -> dict[str, list[dict]]:
    """Line section at mid-length, |x| <= 2 b, z <= 2 b: closed form and numerical, per component / p0."""
    s = hertz_line(b_over_d)
    z = np.linspace(0.02, 2.0, 60) * s.a
    f = subsurface_stress(s.p, s.d0, s.d1, z, s.nu, components=("tau_max", "xz"), section=(1, s.c1))
    X, Z = np.meshgrid(s.x(), z)
    ref = line_stresses(s.hertz, X, Z, s.nu)
    return {k: [{"x_over_a": float(X[i, j] / s.a), "z_over_a": float(Z[i, j] / s.a),
                 "closed": float(ref[r][i, j] / s.p0), "numerical": float(f[k][i, j] / s.p0)}
                for i in range(len(z)) for j in range(len(s.x()))]
            for k, r in (("tau_max", "tau_max"), ("xz", "tau_xz"))}


def run(results=RESULTS) -> dict:
    """Every check; write and return the records and the figures."""
    rows = []
    for d0, d1 in CELLS:
        rows += check(one_cell(d0, d1))
    for aod in A_OVER_D:
        rows += check(hertz_circle(aod))
    rows += check(hertz_circle(A_OVER_D_JUDGED, d0_over_d1=2.0))
    for bod in B_OVER_D:
        rows += check(hertz_line(bod))
    for aod in U_OVER_D:
        rows += check(uniform_circle(aod))
    peak = {r["a_over_d"]: r["measured"] for r in rows if r["id"] == "H1" and r["quantity"].startswith("max tau_max")}
    conv = []
    for lv in zip(A_OVER_D, A_OVER_D[1:], A_OVER_D[2:]):
        m = richardson_triple(*(peak[a] for a in lv), 2.0)
        conv.append({"quantity": "max tau_max on the circle axis / p0", "a_over_d_coarse": lv[0],
                     "a_over_d_fine": lv[2], "status": m.status, "observed_order": m.p,
                     "extrapolated": m.f_extrapolated, "gci_fine": m.gci_fine_medium, "verdict": "RECORD"})
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    write_records_csv(results / "v108_check.csv", rows)
    write_records_csv(results / "v108_convergence.csv", conv)
    sweep = [{**r, "series": {"H1": "circle axis (H1)", "H2": "line section (H2)", "U1": "uniform circle (U1)"}[r["id"]],
              "quantity": r["quantity"].split(" on the")[0].split(",")[0]}
             for r in rows if r["id"] in ("H1", "H2", "U1") and r["tol"] == r["tol"]
             and not r["quantity"].startswith("sign of")]       # a fraction agreeing, not an error: table only
    figures = [plots.relative_errors(sweep, results, "v108", x="a_over_d", x_label=r"$a/d$", slope=-2.0,
                                     caption="max |numerical - closed form| / p0 (not relative); dashed: 0.01, "
                                             "judged from a/d 32")]
    sec = section_records()
    figures += [plots.stress_section(sec["tau_max"], results, "v108", component="tau_max",
                                     label=r"$\tau_{max}/p_0$", variant="line_bd32"),
                plots.stress_section(sec["xz"], results, "v108", component="tau_xz",
                                     label=r"$\tau_{xz}/p_0$", variant="line_bd32")]
    return {"check": rows, "convergence": conv, "figures": figures}


if __name__ == "__main__":
    from axisforge.outputs._format import format_table
    out = run()
    print(format_table((("id", "id", "s"), ("kind", "kind", "s"), ("a_over_d", "a/d", ".1f"),
                        ("d0_over_d1", "d0/d1", ".2f"), ("quantity", "quantity", "s"), ("measured", "num", ".5g"),
                        ("reference", "ref", ".5g"), ("rel_err", "|err|/p0", ".2e"), ("tol", "tol", ".0e"),
                        ("verdict", "verdict", "s")), out["check"]))
    judged = [r for r in out["check"] if r["verdict"] != "RECORD"]
    print(f"v108: {sum(r['verdict'] == 'PASS' for r in judged)} PASS, {sum(r['verdict'] == 'MISS' for r in judged)} "
          f"MISS of {len(judged)} judged")
