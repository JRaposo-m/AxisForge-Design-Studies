"""Figures of the cylindrical roller family (README section 7): records in, PNG out through ``studies/outputs``.

Nothing is drawn here; every file name starts with its README figure id (``FIGURES``). Values in captions come from
the records. Every AxisForge point is at phase 0 (a roller on the load line).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from studies.outputs.l000_axisforge.plots import bearing_loads as plots
from studies.r00_analytical_references.r03_load_zone import n_eff_roller, sjovall_integrals, stribeck_constant

from .._base import Family
from ..master import jr_line

FIGURES = {"N0": ("F3", "F11", "F12")}
CONT = "continuous lamina model (D5)"
N_LIGHT, N_HEAVY = 29 / 18, 10 / 9


def figures(fam: Family, lv: str, out: dict, fig_dir: Path) -> list[Path]:
    """The figures of level ``lv`` (``FIGURES``) from the records of ``results.run_level``."""
    return {"N0": _n0}[lv](fam, lv, out, Path(fig_dir))


def _flat(name: str, quantity: str, x: str, xs, y: float) -> list[dict]:
    """A horizontal reference line as records (a limit value drawn over the range ``xs`` of the sweep)."""
    return [{x: float(v), "quantity": quantity, "y": y, "series": name, "source": "limit"} for v in xs]


def _n0(fam, lv, out, fig_dir):
    """F3 J_r(eps) by F_r; F11 n_eff(u) of one roller; F12 St(s = 0) against k."""
    tag, figs = f"{fam.name}_{lv}", []
    recs = [{"epsilon": k["epsilon"], "quantity": "J_r", "y": k["J_r_AF"], "series": f"F_r = {k['Fr_N'] / 1e3:g} kN",
             "source": "AxisForge"} for k in out["judge"] if k["judged"]]
    for n, label in ((N_LIGHT, "29/18 (light limit)"), (N_HEAVY, "10/9 (heavy limit)")):
        recs += jr_line(n, f"Eq. 7.20, n = {label}")
    figs.append(plots.load_zone_sweep(recs, fig_dir, "F3_s001", x="epsilon", x_label=r"$\varepsilon$",
                                      panels={"J_r": r"$J_r = F_r / (Z\,Q_{max})$"},
                                      limits={"J_r": round(sjovall_integrals(0.5, n=N_HEAVY)["J_r"], 4)},
                                      variant=f"jr_curve_{tag}",
                                      caption=f"{fam.name} {lv}: each point one AxisForge run (one s, one F_r, phase 0); "
                                              "Harris Eq. 7.22; the roller law lies between the two limits of D5 "
                                              "(n = 29/18 light, 10/9 heavy), the curves are bounds, not judges"))
    # F11: n_eff(u)
    law = out["tables"]["s001_roller_law"]
    zero = sorted((k for k in out["judge"] if k.get("judged") and k["s_um"] == 0.0), key=lambda k: k["Fr_N"])
    uu = np.geomspace(0.01, 100.0, 120)
    recs = [{"u": float(u), "quantity": "n", "y": n_eff_roller(float(u)), "series": CONT, "source": "r03"} for u in uu]
    for name, y in ((f"29/18 = {N_LIGHT:.3f} (light limit)", N_LIGHT), ("1.5 (ball)", 1.5),
                    (f"10/9 = {N_HEAVY:.3f} (heavy limit, ISO Eq. (34))", N_HEAVY)):
        recs += _flat(name, "n", "u", uu[[0, -1]], y)
    recs += [{"u": r["u"], "quantity": "n", "y": r["n_eff_lamina"], "series": "AxisForge law, 40 laminae",
              "source": "AxisForge"} for r in law if 0.01 <= r["u"] <= 100.0]
    recs += [{"u": k["u_max"], "quantity": "n", "y": k["n_eff_lamina"], "series": "most loaded roller, s = 0",
              "source": "AxisForge"} for k in zero]
    pts = "; ".join(f"{k['Fr_N'] / 1e3:g} kN: u {k['u_max']:.3f}, {k['n_eff']:.3f}" for k in zero)
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F11_s001", variant=f"n_eff_{tag}", x="u", log_x=True,
        x_label=r"$u = \delta / \delta_p$,  $\delta_p = 0.0007\,D_{we}$", y_lim={"n": (1.05, 1.70)},
        panels={"n": r"$n_{eff} = d\ln Q / d\ln\delta$"}, markersize=2.5,
        colours={CONT: "k", f"29/18 = {N_LIGHT:.3f} (light limit)": "0.45", "1.5 (ball)": "0.65",
                 f"10/9 = {N_HEAVY:.3f} (heavy limit, ISO Eq. (34))": "0.45",
                 "AxisForge law, 40 laminae": "tab:blue", "most loaded roller, s = 0": "tab:red"},
        caption=f"{fam.name} {lv}: one roller, ISO/TS 16281 Eqs (36), (41), (42); line r03 n_eff(u) = u Phi'/Phi; markers "
                "AxisForge law, finite difference\n(ripple of the 40 laminae); continuous n_eff at the most loaded "
                f"roller: {pts}"))
    # F12: St(s = 0) against k
    st = out["tables"]["s001_N0_St_zero_k"]
    ks = [r["k"] for r in st]
    recs = [{"k": r["k"], "quantity": "St", "y": r["St_cont"], "series": CONT, "source": "r03 ring"} for r in st]
    recs += [{"k": r["k"], "quantity": "St", "y": r["St_phase_half"], "series": "phase pi/Z (r03, AxisForge law)",
              "source": "r03"} for r in st]
    recs += [{"k": r["k"], "quantity": "St", "y": r["St_AF"], "series": "phase 0", "source": "AxisForge"} for r in st]
    for name, n in ((f"n = 29/18: {stribeck_constant(n=N_LIGHT):.3f}", N_LIGHT),
                    (f"n = 10/9: {stribeck_constant(n=N_HEAVY):.3f} (Harris Eq. 7.25)", N_HEAVY)):
        recs += _flat(name, "St", "k", ks[::len(ks) - 1], stribeck_constant(n=n))
    c = next(c for c in out["cases"] if c["s_um"] == 0.0)
    c_over_c0 = c["C_iso281_N"] / c["C0_N"]
    spread = max(abs(r["St_AF"] / r["St_phase_half"] - 1.0) for r in st)
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F12_s001", variant=f"St_zero_k_{tag}", x="k", log_x=True,
        x_label=r"$k = F_r / C_0$  ($C_0$ Harris Eq. 9.9)", panels={"St": r"$St = Z\,Q_{max} / F_r$, $s = 0$"},
        x_marks={"0.25 C": 0.25 * c_over_c0, "0.5 C": 0.5 * c_over_c0,
                 # A4 at phase 0: k St(k) = 5 (Q_max = Q_lim = C0 / (0.2 Z)), interpolated on the AxisForge points
                 "A4": float(np.exp(np.interp(np.log(5.0), np.log([r["k"] * r["St_AF"] for r in st]), np.log(ks))))},
        colours={CONT: "k", "phase pi/Z (r03, AxisForge law)": "tab:blue", "phase 0": "tab:red",
                 f"n = 29/18: {stribeck_constant(n=N_LIGHT):.3f}": "0.45",
                 f"n = 10/9: {stribeck_constant(n=N_HEAVY):.3f} (Harris Eq. 7.25)": "0.45"},
        caption=f"{fam.name} {lv}: NU210-like, Z = {c['Z']}, s = 0; phase 0 AxisForge, phase pi/Z r03 with the "
                f"AxisForge roller law (1-DOF ring exact at both);\nline the continuous ring of D5; the phase moves St "
                f"by up to {spread:.1%}; 0.25 C, 0.5 C: Harris p. 254 design loads; A4 at k = 5 / St"))
    return figs
